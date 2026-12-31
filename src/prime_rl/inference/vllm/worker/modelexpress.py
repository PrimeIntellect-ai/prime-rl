"""vLLM extension using the public ModelExpress generator client."""

import atexit
import os
import uuid
from typing import TYPE_CHECKING, cast

import torch
from modelexpress_rl import (
    ModelExpressGeneratorClient,
    ModelExpressGeneratorConfig,
    VllmGeneratorContext,
    WeightSource,
    WeightVersionRef,
)
from torch import nn
from vllm.logger import init_logger

from prime_rl.inference.vllm.qwen38_weight_loading import install_host_tables_in_place
from prime_rl.inference.vllm.slice_reads import patch_slice_reads
from prime_rl.inference.vllm.untrained_weights import (
    drop_unbuilt_parameters,
    patch_untrained_weight_capture,
    skipped_weights,
)
from prime_rl.inference.vllm.worker.weight_transfer import WeightRPCMixin

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

    from prime_rl.inference.adapter_reader import AdapterReader
    from prime_rl.inference.sparse_weights.updater import SparseUpdater
else:
    Worker = object

logger = init_logger("vllm.prime_rl.modelexpress")

STAGING_HEADROOM_BYTES = 1024**3
"""GPU memory to leave free next to the staging buffers, for the tensors that an install creates."""


def fitting_staging_buffers(count: int, buffer_bytes: int, free_bytes: int) -> int:
    """How many of ``count`` staging buffers to use. An update needs one, and more only make it faster."""
    return max(1, min(count, (free_bytes - STAGING_HEADROOM_BYTES) // buffer_bytes))


class ModelExpressWeightUpdateWorker(WeightRPCMixin, Worker):
    _sparse: "SparseUpdater | None" = None
    _adapters: "AdapterReader | None" = None

    def liveness_probe(self) -> None:
        return None

    def init_broadcaster(
        self,
        host,
        port,
        timeout,
        session_id,
        staging_buffer_bytes=None,
        staging_buffers_count=1,
    ):
        # The id names this worker's MX registration, version leases and NIXL agent, so it must be unique per worker.
        # vLLM's ranks and device indices are not: they restart in every data-parallel engine, every external-LB server
        # and every P/D role. Nor are process ids, across containers that share a GPU. The GPU's UUID, the process id
        # and a nonce the worker draws once together are, without any knowledge of the inference layout.
        if getattr(self, "_mx_nonce", None) is None:
            self._mx_nonce = uuid.uuid4().hex[:8]
        gpu_uuid = getattr(torch, self.device.type).get_device_properties(self.device).uuid
        worker_id = f"{session_id}:{gpu_uuid}:{os.getpid()}:{self._mx_nonce}"
        # Admin planes that discover engines call this before every update; the client the engine runs stays.
        previous = getattr(self, "_generator", None)
        if previous is not None and previous.worker_id == worker_id:
            return
        if previous is not None:
            previous.close()

        from transformers import AutoConfig

        from prime_rl.trainer.models import get_custom_causal_lm_cls
        from prime_rl.trainer.models.conversion_ops import apply_prime_to_hf

        patch_untrained_weight_capture()
        patch_slice_reads()
        # The trainer publishes PrimeRL-native tensors, so the conversion chain must come from the
        # PrimeRL config class registered on import above, not vLLM's own config class.
        model_config = self.model_runner.model_config
        hf_config = AutoConfig.from_pretrained(model_config.model, trust_remote_code=model_config.trust_remote_code)
        chain = get_custom_causal_lm_cls(hf_config).conversion_chain(hf_config)
        model = cast(nn.Module, self.model_runner.get_model())
        drop_unbuilt_parameters(model)
        install_host_tables_in_place(model)
        if staging_buffer_bytes is not None:
            # vLLM has allocated its KV cache by now, so this is the memory outside its budget.
            free_bytes, _ = getattr(torch, self.device.type).mem_get_info(self.device)
            requested_buffers = staging_buffers_count
            staging_buffers_count = fitting_staging_buffers(requested_buffers, staging_buffer_bytes, free_bytes)
            if staging_buffers_count < requested_buffers:
                logger.info(
                    "Staging weight updates in %d buffer(s) instead of %d: %.1f GiB of GPU memory are free",
                    staging_buffers_count,
                    requested_buffers,
                    free_bytes / 1024**3,
                )
        self._generator = ModelExpressGeneratorClient.initialize(
            ModelExpressGeneratorConfig(
                engine_context=VllmGeneratorContext(
                    model=model,
                    vllm_config=self.vllm_config,
                    convert_native_to_hf=(lambda tensors: apply_prime_to_hf(tensors, chain)) if chain else None,
                ),
                model_name=model_config.served_model_name,
                server_url=f"{host}:{port}",
                source_order=(WeightSource.TRAINER,),
                worker_id=worker_id,
                staging_buffer_bytes=staging_buffer_bytes,
                staging_buffers_count=staging_buffers_count,
            )
        )
        atexit.register(self._generator.close)

    @torch.no_grad()
    def update_weights_from_modelexpress(self, version_uid: str) -> None:
        if not version_uid:
            raise ValueError("modelexpress requires version_uid")
        if self._sparse is not None:
            self._sparse.forget_version()
        version = WeightVersionRef(version_uid)
        staged = self._generator.stage_weight(version=version)
        try:
            self._generator.apply_weight(staged)
        finally:
            staged.release()

    def weight_formats(self, tensors: dict[str, tuple[str, list[int]]]) -> dict[str, str]:
        """In which format this worker keeps each checkpoint tensor that it holds, "" for as it is."""
        from prime_rl.inference.sparse_weights.reader import DTYPES
        from prime_rl.inference.vllm.worker.sparse_weights import weight_formats

        model = cast(nn.Module, self.model_runner.get_model())
        return weight_formats(model, {name: (tuple(shape), DTYPES[dtype]) for name, (dtype, shape) in tensors.items()})

    def start_sparse_pull(self, server_url: str, version_uid: str, policy_version: int) -> None:
        """Start to read what a version changed, next to the engine."""
        from prime_rl.inference.sparse_weights.reader import SparseReader, TrainerMemory
        from prime_rl.inference.vllm.worker.sparse_weights import shard_workers, sparse_updater

        workers = shard_workers(self.device)
        with workers.together():
            is_current = self._sparse is not None and self._sparse.reader.memory.is_from_trainer_of(version_uid)
        if workers.anywhere(not is_current):
            memory = updater = None
            try:
                with workers.together():
                    if self._sparse is not None:
                        self._sparse.close()
                        self._sparse = None
                    model = cast(nn.Module, self.model_runner.get_model())
                    memory = TrainerMemory(server_url, self.device.index, version_uid)
                    reader = SparseReader(memory, version_uid)
                updater = sparse_updater(model, reader, self.device)
                with workers.together():
                    skipped_weights(model, set(updater.weights.param_names), self.load_config.load_format)
            except BaseException:
                if updater is not None:
                    updater.close()
                elif memory is not None:
                    memory.close()
                raise
            self._sparse = updater
        self._sparse.start_pull(version_uid, policy_version)

    def sparse_pull_done(self) -> bool:
        """Whether the read has ended. Raises what it raised."""
        return self._sparse.pull_done()

    def apply_sparse_weights(self) -> None:
        """Bring the live weights to the version that this worker read last."""
        self._sparse.apply()

    def start_adapter_pull(self, server_url: str, version_uid: str) -> None:
        """Start to read the LoRA adapter of a version, next to the engine."""
        if self._adapters is None:
            from prime_rl.inference.adapter_reader import AdapterReader
            from prime_rl.inference.vllm.worker.adapter import load_adapters_from_memory

            self._adapters = AdapterReader(self.device.index)
            load_adapters_from_memory(self.model_runner.lora_manager, self._adapters)
        self._adapters.start_pull(server_url, version_uid)

    def adapter_pull_done(self) -> bool:
        """Whether the read has ended. Raises what it raised."""
        return self._adapters.pull_done()
