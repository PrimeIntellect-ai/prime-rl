"""vLLM extension using the public ModelExpress generator client."""

import atexit
import os
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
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
from prime_rl.inference.vllm.untrained_weights import drop_unbuilt_parameters, patch_untrained_weight_capture
from prime_rl.inference.vllm.worker.weight_transfer import WeightRPCMixin
from prime_rl.utils.sparse_weights import PULLING

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker
else:
    Worker = object

logger = init_logger("vllm.prime_rl.modelexpress")

STAGING_HEADROOM_BYTES = 1024**3
"""GPU memory to leave free next to the staging buffers, for the tensors that an install creates."""


def fitting_staging_buffers(count: int, buffer_bytes: int, free_bytes: int) -> int:
    """How many of ``count`` staging buffers to use. An update needs one, and more only make it faster."""
    return max(1, min(count, (free_bytes - STAGING_HEADROOM_BYTES) // buffer_bytes))


class ModelExpressWeightUpdateWorker(WeightRPCMixin, Worker):
    # The policy version in the live weights, None if unknown, as after a load from disk
    _held_version: int | None = None
    _sparse = None
    _sparse_failure: str | None = None
    _pull: Future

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
        self._server_url = f"{host}:{port}"
        self._generator = ModelExpressGeneratorClient.initialize(
            ModelExpressGeneratorConfig(
                engine_context=VllmGeneratorContext(
                    model=model,
                    vllm_config=self.vllm_config,
                    convert_native_to_hf=(lambda tensors: apply_prime_to_hf(tensors, chain)) if chain else None,
                ),
                model_name=model_config.served_model_name,
                server_url=self._server_url,
                source_order=(WeightSource.TRAINER,),
                worker_id=worker_id,
                staging_buffer_bytes=staging_buffer_bytes,
                staging_buffers_count=staging_buffers_count,
            )
        )
        atexit.register(self._generator.close)

    @torch.no_grad()
    def update_weights_from_modelexpress(self, version_uid: str, policy_version: int | None = None) -> None:
        if not version_uid:
            raise ValueError("modelexpress requires version_uid")
        self._held_version = None
        version = WeightVersionRef(version_uid)
        staged = self._generator.stage_weight(version=version)
        try:
            self._generator.apply_weight(staged)
        finally:
            staged.release()
        self._held_version = policy_version

    def start_sparse_pull(self, version_uid: str, policy_version: int) -> str | None:
        """Start to read what a version changed, next to the engine. Returns ``sparse_pull_refusal``."""
        from prime_rl.inference.vllm.worker.sparse_weights import SparseWeights

        self._pull = Future()
        if self._sparse is None and self._sparse_failure is None:
            try:
                model = cast(nn.Module, self.model_runner.get_model())
                self._sparse = SparseWeights(model, self._server_url, self.device, version_uid)
                self._pull_pool = ThreadPoolExecutor(1)
            except Exception as error:
                # On every worker of a tensor-parallel group alike, so that none tries again without the others
                self._sparse_failure = str(error) or repr(error)
        if self._sparse_failure is None:
            self._pull = self._pull_pool.submit(self._sparse.pull, version_uid, policy_version, self._held_version)
        else:
            self._pull.set_exception(RuntimeError(self._sparse_failure))
        return self.sparse_pull_refusal()

    def sparse_pull_refusal(self) -> str | None:
        """Why this worker cannot apply the version it reads: None once it can, ``PULLING`` until it knows."""
        if not self._pull.done():
            return PULLING
        error = self._pull.exception()
        if error is not None:
            logger.warning("Cannot apply a sparse weight update", exc_info=error)
        return None if error is None else str(error) or repr(error)

    def apply_sparse_weights(self, policy_version: int) -> str | None:
        """Apply the version that this worker read. Returns why the live weights are wrong now, or None."""
        from prime_rl.inference.sparse_reader import Refused

        self._held_version = None
        try:
            self._sparse.apply()
        except Exception as error:
            logger.warning("The live weights are not the trainer's after a sparse update", exc_info=error)
            if not isinstance(error, Refused):
                # The next one would fail too
                self._sparse_failure = f"an earlier sparse update failed: {error}"
            return str(error) or repr(error)
        self._held_version = policy_version
        return None
