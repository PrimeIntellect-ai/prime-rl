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

from prime_rl.inference.vllm.qwen38_weight_loading import install_host_tables_in_place
from prime_rl.inference.vllm.slice_reads import patch_slice_reads
from prime_rl.inference.vllm.untrained_weights import drop_unbuilt_parameters, patch_untrained_weight_capture
from prime_rl.inference.vllm.worker.weight_transfer import WeightRPCMixin
from prime_rl.utils.nixl import allow_transfers_without_network

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker
else:
    Worker = object


class ModelExpressWeightUpdateWorker(WeightRPCMixin, Worker):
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

        allow_transfers_without_network()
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
        version = WeightVersionRef(version_uid)
        staged = self._generator.stage_weight(version=version)
        try:
            self._generator.apply_weight(staged)
        finally:
            staged.release()
