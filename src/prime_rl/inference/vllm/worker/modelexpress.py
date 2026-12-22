"""vLLM extension using the public ModelExpress generator client."""

import atexit
import inspect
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

from prime_rl.inference.patches import finalize_deepseek_v4_weights

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker
else:
    Worker = object


def redo_composed_loader_transforms(model: nn.Module) -> None:
    """Transform again each weight that loads through vLLM's ``composed_weight_loader``, which
    copies the checkpoint weight and then transforms it in place (Mamba's ``A = -exp(A_log)``).
    ModelExpress replays only the copies, so its install leaves these weights untransformed."""
    from vllm.model_executor.model_loader.weight_utils import composed_weight_loader

    composed = composed_weight_loader(None, None).__code__
    for param in model.parameters():
        loader = inspect.unwrap(getattr(param, "weight_loader", None))
        if getattr(loader, "__code__", None) is composed:
            transform = loader.__closure__[composed.co_freevars.index("fn")].cell_contents
            param.data.copy_(transform(param))


class ModelExpressWeightUpdateWorker(Worker):
    def weights_digest(self) -> dict:
        from prime_rl.inference.vllm.worker.digest import weights_digest

        return weights_digest(self)

    def liveness_probe(self) -> None:
        return None

    def init_broadcaster(
        self,
        host,
        port,
        rank_offset,
        inference_world_size,
        timeout,
        session_id="default",
        staging_buffer_bytes=None,
        staging_buffers_count=1,
    ):
        from transformers import AutoConfig

        from prime_rl.trainer.models import get_custom_causal_lm_cls
        from prime_rl.trainer.models.conversion_ops import apply_prime_to_hf

        # The trainer publishes PrimeRL-native tensors, so the conversion chain must come from the
        # PrimeRL config class registered on import above, not vLLM's own config class.
        model_config = self.model_runner.model_config
        hf_config = AutoConfig.from_pretrained(model_config.model, trust_remote_code=model_config.trust_remote_code)
        chain = get_custom_causal_lm_cls(hf_config).conversion_chain(hf_config)
        worker_id = f"{session_id}:{rank_offset + self.rank}"
        self._generator = ModelExpressGeneratorClient.initialize(
            ModelExpressGeneratorConfig(
                engine_context=VllmGeneratorContext(
                    model=cast(nn.Module, self.model_runner.get_model()),
                    vllm_config=self.vllm_config,
                    convert_native_to_hf=(lambda tensors: apply_prime_to_hf(tensors, chain)) if chain else None,
                ),
                model_name=self.model_runner.model_config.model,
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
        model = self.model_runner.get_model()
        redo_composed_loader_transforms(model)
        finalize_deepseek_v4_weights(model)
