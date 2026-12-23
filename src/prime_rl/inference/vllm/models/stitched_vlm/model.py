"""Stitched VLMs in vLLM: any vLLM text model, the trainer's MoonViT tower and the trainer's projector.

The image embeddings are those of the trainer's ``StitchedInnerModel.embed_images``. The tower's features are the
encoder outputs vLLM caches; the projector runs when they are put into the token embeddings, so the cache holds
outputs of frozen weights only and stays valid when the projector's weights are updated. With learned delimiters,
every ``image_start_token_id`` and ``image_end_token_id`` gets the projector's learned vector, as in training, where
they come only with an image.
"""

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import MultiModalEmbeddings, SupportsMultiModal
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from prime_rl.inference.vllm.models.stitched_vlm.processing import (
    StitchedVLMDummyInputsBuilder,
    StitchedVLMMultiModalProcessor,
    StitchedVLMProcessingInfo,
)
from prime_rl.trainer.models.moonvit import MoonViT
from prime_rl.trainer.models.stitched_vlm import StitchedVLMConfig
from prime_rl.trainer.models.stitched_vlm.modeling_stitched_vlm import VisionProjector


@MULTIMODAL_REGISTRY.register_processor(
    StitchedVLMMultiModalProcessor,
    info=StitchedVLMProcessingInfo,
    dummy_inputs=StitchedVLMDummyInputsBuilder,
)
class StitchedVLMForConditionalGeneration(nn.Module, SupportsMultiModal):
    # Checkpoints keep the text model's own names next to model.visual.* and model.multi_modal_projector.*.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.multi_modal_projector.": "multi_modal_projector.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # For vLLM's chat API, with the image tokens tools/stitch_vlm.py picks by default.
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: StitchedVLMConfig = vllm_config.model_config.hf_config
        self.config = config
        # The vision side runs unquantized in bf16, as in training.
        with self._mark_tower_model(vllm_config, "image"):
            attn_impl = (
                "flash_attention_4" if current_platform.is_device_capability_family(100) else "flash_attention_2"
            )
            self.visual = MoonViT(config.vision_config, attn_impl=attn_impl).to(torch.bfloat16)
        self.multi_modal_projector = VisionProjector(config).to(torch.bfloat16)
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        """Per image, the tower's features of its merge windows, ``(num_tokens, merged_size)``."""
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is None:
            return []
        grid_thw = kwargs["image_grid_thw"]
        features = self.visual(pixel_values, grid_thw.to(pixel_values.device, non_blocking=True))
        windows = self.config.vision_config.merge_kernel_size**2
        return features.split((grid_thw.prod(-1) // windows).tolist())

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeds = self.language_model.embed_input_ids(input_ids)
        projector = self.multi_modal_projector
        if multimodal_embeddings is not None and len(multimodal_embeddings) > 0:
            embeds[is_multimodal] = projector(torch.cat(list(multimodal_embeddings))).to(embeds.dtype)
        if projector.image_start is not None:
            for token_id, vector in (
                (self.config.image_start_token_id, projector.image_start),
                (self.config.image_end_token_id, projector.image_end),
            ):
                embeds = torch.where((input_ids == token_id).unsqueeze(-1), vector.to(embeds.dtype), embeds)
        return embeds

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights, mapper=self.hf_to_vllm_mapper)
