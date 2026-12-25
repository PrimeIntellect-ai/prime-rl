"""vLLM multimodal processing for stitched VLMs, with the trainer's image processor.

A prompt spells an image as ``image_start_token_id``, one ``image_token_id`` and ``image_end_token_id``; the image
token becomes one per merge window of the image's MoonViT grid, and those are the positions that get image features.
"""

import functools
from collections.abc import Mapping, Sequence

import torch
from transformers import BatchFeature
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)

from prime_rl.trainer.models.moonvit import MoonViTConfig, plan_resize
from prime_rl.trainer.models.stitched_vlm import StitchedVLMConfig
from prime_rl.trainer.models.stitched_vlm.processing_stitched_vlm import MoonViTImageProcessor


@functools.cache
def largest_image(patch_size: int, merge: int, max_patches: int, max_patches_per_side: int) -> ImageSize:
    """The image size with the most decoder tokens (then patches) under the budget, found as vLLM's Kimi-K3
    processor does: over the widest image of each width and height in patches."""
    config = MoonViTConfig(
        patch_size=patch_size,
        merge_kernel_size=merge,
        max_patches=max_patches,
        max_patches_per_side=max_patches_per_side,
    )
    max_side = max_patches_per_side * patch_size
    best_score, best_size = (-1, -1), (max_side, max_side)
    for width_patches in range(max_patches_per_side + 1):
        width = min((width_patches + 1) * patch_size - 1, max_side)
        for height_patches in range(width_patches, max_patches_per_side + 1):
            height = min((height_patches + 1) * patch_size - 1, max_side)
            plan = plan_resize(width, height, config)
            grid_height, grid_width = plan.grid_hw
            score = (plan.num_tokens, grid_height * grid_width)
            if score > best_score:
                best_score, best_size = score, (width, height)
    return ImageSize(*best_size)


class StitchedVLMProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> StitchedVLMConfig:
        return self.ctx.get_hf_config(StitchedVLMConfig)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}


class StitchedVLMDummyInputsBuilder(BaseDummyInputsBuilder[StitchedVLMProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        config = self.info.get_hf_config()
        image = [config.image_start_token_id, config.image_token_id, config.image_end_token_id]
        return self.info.get_tokenizer().decode(image) * mm_counts.get("image", 0)

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: MultiModalDummyOptions
    ) -> MultiModalDataDict:
        vision = self.info.get_hf_config().vision_config
        size = largest_image(
            vision.patch_size, vision.merge_kernel_size, vision.max_patches, vision.max_patches_per_side
        )
        return {
            "image": self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class StitchedVLMMultiModalProcessor(BaseMultiModalProcessor[StitchedVLMProcessingInfo]):
    def _call_hf_processor(self, hf_data: Mapping[str, object], hf_kwargs: Mapping[str, object]) -> BatchFeature:
        processor = MoonViTImageProcessor(self.info.get_hf_config().vision_config)
        return BatchFeature(processor(hf_data["images"], return_tensors="pt"))

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3), dtype=torch.long))
        return {
            "pixel_values": MultiModalFieldConfig.flat_from_sizes("image", grid_thw.prod(-1)),
            # The tower reads the grids on the device; their sizes split its output on the host.
            "image_grid_thw": MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.get_hf_config()
        windows = config.vision_config.merge_kernel_size**2

        def replacement(item_idx: int) -> list[int]:
            grid_thw = out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            return [config.image_token_id] * (int(grid_thw.prod()) // windows)

        return [PromptReplacement(modality="image", target=[config.image_token_id], replacement=replacement)]
