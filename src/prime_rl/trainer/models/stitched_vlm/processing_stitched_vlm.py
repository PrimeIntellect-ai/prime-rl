import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from prime_rl.trainer.models.moonvit import MoonViTConfig, process_image
from prime_rl.trainer.models.stitched_vlm.configuration_stitched_vlm import StitchedVLMConfig


class MoonViTImageProcessor:
    """MoonViT's processor with the interface of an HF image processor, as renderers call it: uint8
    ``pixel_values`` ``(num_patches, 588)`` and ``image_grid_thw`` ``(num_images, 3)``."""

    def __init__(self, config: MoonViTConfig):
        self.config = config
        self.merge_size = config.merge_kernel_size

    def __call__(self, images: list[Image.Image], return_tensors: str = "np") -> dict[str, np.ndarray | torch.Tensor]:
        if return_tensors not in ("np", "pt"):
            raise ValueError(f"MoonViTImageProcessor returns numpy arrays or torch tensors, not {return_tensors!r}")
        processed = [process_image(image, self.config) for image in images]
        out = {
            "pixel_values": np.concatenate([pixels for pixels, _ in processed]),
            "image_grid_thw": np.array([grid for _, grid in processed], dtype=np.int64),
        }
        return {key: torch.from_numpy(value) for key, value in out.items()} if return_tensors == "pt" else out


class StitchedVLMProcessor:
    """The text model's tokenizer and MoonViT's image processor. The vision settings live in config.json, so
    saving writes nothing besides the tokenizer, which the checkpoint saves on its own."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, image_processor: MoonViTImageProcessor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    @classmethod
    def from_pretrained(cls, name: str, config: StitchedVLMConfig, **kwargs) -> "StitchedVLMProcessor":
        return cls(AutoTokenizer.from_pretrained(name, **kwargs), MoonViTImageProcessor(config.vision_config))

    def save_pretrained(self, directory) -> None:
        pass
