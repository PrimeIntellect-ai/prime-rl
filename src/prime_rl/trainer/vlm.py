"""VLMs are the ``_CUSTOM_VLM_MAPPING`` models. They keep the vision encoder at ``model.model.visual``
and the decoder at ``model.model.language_model``; text models keep the decoder at ``model.model``."""

import base64
import contextlib
from collections.abc import Callable, Mapping
from io import BytesIO
from typing import Any
from urllib.request import urlopen

import torch
import torch.nn as nn
from PIL import ExifTags, Image, ImageOps
from torch import Tensor

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.transports.batch import MMRefs
from prime_rl.utils.logger import get_logger

ProcessImages = Callable[[list[Image.Image]], tuple[dict[str, Tensor], list[int]]]
"""Turns images into vision forward kwargs and the number of placeholder tokens of each image."""


def get_vision_encoder(model: nn.Module) -> nn.Module | None:
    return getattr(model.model, "visual", None)


def get_multimodal_projector(model: nn.Module) -> nn.Module | None:
    """The projector from vision features to decoder embeddings, when it is separate from the vision encoder."""
    return getattr(model.model, "multi_modal_projector", None)


def get_language_model(model: nn.Module) -> nn.Module:
    return getattr(model.model, "language_model", model.model)


def get_layer_prefix(model: nn.Module) -> str:
    """Weight key prefix of the decoder layers."""
    return "model.language_model.layers." if hasattr(model.model, "language_model") else "model.layers."


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert an image like vLLM, so training sees the picture that inference saw: apply the EXIF rotation and put
    transparent pixels on white."""
    with contextlib.suppress(Exception):  # damaged EXIF data
        if image.getexif().get(ExifTags.Base.Orientation, 1) != 1:
            image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        opaque = Image.new("RGB", image.size, "white")
        opaque.paste(image, mask=image.getchannel("A"))
        return opaque
    return image.convert("RGB")


def load_image(data_url: str) -> Image.Image:
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Multimodal training requires base64 data image URLs")
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return to_rgb(image)


def load_image_part(part: Mapping[str, Any]) -> Image.Image:
    """Load the image of a message's content part: a PIL image, bytes, a path, or a ``data:``, ``file:`` or
    ``http(s):`` URL."""
    keys = ("image", "image_url", "input_image", "url", "path")
    source = next((part[key] for key in keys if part.get(key) is not None), None)
    if isinstance(source, Mapping):  # an OpenAI image_url, or a Hugging Face image: {"bytes": ..., "path": ...}
        source = next((source[key] for key in ("url", "bytes", "path") if source.get(key) is not None), None)
    if source is None:
        raise ValueError(f"Image without a source: {dict(part)}")
    if isinstance(source, Image.Image):
        return to_rgb(source)
    if isinstance(source, str) and source.startswith(("data:", "file:", "http:", "https:")):
        with urlopen(source) as response:
            source = response.read()
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
        return to_rgb(image)


def process_qwen_vl_images(images: list[Image.Image], processor: Any) -> tuple[dict[str, Tensor], list[int]]:
    """``ProcessImages`` of the Qwen-VL models."""
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise ValueError("Multimodal samples require a model image processor")
    processed = image_processor(images=images, return_tensors="pt")
    kwargs = {key: torch.as_tensor(processed[key]).contiguous() for key in ("pixel_values", "image_grid_thw")}
    merge_size = int(image_processor.merge_size)
    lengths = [int(grid.prod()) // (merge_size * merge_size) for grid in kwargs["image_grid_thw"].reshape(-1, 3)]
    return kwargs, lengths


def materialize_images(refs: MMRefs, process_images: ProcessImages) -> dict[str, Tensor]:
    """Decode the image refs of a micro batch into vision forward kwargs."""
    kwargs, lengths = process_images([load_image(ref.url) for ref in refs.images])
    expected = [ref.length for ref in refs.images]
    if lengths != expected:
        raise ValueError(f"Image placeholder lengths differ from vLLM: expected {expected}, got {lengths}")
    return kwargs


def setup_processor(config: TrainerModelConfig):
    """Load an ``AutoProcessor`` for VLM models. Returns ``None`` for text-only models."""
    from transformers import AutoConfig, AutoProcessor

    import prime_rl.trainer.models  # noqa: F401  (registers the PrimeRL configs with AutoConfig)

    logger = get_logger()
    model_config = AutoConfig.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    if model_config.model_type == "stitched_vlm":
        from prime_rl.trainer.models.stitched_vlm.processing_stitched_vlm import StitchedVLMProcessor

        logger.info("Loaded multimodal processor: StitchedVLMProcessor")
        return StitchedVLMProcessor.from_pretrained(config.name, model_config)
    try:
        processor = AutoProcessor.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    except (ValueError, OSError, KeyError) as e:
        logger.debug(f"No AutoProcessor available for {config.name} ({type(e).__name__}); treating as text-only.")
        return None
    if not (getattr(processor, "image_processor", None) or getattr(processor, "video_processor", None)):
        logger.debug(f"AutoProcessor for {config.name} has no image/video processor; treating as text-only.")
        return None
    logger.info(f"Loaded multimodal processor: {type(processor).__name__}")
    return processor
