"""VLMs are the ``_CUSTOM_VLM_MAPPING`` models. They keep the vision encoder at ``model.model.visual``
and the decoder at ``model.model.language_model``; text models keep the decoder at ``model.model``."""

import base64
import itertools
from io import BytesIO

import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.utils.logger import get_logger


def get_vision_encoder(model: nn.Module) -> nn.Module | None:
    return getattr(model.model, "visual", None)


def get_language_model(model: nn.Module) -> nn.Module:
    return getattr(model.model, "language_model", model.model)


def get_layer_prefix(model: nn.Module) -> str:
    """Weight key prefix of the decoder layers."""
    return "model.language_model.layers." if hasattr(model.model, "language_model") else "model.layers."


def shuffle_images(mm_kwargs: dict[str, Tensor], seed: int) -> tuple[dict[str, Tensor], int]:
    """Swap the pixels of images that have the same ``image_grid_thw`` (so the same number of placeholder tokens),
    leaving no image in place where it has a partner. Returns the new kwargs and how many images moved."""
    grids = mm_kwargs["image_grid_thw"]
    lengths = grids.prod(-1).tolist()
    starts = [0, *itertools.accumulate(lengths)]
    blocks = [mm_kwargs["pixel_values"][start:end] for start, end in zip(starts, starts[1:])]
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, grid in enumerate(grids.tolist()):
        groups.setdefault(tuple(grid), []).append(index)
    generator = torch.Generator().manual_seed(seed)
    source = list(range(len(blocks)))
    for members in groups.values():
        if len(members) > 1:
            order = [members[i] for i in torch.randperm(len(members), generator=generator).tolist()]
            for target, donor in zip(order, order[1:] + order[:1]):
                source[target] = donor
    moved = sum(index != donor for index, donor in enumerate(source))
    return {**mm_kwargs, "pixel_values": torch.cat([blocks[donor] for donor in source])}, moved


def load_image(data_url: str) -> Image.Image:
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Multimodal training requires base64 data image URLs")
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return image.convert("RGB")


def setup_processor(config: TrainerModelConfig):
    """Load an ``AutoProcessor`` for VLM models. Returns ``None`` for text-only models."""
    from transformers import AutoProcessor

    logger = get_logger()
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
