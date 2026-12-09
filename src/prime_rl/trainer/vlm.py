"""VLMs are the ``_CUSTOM_VLM_MAPPING`` models. They keep the vision encoder at ``model.model.visual``
and the decoder at ``model.model.language_model``; text models keep the decoder at ``model.model``."""

import base64
import time
from io import BytesIO

import torch.nn as nn
from PIL import Image

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.utils.logger import get_logger


def get_vision_encoder(model: nn.Module) -> nn.Module | None:
    return getattr(model.model, "visual", None)


def get_language_model(model: nn.Module) -> nn.Module:
    return getattr(model.model, "language_model", model.model)


def get_layer_prefix(model: nn.Module) -> str:
    """Weight key prefix of the decoder layers."""
    return "model.language_model.layers." if hasattr(model.model, "language_model") else "model.layers."


SEPARATE_VISION_PREFIX = "model.visual."


def separately_loaded_vision_keys(model: nn.Module) -> list[str]:
    """The state dict keys of a vision encoder whose weights load from an HF checkpoint apart from the language model
    (``[model.vlm] vision_weights``), as for Nemotron-H Omni, whose SFT checkpoints hold only the language model."""
    if not getattr(model, "loads_vision_weights_separately", False):
        return []
    return [key for key in model.state_dict() if key.startswith(SEPARATE_VISION_PREFIX)]


def load_image(data_url: str) -> Image.Image:
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Multimodal training requires base64 data image URLs")
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return image.convert("RGB")


def setup_processor(config: TrainerModelConfig, required: bool = False):
    """Load an ``AutoProcessor`` for VLM models. Returns ``None`` for text-only models.

    With ``required`` (multimodal training), a failed load is retried and then raised with its cause, instead of
    being read as a text-only model.
    """
    from transformers import AutoProcessor

    logger = get_logger()
    attempts = 3 if required else 1
    for attempt in range(1, attempts + 1):
        try:
            processor = AutoProcessor.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
            break
        except (ValueError, OSError, KeyError) as e:
            if not required:
                logger.debug(
                    f"No AutoProcessor available for {config.name} ({type(e).__name__}); treating as text-only."
                )
                return None
            logger.warning(
                f"Loading the AutoProcessor for {config.name} failed (attempt {attempt}/{attempts}): "
                f"{type(e).__name__}: {e}"
            )
            if attempt == attempts:
                raise
            time.sleep(10 * attempt)
    if not (getattr(processor, "image_processor", None) or getattr(processor, "video_processor", None)):
        log = logger.warning if required else logger.debug
        log(f"AutoProcessor for {config.name} ({type(processor).__name__}) has no image/video processor")
        return None
    logger.info(f"Loaded multimodal processor: {type(processor).__name__}")
    return processor
