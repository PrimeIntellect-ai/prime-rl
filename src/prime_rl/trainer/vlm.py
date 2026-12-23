"""VLMs are the ``_CUSTOM_VLM_MAPPING`` models. They keep the vision encoder at ``model.model.visual``
and the decoder at ``model.model.language_model``; text models keep the decoder at ``model.model``."""

import base64
from io import BytesIO

import torch.nn as nn
from PIL import Image

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.utils.logger import get_logger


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


def load_image(data_url: str) -> Image.Image:
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Multimodal training requires base64 data image URLs")
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return image.convert("RGB")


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
