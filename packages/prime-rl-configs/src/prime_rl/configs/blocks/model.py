from urllib.parse import urlsplit

from pydantic import model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import REMOTE_URL_SCHEMES, split_remote_step_url


class VLMConfig(BaseConfig):
    """Vision-language model support."""

    freeze_vision_encoder: bool = True
    """Freeze the vision encoder parameters during training."""

    freeze_language_model: bool = False
    """Train only the multimodal projector (and the vision encoder, if not frozen): the language model's
    embeddings, layers and LM head stay fixed, e.g. to align a fresh projector to a pretrained text model."""

    freeze_projector: bool = False
    """Freeze the multimodal projector, when the model has one apart from the vision encoder, e.g. to train the
    language model on an already aligned projector."""

    @model_validator(mode="after")
    def check_something_trains(self):
        if self.freeze_language_model and self.freeze_projector and self.freeze_vision_encoder:
            raise ValueError("model.vlm freezes the language model, the projector and the vision encoder")
        return self


class BaseModelConfig(BaseConfig):
    """The model a process loads."""

    name: str = "Qwen/Qwen3-0.6B"
    """HF model name, local path, or remote checkpoint step URL (``s3://.../step_<N>``)."""

    trust_remote_code: bool = False
    """Trust remote code when initializing the tokenizer."""

    @model_validator(mode="after")
    def check_remote_model_name(self):
        if "://" in self.name:
            scheme = urlsplit(self.name).scheme.lower()
            if scheme not in REMOTE_URL_SCHEMES:
                raise ValueError(
                    f"model.name {self.name!r}: remote step URLs must use one of {sorted(REMOTE_URL_SCHEMES)}"
                )
            split_remote_step_url(self.name, field="model.name")
        return self


class TokenizerConfig(BaseConfig):
    """The tokenizer and chat template a process uses."""

    name: str | None = None
    """Tokenizer name or path. If None, the model's default tokenizer is used."""

    trust_remote_code: bool | None = None
    """Trust remote code when initializing the tokenizer. If None, inherits the model's ``trust_remote_code`` setting."""

    chat_template: str | None = None
    """Chat template for the tokenizer. Either a Jinja2 template string or a path to a template file. If None, the tokenizer's default chat template is used."""
