from prime_rl.configs.base import BaseConfig


class VLMConfig(BaseConfig):
    """Vision-language model support."""

    freeze_vision_encoder: bool = True
    """Freeze the vision encoder parameters during training."""


class BaseModelConfig(BaseConfig):
    """The model a process loads."""

    name: str = "Qwen/Qwen3-0.6B"
    """HF model name or local path."""

    trust_remote_code: bool = False
    """Trust remote code when initializing the tokenizer."""


class TokenizerConfig(BaseConfig):
    """The tokenizer and chat template a process uses."""

    name: str | None = None
    """Tokenizer name or path. If None, the model's default tokenizer is used."""

    trust_remote_code: bool | None = None
    """Trust remote code when initializing the tokenizer. If None, inherits the model's ``trust_remote_code`` setting."""

    chat_template: str | None = None
    """Chat template for the tokenizer. Either a Jinja2 template string or a path to a template file. If None, the tokenizer's default chat template is used."""
