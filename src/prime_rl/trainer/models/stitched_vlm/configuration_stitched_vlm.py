from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig

from prime_rl.trainer.models.moonvit import MoonViTConfig


class StitchedVLMConfig(PretrainedConfig):
    """A text model with a frozen donor vision tower (Kimi-K3's MoonViT-V2) and a fresh projector.

    The projector maps each merge window's vision features to one decoder position:
    ``Linear(merged, projector_hidden_size) -> GELU -> Linear(projector_hidden_size, d) -> RMSNorm(d)``.
    An image is spelled ``image_start_token_id``, one ``image_token_id`` per merge window, ``image_end_token_id``;
    the image tokens get the projected features and, with ``learned_image_delimiters``, the delimiters get two
    learned vectors instead of their (possibly untrained) embedding rows."""

    model_type = "stitched_vlm"
    sub_configs = {"text_config": AutoConfig, "vision_config": MoonViTConfig}

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vision_config: dict | MoonViTConfig | None = None,
        projector_hidden_size: int = 4096,
        projector_norm_eps: float = 1e-5,
        image_token_id: int = 151655,
        image_start_token_id: int = 151652,
        image_end_token_id: int = 151653,
        learned_image_delimiters: bool = True,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = AutoConfig.for_model(**text_config)
        if isinstance(vision_config, dict):
            vision_config = MoonViTConfig(**vision_config)
        self.text_config = text_config
        self.vision_config = MoonViTConfig() if vision_config is None else vision_config
        self.projector_hidden_size = projector_hidden_size
        self.projector_norm_eps = projector_norm_eps
        self.image_token_id = image_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.learned_image_delimiters = learned_image_delimiters
        if text_config is not None:
            kwargs.setdefault("tie_word_embeddings", getattr(text_config, "tie_word_embeddings", False))
        super().__init__(**kwargs)
