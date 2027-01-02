from typing import Literal

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PretrainedConfig

GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")
ATTENTION_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
SHORTCUT_MOE_LAYER_TYPES = ("shortcut_moe_gdp", "shortcut_moe_attn")
SHAPELESS_FIELDS = (
    "activation_clamp_value",
    "gdp_norm_eps",
    "num_experts_per_tok",
    "residual_in_fp32",
    "rms_norm_eps",
    "routed_scaling_factor",
    "wide_residual_retention_max_forget",
)
"""Fields that change what the model computes but no weight's shape, so that loading cannot notice a wrong default."""
LAYER_TYPES = (*GDP_LAYER_TYPES, *ATTENTION_LAYER_TYPES, "mlp")


def _check_shapeless_fields(text_config: dict) -> None:
    if missing := [field for field in SHAPELESS_FIELDS if field not in text_config]:
        raise ValueError(f"The Nemotron Shortcut checkpoint's text config lacks {missing}")


@strict
class Nemotron4TextConfig(PretrainedConfig):
    """The default sizes are placeholders: a checkpoint's config.json sets them."""

    model_type = "nemotron4_text"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 1024,
        intermediate_size: int = 4096,
        layer_types: list[str] | None = None,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 1,
        head_dim: int = 128,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-5,
        mlp_hidden_act: str = "relu2",
        activation_clamp_value: float | None = None,
        index_topk: int | None = None,
        index_head_dim: int = 128,
        gdp_num_heads: int = 8,
        gdp_num_groups: int = 8,
        gdp_head_dim: int = 64,
        gdp_key_head_dim: int = 128,
        gdp_num_householder: int = 2,
        gdp_conv_kernel: int = 4,
        gdp_norm_eps: float = 1e-5,
        gdp_g_clamp_value: float | None = None,
        n_routed_experts: int = 8,
        num_experts_per_tok: int = 2,
        moe_intermediate_size: int = 1024,
        moe_latent_size: int = 256,
        moe_shared_expert_intermediate_size: int | None = 1024,
        moe_use_norm_before_up_proj: bool = True,
        moe_shortcut_post_norm: bool = False,
        moe_router_bias_space: Literal["score", "logit"] = "score",
        routed_scaling_factor: float = 1.0,
        wide_residual_num_streams: int = 2,
        wide_residual_learned_retention: bool = True,
        wide_residual_retention_max_forget: float = 0.2,
        residual_in_fp32: bool = False,
        initializer_range: float = 0.02,
        load_balance_coeff: float | None = None,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        **kwargs,
    ) -> None:
        num_hidden_layers = kwargs.pop("num_hidden_layers", None)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.mlp_hidden_act = mlp_hidden_act
        self.activation_clamp_value = activation_clamp_value

        self.index_topk = index_topk
        self.index_head_dim = index_head_dim

        self.gdp_num_heads = gdp_num_heads
        self.gdp_num_groups = gdp_num_groups
        self.gdp_head_dim = gdp_head_dim
        self.gdp_key_head_dim = gdp_key_head_dim
        self.gdp_num_householder = gdp_num_householder
        self.gdp_conv_kernel = gdp_conv_kernel
        self.gdp_norm_eps = gdp_norm_eps
        self.gdp_g_clamp_value = gdp_g_clamp_value

        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.moe_use_norm_before_up_proj = moe_use_norm_before_up_proj
        self.moe_shortcut_post_norm = moe_shortcut_post_norm
        self.moe_router_bias_space = moe_router_bias_space
        self.routed_scaling_factor = routed_scaling_factor

        self.wide_residual_num_streams = wide_residual_num_streams
        self.wide_residual_learned_retention = wide_residual_learned_retention
        self.wide_residual_retention_max_forget = wide_residual_retention_max_forget
        self.residual_in_fp32 = residual_in_fp32

        self.initializer_range = initializer_range
        self.load_balance_coeff = load_balance_coeff

        # Checkpoint keys the text model does not use (e.g. the MTP head's) pass through, so an export keeps them.
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        # Set last: transformers checks `layer_types` in its own init and does not know this model's block types.
        self.layer_types = layer_types or ["linear_attention", "mlp", "shortcut_moe_gdp", "full_attention"]
        if unknown := set(self.layer_types) - set(LAYER_TYPES):
            raise ValueError(f"Unknown Nemotron Shortcut layer types: {sorted(unknown)}")
        if num_hidden_layers is not None and num_hidden_layers != len(self.layer_types):
            raise ValueError(
                f"num_hidden_layers={num_hidden_layers}, but layer_types has {len(self.layer_types)} layers"
            )

    def validate_layer_type(self) -> None:
        """Replaces transformers' own check, which also runs on save and does not know this model's block types.

        `strict` makes the class use this override. `__init__` has already checked the types.
        """

    @classmethod
    def from_dict(cls, config_dict: dict, **kwargs):
        _check_shapeless_fields(config_dict)
        return super().from_dict(config_dict, **kwargs)

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @num_hidden_layers.setter
    def num_hidden_layers(self, value: int) -> None:
        self.layer_types = self.layer_types[:value]


class Nemotron4Config(PretrainedConfig):
    """A Nemotron Shortcut checkpoint's config, trained on text only: vision keys pass through."""

    model_type = "nemotron4"
    sub_configs = {"text_config": Nemotron4TextConfig}

    def __init__(
        self,
        text_config: Nemotron4TextConfig | dict | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = Nemotron4TextConfig(**text_config)
        self.text_config = text_config or Nemotron4TextConfig()

        for token in ("pad_token_id", "bos_token_id", "eos_token_id"):
            kwargs.setdefault(token, getattr(self.text_config, token))
        if tie_word_embeddings and not self.text_config.tie_word_embeddings:
            raise ValueError("vLLM reads tie_word_embeddings from the text_config, where it is not set")
        super().__init__(tie_word_embeddings=self.text_config.tie_word_embeddings, **kwargs)

    @classmethod
    def from_dict(cls, config_dict: dict, **kwargs):
        _check_shapeless_fields(config_dict.get("text_config", {}))
        return super().from_dict(config_dict, **kwargs)


__all__ = ["Nemotron4Config", "Nemotron4TextConfig"]
