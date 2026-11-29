from transformers.configuration_utils import PretrainedConfig

# Kimi-Linear-48B-A3B: KDA in three of every four layers, NoPE MLA in the rest and the last layer.
_DEFAULT_LINEAR_ATTN_CONFIG = {
    "full_attn_layers": [4, 8, 12, 16, 20, 24, 27],
    "kda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26],
    "num_heads": 32,
    "head_dim": 128,
    "short_conv_kernel_size": 4,
}


class KimiLinearConfig(PretrainedConfig):
    """Configuration of Moonshot AI's Kimi Linear, with the checkpoint's own argument names.

    The defaults are those of `moonshotai/Kimi-Linear-48B-A3B-Instruct`. `linear_attn_config` numbers its
    `kda_layers` and `full_attn_layers` from 1.
    """

    model_type = "kimi_linear"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 163840,
        hidden_size: int = 2304,
        head_dim: int | None = None,
        intermediate_size: int = 9216,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        hidden_act: str = "silu",
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int | None = 163839,
        bos_token_id: int | None = 163584,
        eos_token_id: int | list[int] | None = 163586,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
        tie_word_embeddings: bool = False,
        moe_intermediate_size: int | None = 1024,
        moe_renormalize: bool = True,
        moe_router_activation_func: str = "sigmoid",
        num_experts: int | None = 256,
        num_experts_per_token: int | None = 8,
        num_shared_experts: int = 1,
        routed_scaling_factor: float = 2.446,
        first_k_dense_replace: int = 1,
        moe_layer_freq: int = 1,
        use_grouped_topk: bool = True,
        num_expert_group: int = 1,
        topk_group: int = 1,
        q_lora_rank: int | None = None,
        kv_lora_rank: int | None = 512,
        qk_nope_head_dim: int | None = 128,
        qk_rope_head_dim: int | None = 64,
        v_head_dim: int | None = 128,
        mla_use_nope: bool = True,
        num_nextn_predict_layers: int = 0,
        linear_attn_config: dict | None = None,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.mla_use_nope = mla_use_nope

        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.moe_renormalize = moe_renormalize
        self.num_shared_experts = num_shared_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_router_activation_func = moe_router_activation_func
        self.moe_intermediate_size = moe_intermediate_size
        self.first_k_dense_replace = first_k_dense_replace
        self.moe_layer_freq = moe_layer_freq
        self.use_grouped_topk = use_grouped_topk
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.num_nextn_predict_layers = num_nextn_predict_layers

        self.linear_attn_config = dict(
            _DEFAULT_LINEAR_ATTN_CONFIG if linear_attn_config is None else linear_attn_config
        )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def layer_types(self) -> list[str]:
        """Each layer's token mixer: `linear_attention` (KDA) or `full_attention` (MLA)."""
        kda_layers = set(self.linear_attn_config["kda_layers"])
        return [
            "linear_attention" if layer_idx + 1 in kda_layers else "full_attention"
            for layer_idx in range(self.num_hidden_layers)
        ]

    @property
    def mlp_layer_types(self) -> list[str]:
        """Each layer's channel mixer: `sparse` (MoE) or `dense`."""
        return [
            "sparse"
            if self.num_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
            else "dense"
            for layer_idx in range(self.num_hidden_layers)
        ]

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


__all__ = ["KimiLinearConfig"]
