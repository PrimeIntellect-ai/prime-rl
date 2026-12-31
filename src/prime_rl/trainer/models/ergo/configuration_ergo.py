from transformers.configuration_utils import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    """Configuration for Amazon Ergo. Field names are those of the released `config.json`, which vLLM reads too."""

    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 1_000_000.0,
        rms_norm_eps: float = 1e-12,
        initializer_range: float = 0.02,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int = 32768,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        moe_routed_scaling_factor: float = 8**0.5,
        moe_expert_output_rms_norm: bool = True,
        load_balance_coeff: float | None = None,
        layer_types: list[str] | None = None,
        mlp_layer_types: list[str] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        if global_attention_scale is not None:
            raise NotImplementedError("Ergo's global_attention_scale is not supported")
        if not moe_expert_output_rms_norm:
            raise NotImplementedError("Ergo requires moe_expert_output_rms_norm=True")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        self.load_balance_coeff = load_balance_coeff
        self.layer_types = layer_types or [
            "full_attention" if (layer + 1) % global_attention_every_n_layers == 0 else "sliding_attention"
            for layer in range(num_hidden_layers)
        ]
        self.mlp_layer_types = mlp_layer_types or [
            "dense" if layer < num_dense_blocks else "sparse" for layer in range(num_hidden_layers)
        ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


__all__ = ["ErgoConfig"]
