"""HF <-> PrimeRL weight conversion for Amazon Ergo.

The checkpoint fuses the query, key and value projections, and already stacks the experts of a layer. It stores the
router, expert and shared-expert weights as ``[in, out]``, where PrimeRL and ``nn.Linear`` hold ``[out, in]``. The
shared expert's are square, so a missing transpose would not change their shape.
"""

from dataclasses import dataclass

from torch import Tensor

from prime_rl.trainer.models.conversion_ops import ConvOp, Rename, SplitConcat

MODEL_NAMES = (
    ("tok_embeddings.weight", "model.embed_tokens.weight"),
    ("norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
)
LAYER_NAMES = (
    ("attention.wo.weight", "self_attn.o_proj.weight"),
    ("attention.q_norm.weight", "self_attn.q_norm.weight"),
    ("attention.k_norm.weight", "self_attn.k_norm.weight"),
    ("attention_norm.weight", "input_layernorm.weight"),
    ("post_attention_norm.weight", "post_attention_layernorm.weight"),
    ("post_attention_residual.scale", "attention_residual_gate.weight"),
    ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
    ("post_ffn_norm.weight", "post_feedforward_layernorm.weight"),
    ("post_ffn_residual.scale", "feedforward_residual_gate.weight"),
)
DENSE_NAMES = (
    ("feed_forward.up.weight", "mlp.up_proj.weight"),
    ("feed_forward.down.weight", "mlp.down_proj.weight"),
)
MOE_NAMES = (
    ("feed_forward.router_bias", "mlp.router.selection_bias"),
    ("feed_forward.expert_output_norm.scale", "mlp.experts.output_norm.weight"),
    ("feed_forward.shared_expert_output_norm.scale", "mlp.shared_expert.norm.weight"),
)
MOE_TRANSPOSED_2D_NAMES = (
    ("feed_forward.gate_kernel", "mlp.router.gate.weight"),
    ("feed_forward.shared_up_proj", "mlp.shared_expert.up_proj.weight"),
    ("feed_forward.shared_down_proj", "mlp.shared_expert.down_proj.weight"),
)
MOE_TRANSPOSED_EXPERT_NAMES = (
    ("feed_forward.up_proj", "mlp.experts.up_proj"),
    ("feed_forward.down_proj", "mlp.experts.down_proj"),
)


@dataclass
class RenameTransposed(ConvOp):
    """Rename a weight and swap its last two dims."""

    hf: str
    prime: str
    preserves_rows: bool = False

    def hf_to_prime(self, sd: dict[str, Tensor]) -> None:
        if self.hf in sd:
            sd[self.prime] = sd.pop(self.hf).transpose(-2, -1)

    def prime_to_hf(self, sd: dict[str, Tensor]) -> None:
        if self.prime in sd:
            sd[self.hf] = sd.pop(self.prime).transpose(-2, -1)


def is_hf_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(
        name.endswith("attention.wqkv.weight") or name in ("tok_embeddings.weight", "norm.weight", "output.weight")
        for name in state_dict
    )


def is_prime_state_dict(state_dict: dict[str, Tensor]) -> bool:
    # NCCL weight broadcast converts one layer at a time plus a non-layer group (embeddings, final norm, lm_head).
    return any(
        name.endswith("self_attn.q_proj.weight")
        or name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
        for name in state_dict
    )


def conversion_chain(config) -> list[ConvOp]:
    query_size = config.num_attention_heads * config.head_dim
    key_value_size = config.num_key_value_heads * config.head_dim

    ops: list[ConvOp] = [Rename(hf, prime) for hf, prime in MODEL_NAMES]
    for layer_idx, mlp_type in enumerate(config.mlp_layer_types):
        hf_layer, prime_layer = f"layers.{layer_idx}", f"model.layers.{layer_idx}"
        ops.append(
            SplitConcat(
                combined=f"{hf_layer}.attention.wqkv.weight",
                parts=[
                    (f"{prime_layer}.self_attn.q_proj.weight", query_size),
                    (f"{prime_layer}.self_attn.k_proj.weight", key_value_size),
                    (f"{prime_layer}.self_attn.v_proj.weight", key_value_size),
                ],
            )
        )
        names = LAYER_NAMES + (DENSE_NAMES if mlp_type == "dense" else MOE_NAMES)
        ops.extend(Rename(f"{hf_layer}.{hf}", f"{prime_layer}.{prime}") for hf, prime in names)
        if mlp_type == "sparse":
            ops.extend(
                RenameTransposed(f"{hf_layer}.{hf}", f"{prime_layer}.{prime}") for hf, prime in MOE_TRANSPOSED_2D_NAMES
            )
            ops.extend(
                RenameTransposed(f"{hf_layer}.{hf}", f"{prime_layer}.{prime}", preserves_rows=True)
                for hf, prime in MOE_TRANSPOSED_EXPERT_NAMES
            )
    return ops


__all__ = ["conversion_chain", "is_hf_state_dict", "is_prime_state_dict"]
