"""HF<->PrimeRL weight conversion for Kimi Linear, as a declarative op chain.

* MoE layers: the checkpoint's ``block_sparse_moe`` is PrimeRL's ``mlp``. The router ``gate.weight`` and
  ``gate.e_score_correction_bias`` become ``mlp.router.gate.weight`` and ``mlp.router.selection_bias``, the
  per-expert ``w1``/``w2``/``w3`` stack into ``mlp.experts.{gate,down,up}_proj``, and ``shared_experts`` is
  ``mlp.shared_expert``. The prime-only runtime buffer ``mlp.tokens_per_expert`` is dropped on the way to HF.
* KDA's ``A_log`` and ``dt_bias`` sit on a decay submodule (``self_attn.decay.A_log``), which stays in FP32. The
  checkpoint stores ``A_log`` as ``(1, 1, num_heads, 1)``; PrimeRL keeps it flat.
* MTP layers, if any, have no PrimeRL counterpart and are dropped.
"""

from torch import Tensor

from prime_rl.trainer.models.conversion_ops import GATE_DOWN_UP, ConvOp, Drop, MapValue, Rename, routed_experts_op

# The checkpoint names the routed experts' projections w1 (gate), w2 (down) and w3 (up).
_KIMI_EXPERT_PROJ_ORDER = (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3"))


def conversion_chain(config) -> list[ConvOp]:
    ops: list[ConvOp] = []
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        if config.layer_types[layer_idx] == "linear_attention":
            for tensor in ("A_log", "dt_bias"):
                ops.append(Rename(f"{prefix}.self_attn.{tensor}", f"{prefix}.self_attn.decay.{tensor}"))
            ops.append(
                MapValue(
                    f"{prefix}.self_attn.decay.A_log",
                    forward=lambda a_log: a_log.reshape(-1),
                    backward=lambda a_log: a_log.reshape(1, 1, -1, 1),
                )
            )
        if config.mlp_layer_types[layer_idx] == "sparse":
            hf_moe, prime_moe = f"{prefix}.block_sparse_moe", f"{prefix}.mlp"
            ops.append(Rename(f"{hf_moe}.gate.weight", f"{prime_moe}.router.gate.weight"))
            ops.append(Rename(f"{hf_moe}.gate.e_score_correction_bias", f"{prime_moe}.router.selection_bias"))
            ops.append(
                routed_experts_op(
                    prefix,
                    hf_experts="block_sparse_moe.experts",
                    prime_experts="mlp.experts",
                    proj_order=_KIMI_EXPERT_PROJ_ORDER,
                )
            )
            for prime_proj, hf_proj in GATE_DOWN_UP:
                ops.append(
                    Rename(
                        f"{hf_moe}.shared_experts.{hf_proj}.weight", f"{prime_moe}.shared_expert.{prime_proj}.weight"
                    )
                )
            ops.append(Drop(f"{prime_moe}.tokens_per_expert"))
    for mtp_idx in range(config.num_nextn_predict_layers):
        ops.append(Drop(f"model.layers.{config.num_hidden_layers + mtp_idx}.", is_prefix=True))
    return ops


def is_hf_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(".block_sparse_moe." in name or name.endswith(".self_attn.A_log") for name in state_dict)


def is_prime_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(name.endswith(("mlp.router.gate.weight", ".self_attn.decay.A_log")) for name in state_dict)


__all__ = ["conversion_chain", "is_hf_state_dict", "is_prime_state_dict"]
