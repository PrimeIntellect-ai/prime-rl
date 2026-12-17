"""On-disk <-> PrimeRL weight conversion for DeepSeek-V4.1.

The published `deepseek-ai/DeepSeek-V4.1-Flash` keys use V4's compact naming (`attn`, `ffn`, `wkv`,
`wq_a`, `hc_attn_fn`, per-expert `w1`/`w2`/`w3`) with no `model.` prefix, plus the engram tables
(`layers.{i}.engram.*`). The vision tower, its aligner and the DSpark draft head (`mtp.*`) are not
trained and are dropped, as is the gate's vision-token routing bias. The weight export copies all but the
draft head back from the source checkpoint, so its output carries no draft weights for speculative decoding.

The chain expects the bf16 checkpoint (`PrimeIntellect/DeepSeek-V4.1-Flash-bf16`), where everything
except the engram tables is bf16. The tables stay fp8 there because vLLM serves them only in fp8, so
the chain dequantizes them and rejects any other quantized weight.

Every op is written per key and is reversible apart from those drops and the dequantization, so the
chain also runs backwards (`convert_to_hf`) for a checkpoint written under the published names.
"""

from __future__ import annotations

from torch import Tensor

from prime_rl.trainer.models.conversion_ops import ConvOp, Drop, Passthrough, PrefixRename, Rename, routed_experts_op
from prime_rl.trainer.models.dequantize import dequantize_ops

BF16_CHECKPOINT_HINT = "load the bf16 checkpoint PrimeIntellect/DeepSeek-V4.1-Flash-bf16"


def _layer_ops(config, layer_idx: int) -> list[ConvOp]:
    """One layer's published names -> prime-rl's module names, one hop per key."""
    p = f"layers.{layer_idx}"
    attn, moe = f"{p}.attn", f"{p}.ffn"
    prime_attn, prime_moe = f"{p}.self_attn", f"{p}.mlp"
    ops: list[ConvOp] = [
        Rename(f"{p}.attn_norm.weight", f"{p}.input_layernorm.weight"),
        Rename(f"{p}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight"),
        Rename(f"{p}.hc_attn_fn", f"{p}.attn_hc.fn"),
        Rename(f"{p}.hc_attn_base", f"{p}.attn_hc.base"),
        Rename(f"{p}.hc_attn_scale", f"{p}.attn_hc.scale"),
        Rename(f"{p}.hc_ffn_fn", f"{p}.ffn_hc.fn"),
        Rename(f"{p}.hc_ffn_base", f"{p}.ffn_hc.base"),
        Rename(f"{p}.hc_ffn_scale", f"{p}.ffn_hc.scale"),
        Rename(f"{attn}.wq_a.weight", f"{prime_attn}.q_a_proj.weight"),
        Rename(f"{attn}.q_norm.weight", f"{prime_attn}.q_a_norm.weight"),
        Rename(f"{attn}.wq_b.weight", f"{prime_attn}.q_b_proj.weight"),
        Rename(f"{attn}.wkv.weight", f"{prime_attn}.kv_proj.weight"),
        Rename(f"{attn}.kv_norm.weight", f"{prime_attn}.kv_norm.weight"),
        Rename(f"{attn}.wo_a.weight", f"{prime_attn}.o_a_proj.weight"),
        Rename(f"{attn}.wo_b.weight", f"{prime_attn}.o_b_proj.weight"),
        Rename(f"{attn}.attn_sink", f"{prime_attn}.sinks"),
        Rename(f"{moe}.gate.weight", f"{prime_moe}.router.gate.weight"),
        Rename(f"{moe}.gate.bias", f"{prime_moe}.router.selection_bias"),
        Passthrough(f"{moe}.gate.bias_vl"),
        Rename(f"{moe}.shared_experts.w1.weight", f"{prime_moe}.shared_expert.gate_proj.weight"),
        Rename(f"{moe}.shared_experts.w2.weight", f"{prime_moe}.shared_expert.down_proj.weight"),
        Rename(f"{moe}.shared_experts.w3.weight", f"{prime_moe}.shared_expert.up_proj.weight"),
        routed_experts_op(
            p,
            hf_experts="ffn.experts",
            prime_experts="mlp.experts",
            proj_order=(("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")),
        ),
    ]
    if layer_idx in config.kv_source_layer_ids:
        comp, prime_comp = f"{attn}.compressor", f"{prime_attn}.compressor"
        ops += [
            Rename(f"{comp}.wkv.weight", f"{prime_comp}.kv_proj.weight"),
            Rename(f"{comp}.wgate.weight", f"{prime_comp}.gate_proj.weight"),
            Rename(f"{comp}.norm.weight", f"{prime_comp}.kv_norm.weight"),
        ]
    if layer_idx in config.index_source_layer_ids:
        idx, prime_idx = f"{attn}.indexer", f"{prime_attn}.indexer"
        ops += [
            Rename(f"{idx}.wq_b.weight", f"{prime_idx}.q_b_proj.weight"),
            Rename(f"{idx}.weights_proj.weight", f"{prime_idx}.weights_proj.weight"),
            Rename(f"{idx}.wk.weight", f"{prime_idx}.k_proj.weight"),
            Rename(f"{idx}.k_norm.weight", f"{prime_idx}.k_norm.weight"),
        ]
    if layer_idx in config.engram_layer_ids:
        # The tables live in the model's shared n-gram embeddings, outside the decoder layers' FSDP units.
        ops += [Rename(f"{p}.engram.embed.weight", f"ngram.tables.{layer_idx}.weight")]
    return ops


def conversion_chain(config) -> list[ConvOp]:
    text_config = config.get_text_config()
    ops: list[ConvOp] = [
        Drop("mtp.", is_prefix=True),
        Passthrough("vision.", is_prefix=True),
        Passthrough("aligner.", is_prefix=True),
        Passthrough("image_start"),
        Passthrough("image_end"),
        Passthrough("image_newline"),
        Rename("head.weight", "lm_head.weight"),
    ]
    for layer_idx in range(text_config.num_hidden_layers):
        ops += _layer_ops(text_config, layer_idx)
    # Every op above is written in the bare on-disk spelling, so the `model.` prefix goes on last.
    ops += [
        Rename("embed.weight", "model.embed_tokens.weight"),
        Rename("norm.weight", "model.norm.weight"),
        PrefixRename("layers.", "model.layers."),
        PrefixRename("ngram.", "model.ngram."),
    ]
    engram_tables = [f"layers.{layer_idx}.engram.embed.weight" for layer_idx in text_config.engram_layer_ids]
    return [*dequantize_ops(engram_tables, BF16_CHECKPOINT_HINT), *ops]


def is_hf_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(name.endswith("ffn.gate.weight") or "ffn.shared_experts." in name for name in state_dict)


def is_prime_state_dict(state_dict: dict[str, Tensor]) -> bool:
    # The filesystem weight broadcast converts one layer at a time plus a final group of every non-layer
    # key, so the latter must be recognizable on its own, hence `lm_head` (published as `head`).
    return any(
        name.endswith("mlp.router.gate.weight") or "mlp.shared_expert." in name or name == "lm_head.weight"
        for name in state_dict
    )
