"""Dequantize checkpoint weights stored quantized, as a `.weight` with a `.scale` sibling.

`dequantize_weight` implements DeepSeek's formats: dense FP8 (`float8_e4m3fn` weight with
`float8_e8m0fnu` block scales, 128x128 blocks in the V4 checkpoints) and packed MXFP4 MoE experts
(two 4-bit e2m1 values per `int8` byte, `float8_e8m0fnu` scales over 1x32 blocks after unpacking).
It derives the block size from the weight and scale shapes. Neither prime-rl's model code nor its
DCP loading path can consume either format, so both become plain `bfloat16` tensors before the
checkpoint's state dict reaches the model.

`Dequantize` ops do so ahead of the renames in a model's conversion chain
(`prime_rl.trainer.models.conversion_ops`), one per published weight or routed-expert projection,
so the streaming loader traces them: each op call is one read unit, which lets a rank read only its
own rows or experts together with their scales. A `RejectQuantized` op after them raises on any
weight still quantized. Converting back emits the bf16 weights.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import count

import torch
from torch import Tensor

from prime_rl.trainer.models.conversion_ops import ConvOp, Rename, Sequence, Stack, StateDict

FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _unpack_mxfp4(packed: Tensor) -> Tensor:
    """Two packed e2m1 nibbles per `int8` byte -> `float32`, doubling the last dim."""
    lut = FP4_E2M1_LUT.to(packed.device)
    u8 = packed.contiguous().view(torch.uint8)
    low_nibble = (u8 & 0xF).long()
    high_nibble = ((u8 >> 4) & 0xF).long()
    unpacked = torch.stack([lut[low_nibble], lut[high_nibble]], dim=-1)
    return unpacked.reshape(*packed.shape[:-1], 2 * packed.shape[-1])


def dequantize_weight(weight: Tensor, scale: Tensor) -> Tensor:
    """Dequantize one on-disk `(weight, scale)` pair to `bfloat16`.

    Dispatches on `weight.dtype`: `torch.int8` is a packed MXFP4 MoE expert weight
    (unpacked before scaling); `torch.float8_e4m3fn` is a dense fp8 weight. Both apply the
    same per-block scale multiply, with block size derived from the ratio between the
    (unpacked) weight's shape and the scale's shape, since dense layers use 128x128 blocks
    and MoE experts use 1x32 blocks. `scale` is `float8_e8m0fnu`, which decodes correctly via
    a plain `.float()` cast.
    """
    if weight.dtype == torch.int8:
        values = _unpack_mxfp4(weight)
    elif weight.dtype == torch.float8_e4m3fn:
        values = weight.float()
    else:
        raise ValueError(f"Unsupported quantized weight dtype: {weight.dtype}")

    rows, cols = values.shape[-2:]
    scale_rows, scale_cols = scale.shape[-2:]
    if rows % scale_rows or cols % scale_cols:
        raise ValueError(
            f"Weight shape {tuple(values.shape[-2:])} not divisible by scale grid {tuple(scale.shape[-2:])}"
        )
    block_rows, block_cols = rows // scale_rows, cols // scale_cols

    scale_expanded = scale.float().repeat_interleave(block_rows, dim=-2).repeat_interleave(block_cols, dim=-1)
    return (values * scale_expanded).bfloat16()


def published_weights(ops: list[ConvOp]) -> list[str]:
    """The published `.weight` keys that `ops` rename or stack, a stacked expert's with its `{e}` kept."""
    weights = []
    for op in ops:
        if isinstance(op, Sequence):
            weights += published_weights(op.ops)
        elif isinstance(op, Rename) and op.hf.endswith(".weight"):
            weights.append(op.hf)
        elif isinstance(op, Stack) and op.item.endswith(".weight"):
            weights.append(op.item)
    return weights


def _quantized(weight: str, state_dict: StateDict) -> list[tuple[str, str]]:
    """The `(weight, scale)` keys `state_dict` stores for `weight`, or for each expert's key when it holds `{e}`."""
    keys = (weight.format(e=e) for e in count()) if "{e}" in weight else [weight]
    pairs = []
    for key in keys:
        if key not in state_dict:
            break
        if (scale := key.removesuffix(".weight") + ".scale") in state_dict:
            pairs.append((key, scale))
    return pairs


@dataclass
class Dequantize(ConvOp):
    """Dequantize the published `weight` (each expert's, for an `{e}` in it) to `bfloat16` and drop its scale.

    Rows are preserved whenever weight and scale share dim 0; a block scale has fewer rows, so the loader never slices it.
    """

    weight: str
    preserves_rows = True

    def hf_to_prime(self, sd: StateDict) -> None:
        for weight, scale in _quantized(self.weight, sd):
            sd[weight] = dequantize_weight(sd[weight], sd.pop(scale))

    def prime_to_hf(self, sd: StateDict) -> None:
        return None


@dataclass
class RejectQuantized(ConvOp):
    """Raise a `ValueError` ending in `hint` for any weight still stored with a scale sibling."""

    hint: str
    scale_suffix: str = ".scale"

    def hf_to_prime(self, sd: StateDict) -> None:
        for key in sd:
            if key.endswith(self.scale_suffix) and (weight := key.removesuffix(self.scale_suffix) + ".weight") in sd:
                raise ValueError(f"{weight} is quantized; {self.hint}")

    def prime_to_hf(self, sd: StateDict) -> None:
        return None


def reject_fp8_release() -> ConvOp:
    """Reject the blockwise FP8 layout of Qwen's releases, a `.weight` with a `.weight_scale_inv` sibling."""
    return RejectQuantized(
        "load the BF16 release or dequantize it with tools/convert_fp8_to_bf16.py first", ".weight_scale_inv"
    )


def dequantize_ops(weights: Iterable[str], hint: str) -> list[ConvOp]:
    """A `Dequantize` per published weight, then a `RejectQuantized` raising with `hint` on any weight left quantized."""
    return [*(Dequantize(weight) for weight in weights), RejectQuantized(hint)]
