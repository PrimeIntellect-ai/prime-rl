from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

import torch
from torch.distributed import ProcessGroup

from prime_rl.trainer.models.kernels.mega_moe_mxfp8 import (
    MX_BLOCK,
    cast_weight_along_rows,
    mx_cast,
    mx_weight_sf,
    pack_ue8m0_k_major,
)
from prime_rl.trainer.models.kernels.mxfp4 import mxfp4_blockwise_fp8, mxfp4_round, quant_rows_e8m0
from prime_rl.trainer.models.layers.activations import Activation, ClampedSilu, Silu
from prime_rl.trainer.models.layers.expert_compute import to_local
from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master, MegaMoeMXFP8Weight

if TYPE_CHECKING:
    from prime_rl.trainer.models.layers.moe import GroupedExperts


MegaMoePrecision = Literal["bf16", "mxfp8", "mxfp8_qat", "fp8", "fp8_bwd", "nvfp4", "mxfp4", "mxfp4_a16"]
# `deep_gemm` symbols each precision needs, named `<precision>_mega_moe[_backward]`; only the prime-mega-moe
# build has the training kernels
_REQUIRED_KERNELS: dict[str, tuple[str, ...]] = {
    "bf16": ("bf16_mega_moe", "bf16_mega_moe_backward"),
    "mxfp8": ("mxfp8_mega_moe", "mxfp8_mega_moe_backward"),
    "mxfp8_qat": ("mxfp8_mega_moe", "bf16_mega_moe_backward"),
    "fp8": (
        "fp8_mega_moe",
        "fp8_mega_moe_backward",
        "quantize_weight_blockwise_fp8",
        "quantize_l1_weight_for_fp8_mega_moe",
    ),
    "fp8_bwd": ("bf16_mega_moe", "fp8_mega_moe_backward", "quantize_weight_blockwise_fp8"),
    "nvfp4": (
        "nvfp4_mega_moe",
        "nvfp4_mega_moe_backward",
        "nvfp4_quantize_tokens",
        "quantize_weights_for_nvfp4_mega_moe",
        "nvfp4_weights_to_mxfp8_rows",
    ),
    "mxfp4": ("fp8_mega_moe", "fp8_mega_moe_backward"),
    "mxfp4_a16": ("bf16_mega_moe", "bf16_mega_moe_backward"),
}
_MIN_CAPABILITY: dict[str, tuple[int, int]] = {
    "bf16": (9, 0),
    "mxfp8": (10, 0),
    "mxfp8_qat": (10, 0),
    "fp8": (9, 0),
    "fp8_bwd": (9, 0),
    "nvfp4": (10, 0),
    "mxfp4": (9, 0),
    "mxfp4_a16": (9, 0),
}


def mega_moe_available(precision: MegaMoePrecision = "bf16") -> bool:
    try:
        import deep_gemm
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() < _MIN_CAPABILITY[precision]:
        return False
    if not all(hasattr(deep_gemm, name) for name in _REQUIRED_KERNELS[precision]):
        return False
    # `mxfp8_qat` sizes the allocation its two staging layouts share
    return precision != "mxfp8_qat" or hasattr(deep_gemm.SymmBuffer, "num_bytes")


def check_mega_moe_dims(hidden: int, intermediate_hidden: int, precision: MegaMoePrecision = "bf16") -> None:
    multiple = 256 if precision == "nvfp4" else 128
    if hidden % 256 or intermediate_hidden % multiple:
        raise ValueError(
            f"Mega MoE `{precision}` requires hidden ({hidden}) to be a multiple of 256 and intermediate_hidden "
            f"({intermediate_hidden}) a multiple of {multiple}."
        )


def num_concurrent_nccl_kernels(dp_replicate: int) -> int:
    """NCCL kernels FSDP can run at once: an all-gather and a reduce-scatter, plus an all-reduce under HSDP."""
    return 3 if dp_replicate > 1 else 2


def default_nccl_max_ctas(num_reserved_sms: int, num_concurrent: int) -> None:
    """Set ``NCCL_MAX_CTAS`` to ``num_reserved_sms // num_concurrent`` unless it is already set, then check it. In the
    worst case each NCCL kernel uses all ``NCCL_MAX_CTAS``, so at most ``num_reserved_sms // NCCL_MAX_CTAS`` can run
    next to a Mega MoE grid."""
    os.environ.setdefault("NCCL_MAX_CTAS", str(max(num_reserved_sms // num_concurrent, 1)))
    check_nccl_max_ctas(num_reserved_sms, num_concurrent)


def check_nccl_max_ctas(num_reserved_sms: int, num_concurrent: int) -> None:
    """Raise unless ``num_concurrent`` NCCL kernels of ``NCCL_MAX_CTAS`` CTAs fit in the reserved SMs."""
    nccl_max_ctas = os.environ.get("NCCL_MAX_CTAS")
    max_ctas = num_reserved_sms // num_concurrent
    if max_ctas < 1 or nccl_max_ctas is None or not nccl_max_ctas.isdigit() or not 1 <= int(nccl_max_ctas) <= max_ctas:
        raise ValueError(
            f"Mega MoE reserves {num_reserved_sms} SMs for NCCL, which must fit {num_concurrent} concurrent NCCL "
            f"kernels, so `NCCL_MAX_CTAS` must be an integer in [1, {max_ctas}] (got {nccl_max_ctas!r}); unset it "
            f"to use {max_ctas} or raise `num_reserved_sms`."
        )


def reserve_sms_for_comm(num_reserved_sms: int, num_concurrent: int) -> int:
    """SMs the Mega MoE grids run on: ``total - num_reserved_sms``"""
    check_nccl_max_ctas(num_reserved_sms, num_concurrent)
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return max(total - num_reserved_sms, 1)


@contextmanager
def _deep_gemm_num_sms(num_sms: int):
    """``deep_gemm.set_num_sms`` is process-wide and read at launch"""
    import deep_gemm

    previous = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(previous)


@dataclass(frozen=True)
class MegaMoeBuffers:
    """Symmetric buffers the forward and backward kernels stage their inputs into."""

    forward: object
    backward: object


# Staging layout of each direction's symmetric buffer
_STAGING_MMA_TYPES: dict[str, tuple[str, str]] = {  # (forward, backward)
    "bf16": ("bf16xbf16", "bf16xbf16"),
    "mxfp8": ("fp8xfp8", "fp8xfp8"),
    "mxfp8_qat": ("fp8xfp8", "bf16xbf16"),
    "fp8": ("fp8xfp8", "bf16xbf16"),
    "fp8_bwd": ("bf16xbf16", "bf16xbf16"),
    "nvfp4": ("nvfp4", "nvfp4"),
    "mxfp4": ("fp8xfp8", "bf16xbf16"),
    "mxfp4_a16": ("bf16xbf16", "bf16xbf16"),
}


def build_mega_moe_buffers(
    group: ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    top_k: int,
    hidden: int,
    intermediate_hidden: int,
    precision: MegaMoePrecision,
) -> MegaMoeBuffers:
    import deep_gemm

    check_mega_moe_dims(hidden, intermediate_hidden, precision)
    args = (group, num_experts, num_max_tokens_per_rank, top_k, hidden, intermediate_hidden)
    forward_mma_type, backward_mma_type = _STAGING_MMA_TYPES[precision]
    if forward_mma_type == backward_mma_type:
        buffer = deep_gemm.SymmBuffer(*args, mma_type=backward_mma_type)
        return MegaMoeBuffers(forward=buffer, backward=buffer)
    # Both directions restage their inputs on every call, so one layout views the other's allocation instead of
    # allocating a second symmetric buffer: the smaller one, when the sizes are known
    larger, smaller = backward_mma_type, forward_mma_type
    if hasattr(deep_gemm.SymmBuffer, "num_bytes"):
        sizes = {
            mma_type: deep_gemm.SymmBuffer.num_bytes(*args, mma_type=mma_type)
            for mma_type in (forward_mma_type, backward_mma_type)
        }
        larger, smaller = sorted((forward_mma_type, backward_mma_type), key=sizes.get, reverse=True)
    base = deep_gemm.SymmBuffer(*args, mma_type=larger)
    buffers = {larger: base, smaller: deep_gemm.SymmBuffer(*args, mma_type=smaller, base=base)}
    return MegaMoeBuffers(forward=buffers[forward_mma_type], backward=buffers[backward_mma_type])


# Custom ops take an int key: the buffers are not tensors
_BUFFER_REGISTRY: dict[int, tuple[MegaMoePrecision, MegaMoeBuffers, int, dict]] = {}


def register_mega_moe_buffers(buffers: MegaMoeBuffers, precision: MegaMoePrecision, num_sms: int, **options) -> int:
    """``options``: keyword arguments of the precision's forward and backward (``four_over_six`` for NVFP4)."""
    key = id(buffers)
    _BUFFER_REGISTRY[key] = (precision, buffers, num_sms, options)
    return key


def _stage_routing(buffer, num_tokens: int, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> None:
    buffer.topk_idx[:num_tokens].copy_(topk_idx.view(num_tokens, buffer.num_topk))
    buffer.topk_weights[:num_tokens].copy_(topk_weights.view(num_tokens, buffer.num_topk))


def _stage_inputs(buffer, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> None:
    num_tokens = x.shape[0]
    buffer.x[:num_tokens].copy_(x)
    _stage_routing(buffer, num_tokens, topk_idx, topk_weights)


def _grad_buffers(x: torch.Tensor, buffer, dw1_shape, dw2_shape, dw_dtype: torch.dtype):
    num_tokens, hidden = x.shape
    dx = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=x.device)
    dw1 = torch.empty(dw1_shape, dtype=dw_dtype, device=x.device)
    dw2 = torch.empty(dw2_shape, dtype=dw_dtype, device=x.device)
    dtopk = torch.empty((num_tokens, buffer.num_topk), dtype=torch.float32, device=x.device)
    return dx, dw1, dw2, dtopk


# BF16


@dataclass
class MegaMoeBF16ExpertWeights:
    l1: torch.Tensor
    """Gate/up concatenated ``[E, 2I, H]``."""
    l2: torch.Tensor
    """``[E, H, I]``."""

    @classmethod
    def build(cls, gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> MegaMoeBF16ExpertWeights:
        return cls(l1=gate_up_proj.to(torch.bfloat16).contiguous(), l2=down_proj.to(torch.bfloat16).contiguous())


def mega_moe_forward_bf16(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp):
    import deep_gemm

    weights = MegaMoeBF16ExpertWeights.build(gate_up_proj, down_proj)
    _stage_inputs(buffer, x, topk_idx, topk_weights)
    y = torch.empty_like(x)
    deep_gemm.bf16_mega_moe(y, weights.l1, weights.l2, buffer, activation_clamp=activation_clamp)
    return y


def mega_moe_backward_bf16(dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp):
    import deep_gemm

    weights = MegaMoeBF16ExpertWeights.build(gate_up_proj, down_proj)
    _stage_inputs(buffer, x, topk_idx, topk_weights)
    dx, dw1, dw2, dtopk = _grad_buffers(x, buffer, weights.l1.shape, weights.l2.shape, dw_dtype)
    deep_gemm.bf16_mega_moe_backward(
        dx, dw1, dw2, dtopk, dy, weights.l1, weights.l2, buffer, activation_clamp=activation_clamp
    )
    return dx, dw1, dw2, dtopk


# MXFP8 (SM100): E4M3 with 1x32 UE8M0 block scales


@dataclass
class MegaMoeMXFP8ExpertWeights:
    l1: tuple[torch.Tensor, torch.Tensor]
    """Interleaved ``[E, 2I, H]`` scaled along H (forward L1 operand, backward Z recompute)."""
    l2: tuple[torch.Tensor, torch.Tensor] | None
    """``[E, H, I]`` scaled along I (forward L2 operand)."""
    l1_t: tuple[torch.Tensor, torch.Tensor] | None
    """Interleaved ``[E, 2I, H]`` scaled along 2I (backward dX)."""
    l2_t: tuple[torch.Tensor, torch.Tensor] | None
    """``[E, H, I]`` scaled along H (backward dz = dy @ W2)."""

    @classmethod
    def build(cls, gate_up_proj, down_proj, for_backward: bool) -> MegaMoeMXFP8ExpertWeights:
        """The operands the forward (or the backward) reads, cast from the bf16 weights, or the all-gathered operands
        (`MegaMoeMXFP8Weight`) given as ``(l1, l1_sf, l1_t, l1_t_sf)`` and ``(l2, l2_sf, l2_t, l2_t_sf)``."""
        if isinstance(gate_up_proj, tuple):
            # The MN-major scales arrive as their contiguous `[E, K / 128, MN]` storage
            (l1, l1_sf, l1_t, l1_t_sf), (l2, l2_sf, l2_t, l2_t_sf) = gate_up_proj, down_proj
            l1, l1_t, l2, l2_t = (l1, l1_sf.mT), (l1_t, l1_t_sf.mT), (l2, l2_sf.mT), (l2_t, l2_t_sf.mT)
            if for_backward:
                return cls(l1=l1, l2=None, l1_t=l1_t, l2_t=l2_t)
            return cls(l1=l1, l2=l2, l1_t=None, l2_t=None)
        l1, l1_t = mxfp8_gate_up_operands(gate_up_proj, transposed=for_backward)
        l2, l2_t = mxfp8_down_operands(down_proj, forward=not for_backward, transposed=for_backward)
        return cls(l1=l1, l2=l2, l1_t=l1_t, l2_t=l2_t)


def mxfp8_gate_up_operands(gate_up_proj: torch.Tensor, transposed: bool):
    """`MegaMoeMXFP8ExpertWeights.l1` and, if ``transposed``, ``l1_t`` (else None) of ``gate_up_proj``: per expert."""
    from deep_gemm.mega import _interleave_weights

    num_experts, two_i, hidden = gate_up_proj.shape
    l1_bf16 = _interleave_weights(gate_up_proj.contiguous())
    l1_fp8, l1_sf = mx_cast(l1_bf16.view(num_experts * two_i, hidden), along_rows=False)
    l1 = (l1_fp8.view(num_experts, two_i, hidden), mx_weight_sf(l1_sf.view(num_experts, two_i, -1), two_i, hidden))
    if not transposed:
        return l1, None
    l1_t_fp8, l1_t_sf = cast_weight_along_rows(l1_bf16)
    return l1, (l1_t_fp8, mx_weight_sf(l1_t_sf, hidden, two_i))


def mxfp8_down_operands(down_proj: torch.Tensor, forward: bool, transposed: bool):
    """`MegaMoeMXFP8ExpertWeights.l2` if ``forward`` and ``l2_t`` if ``transposed`` (else None) of ``down_proj``: per
    expert."""
    num_experts, hidden, inter = down_proj.shape
    down = down_proj.contiguous()
    l2 = l2_t = None
    if forward:
        l2_fp8, l2_sf = mx_cast(down.view(num_experts * hidden, inter), along_rows=False)
        l2 = (l2_fp8.view(num_experts, hidden, inter), mx_weight_sf(l2_sf.view(num_experts, hidden, -1), hidden, inter))
    if transposed:
        l2_t_fp8, l2_t_sf = cast_weight_along_rows(down)
        l2_t = (l2_t_fp8, mx_weight_sf(l2_t_sf, inter, hidden))
    return l2, l2_t


def mega_moe_forward_mxfp8(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp):
    import deep_gemm

    weights = MegaMoeMXFP8ExpertWeights.build(gate_up_proj, down_proj, for_backward=False)
    num_tokens = x.shape[0]
    x_fp8, x_sf = mx_cast(x, along_rows=False)
    buffer.x[:num_tokens].copy_(x_fp8)
    buffer.x_sf[:num_tokens].copy_(pack_ue8m0_k_major(x_sf))
    _stage_routing(buffer, num_tokens, topk_idx, topk_weights)
    y = torch.empty_like(x)
    deep_gemm.mxfp8_mega_moe(y, weights.l1, weights.l2, buffer, activation_clamp=activation_clamp)
    return y


def mxfp8_decoded_weights(weights: MegaMoeMXFP8ExpertWeights) -> tuple[torch.Tensor, torch.Tensor]:
    """`mxfp8_rounded_weights` decoded from an MXFP8 forward's quantized operands (``[E, 2I, H]`` natural gate/up
    rows, ``[E, H, I]``) by a kernel, without fp32 temporaries: LLEP decodes the copies it holds."""
    from deep_gemm.llep import dequant_mxfp8

    (l1, l1_sf), (l2, l2_sf) = weights.l1, weights.l2
    gate_up = torch.empty(l1.shape, dtype=torch.bfloat16, device=l1.device)
    down = torch.empty(l2.shape, dtype=torch.bfloat16, device=l2.device)
    # The scale tensors are MN-major views of `[E, K / 128, MN]` storage
    dequant_mxfp8(l1, l1_sf.transpose(1, 2), gate_up, interleaved=True)
    dequant_mxfp8(l2, l2_sf.transpose(1, 2), down)
    return gate_up, down


def mega_moe_backward_mxfp8(dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp):
    import deep_gemm

    weights = MegaMoeMXFP8ExpertWeights.build(gate_up_proj, down_proj, for_backward=True)
    _stage_routing(buffer, x.shape[0], topk_idx, topk_weights)
    # The kernel writes dW1 in the natural [gate | up] row order, undoing the L1 interleave
    dx, dw1, dw2, dtopk = _grad_buffers(x, buffer, weights.l1[0].shape, weights.l2_t[0].shape, dw_dtype)
    deep_gemm.mxfp8_mega_moe_backward(
        dx, dw1, dw2, dtopk, dy, x, weights.l1, weights.l1_t, weights.l2_t, buffer, activation_clamp=activation_clamp
    )
    return dx, dw1, dw2, dtopk


def mxfp8_rounded_weights(gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The bf16 weights the MXFP8 forward computes with: each expert weight cast along K as
    `MegaMoeMXFP8ExpertWeights` casts it (the gate/up interleave only reorders rows), and decoded (exact)."""

    def rounded(weight: torch.Tensor) -> torch.Tensor:
        num_experts, n, k = weight.shape
        fp8, sf = mx_cast(weight.contiguous().view(num_experts * n, k), along_rows=False)
        return (fp8.float().view(-1, k // MX_BLOCK, MX_BLOCK) * sf.unsqueeze(-1)).view(weight.shape).bfloat16()

    return rounded(gate_up_proj), rounded(down_proj)


def mega_moe_backward_mxfp8_qat(
    dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp
):
    """MXFP8 quantization-aware training: the bf16 backward on the weights the MXFP8 forward computed with and the
    bf16 tokens (the straight-through estimator), so the gradients carry no MXFP8 rounding."""
    gate_up, down = mxfp8_rounded_weights(gate_up_proj, down_proj)
    return mega_moe_backward_bf16(dy, x, topk_idx, topk_weights, gate_up, down, buffer, dw_dtype, activation_clamp)


# FP8 (SM90): E4M3 with 128x128 fp32 block scales for weights, 1x128 for tokens


@dataclass
class MegaMoeFP8ExpertWeights:
    l1: tuple[torch.Tensor, torch.Tensor]
    """``[E, 2I, H]`` natural gate/up rows. Forward: one scale per 64 gate + 64 up rows x 128 columns
    (``[E, I/64, H/128]``); backward: ``[E, 2I/128, H/128]``."""
    l2: tuple[torch.Tensor, torch.Tensor] | None
    """``[E, H, I]`` with ``[E, H/128, I/128]`` scales (forward L2 operand)."""
    l2_t: tuple[torch.Tensor, torch.Tensor] | None
    """W2 transposed ``[E, I, H]`` with ``[E, I/128, H/128]`` scales (backward dh = dy @ W2)."""
    l1_t: tuple[torch.Tensor, torch.Tensor] | None
    """W1 transposed ``[E, H, 2I]`` with ``[E, H/128, 2I/128]`` scales (backward dX)."""

    @classmethod
    def build(cls, gate_up_proj: torch.Tensor, down_proj: torch.Tensor, for_backward: bool) -> MegaMoeFP8ExpertWeights:
        import deep_gemm

        gate_up = gate_up_proj.to(torch.bfloat16).contiguous()
        down = down_proj.to(torch.bfloat16).contiguous()
        if not for_backward:
            return cls(
                l1=deep_gemm.quantize_l1_weight_for_fp8_mega_moe(gate_up),
                l2=deep_gemm.quantize_weight_blockwise_fp8(down),
                l2_t=None,
                l1_t=None,
            )
        return cls(
            l1=deep_gemm.quantize_weight_blockwise_fp8(gate_up),
            l2=None,
            l2_t=deep_gemm.quantize_weight_blockwise_fp8(down, transpose=True),
            l1_t=deep_gemm.quantize_weight_blockwise_fp8(gate_up, transpose=True),
        )


def _quant_rows_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t, h = x.shape
    blocks = x.view(t, h // 128, 128)
    scale = blocks.abs().amax(dim=2, keepdim=True).float().clamp(min=1e-12) / 448.0
    q = (blocks.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(t, h)
    return q, scale.view(t, h // 128)


def mega_moe_forward_fp8(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp):
    weights = MegaMoeFP8ExpertWeights.build(gate_up_proj, down_proj, for_backward=False)
    return _fp8_forward(x, _quant_rows_1x128(x), topk_idx, topk_weights, weights, buffer, activation_clamp)


def _fp8_forward(x, x_quantized, topk_idx, topk_weights, weights: MegaMoeFP8ExpertWeights, buffer, activation_clamp):
    import deep_gemm

    num_tokens = x.shape[0]
    x_q, x_sf = x_quantized
    buffer.x[:num_tokens].copy_(x_q)
    buffer.x_sf.view(torch.float32)[:num_tokens].copy_(x_sf)
    _stage_routing(buffer, num_tokens, topk_idx, topk_weights)
    y = torch.empty_like(x)
    deep_gemm.fp8_mega_moe(y, weights.l1, weights.l2, buffer, activation_clamp=activation_clamp)
    return y


def mega_moe_backward_fp8(dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp):
    weights = MegaMoeFP8ExpertWeights.build(gate_up_proj, down_proj, for_backward=True)
    return _fp8_backward(dy, x, topk_idx, topk_weights, weights, buffer, dw_dtype, activation_clamp)


def _fp8_backward(dy, x, topk_idx, topk_weights, weights: MegaMoeFP8ExpertWeights, buffer, dw_dtype, activation_clamp):
    import deep_gemm

    _stage_inputs(buffer, x, topk_idx, topk_weights)
    l2_t = weights.l2_t[0]
    dx, dw1, dw2, dtopk = _grad_buffers(
        x, buffer, weights.l1[0].shape, (l2_t.shape[0], l2_t.shape[2], l2_t.shape[1]), dw_dtype
    )
    deep_gemm.fp8_mega_moe_backward(
        dx, dw1, dw2, dtopk, dy, *weights.l1, *weights.l2_t, *weights.l1_t, buffer, activation_clamp=activation_clamp
    )
    return dx, dw1, dw2, dtopk


# NVFP4 (SM100): vLLM's online `nvfp4_per_token` MoE numerics forward, MXFP8 backward on the forward's NVFP4 operands


# The tag of the forward call whose stash each buffer holds (`nvfp4_mega_moe(stash_tag=...)`): the count of forward calls
# on the buffer, the same on every rank. The backward of that call reads the stash; any other backward first runs its
# forward again (bitwise the same), which every rank then does.
_NVFP4_STASH_TAGS: dict[int, int] = {}


def _nvfp4_weights(gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
    import deep_gemm

    return deep_gemm.quantize_weights_for_nvfp4_mega_moe(
        gate_up_proj.to(torch.bfloat16).contiguous(), down_proj.to(torch.bfloat16).contiguous()
    )


def mega_moe_forward_nvfp4(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp, four_over_six):
    import deep_gemm

    l1, l2, weight_scales = _nvfp4_weights(gate_up_proj, down_proj)
    deep_gemm.nvfp4_quantize_tokens(x, buffer, four_over_six)
    _stage_routing(buffer, x.shape[0], topk_idx, topk_weights)
    stash_tag = _NVFP4_STASH_TAGS.get(id(buffer), 0) + 1
    _NVFP4_STASH_TAGS[id(buffer)] = stash_tag
    y = torch.empty_like(x)
    deep_gemm.nvfp4_mega_moe(
        y,
        l1,
        l2,
        weight_scales,
        buffer,
        activation_clamp=activation_clamp,
        four_over_six=four_over_six,
        stash_tag=stash_tag,
    )
    return y


def mega_moe_backward_nvfp4(
    dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp, four_over_six, stash_tag
):
    import deep_gemm

    if _NVFP4_STASH_TAGS.get(id(buffer)) != stash_tag:
        mega_moe_forward_nvfp4(
            x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp, four_over_six
        )
    l1_t, l2_t = deep_gemm.nvfp4_weights_to_mxfp8_rows(*_nvfp4_weights(gate_up_proj, down_proj))
    # The kernel writes dW1 in the natural [gate | up] row order
    dx, dw1, dw2, dtopk = _grad_buffers(x, buffer, gate_up_proj.shape, down_proj.shape, dw_dtype)
    deep_gemm.nvfp4_mega_moe_backward(
        dx,
        dw1,
        dw2,
        dtopk,
        dy,
        x,
        l1_t,
        l2_t,
        buffer,
        _NVFP4_STASH_TAGS[id(buffer)],
        activation_clamp=activation_clamp,
        four_over_six=four_over_six,
    )
    return dx, dw1, dw2, dtopk


# MXFP4 (SM90): the engines' online MXFP4 expert weights (`mxfp4_quantize`). `mxfp4` runs FP8 activations scaled by a
# power of two per 1 x 128 and the blockwise-FP8 backward, the FP8 kernels reading the weights folded exactly into E4M3
# (`mxfp4_blockwise_fp8`); `mxfp4_a16` runs the bf16 kernels both ways on the weights decoded (exact in bf16). Both
# backwards run on the forward's weights (the straight-through estimator).


def mxfp4_fp8_weights(gate_up_proj, down_proj, for_backward: bool) -> MegaMoeFP8ExpertWeights:
    """`MegaMoeFP8ExpertWeights` holding the MXFP4 quantization of the weights."""
    if not for_backward:
        l1, _ = mxfp4_blockwise_fp8(gate_up_proj)
        l2, _ = mxfp4_blockwise_fp8(down_proj)
        return MegaMoeFP8ExpertWeights(l1=l1, l2=l2, l2_t=None, l1_t=None)
    l1, l1_t = mxfp4_blockwise_fp8(gate_up_proj, transposed=True)
    _, l2_t = mxfp4_blockwise_fp8(down_proj, natural=False, transposed=True)
    return MegaMoeFP8ExpertWeights(l1=l1, l2=None, l2_t=l2_t, l1_t=l1_t)


def mega_moe_forward_mxfp4(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp):
    import deep_gemm

    weights = mxfp4_fp8_weights(gate_up_proj, down_proj, for_backward=False)
    num_tokens = x.shape[0]
    quant_rows_e8m0(x, out=(buffer.x[:num_tokens], buffer.x_sf.view(torch.float32)[:num_tokens]))
    _stage_routing(buffer, num_tokens, topk_idx, topk_weights)
    y = torch.empty_like(x)
    deep_gemm.fp8_mega_moe(y, weights.l1, weights.l2, buffer, activation_clamp=activation_clamp)
    return y


def mega_moe_forward_mxfp4_a16(x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, activation_clamp):
    gate_up, down = mxfp4_round(gate_up_proj), mxfp4_round(down_proj)
    return mega_moe_forward_bf16(x, topk_idx, topk_weights, gate_up, down, buffer, activation_clamp)


def mega_moe_backward_mxfp4_a16(
    dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp
):
    gate_up, down = mxfp4_round(gate_up_proj), mxfp4_round(down_proj)
    return mega_moe_backward_bf16(dy, x, topk_idx, topk_weights, gate_up, down, buffer, dw_dtype, activation_clamp)


def mega_moe_backward_mxfp4(dy, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer, dw_dtype, activation_clamp):
    weights = mxfp4_fp8_weights(gate_up_proj, down_proj, for_backward=True)
    return _fp8_backward(dy, x, topk_idx, topk_weights, weights, buffer, dw_dtype, activation_clamp)


MEGA_MOE_IMPLS: dict[str, tuple[Callable, Callable]] = {
    "bf16": (mega_moe_forward_bf16, mega_moe_backward_bf16),
    "mxfp8": (mega_moe_forward_mxfp8, mega_moe_backward_mxfp8),
    "mxfp8_qat": (mega_moe_forward_mxfp8, mega_moe_backward_mxfp8_qat),
    "fp8": (mega_moe_forward_fp8, mega_moe_backward_fp8),
    "fp8_bwd": (mega_moe_forward_bf16, mega_moe_backward_fp8),
    "nvfp4": (mega_moe_forward_nvfp4, mega_moe_backward_nvfp4),
    "mxfp4": (mega_moe_forward_mxfp4, mega_moe_backward_mxfp4),
    "mxfp4_a16": (mega_moe_forward_mxfp4_a16, mega_moe_backward_mxfp4_a16),
}


def _dw_dtype(weight_dtype: torch.dtype) -> torch.dtype:
    return weight_dtype if weight_dtype in (torch.bfloat16, torch.float32) else torch.float32


def weight_inputs(gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> list[torch.Tensor]:
    """The ops' weight inputs: the bf16 weights, or the four operands of each MXFP8 all-gathered weight
    (`MegaMoeMXFP8Weight`)."""
    if isinstance(gate_up_proj, MegaMoeMXFP8Weight):
        return [getattr(w, name) for w in (gate_up_proj, down_proj) for name in MegaMoeMXFP8Weight.INNER]
    return [gate_up_proj, down_proj]


def split_weight_inputs(weights: list[torch.Tensor]):
    """``(gate_up_proj, down_proj)`` from `weight_inputs`: tensors, or each weight's operands as a tuple."""
    if len(weights) == 2:
        return weights[0], weights[1]
    half = len(weights) // 2
    return tuple(weights[:half]), tuple(weights[half:])


@torch.library.custom_op("prime_rl::mega_moe_forward", mutates_args=())
def mega_moe_forward_op(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: list[torch.Tensor],
    buffer_key: int,
    activation_clamp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    precision, buffers, num_sms, options = _BUFFER_REGISTRY[buffer_key]
    forward, _ = MEGA_MOE_IMPLS[precision]
    with _deep_gemm_num_sms(num_sms):
        y = forward(
            x.to(torch.bfloat16).contiguous(),
            topk_idx,
            topk_weights,
            *split_weight_inputs(weights),
            buffers.forward,
            activation_clamp,
            **options,
        )
    # The call's NVFP4 stash tag (0 otherwise), for its backward
    stash_tag = _NVFP4_STASH_TAGS[id(buffers.forward)] if precision == "nvfp4" else 0
    return y.to(x.dtype), torch.tensor(stash_tag, dtype=torch.int64)


@mega_moe_forward_op.register_fake
def _mega_moe_forward_fake(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: list[torch.Tensor],
    buffer_key: int,
    activation_clamp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty((), dtype=torch.int64)


@torch.library.custom_op("prime_rl::mega_moe_backward", mutates_args=())
def mega_moe_backward_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: list[torch.Tensor],
    weight_dtype: torch.dtype,
    stash_tag: torch.Tensor,
    buffer_key: int,
    activation_clamp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    precision, buffers, num_sms, options = _BUFFER_REGISTRY[buffer_key]
    _, backward = MEGA_MOE_IMPLS[precision]
    if precision == "nvfp4":
        options = {**options, "stash_tag": int(stash_tag)}
    with _deep_gemm_num_sms(num_sms):
        dx, dw1, dw2, dtopk = backward(
            dy.to(torch.bfloat16).contiguous(),
            x.to(torch.bfloat16).contiguous(),
            topk_idx,
            topk_weights,
            *split_weight_inputs(weights),
            buffers.backward,
            _dw_dtype(weight_dtype),
            activation_clamp,
            **options,
        )
    return dx.to(x.dtype), dw1.to(weight_dtype), dw2.to(weight_dtype), dtopk


@mega_moe_backward_op.register_fake
def _mega_moe_backward_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: list[torch.Tensor],
    weight_dtype: torch.dtype,
    stash_tag: torch.Tensor,
    buffer_key: int,
    activation_clamp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gate_up_shape, down_shape = weights[0].shape, weights[len(weights) // 2].shape
    return (
        torch.empty_like(x),
        x.new_empty(gate_up_shape, dtype=weight_dtype),
        x.new_empty(down_shape, dtype=weight_dtype),
        torch.empty_like(topk_weights, dtype=torch.float32),
    )


class MegaMoE(torch.autograd.Function):
    """Mega MoE on the bf16 expert weights, or on MXFP8 all-gathered ones (`MegaMoeMXFP8Weight`), whose operands the
    kernels read instead of casting the weights."""

    @staticmethod
    def forward(ctx, x, topk_idx, topk_weights, gate_up_proj, down_proj, buffer_key: int, activation_clamp):
        y, stash_tag = torch.ops.prime_rl.mega_moe_forward(
            x, topk_idx, topk_weights, weight_inputs(gate_up_proj, down_proj), buffer_key, activation_clamp
        )
        # All-gathered weights stay on ctx, since FSDP gathers them again for the backward
        ctx.gathered = (gate_up_proj, down_proj) if isinstance(gate_up_proj, MegaMoeMXFP8Weight) else None
        saved_weights = () if ctx.gathered is not None else (gate_up_proj, down_proj)
        ctx.save_for_backward(x, topk_idx, topk_weights, stash_tag, *saved_weights)
        ctx.weight_dtype, ctx.buffer_key, ctx.activation_clamp = gate_up_proj.dtype, buffer_key, activation_clamp
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, topk_idx, topk_weights, stash_tag, *saved_weights = ctx.saved_tensors
        gate_up_proj, down_proj = ctx.gathered if ctx.gathered is not None else saved_weights
        dx, dw1, dw2, dtopk = torch.ops.prime_rl.mega_moe_backward(
            grad_y,
            x,
            topk_idx,
            topk_weights,
            weight_inputs(gate_up_proj, down_proj),
            ctx.weight_dtype,
            stash_tag,
            ctx.buffer_key,
            ctx.activation_clamp,
        )
        return dx, None, dtopk, dw1, dw2, None, None


def _activation_clamp(activation: type[Activation] | Activation) -> float | None:
    if activation is Silu or isinstance(activation, Silu):
        return None
    if isinstance(activation, ClampedSilu):
        return float(activation.limit)
    raise ValueError("Mega MoE requires a SwiGLU (`silu` or DeepSeek V4 `ClampedSilu`) expert activation.")


class MegaMoEExpertCompute:
    """One instance serves every MoE layer: the symmetric buffers are sized once from the shared
    expert shapes and routing, and ``validate`` checks each layer against them. Its kernels run on
    ``num_sms`` SMs (see ``reserve_sms_for_comm``)."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden: int,
        intermediate_hidden: int,
        group: ProcessGroup,
        max_tokens_per_rank: int,
        num_sms: int,
        precision: MegaMoePrecision = "bf16",
        four_over_six: bool = False,
    ) -> None:
        if not mega_moe_available(precision):
            names = [*_REQUIRED_KERNELS[precision], *(["SymmBuffer.num_bytes"] if precision == "mxfp8_qat" else [])]
            kernels = " and ".join(f"`{name}`" for name in names)
            raise RuntimeError(
                f"Mega MoE `{precision}` requires an SM{_MIN_CAPABILITY[precision][0]}0+ GPU and the "
                "prime-mega-moe `deep_gemm` wheel from Prime Intellect installed as the top-level `deep_gemm` package; "
                f"this build does not expose {kernels}."
            )
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.max_tokens_per_rank = max_tokens_per_rank
        buffers = build_mega_moe_buffers(
            group, num_experts, max_tokens_per_rank, top_k, hidden, intermediate_hidden, precision
        )
        # Registered once here: a registry write inside the compiled, checkpointed block is a side effect dynamo rejects.
        options = {"four_over_six": four_over_six} if precision == "nvfp4" else {}
        self.buffer_key = register_mega_moe_buffers(buffers, precision, num_sms, **options)
        # The master of each weight under model.moe.dispatch.quantized_all_gather
        self.quantized_master_cls = MegaMoeMXFP8Master if precision == "mxfp8" else None

    def validate(self, experts: "GroupedExperts") -> None:
        if experts.gate_proj is None and experts.gate_up_proj is None:
            raise ValueError("Mega MoE requires gated experts (SwiGLU gate+up), got non-gated experts.")
        if any(bias is not None for bias in (experts.gate_proj_bias, experts.up_proj_bias, experts.down_proj_bias)):
            raise ValueError("Mega MoE does not support expert biases.")
        _activation_clamp(experts.activation)
        shape = (experts.num_experts, experts.down_proj.shape[1], experts.hidden_dim)
        expected = (self.num_experts, self.hidden, self.intermediate_hidden)
        if shape != expected:
            raise ValueError(
                "Mega MoE's buffers are sized for (num_experts, hidden, intermediate_hidden)="
                f"{expected}; got experts with {shape}."
            )

    def destroy(self) -> None:
        _, buffers, _, _ = _BUFFER_REGISTRY.pop(self.buffer_key)
        if buffers.forward is not buffers.backward:
            buffers.forward.destroy()
        buffers.backward.destroy()

    def validate_top_k(self, top_k: int) -> None:
        if top_k != self.top_k:
            raise ValueError(f"Mega MoE's buffers are sized for top_k={self.top_k}; got a router with top_k={top_k}.")

    def __call__(
        self,
        experts: "GroupedExperts",
        x: torch.Tensor,
        top_scores: torch.Tensor,
        selected_experts_indices: torch.Tensor,
    ) -> torch.Tensor:
        # The trainer configs reject a max_tokens_per_rank below a rank's share of the micro batch, so every rank fits;
        # this only catches direct use with a smaller buffer
        num_tokens = x.shape[0]
        if num_tokens > self.max_tokens_per_rank:
            raise RuntimeError(
                f"Mega MoE buffer is sized for {self.max_tokens_per_rank} tokens/rank, got {num_tokens}. "
                "Raise `model.moe.dispatch.max_tokens_per_rank`."
            )
        if experts.gate_up_proj is not None:
            gate_up_proj = to_local(experts.gate_up_proj)
        else:
            gate_up_proj = torch.cat([to_local(experts.gate_proj), to_local(experts.up_proj)], dim=1)
        return MegaMoE.apply(
            x,
            selected_experts_indices.to(torch.int64),
            top_scores.to(torch.float32),
            gate_up_proj,
            to_local(experts.down_proj),
            self.buffer_key,
            _activation_clamp(experts.activation),
        )
