"""Blockwise FP8 for the gathered routed experts (`GatheredFp8Compute`, ``model.moe.compute.type = "deepgemm_fp8"`` with
``backend = "gathered"``): the forward and input-gradient GEMMs on DeepGEMM with
1x128 activation and 128x128 weight scales, the weight gradients on the 1d1d kernel of `fp8_wgrad` (below).

DeepGEMM's grouped GEMM needs every expert's rows to start on a 128-row boundary, so the FP8 path pads each expert's
grouped rows to a multiple of 128 (`pad_routes`). Padding rows have token -1, which every gather reads as a zero row,
and carry a routing weight of 0, so their input and weight gradients are exactly zero and no slot reads their outputs.
The gate_up weight's rows alternate between 128-row blocks of gate and up rows (`cast_weight`), so every 128x128
weight block and every 1x128 block of the pre-activation and of its gradient holds only gate or only up channels, as
with separate gate and up weights, while each 256-column block holds the matching gate and up channels. Activations
are cast where they are produced: the row gather casts the tokens per 1x128 block, the SwiGLU casts its output, and
the SwiGLU backward casts the pre-activation's gradient, each writing its scales in the MN-major layout DeepGEMM
reads. The SwiGLU also casts the pre-activation itself per 1x128 block, and the backward reads that FP8 copy instead
of a BF16 one. With the FP8 dispatch the sender casts the tokens instead, as the dispatch's scatter writes them
(`scatter_quant`), and the row gather copies the FP8 rows and scales (`gather_fp8`). The output gradient arrives in
FP8 from the combine's backward, and the row gather copies it too.

The weight gradients (`down_dgrad_t`, `gate_up_wgrad_fp8`, `down_wgrad_fp8`) run on the 1d1d kernel of `fp8_wgrad`,
every operand cast per 128x1 block along the rows (the weight gradients' reduction axis) in its token-contiguous
layout, with no BF16 copies.

Every backward cast floors its block amax at ``GRAD_AMAX_FLOOR`` (1e-30) instead of the forward's 1e-10, so the scales
of small gradients stay exact power-of-two multiples of the unscaled ones far below the loss's own scale.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor

from prime_rl.trainer.distributed.per_rank import fp8_wgrad, kernels
from prime_rl.trainer.distributed.per_rank.compute import (
    ExpertWeight,
    GatheredCompute,
    GatheredRoutes,
    PlainRows,
    RowEncoding,
    Transfer,
)
from prime_rl.trainer.distributed.per_rank.ops import OwnRows, write_sum
from prime_rl.trainer.models.kernels.fp8_utils import (
    ACTIVATION_AMAX_FLOOR,
    FP8_MAX,
    GROUP_ALIGNMENT,
    _amax,
    _fp8_quantize,
    _fp8_scale,
    _nan_max,
    _pow2_ceil,
    ceil_div,
)
from prime_rl.trainer.models.kernels.fp8_utils import (
    GRAD_AMAX_FLOOR as GRAD_AMAX_FLOOR,
)

QUANT_BLOCK_M = 32
QUANT_NUM_WARPS = 4
GATHER_FP8_BLOCK_M = 64
_ACTIVATION_FLOOR = tl.constexpr(ACTIVATION_AMAX_FLOOR)


def _scales(blocks: int, rows: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """An MN-major fp32 scale buffer ``[blocks, rows aligned to 4]`` and its ``[rows, blocks]`` view."""
    buffer = torch.empty((blocks, ceil_div(rows, 4) * 4), dtype=torch.float32, device=device)
    return buffer, buffer[:, :rows].T


@triton.jit
def _quant(x, AMAX_FLOOR: tl.constexpr, POW2: tl.constexpr = False):
    """Per-row 1x128 cast of an fp32 ``[rows, 128]`` block: the FP8 values and the row scales."""
    scale = tl.math.div_rn(_nan_max(_amax(x, 1), AMAX_FLOOR), FP8_MAX)
    if POW2:
        scale = _pow2_ceil(scale)
    return _fp8_quantize(x, scale[:, None]), scale


@triton.jit
def _gather_quant_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    scale_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    token = tl.load(index_ptr + row, mask=mask, other=-1).to(tl.int64)
    col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + token[:, None] * cols + col[None, :], mask=(token >= 0)[:, None], other=0.0).to(tl.float32)
    y, scale = _quant(x, _ACTIVATION_FLOOR, True)
    tl.store(out_ptr + row.to(tl.int64)[:, None] * cols + col[None, :], y, mask=mask[:, None])
    tl.store(scale_ptr + pid_k * scale_stride + row, scale, mask=mask)


def gather_quant(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    """Rows ``x[index]`` cast to FP8 per 1x128 block with power-of-two scales: ``[R, C]`` values and ``[R, C / 128]``
    MN-major scales."""
    rows, cols = index.shape[0], x.shape[1]
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    buffer, scales = _scales(cols // GROUP_ALIGNMENT, rows, x.device)
    if rows > 0:
        _gather_quant_kernel[(triton.cdiv(rows, QUANT_BLOCK_M), cols // GROUP_ALIGNMENT)](
            x,
            index,
            out,
            buffer,
            rows,
            cols,
            buffer.stride(0),
            BLOCK_M=QUANT_BLOCK_M,
            BLOCK_K=GROUP_ALIGNMENT,
            num_warps=QUANT_NUM_WARPS,
        )
    return out, scales


@triton.jit(do_not_specialize=kernels._OWN_ARGS)
def _scatter_quant_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    out_scale_ptr,
    cols,
    slots,
    own_ptr,
    own_scale_ptr,
    own_lo,
    own_hi,
    own_shift,
    BLOCKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    segment = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, BLOCKS)
    col = block[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    num_blocks = cols // BLOCK_K
    mask = block[:, None] < num_blocks
    x = tl.load(x_ptr + segment * cols + col, mask=mask, other=0.0).to(tl.float32)
    y, scale = _quant(x, AMAX_FLOOR, True)
    for w in range(slots):
        row = tl.load(index_ptr + segment * slots + w).to(tl.int64)
        if row >= 0:
            if row >= own_lo and row < own_hi:
                dst = row - own_lo + own_shift
                tl.store(own_ptr + dst * cols + col, y, mask=mask)
                tl.store(own_scale_ptr + dst * num_blocks + block, scale, mask=block < num_blocks)
            else:
                tl.store(out_ptr + row * cols + col, y, mask=mask)
                tl.store(out_scale_ptr + row * num_blocks + block, scale, mask=block < num_blocks)


def scatter_quant(
    x: Tensor,
    index: Tensor,
    out: Tensor,
    out_scale: Tensor,
    own: tuple[Tensor, Tensor, int, int, int],
    amax_floor: float = ACTIVATION_AMAX_FLOOR,
) -> None:
    """`kernels.scatter_slots` of ``x`` cast to FP8 per 1x128 block (as `gather_quant` casts): every segment's row
    goes to rows ``index[s, w]`` of ``out`` (``[R, C]`` FP8) and ``out_scale`` (``[R, C / 128]`` row-major), and with
    ``own = (dst, dst_scale, lo, hi, shift)`` rows ``lo:hi`` to rows ``shift:`` of ``dst`` and ``dst_scale``."""
    segments, slots = index.shape
    cols = x.shape[1]
    own_dst, own_scale, own_lo, own_hi, own_shift = own
    if segments > 0:
        _scatter_quant_kernel[(segments,)](
            x,
            index,
            out,
            out_scale,
            cols,
            slots,
            own_dst,
            own_scale,
            own_lo,
            own_hi,
            own_shift,
            BLOCKS=triton.next_power_of_2(cols // GROUP_ALIGNMENT),
            BLOCK_K=GROUP_ALIGNMENT,
            AMAX_FLOOR=amax_floor,
            num_warps=QUANT_NUM_WARPS,
        )


@triton.jit
def _gather_fp8_kernel(
    x_ptr,
    x_scale_ptr,
    index_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    scale_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    token = tl.load(index_ptr + row, mask=mask, other=-1).to(tl.int64)
    col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    real = token >= 0
    y = tl.load(x_ptr + token[:, None] * cols + col[None, :], mask=real[:, None], other=0.0)
    scale = tl.load(x_scale_ptr + token * (cols // BLOCK_K) + pid_k, mask=real, other=0.0)
    scale = tl.where(real, scale, tl.math.div_rn(tl.zeros_like(scale) + _ACTIVATION_FLOOR, FP8_MAX))
    tl.store(out_ptr + row.to(tl.int64)[:, None] * cols + col[None, :], y, mask=mask[:, None])
    tl.store(scale_ptr + pid_k * scale_stride + row, scale, mask=mask)


def gather_fp8(x: Tensor, x_scale: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    """Rows ``index`` of FP8 ``x`` (``[N, C]``) and of its row-major 1x128 scales (``[N, C / 128]``): ``[R, C]``
    values and ``[R, C / 128]`` MN-major scales, what `gather_quant` returns for the BF16 rows."""
    rows, cols = index.shape[0], x.shape[1]
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    buffer, scales = _scales(cols // GROUP_ALIGNMENT, rows, x.device)
    if rows > 0:
        _gather_fp8_kernel[(triton.cdiv(rows, GATHER_FP8_BLOCK_M), cols // GROUP_ALIGNMENT)](
            x,
            x_scale,
            index,
            out,
            buffer,
            rows,
            cols,
            buffer.stride(0),
            BLOCK_M=GATHER_FP8_BLOCK_M,
            BLOCK_K=GROUP_ALIGNMENT,
            num_warps=QUANT_NUM_WARPS,
        )
    return out, scales


@triton.jit
def _swiglu_quant_kernel(
    preact_ptr,
    out_ptr,
    scale_ptr,
    preact_q_ptr,
    preact_scale_ptr,
    rows,
    cols,
    scale_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    row = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask = row < rows
    pair = pid_k * 2 * BLOCK_K + tl.arange(0, 2 * BLOCK_K)
    h = tl.load(preact_ptr + row[:, None] * (2 * cols) + pair[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    halves = tl.reshape(h, (BLOCK_M, 2, BLOCK_K))
    h_scale = _fp8_scale(_amax(halves, 2), False)
    h_q = _fp8_quantize(halves, h_scale[:, :, None])
    tl.store(
        preact_q_ptr + row[:, None] * (2 * cols) + pair[None, :],
        tl.reshape(h_q, (BLOCK_M, 2 * BLOCK_K)),
        mask=mask[:, None],
    )
    lo, hi = tl.split(h_scale)
    blocks = 2 * cols // BLOCK_K
    tl.store(preact_scale_ptr + row * blocks + 2 * pid_k, lo, mask=mask)
    tl.store(preact_scale_ptr + row * blocks + 2 * pid_k + 1, hi, mask=mask)
    gate, up = tl.split(tl.permute(halves, (0, 2, 1)))
    act = gate * tl.sigmoid(gate) * up
    y, scale = _quant(act, _ACTIVATION_FLOOR)
    col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row[:, None] * cols + col[None, :], y, mask=mask[:, None])
    tl.store(scale_ptr + pid_k * scale_stride + row, scale, mask=mask)


def swiglu_quant(preact: Tensor) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """The interleaved pre-activation ``[R, 2I]`` cast to FP8 per 1x128 block with row-major scales (what the
    backward keeps), and its SwiGLU ``[R, I]`` cast to FP8 per 1x128 block with MN-major scales."""
    rows, cols = preact.shape[0], preact.shape[1] // 2
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=preact.device)
    buffer, scales = _scales(cols // GROUP_ALIGNMENT, rows, preact.device)
    preact_q = torch.empty(preact.shape, dtype=torch.float8_e4m3fn, device=preact.device)
    preact_scale = torch.empty((rows, 2 * cols // GROUP_ALIGNMENT), dtype=torch.float32, device=preact.device)
    if rows > 0:
        _swiglu_quant_kernel[(triton.cdiv(rows, QUANT_BLOCK_M), cols // GROUP_ALIGNMENT)](
            preact,
            out,
            buffer,
            preact_q,
            preact_scale,
            rows,
            cols,
            buffer.stride(0),
            BLOCK_M=QUANT_BLOCK_M,
            BLOCK_K=GROUP_ALIGNMENT,
            num_warps=QUANT_NUM_WARPS,
        )
    return (preact_q, preact_scale), (out, scales)


@dataclass(frozen=True)
class PaddedRoutes:
    """`GatheredRoutes` with every local expert's rows padded to a multiple of 128 (`pad_routes`): the slot map into
    the padded rows, every padded row's token (-1 for padding) and flat slot (the extra slot ``S * W`` for padding),
    the padded rows of each expert (``cu_seqlens``) and every padded row's expert (DeepGEMM's grouped layout)."""

    slots: Tensor
    token_of_row: Tensor
    slot_of_row: Tensor
    cu_seqlens: Tensor
    expert_of_row: Tensor


@triton.jit
def _padded_bounds_kernel(cu_rows_ptr, padded_cu_ptr, shift_ptr, experts, EXPERTS: tl.constexpr, ALIGN: tl.constexpr):
    e = tl.arange(0, EXPERTS)
    starts = tl.load(cu_rows_ptr + e, mask=e < experts, other=0)
    counts = tl.load(cu_rows_ptr + e + 1, mask=e < experts, other=0) - starts
    padded_ends = tl.cumsum((counts + ALIGN - 1) // ALIGN * ALIGN, axis=0)
    padded_starts = padded_ends - (counts + ALIGN - 1) // ALIGN * ALIGN
    tl.store(padded_cu_ptr + e + 1, padded_ends, mask=e < experts)
    tl.store(padded_cu_ptr + e, 0, mask=e == 0)
    tl.store(shift_ptr + e, padded_starts - starts, mask=e < experts)


@triton.jit
def _upper_bound(cu_ptr, value, experts, LOG2_EXPERTS: tl.constexpr):
    """The number of experts whose end ``cu_ptr[e + 1]`` is at most ``value``."""
    pos = tl.zeros_like(value)
    for step in tl.static_range(LOG2_EXPERTS, -1, -1):
        cand = pos + (1 << step)
        end = tl.load(cu_ptr + cand, mask=cand <= experts, other=2**31 - 1)
        pos = tl.where(end <= value, cand, pos)
    return pos


# The slots change with every call's routing, as `kernels._OWN_ARGS` do; the padded rows are a multiple of 128.
@triton.jit(do_not_specialize=["num_slots", "slot_programs"])
def _pad_routes_kernel(
    cu_rows_ptr,
    padded_cu_ptr,
    shift_ptr,
    slots_ptr,
    token_ptr,
    slot_ptr,
    padded_slots_ptr,
    padded_token_ptr,
    padded_slot_ptr,
    expert_ptr,
    num_slots,
    num_padded,
    slot_programs,
    experts,
    LOG2_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < slot_programs:
        slot = pid * BLOCK + tl.arange(0, BLOCK)
        row = tl.load(slots_ptr + slot, mask=slot < num_slots, other=-1)
        row_expert = _upper_bound(cu_rows_ptr, row, experts, LOG2_EXPERTS)
        shift = tl.load(shift_ptr + row_expert, mask=row >= 0, other=0)
        tl.store(padded_slots_ptr + slot, tl.where(row >= 0, row + shift, -1), mask=slot < num_slots)
    else:
        padded_row = (pid - slot_programs) * BLOCK + tl.arange(0, BLOCK)
        mask = padded_row < num_padded
        expert = _upper_bound(padded_cu_ptr, padded_row, experts, LOG2_EXPERTS)
        start = tl.load(cu_rows_ptr + expert, mask=mask, other=0)
        count = tl.load(cu_rows_ptr + expert + 1, mask=mask, other=0) - start
        local = padded_row - tl.load(padded_cu_ptr + expert, mask=mask, other=0)
        real = mask & (local < count)
        tl.store(padded_token_ptr + padded_row, tl.load(token_ptr + start + local, mask=real, other=-1), mask=mask)
        tl.store(padded_slot_ptr + padded_row, tl.load(slot_ptr + start + local, mask=real, other=num_slots), mask=mask)
        tl.store(expert_ptr + padded_row, expert, mask=mask)


def padded_rows(rows_per_expert: Tensor) -> int:
    """The number of rows after padding every local expert's rows (an int64 host tensor) to a multiple of 128."""
    return int(((rows_per_expert + GROUP_ALIGNMENT - 1) // GROUP_ALIGNMENT * GROUP_ALIGNMENT).sum())


def pad_routes(routes: GatheredRoutes, num_padded: int) -> PaddedRoutes:
    """``routes`` in the padded layout of ``num_padded`` rows (`padded_rows`). The maps come from
    ``routes.cu_seqlens`` on the device, so nothing synchronizes."""
    device = routes.slots.device
    experts = routes.cu_seqlens.shape[0] - 1
    flat = routes.slots.reshape(-1)
    slots = torch.empty_like(flat)
    token_of_row = torch.empty(num_padded, dtype=torch.int32, device=device)
    slot_of_row = torch.empty(num_padded, dtype=torch.int64, device=device)
    cu_seqlens = torch.empty(experts + 1, dtype=torch.int32, device=device)
    expert_of_row = torch.empty(num_padded, dtype=torch.int32, device=device)
    shift = torch.empty(experts, dtype=torch.int32, device=device)
    experts_pow2 = triton.next_power_of_2(experts)
    _padded_bounds_kernel[(1,)](
        routes.cu_seqlens, cu_seqlens, shift, experts, EXPERTS=experts_pow2, ALIGN=GROUP_ALIGNMENT
    )
    block = 1024
    slot_programs = triton.cdiv(flat.numel(), block)
    programs = slot_programs + triton.cdiv(num_padded, block)
    if programs > 0:
        _pad_routes_kernel[(programs,)](
            routes.cu_seqlens,
            cu_seqlens,
            shift,
            flat,
            routes.token_of_row,
            routes.slot_of_row,
            slots,
            token_of_row,
            slot_of_row,
            expert_of_row,
            flat.numel(),
            num_padded,
            slot_programs,
            experts,
            LOG2_EXPERTS=experts_pow2.bit_length() - 1,
            BLOCK=block,
            num_warps=4,
        )
    return PaddedRoutes(slots.view_as(routes.slots), token_of_row, slot_of_row, cu_seqlens, expert_of_row)


def _grouped_fp8(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], out_cols: int, expert_of_row: Tensor) -> Tensor:
    out = torch.empty((a[0].shape[0], out_cols), dtype=torch.bfloat16, device=a[0].device)
    if a[0].shape[0] > 0:
        from vllm.third_party import deep_gemm

        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, out, expert_of_row, use_psum_layout=False)
    return out


def gate_up_rows(
    x_fp8: tuple[Tensor, Tensor], w1: tuple[Tensor, Tensor], expert_of_row: Tensor
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """The FP8 interleaved pre-activation of the gathered FP8 rows ``x_fp8`` (what the backward keeps) and its FP8
    SwiGLU."""
    return swiglu_quant(_grouped_fp8(x_fp8, w1, w1[0].shape[1], expert_of_row))


def gate_up_forward(
    x: Tensor, w1: tuple[Tensor, Tensor], token_of_row: Tensor, expert_of_row: Tensor
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """`gate_up_rows` of every padded row's token cast to FP8 per 1x128 block."""
    return gate_up_rows(gather_quant(x, token_of_row), w1, expert_of_row)


def row_chunks(rows_per_expert: list[int], chunks: int) -> list[int]:
    """Padded-row boundaries of ``chunks`` ranges of whole experts (equal expert counts) from the host rows per
    expert."""
    padded = [ceil_div(rows, GROUP_ALIGNMENT) * GROUP_ALIGNMENT for rows in rows_per_expert]
    experts = len(padded)
    return [sum(padded[: experts * c // chunks]) for c in range(chunks + 1)]


def _tokens_t(rows: int, cols: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """An FP8 operand of `fp8_wgrad.fp8_wgrad_1d1d`: ``[cols, rows]`` values (rows contiguous across experts) and
    ``[rows / 128, cols]`` scales per 128x1 block."""
    return (
        torch.empty((cols, rows), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((rows // GROUP_ALIGNMENT, cols), dtype=torch.float32, device=device),
    )


def gather_quant_t(
    x: Tensor, token_of_row: Tensor, expert_of_row: Tensor, cu_seqlens: Tensor, out: tuple[Tensor, Tensor]
) -> None:
    """Rows ``x[token_of_row]`` of every padded row cast per 128x1 block into ``out`` (`_tokens_t`)."""
    rows = token_of_row.shape[0]
    if rows == 0:
        return
    fp8_wgrad.cuda_ops().gather_quant_t(
        x, token_of_row, expert_of_row, cu_seqlens, out[0], out[1], 0, rows, out[0].shape[1]
    )


@dataclass(frozen=True)
class SwigluGradsT:
    """The SwiGLU backward's outputs: the pre-activation's gradient cast per 1x128 block (values, the MN-major scale
    buffer and its ``[R, 2I / 128]`` view) for the input gradient, and per 128x1 block (gate rows then up rows) for the
    weight gradient, the weighted SwiGLU output per 128x1 block, both in the token-contiguous layout of `_tokens_t`,
    and the routing weights' gradient per row."""

    grad_q: Tensor
    grad_scale_buffer: Tensor
    grad_scale: Tensor
    grad_t: tuple[Tensor, Tensor]
    act_t: tuple[Tensor, Tensor]
    dots: Tensor

    @staticmethod
    def empty(rows: int, cols: int, device: torch.device) -> "SwigluGradsT":
        buffer, scales = _scales(2 * cols // GROUP_ALIGNMENT, rows, device)
        return SwigluGradsT(
            torch.empty((rows, 2 * cols), dtype=torch.float8_e4m3fn, device=device),
            buffer,
            scales,
            _tokens_t(rows, 2 * cols, device),
            _tokens_t(rows, cols, device),
            torch.empty(rows, dtype=torch.float32, device=device),
        )


def swiglu_backward_t(
    preact: tuple[Tensor, Tensor],
    grad_act: Tensor,
    row_scores: Tensor,
    expert_of_row: Tensor,
    cu_seqlens: Tensor,
    out: SwigluGradsT,
    start: int,
    groups: int = 4,
) -> None:
    """The SwiGLU backward of the padded rows ``start:start + len(grad_act)`` into ``out``, from the FP8 interleaved
    pre-activation and the routing weights of all rows and the gradient of those rows' unweighted SwiGLU output. Each
    CUDA block covers 128 rows and writes the transposed casts through shared memory."""
    rows, cols = grad_act.shape
    if rows == 0:
        return
    dots = torch.empty((cols // (GROUP_ALIGNMENT // 2), rows), dtype=torch.float32, device=grad_act.device)
    fp8_wgrad.cuda_ops().swiglu_backward_t(
        preact[0],
        preact[1],
        grad_act,
        row_scores,
        expert_of_row,
        cu_seqlens,
        out.grad_q,
        out.grad_scale_buffer,
        out.grad_t[0],
        out.grad_t[1],
        out.act_t[0],
        out.act_t[1],
        dots,
        start,
        groups,
        out.grad_t[0].shape[1],
    )
    out.dots[start : start + rows] = dots.sum(dim=0)


def down_dgrad_t(
    grad_out: tuple[Tensor, Tensor],
    preact: tuple[Tensor, Tensor],
    w2_t: tuple[Tensor, Tensor],
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    expert_of_row: Tensor,
    cu_seqlens: Tensor,
    bounds: list[int],
) -> tuple[SwigluGradsT, tuple[Tensor, Tensor], Tensor]:
    """The SwiGLU backward's outputs (`SwigluGradsT`), the gathered output gradient cast per 128x1 block for the down
    weight gradient, and the routing weights' gradient, running the GEMM and the SwiGLU backward per row range of
    ``bounds`` (whole experts) so that the GEMM's BF16 output is one range's size."""
    out = SwigluGradsT.empty(preact[0].shape[0], preact[0].shape[1] // 2, preact[0].device)
    grad_out_t = gather_output_grad(grad_out, token_of_row)
    flat_scores = torch.cat((scores.reshape(-1).float(), scores.new_zeros(1, dtype=torch.float32)))
    row_scores = flat_scores[slot_of_row]
    for start, end in zip(bounds, bounds[1:]):
        if start == end:
            continue
        grad_rows = gather_fp8(*grad_out, token_of_row[start:end])
        grad_act = _grouped_fp8(grad_rows, w2_t, w2_t[0].shape[1], expert_of_row[start:end])
        del grad_rows
        swiglu_backward_t(preact, grad_act, row_scores, expert_of_row, cu_seqlens, out, start)
        del grad_act
    grad_scores = torch.zeros(scores.numel() + 1, dtype=torch.float32, device=scores.device)
    grad_scores[slot_of_row] = out.dots
    return out, grad_out_t, grad_scores[:-1].view(scores.shape).to(scores.dtype)


def gather_output_grad(grad_out: tuple[Tensor, Tensor], token_of_row: Tensor) -> tuple[Tensor, Tensor]:
    """The rows ``token_of_row`` of the FP8 output gradient re-cast per 128x1 block, exact except in E4M3 subnormals."""
    out = _tokens_t(token_of_row.shape[0], grad_out[0].shape[1], grad_out[0].device)
    if token_of_row.shape[0] > 0:
        fp8_wgrad.cuda_ops().gather_fp8_t(grad_out[0], grad_out[1], token_of_row, out[0], out[1])
    return out


def gate_up_wgrad_fp8(
    grad_t: tuple[Tensor, Tensor],
    x: Tensor | tuple[Tensor, Tensor],
    token_of_row: Tensor,
    expert_of_row: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    """The gate_up weight gradient ``[E, 2I, D]`` (gate rows then up rows) in FP8 from the pre-activation's gradient
    cast per 128x1 block, gathering and casting the tokens per 128x1 block. The tokens are BF16, or FP8 with
    row-major 1x128 scales as the FP8 dispatch delivers them."""
    if isinstance(x, tuple):
        x_t = _tokens_t(token_of_row.shape[0], x[0].shape[1], x[0].device)
        if token_of_row.shape[0] > 0:
            fp8_wgrad.cuda_ops().gather_fp8_t(x[0], x[1], token_of_row, x_t[0], x_t[1])
    else:
        x_t = _tokens_t(token_of_row.shape[0], x.shape[1], x.device)
        gather_quant_t(x, token_of_row, expert_of_row, cu_seqlens, x_t)
    return fp8_wgrad.fp8_wgrad_1d1d(grad_t, x_t, cu_seqlens)


def down_wgrad_fp8(grad_out_t: tuple[Tensor, Tensor], act_t: tuple[Tensor, Tensor], cu_seqlens: Tensor) -> Tensor:
    """The down weight gradient ``[E, D, I]`` in FP8 from the output gradient and the weighted SwiGLU output, both
    cast per 128x1 block."""
    return fp8_wgrad.fp8_wgrad_1d1d(grad_out_t, act_t, cu_seqlens)


DGRAD_CHUNKS = 4


class Fp8Rows:
    """Rows sent in FP8 with power-of-two 1x128 scales (`scatter_quant`), every block amax floored at ``amax_floor``:
    the values ``[rows, C]`` and their row-major scales ``[rows, C / 128]``."""

    def __init__(self, amax_floor: float) -> None:
        self.amax_floor = amax_floor

    def payloads(self, rows: int, cols: int, dtype: torch.dtype, device: torch.device) -> list[Tensor]:
        return [
            torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, cols // GROUP_ALIGNMENT), dtype=torch.float32, device=device),
        ]

    def scatter(self, x: Tensor, index: Tensor, outs: list[Tensor], owns: list[OwnRows | None]) -> None:
        values, scales = outs
        own0, own1 = owns[0], owns[1]
        if own0 is None or own1 is None:
            own = (values, scales, 0, 0, 0)
        else:
            own_values, lo, hi, shift = own0
            own_scales, *_ = own1
            own = (own_values, own_scales, lo, hi, shift)
        scatter_quant(x, index, values, scales, own, self.amax_floor)


class _GradHidden:
    """The pre-activation's gradient: its 1x128 cast for the input gradient (dropped once that has run) and its 128x1
    cast for the weight gradient."""

    def __init__(self, grad_t: tuple[Tensor, Tensor], grad_q: Tensor, grad_scale: Tensor) -> None:
        self.grad_t, self.grad_q, self.grad_scale = grad_t, grad_q, grad_scale


class GatheredFp8Compute(GatheredCompute):
    """The routed experts in blockwise FP8 (see the module docstring) on FP8 all-gathered weights
    (`fp8_expert_weights`, gate_up rows interleaved). ``rows`` are the `PaddedRoutes` (slots, token_of_row,
    slot_of_row, cu_seqlens, expert_of_row) and the rows per local expert on the host; ``hidden`` is the FP8
    pre-activation and its FP8 SwiGLU (values and scales each), of which the backward keeps the pre-activation.

    With ``fp8_dispatch``, the dispatch sends the tokens in FP8 and the gate_up GEMM reads them as they arrive; the
    combine's gradient always travels in FP8."""

    needs_host_rows = True

    def __init__(self, fp8_dispatch: bool = False) -> None:
        from prime_rl.trainer.models.layers.fp8_expert_weights import GatheredFp8ExpertMaster

        super().__init__()
        self.fp8_dispatch = fp8_dispatch
        self.quantized_master_cls = GatheredFp8ExpertMaster

    def encoding(self, transfer: Transfer) -> RowEncoding:
        if transfer == "combine_grad":
            return Fp8Rows(GRAD_AMAX_FLOOR)
        return Fp8Rows(ACTIVATION_AMAX_FLOOR) if self.fp8_dispatch else PlainRows()

    def weights(self, experts) -> tuple[ExpertWeight, ExpertWeight]:
        from prime_rl.trainer.models.layers.expert_compute import to_local
        from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertWeight

        w1, w2 = to_local(experts.gate_up_proj), to_local(experts.down_proj)
        if not (isinstance(w1, Fp8ExpertWeight) and isinstance(w2, Fp8ExpertWeight)):
            raise ValueError(
                "The FP8 gathered experts need FP8 all-gathered weights (model.moe.compute.quantized_all_gather)."
            )
        return ExpertWeight.of(w1, [w1._data, w1._scale]), ExpertWeight.of(w2, [w2._data, w2._scale])

    def layout(self, routes: GatheredRoutes, host_rows_per_expert: Tensor | None) -> list[Tensor]:
        p = pad_routes(routes, padded_rows(host_rows_per_expert))
        return [p.slots, p.token_of_row, p.slot_of_row, p.cu_seqlens, p.expert_of_row, host_rows_per_expert]

    def up(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        _slots, token_of_row, _slot_of_row, _cu_seqlens, expert_of_row, _host_rows = rows
        if len(received) == 2:
            x_fp8 = gather_fp8(received[0], received[1], token_of_row)
            (preact, preact_scale), (act, act_scale) = gate_up_rows(x_fp8, (w_up[0], w_up[1]), expert_of_row)
        else:
            (preact, preact_scale), (act, act_scale) = gate_up_forward(
                received[0], (w_up[0], w_up[1]), token_of_row, expert_of_row
            )
        return [preact, preact_scale, act, act_scale]

    def up_fake(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        num_rows, width, like = rows[1].shape[0], w_up[0].shape[1] // 2, w_up[1]
        return [
            like.new_empty((num_rows, 2 * width), dtype=torch.float8_e4m3fn),
            like.new_empty((num_rows, 2 * width // GROUP_ALIGNMENT), dtype=torch.float32),
            like.new_empty((num_rows, width), dtype=torch.float8_e4m3fn),
            like.new_empty((width // GROUP_ALIGNMENT, num_rows), dtype=torch.float32).T,
        ]

    def saved_hidden(self, hidden: list[Tensor]) -> list[Tensor]:
        return hidden[:2]

    def down(self, hidden, w_down, scores, rows, out, own) -> None:
        _preact, _preact_scale, act, act_scale = hidden
        slots, *_, expert_of_row, _host_rows = rows
        w2 = (w_down[0], w_down[1])
        y = _grouped_fp8((act, act_scale), w2, w2[0].shape[1], expert_of_row)
        write_sum(y, slots, out, own, scores)

    def down_backward(self, grad_out, hidden, w_down, scores, rows):
        from prime_rl.trainer.models.layers.fp8_expert_weights import _transposed_blocks

        _slots, token_of_row, slot_of_row, cu_seqlens, expert_of_row, host_rows = rows
        w2_t = _transposed_blocks(w_down[0], w_down[1])
        grads_t, grad_out_t, grad_scores = down_dgrad_t(
            (grad_out[0], grad_out[1]),
            (hidden[0], hidden[1]),
            w2_t,
            scores,
            token_of_row,
            slot_of_row,
            expert_of_row,
            cu_seqlens,
            bounds=row_chunks(host_rows.tolist(), DGRAD_CHUNKS),
        )
        grad_w2 = down_wgrad_fp8(grad_out_t, grads_t.act_t, cu_seqlens)
        return _GradHidden(grads_t.grad_t, grads_t.grad_q, grads_t.grad_scale), grad_w2, grad_scores

    def up_backward_input(self, grad_hidden, received, w_up, rows, out, own) -> None:
        from prime_rl.trainer.models.layers.fp8_expert_weights import _transposed_blocks

        slots, *_, expert_of_row, _host_rows = rows
        w1_t = _transposed_blocks(w_up[0], w_up[1])
        grad_rows = _grouped_fp8((grad_hidden.grad_q, grad_hidden.grad_scale), w1_t, w1_t[0].shape[1], expert_of_row)
        grad_hidden.grad_q = grad_hidden.grad_scale = None
        write_sum(grad_rows, slots, out, own)

    def up_backward_weight(self, grad_hidden, received, w_up, rows) -> Tensor:
        _slots, token_of_row, _slot_of_row, cu_seqlens, expert_of_row, _host_rows = rows
        tokens = (received[0], received[1]) if len(received) == 2 else received[0]
        return gate_up_wgrad_fp8(grad_hidden.grad_t, tokens, token_of_row, expert_of_row, cu_seqlens)
