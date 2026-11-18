"""Blockwise FP8 for the fused-gather routed experts: the forward and input-gradient GEMMs on DeepGEMM with 1x128
activation and 128x128 weight scales, the weight gradients on quack's BF16 GEMMs as in the bf16 fused-gather compute.

DeepGEMM's grouped GEMM needs every expert's rows to start on a 128-row boundary, so the FP8 path pads each expert's
grouped rows to a multiple of 128. Padding rows read token 0 and carry a routing weight of 0, so their input and weight
gradients are exactly zero and no slot reads their outputs. The gate_up weight's rows are interleaved (gate row j, then
up row j), the order quack's concat layout gives the pre-activation, so the pre-activation and its gradient keep the
bf16 compute's layout and its weight-gradient GEMM. Activations are cast where they are produced: the row gather casts
the tokens (and the output gradient) per 1x128 block, the SwiGLU casts its output, and the SwiGLU backward casts the
pre-activation's gradient, each writing its scales in the MN-major layout DeepGEMM reads. The SwiGLU also casts the
pre-activation itself per 1x128 block, and the backward reads that FP8 copy instead of a BF16 one.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor

from prime_rl.trainer.distributed.per_rank.dispatcher import FusedGatherRoutes
from prime_rl.trainer.distributed.per_rank.fused_gather import _gemm, launches
from prime_rl.trainer.models.kernels.fp8_blocks import Fp8Blocks

BLOCK = 128
FP8_MAX = 448.0


def _tma_aligned(rows: int) -> int:
    return -(-rows // 4) * 4


def _scales(blocks: int, rows: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """An MN-major fp32 scale buffer ``[blocks, rows aligned to 4]`` and its ``[rows, blocks]`` view."""
    buffer = torch.empty((blocks, _tma_aligned(rows)), dtype=torch.float32, device=device)
    return buffer, buffer[:, :rows].T


@triton.jit
def _quant(x, FP8_MAX: tl.constexpr):
    """Per-row 1x128 cast of an fp32 ``[rows, 128]`` block: the FP8 values and the row scales (amax / 448)."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    scale = tl.math.div_rn(amax, FP8_MAX)
    y = tl.clamp(x * tl.math.div_rn(1.0, scale)[:, None], -FP8_MAX, FP8_MAX)
    return y.to(tl.float8e4nv), scale


@triton.jit
def _gather_quant_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    scale_stride,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    token = tl.load(index_ptr + row, mask=mask, other=0).to(tl.int64)
    col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + token[:, None] * cols + col[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    y, scale = _quant(x, FP8_MAX)
    tl.store(out_ptr + row.to(tl.int64)[:, None] * cols + col[None, :], y, mask=mask[:, None])
    tl.store(scale_ptr + pid_k * scale_stride + row, scale, mask=mask)


def gather_quant(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    """Rows ``x[index]`` cast to FP8 per 1x128 block: ``[R, C]`` values and ``[R, C / 128]`` MN-major scales."""
    rows, cols = index.shape[0], x.shape[1]
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    buffer, scales = _scales(cols // BLOCK, rows, x.device)
    block_m = 32
    _gather_quant_kernel[(triton.cdiv(rows, block_m), cols // BLOCK)](
        x,
        index,
        out,
        buffer,
        rows,
        cols,
        buffer.stride(0),
        FP8_MAX=FP8_MAX,
        BLOCK_M=block_m,
        BLOCK_K=BLOCK,
        num_warps=4,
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
    FP8_MAX: tl.constexpr,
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
    amax = tl.maximum(tl.max(tl.abs(halves), axis=2), 1e-10)
    h_scale = tl.math.div_rn(amax, FP8_MAX)
    h_q = tl.clamp(halves * tl.math.div_rn(1.0, h_scale)[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(
        preact_q_ptr + row[:, None] * (2 * cols) + pair[None, :],
        tl.reshape(h_q, (BLOCK_M, 2 * BLOCK_K)),
        mask=mask[:, None],
    )
    lo, hi = tl.split(h_scale)
    blocks = 2 * cols // BLOCK_K
    tl.store(preact_scale_ptr + row * blocks + 2 * pid_k, lo, mask=mask)
    tl.store(preact_scale_ptr + row * blocks + 2 * pid_k + 1, hi, mask=mask)
    gate, up = tl.split(tl.reshape(h, (BLOCK_M, BLOCK_K, 2)))
    act = gate * tl.sigmoid(gate) * up
    y, scale = _quant(act, FP8_MAX)
    col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row[:, None] * cols + col[None, :], y, mask=mask[:, None])
    tl.store(scale_ptr + pid_k * scale_stride + row, scale, mask=mask)


def swiglu_quant(preact: Tensor) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """The interleaved pre-activation ``[R, 2I]`` (gate j at column 2j, up j at 2j + 1) cast to FP8 per 1x128 block
    (``[R, 2I]`` values, ``[R, 2I / 128]`` row-major scales: what the backward keeps), and its SwiGLU cast to FP8 per
    1x128 block (``[R, I]`` values, ``[R, I / 128]`` MN-major scales)."""
    rows, cols = preact.shape[0], preact.shape[1] // 2
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=preact.device)
    buffer, scales = _scales(cols // BLOCK, rows, preact.device)
    preact_q = torch.empty(preact.shape, dtype=torch.float8_e4m3fn, device=preact.device)
    preact_scale = torch.empty((rows, 2 * cols // BLOCK), dtype=torch.float32, device=preact.device)
    block_m = 32
    _swiglu_quant_kernel[(triton.cdiv(rows, block_m), cols // BLOCK)](
        preact,
        out,
        buffer,
        preact_q,
        preact_scale,
        rows,
        cols,
        buffer.stride(0),
        FP8_MAX=FP8_MAX,
        BLOCK_M=block_m,
        BLOCK_K=BLOCK,
        num_warps=4,
    )
    return (preact_q, preact_scale), (out, scales)


@triton.jit
def _swiglu_backward_kernel(
    preact_q_ptr,
    preact_scale_ptr,
    grad_act_ptr,
    row_scores_ptr,
    grad_preact_ptr,
    grad_q_ptr,
    grad_scale_ptr,
    scaled_act_ptr,
    dots_ptr,
    rows,
    cols,
    scale_stride,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    row = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask = row < rows
    score = tl.load(row_scores_ptr + row, mask=mask, other=0.0)
    dots = tl.zeros((BLOCK_M,), dtype=tl.float32)
    blocks = 2 * cols // BLOCK_K
    for k in range(0, cols // BLOCK_K):
        col = k * BLOCK_K + tl.arange(0, BLOCK_K)
        pair = k * 2 * BLOCK_K + tl.arange(0, 2 * BLOCK_K)
        h_q = tl.load(preact_q_ptr + row[:, None] * (2 * cols) + pair[None, :], mask=mask[:, None], other=0.0)
        h_lo = tl.load(preact_scale_ptr + row * blocks + 2 * k, mask=mask, other=0.0)
        h_hi = tl.load(preact_scale_ptr + row * blocks + 2 * k + 1, mask=mask, other=0.0)
        h_scale = tl.join(h_lo, h_hi)
        h = tl.reshape(
            tl.reshape(h_q.to(tl.float32), (BLOCK_M, 2, BLOCK_K)) * h_scale[:, :, None], (BLOCK_M, 2 * BLOCK_K)
        )
        gate, up = tl.split(tl.reshape(h, (BLOCK_M, BLOCK_K, 2)))
        grad_act = tl.load(grad_act_ptr + row[:, None] * cols + col[None, :], mask=mask[:, None], other=0.0)
        grad_act = grad_act.to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        silu = gate * sigmoid
        act = silu * up
        dots += tl.sum(grad_act * act, axis=1)
        grad_act = grad_act * score[:, None]
        grad_gate = grad_act * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        grad_up = grad_act * silu
        grad = tl.reshape(tl.join(grad_gate, grad_up), (BLOCK_M, 2 * BLOCK_K))
        grad_bf16 = grad.to(grad_preact_ptr.dtype.element_ty)
        tl.store(grad_preact_ptr + row[:, None] * (2 * cols) + pair[None, :], grad_bf16, mask=mask[:, None])
        halves = tl.reshape(grad_bf16.to(tl.float32), (BLOCK_M, 2, BLOCK_K))
        amax = tl.maximum(tl.max(tl.abs(halves), axis=2), 1e-10)
        scale = tl.math.div_rn(amax, FP8_MAX)
        q = tl.clamp(halves * tl.math.div_rn(1.0, scale)[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        q = tl.reshape(q, (BLOCK_M, 2 * BLOCK_K))
        tl.store(grad_q_ptr + row[:, None] * (2 * cols) + pair[None, :], q, mask=mask[:, None])
        lo, hi = tl.split(scale)
        tl.store(grad_scale_ptr + (2 * k) * scale_stride + row, lo, mask=mask)
        tl.store(grad_scale_ptr + (2 * k + 1) * scale_stride + row, hi, mask=mask)
        scaled_act = (act * score[:, None]).to(scaled_act_ptr.dtype.element_ty)
        tl.store(scaled_act_ptr + row[:, None] * cols + col[None, :], scaled_act, mask=mask[:, None])
    tl.store(dots_ptr + row, dots, mask=mask)


@dataclass(frozen=True)
class SwigluGrads:
    """The SwiGLU backward's outputs over all padded rows: the pre-activation's gradient in BF16 and in FP8 (values,
    the MN-major scale buffer and its ``[R, 2I / 128]`` view), the weighted SwiGLU output and the routing weights'
    gradient per row."""

    grad_preact: Tensor
    grad_q: Tensor
    grad_scale_buffer: Tensor
    grad_scale: Tensor
    scaled_act: Tensor
    dots: Tensor

    @staticmethod
    def empty(rows: int, cols: int, device: torch.device) -> "SwigluGrads":
        buffer, scales = _scales(2 * cols // BLOCK, rows, device)
        return SwigluGrads(
            torch.empty((rows, 2 * cols), dtype=torch.bfloat16, device=device),
            torch.empty((rows, 2 * cols), dtype=torch.float8_e4m3fn, device=device),
            buffer,
            scales,
            torch.empty((rows, cols), dtype=torch.bfloat16, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
        )


def swiglu_backward(
    preact: tuple[Tensor, Tensor],
    grad_act: Tensor,
    row_scores: Tensor,
    out: SwigluGrads,
    start: int,
    block_m: int = 16,
    num_warps: int = 8,
) -> None:
    """The SwiGLU backward of the padded rows ``start:start + len(grad_act)``, into ``out``'s rows: from the FP8
    interleaved pre-activation ``preact`` (values, row-major scales; all rows), the gradient of the unweighted SwiGLU
    output ``grad_act`` and the routing weights (all rows). The pre-activation's gradient goes out in BF16 and cast
    to FP8 per 1x128 block, with the weighted SwiGLU output and ``<grad_act, act>``."""
    rows, cols = grad_act.shape
    end = start + rows
    _swiglu_backward_kernel[(triton.cdiv(rows, block_m),)](
        preact[0][start:end],
        preact[1][start:end],
        grad_act,
        row_scores[start:end],
        out.grad_preact[start:end],
        out.grad_q[start:end],
        out.grad_scale_buffer[:, start:],
        out.scaled_act[start:end],
        out.dots[start:end],
        rows,
        cols,
        out.grad_scale_buffer.stride(0),
        FP8_MAX=FP8_MAX,
        BLOCK_M=block_m,
        BLOCK_K=BLOCK,
        num_warps=num_warps,
    )


@dataclass(frozen=True)
class PaddedRoutes:
    """`FusedGatherRoutes` with every local expert's rows padded to a multiple of 128 (`pad_routes`): the slot map into
    the padded rows, every padded row's token (0 for padding) and flat slot (the extra slot ``S * W`` for padding),
    the padded rows of each expert (``cu_seqlens``) and every padded row's expert (DeepGEMM's grouped layout)."""

    slots: Tensor
    token_of_row: Tensor
    slot_of_row: Tensor
    cu_seqlens: Tensor
    expert_of_row: Tensor


def padded_rows(rows_per_expert: Tensor) -> Tensor:
    """Every expert's rows rounded up to a multiple of 128."""
    return (rows_per_expert + BLOCK - 1) // BLOCK * BLOCK


def pad_routes(routes: FusedGatherRoutes, rows_per_expert: Tensor, num_rows: int, num_padded: int) -> PaddedRoutes:
    """``routes`` (``num_rows`` packed rows, ``rows_per_expert`` per local expert on the device) in the padded layout
    of ``num_padded`` rows."""
    device = routes.slots.device
    counts = rows_per_expert.to(torch.int64)
    padded = padded_rows(counts)
    shift = (torch.cumsum(padded, 0) - padded) - (torch.cumsum(counts, 0) - counts)
    experts = torch.arange(counts.shape[0], device=device)
    row_shift = torch.repeat_interleave(shift, counts, output_size=num_rows)
    padded_row = torch.arange(num_rows, device=device) + row_shift
    flat = routes.slots.reshape(-1)
    slots = torch.where(flat >= 0, flat + row_shift[flat.clamp(min=0).long()].to(flat.dtype), -1)
    token_of_row = torch.zeros(num_padded, dtype=torch.int32, device=device)
    token_of_row[padded_row] = routes.token_of_row
    slot_of_row = torch.full((num_padded,), flat.numel(), dtype=torch.int64, device=device)
    slot_of_row[padded_row] = routes.slot_of_row
    cu_seqlens = torch.cat((padded.new_zeros(1), torch.cumsum(padded, 0))).to(torch.int32)
    expert_of_row = torch.repeat_interleave(experts, padded, output_size=num_padded).to(torch.int32)
    return PaddedRoutes(slots.view_as(routes.slots), token_of_row, slot_of_row, cu_seqlens, expert_of_row)


def _grouped_fp8(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], out_cols: int, expert_of_row: Tensor) -> Tensor:
    from vllm.third_party import deep_gemm

    out = torch.empty((a[0].shape[0], out_cols), dtype=torch.bfloat16, device=a[0].device)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, out, expert_of_row, use_psum_layout=False)
    return out


def row_chunks(rows_per_expert: Tensor, chunks: int) -> list[int]:
    """Padded-row boundaries of ``chunks`` ranges of whole experts (equal expert counts), from the rows per expert on
    the host."""
    ends = torch.cumsum(padded_rows(rows_per_expert), 0).tolist()
    experts = len(ends)
    return [0] + [ends[experts * c // chunks - 1] for c in range(1, chunks + 1)]


def gate_up_forward(
    x: Tensor, w1: Fp8Blocks, routes: PaddedRoutes
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """The interleaved pre-activation ``[R, 2I]`` of every padded row in FP8 (what the backward keeps) and its SwiGLU
    in FP8 (values, scales)."""
    x_fp8 = gather_quant(x, routes.token_of_row)
    preact = _grouped_fp8(x_fp8, (w1.data, w1.scale), w1.data.shape[1], routes.expert_of_row)
    return swiglu_quant(preact)


def down_dgrad(
    grad_out: Tensor,
    preact: tuple[Tensor, Tensor],
    w2: Fp8Blocks,
    scores: Tensor,
    routes: PaddedRoutes,
    bounds: list[int],
) -> tuple[SwigluGrads, Tensor]:
    """The SwiGLU backward's outputs (`SwigluGrads`) and the routing weights' gradient. The GEMM and the SwiGLU
    backward run per row range of ``bounds`` (whole experts), so the GEMM's BF16 output is one range's size."""
    rows = preact[0].shape[0]
    out = SwigluGrads.empty(rows, preact[0].shape[1] // 2, grad_out.device)
    flat_scores = torch.cat((scores.reshape(-1).float(), scores.new_zeros(1, dtype=torch.float32)))
    row_scores = flat_scores[routes.slot_of_row]
    for start, end in zip(bounds, bounds[1:]):
        grad_rows = gather_quant(grad_out, routes.token_of_row[start:end])
        grad_act = _grouped_fp8(grad_rows, (w2.data_t, w2.scale_t), w2.data_t.shape[1], routes.expert_of_row[start:end])
        del grad_rows
        swiglu_backward(preact, grad_act, row_scores, out, start)
        del grad_act
    grad_scores = torch.zeros(scores.numel() + 1, dtype=torch.float32, device=scores.device)
    grad_scores[routes.slot_of_row] = out.dots
    return out, grad_scores[:-1].view(scores.shape).to(scores.dtype)


def gate_up_wgrad(grad_preact: Tensor, x: Tensor, routes: PaddedRoutes, dtype: torch.dtype) -> Tensor:
    """The gate_up weight gradient ``[E, 2I, D]`` (gate rows then up rows), in BF16 on quack."""
    experts = routes.cu_seqlens.shape[0] - 1
    grad_w1 = torch.empty((experts, grad_preact.shape[1], x.shape[1]), dtype=dtype, device=x.device)
    _gemm(
        x.t(),
        grad_preact,
        grad_w1.mT,
        launches()["gate_up_wgrad"],
        cu_seqlens_k=routes.cu_seqlens,
        A_idx=routes.token_of_row,
        concat_layout=("out",),
    )
    return grad_w1


def down_wgrad(grad_out: Tensor, scaled_act: Tensor, routes: PaddedRoutes, dtype: torch.dtype) -> Tensor:
    """The down weight gradient ``[E, D, I]``, in BF16 on quack."""
    experts = routes.cu_seqlens.shape[0] - 1
    grad_w2 = torch.empty((experts, grad_out.shape[1], scaled_act.shape[1]), dtype=dtype, device=grad_out.device)
    return _gemm(
        grad_out.t(),
        scaled_act,
        grad_w2,
        launches()["down_wgrad"],
        cu_seqlens_k=routes.cu_seqlens,
        A_idx=routes.token_of_row,
    )
