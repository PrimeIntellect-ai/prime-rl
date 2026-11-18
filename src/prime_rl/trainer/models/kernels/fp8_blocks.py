"""FP8 128 x 128-block casts of expert weights ``[E, N, K]`` for DeepGEMM, in the orientation that contracts over K
and transposed (a block's scale is the same in either orientation, so both are the same quantization)."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor

BLOCK = 128
FP8_MAX = 448.0


@dataclass(frozen=True)
class Fp8Blocks:
    """An expert weight ``[E, N, K]`` as FP8 128 x 128 blocks with fp32 scales, for the GEMMs that contract over K
    (``data``, ``scale``) and over N (``data_t`` ``[E, K, N]``, ``scale_t``)."""

    data: Tensor
    scale: Tensor
    data_t: Tensor
    scale_t: Tensor


@triton.jit
def _cast_blocks_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    out_t_ptr,
    scale_t_ptr,
    rows,
    cols,
    FP8_MAX: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    row_blocks = tl.num_programs(1)
    col_blocks = tl.num_programs(2)
    row = pid_m * BLOCK + tl.arange(0, BLOCK)
    col = pid_n * BLOCK + tl.arange(0, BLOCK)
    source_row = (row // 2 + (row % 2) * (rows // 2)) if INTERLEAVE else row
    x = tl.load(x_ptr + expert * rows * cols + source_row[:, None] * cols + col[None, :]).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-4)
    scale = amax * (1.0 / FP8_MAX)
    y = x * (1.0 / scale)
    tl.store(out_ptr + expert * rows * cols + row[:, None] * cols + col[None, :], y.to(tl.float8e4nv))
    tl.store(scale_ptr + (expert * row_blocks + pid_m) * col_blocks + pid_n, scale)
    if TRANSPOSE:
        x_t = tl.load(x_ptr + expert * rows * cols + source_row[None, :] * cols + col[:, None])
        x_t = x_t.to(tl.bfloat16).to(tl.float32)
        y_t = (x_t * (1.0 / scale)).to(tl.float8e4nv)
        tl.store(out_t_ptr + expert * rows * cols + col[:, None] * rows + row[None, :], y_t)
        tl.store(scale_t_ptr + (expert * col_blocks + pid_n) * row_blocks + pid_m, scale)


def cast_weight(
    weight: Tensor, interleave: bool = False, transpose: bool = True, out: tuple[Tensor, Tensor] | None = None
) -> Fp8Blocks:
    """``weight`` ``[E, N, K]`` (contiguous BF16, or FP32 first rounded to BF16) as FP8 128 x 128 blocks, and with
    ``transpose`` the same blocks transposed (a block's scale is the same in either orientation). With ``interleave``
    the rows are first reordered from gate rows then up rows to gate row j at 2j and up row j at 2j + 1 (the
    fused-gather experts' pre-activation order). ``out`` gives the buffers of the forward blocks and their scales."""
    experts, rows, cols = weight.shape
    assert weight.is_contiguous() and rows % BLOCK == 0 and cols % BLOCK == 0
    if out is None:
        data = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
        scale = torch.empty((experts, rows // BLOCK, cols // BLOCK), dtype=torch.float32, device=weight.device)
    else:
        data, scale = out
    data_t = torch.empty((experts, cols, rows), dtype=torch.float8_e4m3fn, device=weight.device) if transpose else data
    scale_t = scale.new_empty((experts, cols // BLOCK, rows // BLOCK)) if transpose else scale
    _cast_blocks_kernel[(experts, rows // BLOCK, cols // BLOCK)](
        weight,
        data,
        scale,
        data_t,
        scale_t,
        rows,
        cols,
        FP8_MAX=FP8_MAX,
        INTERLEAVE=interleave,
        TRANSPOSE=transpose,
        BLOCK=BLOCK,
        num_warps=8,
    )
    return Fp8Blocks(data, scale, data_t, scale_t)


@triton.jit
def _transpose_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    expert = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    x_t = tl.load(x_ptr + expert * rows * cols + row[None, :] * cols + col[:, None])
    tl.store(out_ptr + expert * rows * cols + col[:, None] * rows + row[None, :], x_t)


def transpose_blocks(data: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    """FP8 blocks ``[E, N, K]`` and their scales, transposed to ``[E, K, N]``."""
    experts, rows, cols = data.shape
    assert data.is_contiguous() and rows % BLOCK == 0 and cols % BLOCK == 0
    out = torch.empty((experts, cols, rows), dtype=torch.uint8, device=data.device)
    _transpose_kernel[(experts, rows // BLOCK, cols // BLOCK)](
        data.view(torch.uint8), out, rows, cols, BLOCK=BLOCK, num_warps=8
    )
    return out.view(data.dtype), scale.transpose(1, 2).contiguous()
