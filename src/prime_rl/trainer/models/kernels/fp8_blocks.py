"""FP8 128 x 128-block casts of expert weights ``[E, N, K]`` for DeepGEMM, and the transpose of such blocks (a block's
scale is the same in either orientation, so both are the same quantization)."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from prime_rl.trainer.models.kernels.fp8_utils import FP8_MAX_RECIPROCAL, GROUP_ALIGNMENT, _amax, _nan_max

NUM_WARPS = 8
# The smallest block amax, so an all-zero block gets a finite scale.
MIN_SCALE = 1e-4


@triton.jit
def _cast_blocks_kernel(
    x_ptr, out_ptr, scale_ptr, rows, cols, AMAX_FLOOR: tl.constexpr, INTERLEAVE: tl.constexpr, BLOCK: tl.constexpr
):
    expert = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    row = pid_m * BLOCK + tl.arange(0, BLOCK)
    col = pid_n * BLOCK + tl.arange(0, BLOCK)
    source_row = (row // (2 * BLOCK) * BLOCK + row % BLOCK + (row // BLOCK % 2) * (rows // 2)) if INTERLEAVE else row
    x = tl.load(x_ptr + expert * rows * cols + source_row[:, None] * cols + col[None, :]).to(tl.float32)
    # A NaN in the block makes its scale NaN. The reciprocal is the grouped FP8 GEMM's own block cast's
    # (`fp8_utils.grouped_per_block_cast_to_fp8_triton`), so a finite weight casts to the same blocks either way.
    amax = _nan_max(tl.reduce(_amax(x, 1), 0, _nan_max), AMAX_FLOOR)
    scale = amax * FP8_MAX_RECIPROCAL
    y = x * (1.0 / scale)
    tl.store(out_ptr + expert * rows * cols + row[:, None] * cols + col[None, :], y.to(tl.float8e4nv))
    tl.store(scale_ptr + (expert * tl.num_programs(1) + pid_m) * tl.num_programs(2) + pid_n, scale)


def cast_weight(weight: Tensor, interleave: bool = False) -> tuple[Tensor, Tensor]:
    """``weight`` ``[E, N, K]`` (contiguous, fp32 or bf16) as FP8 128 x 128 blocks and their fp32 scales. With
    ``interleave`` the rows are first reordered from gate rows then up rows to alternating 128-row blocks of each
    (gate rows 128k to 128k + 127, then the same up rows), so every block holds only gate or only up rows."""
    experts, rows, cols = weight.shape
    assert weight.is_contiguous() and rows % GROUP_ALIGNMENT == 0 and cols % GROUP_ALIGNMENT == 0
    assert not interleave or rows % (2 * GROUP_ALIGNMENT) == 0
    row_blocks, col_blocks = rows // GROUP_ALIGNMENT, cols // GROUP_ALIGNMENT
    data = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((experts, row_blocks, col_blocks), dtype=torch.float32, device=weight.device)
    _cast_blocks_kernel[(experts, row_blocks, col_blocks)](
        weight,
        data,
        scale,
        rows,
        cols,
        AMAX_FLOOR=MIN_SCALE,
        INTERLEAVE=interleave,
        BLOCK=GROUP_ALIGNMENT,
        num_warps=NUM_WARPS,
    )
    return data, scale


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
    if rows % GROUP_ALIGNMENT or cols % GROUP_ALIGNMENT:
        return data.transpose(1, 2).contiguous(), scale.transpose(1, 2).contiguous()
    assert data.is_contiguous()
    out = torch.empty((experts, cols, rows), dtype=torch.uint8, device=data.device)
    _transpose_kernel[(experts, rows // GROUP_ALIGNMENT, cols // GROUP_ALIGNMENT)](
        data.view(torch.uint8), out, rows, cols, BLOCK=GROUP_ALIGNMENT, num_warps=NUM_WARPS
    )
    return out.view(data.dtype), scale.transpose(1, 2).contiguous()
