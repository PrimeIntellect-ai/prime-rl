from __future__ import annotations

import torch
import triton
import triton.language as tl

from prime_rl.trainer.models.kernels.fp8_utils import (
    FP8_MAX,
    _amax,
    _fp8_quantize,
    _fp8_scale,
    _per_token_fp8_kernel,
    ceil_div,
)

MX_BLOCK = 32


def mx_cast(x: torch.Tensor, along_rows: bool) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    rows, cols = x.shape
    out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    if along_rows:
        assert rows % MX_BLOCK == 0
        sf = torch.empty((cols, rows // MX_BLOCK), dtype=torch.float32, device=x.device)
        logical = (cols, rows)
        x_strides, out_strides = (x.stride(1), x.stride(0)), (out.stride(1), out.stride(0))
    else:
        assert cols % MX_BLOCK == 0
        sf = torch.empty((rows, cols // MX_BLOCK), dtype=torch.float32, device=x.device)
        logical = (rows, cols)
        x_strides, out_strides = (x.stride(0), x.stride(1)), (out.stride(0), out.stride(1))
    grid = lambda meta: (ceil_div(logical[0], meta["BLOCK_M"]), ceil_div(logical[1], meta["BLOCK_K"]))  # noqa: E731
    _per_token_fp8_kernel[grid](
        x,
        out,
        sf,
        logical[0],
        logical[1],
        *x_strides,
        *out_strides,
        sf.stride(0),
        sf.stride(1),
        USE_UE8M0=True,
        BLOCK_M=32,
        BLOCK_K=MX_BLOCK,
        num_warps=4,
    )
    return out, sf


def pack_ue8m0_k_major(sf: torch.Tensor) -> torch.Tensor:
    assert sf.dtype == torch.float32 and sf.size(-1) % 4 == 0
    return (sf.contiguous().view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)


@triton.jit
def _utccp_index(m):
    # Transpose each group of 128 rows from (4, 32) to (32, 4).
    return (m // 128) * 128 + (m % 32) * 4 + (m % 128) // 32


@triton.jit
def _mx_weight_kernel(
    w,
    out,
    sf,
    out_t,
    sf_t,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    block = tl.program_id(0)
    expert = tl.program_id(1).to(tl.int64)
    row_tile = block // (COLS // 128)
    col_tile = block % (COLS // 128)
    r = row_tile * 32 + tl.arange(0, 32)
    c = col_tile * 128 + tl.arange(0, 128)
    if INTERLEAVE:
        # L1 consumes alternating groups of eight gate and eight up rows.
        src = (r // 16) * 8 + (r // 8 % 2) * (ROWS // 2) + r % 8
    else:
        src = r
    base = expert * ROWS * COLS
    x = tl.load(w + base + src[:, None] * COLS + c[None, :]).to(tl.float32)
    dst = base + r[:, None] * COLS + c[None, :]
    sf_base = expert * (ROWS * COLS // 32)
    if out is not None:
        groups = tl.reshape(x, (32, 4, 32))
        scale = _fp8_scale(_amax(groups, 2), True)
        y = _fp8_quantize(groups, scale[:, :, None])
        tl.store(out + dst, tl.reshape(y, (32, 128)))
        exponent = scale.to(tl.uint32, bitcast=True) >> 23
        packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), axis=1)
        tl.store(sf + sf_base // 4 + col_tile * ROWS + _utccp_index(r), packed)
    if out_t is not None:
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
        scale_t = tl.exp2(tl.ceil(tl.log2(tl.math.div_rn(amax, FP8_MAX))))
        y_t = tl.clamp(x * tl.math.div_rn(1.0, scale_t)[None, :], -FP8_MAX, FP8_MAX)
        tl.store(out_t + dst, y_t.to(tl.float8e4nv))
        # Adjacent row tiles own different bytes of the same packed scale.
        byte = (row_tile // 4 * COLS + _utccp_index(c)) * 4 + row_tile % 4
        tl.store(sf_t + sf_base + byte, scale_t.to(tl.uint32, bitcast=True) >> 23)


def cast_mx_weight(w: torch.Tensor, *, gate_up: bool, for_backward: bool):
    """Build Mega MoE FP8 operands and packed UE8M0 scales from one read of each weight tile."""
    experts, rows, cols = w.shape
    assert rows % 128 == cols % 128 == 0
    w = w.contiguous()

    def operand(mn, k):
        data = torch.empty(w.shape, device=w.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty((experts, k // 128, mn), device=w.device, dtype=torch.int32)
        return data, scales

    # Backward recomputes Z with the forward L1 operand, then uses both row-scaled operands.
    out, sf = operand(rows, cols) if gate_up or not for_backward else (None, None)
    out_t, sf_t = operand(cols, rows) if for_backward else (None, None)
    grid = (rows // 32 * (cols // 128), experts)
    _mx_weight_kernel[grid](
        w, out, sf, out_t, sf_t.view(torch.uint8) if for_backward else None, rows, cols, gate_up, num_warps=2
    )
    forward = (out, sf.transpose(1, 2)) if sf is not None else None
    backward = (out_t, sf_t.transpose(1, 2)) if sf_t is not None else None
    return forward, backward
