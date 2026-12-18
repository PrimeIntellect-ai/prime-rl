"""Split very wide Frobenius reductions across SMs. No change to the Newton-Schulz schedule."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum(x, partials, n, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    j = tl.program_id(0)
    i = j * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + row.to(tl.int64) * n + i, i < n, 0.0).to(tl.float32)
    tl.store(partials + row * tl.num_programs(0) + j, tl.sum(a * a, axis=0))


@triton.jit
def _scale(x, denom, y, n, safety, eps, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = row.to(tl.int64) * n + col
    a = tl.load(x + i, col < n, 0.0).to(tl.float32)
    d = tl.load(denom + row)
    tl.store(y + i, a / (d * safety + eps), col < n)


def tiled(x, safety, eps):
    b, n = x.shape
    partials = torch.empty((b, triton.cdiv(n, 4096)), device=x.device, dtype=torch.float32)
    _sum[(partials.shape[1], b)](x, partials, n, 4096)
    denom = partials.sum(1).sqrt()
    y = torch.empty_like(x)
    _scale[(triton.cdiv(n, 4096), b)](x, denom, y, n, safety, eps, 4096)
    return y
