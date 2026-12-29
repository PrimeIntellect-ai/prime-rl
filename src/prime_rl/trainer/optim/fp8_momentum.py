"""Muon momentum stored in FP8 between steps (arXiv 2509.23106, with E4M3 in place of linear int8).

The momentum is cut into blocks of ``BLOCK`` consecutive values along one matrix dim (``block_dim``), each stored as
E4M3 values and one FP32 scale: the layout and the arithmetic of ``per_token_cast_to_fp8_triton`` (scale = block
amax / 448, values times its correctly rounded reciprocal, clamped and rounded to nearest even). A step dequantizes
the momentum, updates it in FP32 and requantizes it.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from prime_rl.trainer.models.kernels.fp8_utils import (
    GRAD_AMAX_FLOOR,
    GROUP_ALIGNMENT,
    _amax,
    _fp8_quantize,
    _fp8_scale_floored,
    per_token_cast_to_fp8_triton,
)

BLOCK = GROUP_ALIGNMENT
FP8_MAX = 448.0
_ROWS = 32
# Scales stay exact down to here, so zero blocks dequantize to zero and tiny momenta keep their precision
_AMAX_FLOOR = tl.constexpr(GRAD_AMAX_FLOOR)


class CPUMomentum(NamedTuple):
    """An FP8 momentum in CPU memory (full offload), blocks along its rows of ``cols`` values."""

    values: Tensor
    scales: Tensor
    cols: int


def block_dim(param: Tensor) -> int:
    """The dim the blocks run along: the last, or the one before it when a shard boundary cuts the last, so that
    every block lies in one shard and its scale shards with it."""
    sharded = set()
    if isinstance(param, DTensor):
        sharded = {p.dim % param.ndim for p in param.placements if p.is_shard()}
    for dim in (param.ndim - 1, param.ndim - 2):
        if dim not in sharded:
            return dim
    raise ValueError(f"fp8_momentum needs an unsharded matrix dim; shape {tuple(param.shape)} is sharded on both")


def scale_shape(shape: torch.Size, dim: int) -> torch.Size:
    return torch.Size((*shape[:dim], math.ceil(shape[dim] / BLOCK), *shape[dim + 1 :]))


def empty_state(param: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    """Zero momentum (E4M3 values and FP32 scales), as DTensors sharded like ``param``."""
    local = param.to_local() if isinstance(param, DTensor) else param
    values = torch.zeros(local.shape, dtype=torch.float8_e4m3fn, device=local.device)
    scales = torch.zeros(scale_shape(local.shape, dim), dtype=torch.float32, device=local.device)
    return like(param, values, param.shape), like(param, scales, scale_shape(param.shape, dim))


def like(param: Tensor, local: Tensor, shape: torch.Size) -> Tensor:
    """``local`` (aliased) as a DTensor of global ``shape`` with ``param``'s mesh and placements, or ``local`` itself if
    ``param`` is a plain tensor."""
    if not isinstance(param, DTensor):
        return local
    stride = torch.empty(shape, device="meta").stride()
    spec = DTensorSpec(param.device_mesh, param.placements, tensor_meta=TensorMeta(shape, stride, local.dtype))
    return DTensor(local, spec, requires_grad=False)


def _rows(x: Tensor, dim: int) -> Tensor:
    """A 2-D view with the block dim last: rows of the matrix (dim = -1) or columns (dim = -2)."""
    return x.movedim(dim, -1).flatten(0, -2) if x.ndim > 2 or dim != x.ndim - 1 else x


def dequantize(values: Tensor, scales: Tensor, dim: int) -> Tensor:
    """FP32 momentum from local E4M3 values and block scales."""
    x = values.float().movedim(dim, -1)
    s = scales.movedim(dim, -1)
    n = x.shape[-1]
    x = torch.nn.functional.pad(x, (0, s.shape[-1] * BLOCK - n)).unflatten(-1, (s.shape[-1], BLOCK))
    return (x * s.unsqueeze(-1)).flatten(-2)[..., :n].movedim(-1, dim)


def quantize_(values: Tensor, scales: Tensor, M: Tensor, dim: int) -> None:
    """Store FP32 momentum ``M`` into local E4M3 values and block scales."""
    if M.is_cuda:
        q, s = per_token_cast_to_fp8_triton(_rows(M.float(), dim), use_ue8m0=False, amax_floor=GRAD_AMAX_FLOOR)
        values.copy_(q.view(*M.movedim(dim, -1).shape).movedim(-1, dim))
        scales.copy_(s.view(*scales.movedim(dim, -1).shape).movedim(-1, dim))
        return
    # The same arithmetic in PyTorch, for CPU tensors
    x = M.float().movedim(dim, -1)
    n, blocks = x.shape[-1], math.ceil(x.shape[-1] / BLOCK)
    x = torch.nn.functional.pad(x, (0, blocks * BLOCK - n)).unflatten(-1, (blocks, BLOCK))
    scale = x.abs().amax(-1).clamp_min(GRAD_AMAX_FLOOR) / FP8_MAX
    q = (x * (1.0 / scale).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    values.copy_(q.flatten(-2)[..., :n].movedim(-1, dim))
    scales.copy_(scale.movedim(-1, dim))


@triton.jit
def _momentum_kernel(
    q_ptr, s_ptr, g_ptr, u_ptr, rows, cols, blocks, mu, NESTEROV: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr
):
    """One pass over a ROWS x BLOCK tile: dequantize, M <- mu*M + G, the Newton-Schulz input, requantize."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    b = tl.program_id(1)
    c = b * BLOCK + tl.arange(0, BLOCK)
    in_rows = r < rows
    mask = in_rows[:, None] & (c[None, :] < cols)
    offsets = r[:, None].to(tl.int64) * cols + c[None, :]
    scale_ptrs = s_ptr + r.to(tl.int64) * blocks + b
    scale = tl.load(scale_ptrs, mask=in_rows, other=0.0)
    m = tl.load(q_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * scale[:, None]
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    m = m * mu + g
    u = m * mu + g if NESTEROV else m
    tl.store(u_ptr + offsets, u.to(u_ptr.dtype.element_ty), mask=mask)
    scale = _fp8_scale_floored(_amax(m, 1), False, _AMAX_FLOOR)
    tl.store(q_ptr + offsets, _fp8_quantize(m, scale[:, None]), mask=mask)
    tl.store(scale_ptrs, scale, mask=in_rows)


def momentum_(values: Tensor, scales: Tensor, dim: int, G: Tensor, U: Tensor, mu: float, nesterov: bool) -> None:
    """M <- μM + G on the FP8 momentum and U <- μM + G (Nesterov) or M, in FP32: one pass over the momentum on the
    GPU when the blocks run along the last dim."""
    if values.is_cuda and dim == values.ndim - 1:
        cols = values.shape[-1]
        rows = values.numel() // cols
        _momentum_kernel[(triton.cdiv(rows, _ROWS), scales.shape[-1])](
            values,
            scales,
            G.reshape(values.shape),
            U.view(values.shape),
            rows,
            cols,
            scales.shape[-1],
            mu,
            NESTEROV=nesterov,
            ROWS=_ROWS,
            BLOCK=BLOCK,
            num_warps=4,
            # mu * M + G rounded twice, as PyTorch computes it (and the CPU path above)
            enable_fp_fusion=False,
        )
        return
    G = G.reshape(values.shape).float()
    M = dequantize(values, scales, dim) * mu + G
    U.copy_((M * mu + G if nesterov else M).view(U.shape))
    quantize_(values, scales, M, dim)
