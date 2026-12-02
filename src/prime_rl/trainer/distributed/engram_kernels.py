"""Triton kernels for the n-gram (Engram) tables: a deduplicating lookup and a fused AdamW.

Ported from PrimeIntellect-ai/prime-pt#563 (its sparse-gradient, lazy AdamW and Engram gate kernels are not ported).

1. `fast_deduplicate_sorted`: int32 sort + conflict-free Triton compaction producing `(unique_ids, inverse,
   positions, unique_idx, send_counts)` for `FastDeduplicatingRowShardedLookup` (no host sync).
2. `gather_rows_triton` & `chunked_segmented_reduce_triton`: coalesced int32 row gather and a 2-pass,
   atomic-free, deterministic chunked segmented reduction (no stragglers even at 28k+ hits per row).
3. `fused_engram_adamw_dense_triton`: single-pass AdamW (bf16 or fp32 grads, IEEE round-to-nearest-even sqrt/div,
   fp32-matched hyperparameter scalars), within 1 ULP fp32 of the compiled foreach AdamW from FMA contraction.

Every entry point falls back to plain PyTorch for CPU tensors and for shapes the kernels do not cover.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


def _fp32(val: float) -> float:
    """Round a Python float to IEEE float32 (matches torch.tensor(val, dtype=torch.float32))."""
    return float(np.float32(val))


def _adamw_scalars_fp32(
    lr: float, beta1: float, beta2: float, weight_decay: float, step: int
) -> tuple[float, float, float, float, float, float, float]:
    """Compute exact fp32 AdamW step scalars matching `scalar_opts.adamw_update_foreach`."""
    b1 = np.float32(beta1)
    b2 = np.float32(beta2)
    lr32 = np.float32(lr)
    wd32 = np.float32(weight_decay)
    one = np.float32(1.0)
    one_minus_b1 = one - b1
    one_minus_b2 = one - b2
    bc1 = one - np.float32(b1 ** np.float32(step))
    bc2 = one - np.float32(b2 ** np.float32(step))
    sqrt_bc2 = np.sqrt(bc2)
    adj_lr = lr32 / bc1
    wd_factor = one - lr32 * wd32
    return (
        float(b1),
        float(b2),
        float(one_minus_b1),
        float(one_minus_b2),
        float(adj_lr),
        float(sqrt_bc2),
        float(wd_factor),
    )


# ---------------------------------------------------------------------------
# 1. Conflict-free int32 deduplication & compaction (zero host sync)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N"])
def _mark_first_kernel(
    sorted_ptr,
    is_first_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    cur = tl.load(sorted_ptr + offs, mask=mask, other=0)
    prev_offs = tl.maximum(offs - 1, 0)
    prev = tl.load(sorted_ptr + prev_offs, mask=mask, other=0)
    is_first = (offs == 0) | (cur != prev)
    tl.store(is_first_ptr + offs, is_first.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["N"])
def _compact_dedup_kernel(
    sorted_ptr,
    positions_ptr,
    is_first_ptr,
    cumsum_ptr,
    unique_ids_ptr,
    inverse_ptr,
    unique_idx_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    u_idx = tl.load(cumsum_ptr + offs, mask=mask, other=1) - 1
    pos = tl.load(positions_ptr + offs, mask=mask, other=0).to(tl.int64)
    is_first = tl.load(is_first_ptr + offs, mask=mask, other=0)
    val = tl.load(sorted_ptr + offs, mask=mask, other=0)

    tl.store(unique_idx_ptr + offs, u_idx, mask=mask)
    tl.store(inverse_ptr + pos, u_idx, mask=mask)
    # Conflict-free: only the first occurrence of each distinct id writes unique_ids[u_idx].
    tl.store(unique_ids_ptr + u_idx.to(tl.int64), val, mask=mask & (is_first != 0))


def fast_deduplicate_sorted(
    ids: Tensor,
    rows_per_rank: int | None = None,
    num_ranks: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """GPU-sync-free sorted deduplication using int32 ids and conflict-free Triton compaction.

    Returns ``(unique_ids, inverse, positions, unique_idx, counts)`` where:
      - ``unique_ids`` (int32, ``[N]``): first ``num_unique`` entries are distinct sorted ids;
      - ``inverse`` (int32, ``ids.shape``): index into ``unique_ids`` for each element of ``ids``;
      - ``positions`` (int64, ``[N]``): permutation such that ``ids.flatten()[positions] == sorted_ids``;
      - ``unique_idx`` (int32, ``[N]``): non-decreasing unique index of each sorted position;
      - ``counts`` (int64, ``[num_ranks]`` or None): distinct ids per rank if ``rows_per_rank`` is given.
    """
    flat = ids.reshape(-1)
    n = flat.numel()
    ids_i32 = flat if flat.dtype == torch.int32 else flat.to(torch.int32)
    sorted_ids, positions = ids_i32.sort()

    if n == 0:
        empty_i32 = sorted_ids.new_empty(0, dtype=torch.int32)
        counts = torch.zeros(num_ranks, device=ids.device, dtype=torch.long) if num_ranks is not None else None
        return empty_i32, empty_i32.view(ids.shape), positions, empty_i32, counts

    if not ids.is_cuda:
        is_first = torch.ones(n, dtype=torch.int32, device=ids.device)
        is_first[1:] = (sorted_ids[1:] != sorted_ids[:-1]).to(torch.int32)
        distinct_before = F.pad(is_first.cumsum(0, dtype=torch.int32), (1, 0))
        unique_idx = distinct_before[1:] - 1
        unique_ids = torch.empty_like(sorted_ids)
        first_mask = is_first.bool()
        unique_ids[unique_idx[first_mask]] = sorted_ids[first_mask]
        inverse = torch.empty_like(unique_idx)
        inverse[positions] = unique_idx
        inverse = inverse.view(ids.shape)
    else:
        is_first = torch.empty(n, dtype=torch.int32, device=ids.device)
        block = 1024
        grid = (triton.cdiv(n, block),)
        _mark_first_kernel[grid](sorted_ids, is_first, n, BLOCK=block)
        cumsum = is_first.cumsum(0, dtype=torch.int32)
        distinct_before = F.pad(cumsum, (1, 0))
        unique_ids = torch.empty_like(sorted_ids)
        inverse_flat = torch.empty(n, dtype=torch.int32, device=ids.device)
        unique_idx = torch.empty(n, dtype=torch.int32, device=ids.device)
        _compact_dedup_kernel[grid](
            sorted_ids, positions, is_first, cumsum, unique_ids, inverse_flat, unique_idx, n, BLOCK=block
        )
        inverse = inverse_flat.view(ids.shape)

    counts = None
    if rows_per_rank is not None and num_ranks is not None:
        # Pure-Python range check avoids any GPU->host sync.
        if num_ranks * rows_per_rank <= (1 << 31) - 1:
            first_rows = torch.arange(num_ranks + 1, device=ids.device, dtype=torch.int32) * rows_per_rank
            boundaries = torch.searchsorted(sorted_ids, first_rows)
        else:
            first_rows = torch.arange(num_ranks + 1, device=ids.device, dtype=torch.int64) * rows_per_rank
            boundaries = torch.searchsorted(sorted_ids.to(torch.int64), first_rows)
        counts = distinct_before[boundaries].to(torch.int64).diff()

    return unique_ids, inverse, positions, unique_idx, counts


# ---------------------------------------------------------------------------
# 2. Coalesced row gather & 2-pass deterministic chunked segmented reduction
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N"])
def _gather_rows_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    N,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < N
    idx = tl.load(index_ptr + r_offs, mask=r_mask, other=0).to(tl.int64)
    d_offs = tl.arange(0, D)
    vals = tl.load(src_ptr + idx[:, None] * D + d_offs[None, :], mask=r_mask[:, None], other=0.0)
    tl.store(out_ptr + r_offs[:, None].to(tl.int64) * D + d_offs[None, :], vals, mask=r_mask[:, None])


def gather_rows_triton(src: Tensor, index: Tensor) -> Tensor:
    """Gather ``src[index]`` using a coalesced Triton kernel (supports int32/int64 index, power-of-2 D)."""
    d = src.shape[-1]
    out_shape = (*index.shape, d)
    flat_idx = index.reshape(-1)
    n = flat_idx.numel()
    if not src.is_cuda or n == 0 or (d & (d - 1)) != 0 or d > 1024:
        return src[index.long()]
    src_c = src.contiguous()
    out = src_c.new_empty((n, d))
    block_r = 4 if d <= 256 else 1
    num_warps = 4 if d <= 256 else 8
    _gather_rows_kernel[(triton.cdiv(n, block_r),)](
        src_c, flat_idx.contiguous(), out, n, D=d, BLOCK_R=block_r, num_warps=num_warps
    )
    return out.view(out_shape)


@triton.jit(do_not_specialize=["N"])
def _chunked_seg_reduce_pass1_kernel(
    grad_ptr,
    positions_ptr,
    unique_idx_ptr,
    out_ptr,
    left_u_ptr,
    left_val_ptr,
    right_u_ptr,
    right_val_ptr,
    N,
    inv_scale,
    HAS_SCALE: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Reduce contiguous sorted chunks of size CHUNK into fp32; interior segments write out[u] directly,
    boundary segments write left_val[c] (continuing from c-1) or right_val[c] (starting in c, continuing to c+1)."""
    c = tl.program_id(0)
    start = c * CHUNK
    end = tl.minimum(start + CHUNK, N)
    d_offs = tl.arange(0, D)

    u_prev = tl.load(unique_idx_ptr + start - 1) if c > 0 else -1
    u_next = tl.load(unique_idx_ptr + end) if end < N else -1

    tl.store(left_u_ptr + c, -1)
    tl.store(right_u_ptr + c, -1)

    p0 = tl.load(positions_ptr + start).to(tl.int64)
    cur_u = tl.load(unique_idx_ptr + start)
    acc = tl.load(grad_ptr + p0 * D + d_offs).to(tl.float32)

    for i in range(start + 1, end):
        u = tl.load(unique_idx_ptr + i)
        p = tl.load(positions_ptr + i).to(tl.int64)
        val = tl.load(grad_ptr + p * D + d_offs).to(tl.float32)
        if u == cur_u:
            acc += val
        else:
            if cur_u == u_prev:
                tl.store(left_u_ptr + c, cur_u)
                tl.store(left_val_ptr + c.to(tl.int64) * D + d_offs, acc)
            else:
                out_v = acc * inv_scale if HAS_SCALE else acc
                tl.store(out_ptr + cur_u.to(tl.int64) * D + d_offs, out_v.to(out_ptr.dtype.element_ty))
            cur_u = u
            acc = val

    if cur_u == u_prev:
        tl.store(left_u_ptr + c, cur_u)
        tl.store(left_val_ptr + c.to(tl.int64) * D + d_offs, acc)
    elif cur_u == u_next:
        tl.store(right_u_ptr + c, cur_u)
        tl.store(right_val_ptr + c.to(tl.int64) * D + d_offs, acc)
    else:
        out_v = acc * inv_scale if HAS_SCALE else acc
        tl.store(out_ptr + cur_u.to(tl.int64) * D + d_offs, out_v.to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["num_chunks"])
def _chunked_seg_reduce_pass2_kernel(
    left_u_ptr,
    left_val_ptr,
    right_u_ptr,
    right_val_ptr,
    out_ptr,
    num_chunks,
    inv_scale,
    HAS_SCALE: tl.constexpr,
    D: tl.constexpr,
):
    """For every chunk c0 starting a cross-chunk segment (right_u[c0] >= 0), walk forward over
    subsequent chunks c > c0 whose left_u[c] == target_u in fixed order and write out[target_u]."""
    c0 = tl.program_id(0)
    target_u = tl.load(right_u_ptr + c0)
    if target_u < 0:
        return
    d_offs = tl.arange(0, D)
    acc = tl.load(right_val_ptr + c0.to(tl.int64) * D + d_offs)
    c = c0 + 1
    while c < num_chunks:
        lu = tl.load(left_u_ptr + c)
        if lu == target_u:
            acc += tl.load(left_val_ptr + c.to(tl.int64) * D + d_offs)
            c += 1
        else:
            c = num_chunks
    out_v = acc * inv_scale if HAS_SCALE else acc
    tl.store(out_ptr + target_u.to(tl.int64) * D + d_offs, out_v.to(out_ptr.dtype.element_ty))


def chunked_segmented_reduce_triton(
    grad: Tensor,
    positions: Tensor,
    unique_idx: Tensor,
    num_unique: int,
    *,
    out_dtype: torch.dtype | None = None,
    scale: float = 1.0,
    chunk_size: int = 64,
) -> Tensor:
    """Deterministic, zero-atomic, straggler-free fp32 segmented sum of ``grad`` grouped by ``unique_idx``.

    Computes ``out[u] = scale * sum_{i: unique_idx[i] == u} grad.reshape(-1, D)[positions[i]].float()`` cast to
    ``out_dtype`` (defaults to ``grad.dtype``). Requires ``unique_idx`` sorted non-decreasing in ``[0, num_unique)``.
    """
    d = grad.shape[-1]
    dst_dtype = grad.dtype if out_dtype is None else out_dtype
    grad_flat = grad.reshape(-1, d).contiguous()
    n = positions.numel()
    if n == 0 or num_unique == 0:
        return grad_flat.new_zeros((num_unique, d), dtype=dst_dtype)

    has_scale = scale != 1.0
    if not grad.is_cuda or (d & (d - 1)) != 0 or d > 1024:
        acc = grad_flat.new_zeros((num_unique, d), dtype=torch.float32)
        acc.index_add_(0, unique_idx.long(), grad_flat[positions.long()].float())
        if has_scale:
            acc.mul_(scale)
        return acc.to(dst_dtype)

    num_chunks = triton.cdiv(n, chunk_size)
    out = grad_flat.new_empty((num_unique, d), dtype=dst_dtype)
    left_u = torch.empty(num_chunks, dtype=torch.int32, device=grad.device)
    right_u = torch.empty(num_chunks, dtype=torch.int32, device=grad.device)
    left_val = torch.empty((num_chunks, d), dtype=torch.float32, device=grad.device)
    right_val = torch.empty((num_chunks, d), dtype=torch.float32, device=grad.device)

    num_warps = 2 if d <= 128 else 4
    _chunked_seg_reduce_pass1_kernel[(num_chunks,)](
        grad_flat,
        positions,
        unique_idx,
        out,
        left_u,
        left_val,
        right_u,
        right_val,
        n,
        _fp32(scale),
        HAS_SCALE=has_scale,
        D=d,
        CHUNK=chunk_size,
        num_warps=num_warps,
    )
    if num_chunks > 1:
        _chunked_seg_reduce_pass2_kernel[(num_chunks,)](
            left_u,
            left_val,
            right_u,
            right_val,
            out,
            num_chunks,
            _fp32(scale),
            HAS_SCALE=has_scale,
            D=d,
            num_warps=num_warps,
        )
    return out


# ---------------------------------------------------------------------------
# 3. Single-pass dense AdamW
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N"])
def _fused_adamw_dense_kernel(
    x_ptr,
    g_ptr,
    m_ptr,
    v_ptr,
    N,
    adj_lr,
    sqrt_bc2,
    one_minus_b1,
    one_minus_b2,
    wd_factor,
    eps,
    HAS_WD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    m = tl.fma(one_minus_b1, g - m, m)
    v = tl.fma(one_minus_b2, g * g - v, v)
    denom = tl.div_rn(tl.sqrt_rn(v), sqrt_bc2) + eps
    if HAS_WD:
        x = x * wd_factor
    x = x - tl.div_rn(m, denom) * adj_lr

    tl.store(x_ptr + offs, x, mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


def fused_engram_adamw_dense_triton(
    x: Tensor,
    g: Tensor,
    m: Tensor,
    v: Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    step: int,
    eps: float,
) -> None:
    """Single-pass HBM-roofline AdamW for fp32 (X, M, V) with bf16 or fp32 gradient G.

    Parity contract vs Inductor-compiled ``scalar_opts.adamw_update_foreach``:
      - ``M`` is bitwise identical (0.0 diff).
      - ``V`` is bitwise identical for bf16 gradients and within 1 ULP fp32 (<= 1e-9) for fp32 gradients.
      - ``X`` is within 1 ULP fp32 (<= 5e-7) due to FMA contraction order on ``x - (m / denom) * adj_lr``.
    """
    n = x.numel()
    if n == 0:
        return
    _b1, _b2, om_b1, om_b2, adj_lr, sqrt_bc2, wd_factor = _adamw_scalars_fp32(lr, beta1, beta2, weight_decay, step)
    has_wd = weight_decay != 0.0

    if not x.is_cuda or x.dtype != torch.float32 or m.dtype != torch.float32 or v.dtype != torch.float32:
        g32 = g.float()
        m.lerp_(g32, om_b1)
        v.lerp_(g32 * g32, om_b2)
        denom = v.sqrt().div_(sqrt_bc2).add_(_fp32(eps))
        if has_wd:
            x.mul_(wd_factor)
        x.sub_(m.div(denom).mul_(adj_lr))
        return

    block = 1024
    grid = (triton.cdiv(n, block),)
    _fused_adamw_dense_kernel[grid](
        x,
        g,
        m,
        v,
        n,
        adj_lr,
        sqrt_bc2,
        om_b1,
        om_b2,
        wd_factor,
        _fp32(eps),
        HAS_WD=has_wd,
        BLOCK=block,
        num_warps=8,
    )


__all__ = [
    "chunked_segmented_reduce_triton",
    "fast_deduplicate_sorted",
    "fused_engram_adamw_dense_triton",
    "gather_rows_triton",
]
