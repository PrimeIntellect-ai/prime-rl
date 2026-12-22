"""Sliding GQA with a per-query bias indexed by distance. BSHD, B=1, dim=128."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _band_fwd(
    Q,
    K,
    V,
    Bias,
    First,
    O,
    LSE,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // G
    q = i * B + tl.arange(0, B)
    d = tl.arange(0, D)
    qh = q * H + h
    x = tl.load(Q + qh[:, None] * D + d[None, :])
    lo = tl.load(First + q)
    acc = tl.full((B, D), 0, tl.float32)
    m = tl.full((B,), -float("inf"), tl.float32)
    den = tl.full((B,), 0, tl.float32)
    for t in range(0, E // B + 1):
        # Self key comes first, so each row has at least one finite logit.
        j = (i - t) * B + (N - M) + tl.arange(0, B)
        kj = (j * (H // G) + hk) * D
        k = tl.load(K + kj[:, None] + d[None, :], j[:, None] >= 0, 0.0)
        v = tl.load(V + kj[:, None] + d[None, :], j[:, None] >= 0, 0.0)
        dist = (q[:, None] + N - M) - j[None, :]
        valid = (j[None, :] >= lo[:, None]) & (dist >= 0) & (dist < E)
        b = tl.load(Bias + qh[:, None].to(tl.int64) * E + dist, valid, 0.0)
        score = tl.where(valid, tl.dot(x, tl.trans(k)) * SCALE + b.to(tl.float32), -float("inf"))
        new_m = tl.maximum(m, tl.max(score, axis=1))
        alpha = tl.exp(m - new_m)
        p = tl.exp(score - new_m[:, None])
        den = den * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m = new_m
    tl.store(O + qh[:, None] * D + d[None, :], acc / den[:, None])
    tl.store(LSE + qh, m + tl.log(den))


@triton.jit
def _band_q(
    Q,
    K,
    V,
    Bias,
    First,
    O,
    LSE,
    DO,
    DLSE,
    DQ,
    DB,
    Delta,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // G
    q = i * B + tl.arange(0, B)
    d = tl.arange(0, D)
    qh = q * H + h
    offs = qh[:, None] * D + d[None, :]
    x = tl.load(Q + offs)
    lo = tl.load(First + q)
    do = tl.load(DO + offs)
    y = tl.load(O + offs)
    lse = tl.load(LSE + qh)
    delta = tl.load(DLSE + qh) - tl.sum(y.to(tl.float32) * do.to(tl.float32), axis=1)
    tl.store(Delta + qh, delta)
    dq = tl.full((B, D), 0, tl.float32)
    for t in range(0, E // B + 1):
        j = (i - t) * B + (N - M) + tl.arange(0, B)
        kj = (j * (H // G) + hk) * D
        k = tl.load(K + kj[:, None] + d[None, :], j[:, None] >= 0, 0.0)
        v = tl.load(V + kj[:, None] + d[None, :], j[:, None] >= 0, 0.0)
        dist = (q[:, None] + N - M) - j[None, :]
        visible = (dist >= 0) & (dist < E)
        valid = (j[None, :] >= lo[:, None]) & visible
        rel = qh[:, None].to(tl.int64) * E + dist
        b = tl.load(Bias + rel, valid, 0.0)
        score = tl.dot(x, tl.trans(k)) * SCALE + b.to(tl.float32)
        p = tl.where(valid, tl.exp(score - lse[:, None]), 0.0)
        ds = (tl.dot(do, tl.trans(v)) + delta[:, None]) * p
        # Every distance has exactly one key, including masked keys before position zero.
        tl.store(DB + rel, ds, visible)
        dq = tl.dot(ds.to(k.dtype), k, dq)
    tl.store(DQ + offs, dq * SCALE)


@triton.jit
def _band_kv(
    Q,
    K,
    V,
    Bias,
    First,
    LSE,
    DO,
    Delta,
    DK,
    DV,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    hk = tl.program_id(1)
    j = i * B + tl.arange(0, B)
    d = tl.arange(0, D)
    offs = (j[:, None] * (H // G) + hk) * D + d[None, :]
    k = tl.load(K + offs)
    v = tl.load(V + offs)
    dk = tl.full((B, D), 0, tl.float32)
    dv = tl.full((B, D), 0, tl.float32)
    for g in range(0, G):
        for t in range(0, E // B + 1):
            q = (i + t) * B - (N - M) + tl.arange(0, B)
            qh = q * H + hk * G + g
            ok = (q >= 0) & (q < M)
            x = tl.load(Q + qh[:, None] * D + d[None, :], ok[:, None], 0.0)
            do = tl.load(DO + qh[:, None] * D + d[None, :], ok[:, None], 0.0)
            lo = tl.load(First + q, ok, N)
            lse = tl.load(LSE + qh, ok, 0.0)
            delta = tl.load(Delta + qh, ok, 0.0)
            dist = (q[:, None] + N - M) - j[None, :]
            valid = (j[None, :] >= lo[:, None]) & (dist >= 0) & (dist < E)
            b = tl.load(Bias + qh[:, None].to(tl.int64) * E + dist, valid, 0.0)
            score = tl.dot(x, tl.trans(k)) * SCALE + b.to(tl.float32)
            p = tl.where(valid, tl.exp(score - lse[:, None]), 0.0)
            ds = (tl.dot(do, tl.trans(v)) + delta[:, None]) * p
            dk = tl.dot(tl.trans(ds.to(x.dtype)), x, dk)
            dv = tl.dot(tl.trans(p.to(x.dtype)), do, dv)
    tl.store(DK + offs, dk * SCALE)
    tl.store(DV + offs, dv)


def _args(q, k, bias, scale):
    b, m, h, d = q.shape
    n, kv = k.shape[1:3]
    e = bias.shape[-1]
    assert b == 1 and d == 128 and h % kv == 0 and m <= n
    assert m % 64 == n % 64 == e % 64 == 0
    assert bias.shape[:3] == (1, m, h) and q.dtype == k.dtype == bias.dtype == torch.bfloat16
    return dict(M=m, N=n, H=h, G=h // kv, SCALE=scale, E=e, D=d, B=64, num_stages=1, num_warps=4)


@torch.library.custom_op("ink2::band_fwd", mutates_args=())
def band_attn(q: Tensor, k: Tensor, v: Tensor, bias: Tensor, first: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    args = _args(q, k, bias, scale)
    assert all(t.is_contiguous() for t in (q, k, v, bias, first))
    assert v.shape == k.shape and v.dtype == k.dtype and first.shape == (q.shape[1],)
    o, lse = _empty_fwd(q, k, v, bias, first, scale)
    _band_fwd[(q.shape[1] // 64, q.shape[2])](q, k, v, bias, first, o, lse, **args)
    return o, lse


@band_attn.register_fake
def _empty_fwd(q, k, v, bias, first, scale):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("ink2::band_bwd", mutates_args=())
def _bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    bias: Tensor,
    first: Tensor,
    o: Tensor,
    lse: Tensor,
    do: Tensor,
    dlse: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    args = _args(q, k, bias, scale)
    dq, dk, dv, db = _empty_bwd(q, k, v, bias, first, o, lse, do, dlse, scale)
    delta = torch.empty_like(lse)
    do = do.contiguous()
    args.update(num_stages=2, num_warps=8)
    _band_q[(q.shape[1] // 64, q.shape[2])](q, k, v, bias, first, o, lse, do, dlse.contiguous(), dq, db, delta, **args)
    if args["N"] % 128 == args["M"] % 128 == args["E"] % 128 == 0:
        args.update(B=128, num_stages=1)
    _band_kv[(k.shape[1] // args["B"], k.shape[2])](q, k, v, bias, first, lse, do, delta, dk, dv, **args)
    return dq, dk, dv, db


@_bwd.register_fake
def _empty_bwd(q, k, v, bias, first, o, lse, do, dlse, scale):
    return tuple(torch.empty_like(t) for t in (q, k, v, bias))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5], *output)
    ctx.scale = inputs[-1]


def _grads(ctx, do, dlse):
    return (*_bwd(*ctx.saved_tensors, do, dlse, ctx.scale), None, None)


band_attn.register_autograd(_grads, setup_context=_save)
