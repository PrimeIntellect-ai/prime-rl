# Adapted from https://github.com/NVIDIA/Megatron-LM/blob/c16d981ca/megatron/core/fusions/fused_mla_yarn_rope_apply.py (BSD-3, Copyright NVIDIA)
"""Fused interleaved RoPE for DeepSeek-V4 attention, matching vLLM's numerics.

DeepSeek-V4 rotates only the trailing `rope_dim` channels of each head, with each rotary pair stored
adjacently. Eagerly, every rotation widens the cos/sin tables and rebuilds the whole head with
`torch.cat`, a large share of attention time. `dsv4_rope` rotates in one kernel pass, reading
fp32 cos and sin from a `[cos | sin]` cache by position, bit for bit with vLLM's `rotary_embedding`.
`dsv4_q_norm_rope` puts the query's RMSNorm in the same op so the query is rounded to bf16 once, and at the
shapes vLLM serves it runs vLLM's own fused prefill kernel. `dsv4_indexer_q_rope_quant` rotates the
Lightning Indexer's query and quantizes it to FP8 in one op, as vLLM does.
"""

import torch
import triton
import triton.language as tl

from prime_rl.trainer.models.kernels.fp8_indexer import per_token_group_quant_fp8
from prime_rl.trainer.models.layers.norms import get_quack_rmsnorm

# Guarded because vLLM ships in the linux-gated `gpu` extra, so some installs lack it.
try:
    import vllm._C_stable_libtorch  # noqa: F401
    from vllm.models.deepseek_v4.common.ops.fused_indexer_q import fused_indexer_q_rope_quant
except ImportError:
    fused_indexer_q_rope_quant = None

VLLM_Q_NORM_ROPE_HEAD_DIM = 512
VLLM_Q_NORM_ROPE_ROPE_DIM = 64
VLLM_Q_NORM_ROPE_NUM_HEADS = (8, 16, 32, 64, 128)
VLLM_INDEXER_FP8_AMAX_FLOOR = 1e-4
"""The floor vLLM puts on each DeepSeek V4 indexer key's and query head's absolute maximum before taking its FP8 scale."""
Q_NORM_ROPE_BACKWARD_BLOCK_H = 4
Q_NORM_ROPE_BACKWARD_NUM_WARPS = 2


@triton.autotune(
    configs=[triton.Config({"BLOCK_H": block_h}, num_warps=warps) for block_h in (1, 2, 4, 8, 16) for warps in (4, 8)],
    key=["num_heads", "head_dim"],
)
@triton.jit
def _triton_rope_kernel(
    X,
    OUT,
    COS_SIN,
    POS,
    num_heads,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Rotate the trailing `rope_dim` channels of `BLOCK_H` heads of one token and copy the rest."""
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    rope_pairs = tl.arange(0, head_dim // 2) - (head_dim - rope_dim) // 2
    is_rope = (rope_pairs >= 0)[None, :]

    cos_sin = COS_SIN + tl.load(POS + token).to(tl.int64) * rope_dim
    cos = tl.load(cos_sin + rope_pairs, mask=rope_pairs >= 0, other=1.0)
    sin = tl.load(cos_sin + rope_dim // 2 + rope_pairs, mask=rope_pairs >= 0, other=0.0)
    if INVERSE:
        sin = -sin

    offsets = (token * num_heads + heads[:, None]) * head_dim + tl.arange(0, head_dim)[None, :]
    mask = heads[:, None] < num_heads
    x = tl.load(X + offsets, mask=mask).to(tl.float32)
    x1, x2 = tl.split(tl.reshape(x, (BLOCK_H, head_dim // 2, 2)))
    # vLLM's contraction: letting the compiler pick flips a bf16 ULP on ~1e-5 of the outputs.
    y1 = tl.where(is_rope, tl.fma(x1, cos, -(x2 * sin)), x1)
    y2 = tl.where(is_rope, tl.fma(x1, sin, x2 * cos), x2)
    y = tl.reshape(tl.join(y1, y2), (BLOCK_H, head_dim))
    tl.store(OUT + offsets, y.to(OUT.dtype.element_ty), mask=mask)


def _triton_rope(
    x: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    inverse: bool,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Rotated copy of `x`, bypassing autograd, rounded once to `out_dtype` (default: `x`'s dtype)."""
    x = x.contiguous()
    out = x.new_empty(x.shape, dtype=out_dtype)
    if out.numel() == 0:
        return out
    num_heads, head_dim = x.shape[-2:]
    grid = lambda meta: (position_ids.numel(), triton.cdiv(num_heads, meta["BLOCK_H"]))
    _triton_rope_kernel[grid](
        x,
        out,
        cos_sin_cache,
        position_ids.contiguous(),
        num_heads,
        head_dim,
        cos_sin_cache.shape[-1],
        INVERSE=inverse,
    )
    return out


@torch.library.custom_op("prime_rl::dsv4_rope", mutates_args=())
def dsv4_rope(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, *, inverse: bool = False
) -> torch.Tensor:
    """Interleaved RoPE on the trailing `rope_dim` channels of each head, bit for bit with vLLM's `rotary_embedding`.

    With `x1 = x[..., 2i]` and `x2 = x[..., 2i + 1]` of the rotary slice, the output holds
    `x1 * cos - x2 * sin` and `x2 * cos + x1 * sin`, computed in fp32 with `cos` and `sin` read from row
    `position_ids[t]` of `cos_sin_cache` for token `t`; the leading channels are copied. `inverse=True`
    rotates by the opposite angle, which undoes the rotation.

    Args:
        x: `(..., heads, head_dim)`, one entry of `position_ids` per token; `head_dim` a power of two.
        cos_sin_cache: `(max_position, rope_dim)` fp32 and contiguous, cos then sin, one entry per pair each.
        position_ids: int32 or int64, one per token, each in `[0, max_position)`.
        inverse: rotate by the opposite angle.
    """
    return _triton_rope(x, cos_sin_cache, position_ids, inverse)


@dsv4_rope.register_fake
def _dsv4_rope_fake(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, *, inverse: bool = False
) -> torch.Tensor:
    return x.new_empty(x.shape)


def _dsv4_rope_setup_context(ctx, inputs, keyword_only_inputs, output) -> None:
    _, cos_sin_cache, position_ids = inputs
    ctx.save_for_backward(cos_sin_cache, position_ids)
    ctx.inverse = keyword_only_inputs["inverse"]


def _dsv4_rope_autograd_backward(ctx, grad: torch.Tensor):
    cos_sin_cache, position_ids = ctx.saved_tensors
    return dsv4_rope(grad, cos_sin_cache, position_ids, inverse=not ctx.inverse), None, None


dsv4_rope.register_autograd(_dsv4_rope_autograd_backward, setup_context=_dsv4_rope_setup_context)


@triton.jit
def _q_norm_rope_backward_kernel(
    GRAD,
    X,
    GRAD_X,
    COS_SIN,
    POS,
    num_heads,
    eps,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Rotate the gradient back in fp32, then the RMSNorm backward, with `rstd` recomputed from `x`."""
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    rope_pairs = tl.arange(0, head_dim // 2) - (head_dim - rope_dim) // 2
    is_rope = (rope_pairs >= 0)[None, :]
    cos_sin = COS_SIN + tl.load(POS + token).to(tl.int64) * rope_dim
    cos = tl.load(cos_sin + rope_pairs, mask=rope_pairs >= 0, other=1.0)
    sin = tl.load(cos_sin + rope_dim // 2 + rope_pairs, mask=rope_pairs >= 0, other=0.0)

    offsets = (token * num_heads + heads[:, None]) * head_dim + tl.arange(0, head_dim)[None, :]
    mask = heads[:, None] < num_heads
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(GRAD + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / head_dim) + eps)[:, None]
    normed = x * rstd

    grad1, grad2 = tl.split(tl.reshape(grad, (BLOCK_H, head_dim // 2, 2)))
    grad_normed1 = tl.where(is_rope, tl.fma(grad1, cos, grad2 * sin), grad1)
    grad_normed2 = tl.where(is_rope, tl.fma(grad2, cos, -(grad1 * sin)), grad2)
    grad_normed = tl.reshape(tl.join(grad_normed1, grad_normed2), (BLOCK_H, head_dim))
    mean_dot = tl.sum(grad_normed * normed, 1)[:, None] * (1.0 / head_dim)
    grad_x = (grad_normed - normed * mean_dot) * rstd
    tl.store(GRAD_X + offsets, grad_x.to(GRAD_X.dtype.element_ty), mask=mask)


def _vllm_q_norm_rope(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, eps: float
) -> torch.Tensor | None:
    """vLLM's fused prefill q norm + RoPE of `q`, or `None` outside the op's contract."""
    num_heads, head_dim = q.shape[-2:]
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and head_dim == VLLM_Q_NORM_ROPE_HEAD_DIM
        and cos_sin_cache.shape[-1] == VLLM_Q_NORM_ROPE_ROPE_DIM
        and num_heads in VLLM_Q_NORM_ROPE_NUM_HEADS
    ):
        return None
    if fused_indexer_q_rope_quant is None:
        raise ImportError("vLLM's fused q norm + RoPE kernel failed to import; install the `gpu` extra")
    rows = q.reshape(-1, num_heads, head_dim).contiguous()
    if rows.numel() == 0:
        return q.new_empty(q.shape)
    # The kv input is only read for the cache insert, which an empty `slot_mapping` skips.
    kv = rows.new_empty(rows.shape[0], head_dim)
    out = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        rows,
        kv,
        q.new_empty(1, 1, dtype=torch.uint8),
        q.new_empty(0, dtype=torch.int64),
        position_ids.reshape(-1).long(),
        cos_sin_cache,
        q_head_padded=num_heads,
        eps=eps,
        cache_block_size=1,
        apply_q_norm=True,
        kv_mxfp8=False,
        apply_q_rope=True,
        is_q_interleaved=False,
    )
    return out.view(q.shape)


@torch.library.custom_op("prime_rl::dsv4_q_norm_rope", mutates_args=())
def dsv4_q_norm_rope(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, eps: float
) -> torch.Tensor:
    """Unweighted RMSNorm over `head_dim`, then interleaved RoPE, in fp32 and rounded once to `q`'s dtype.

    At the shapes vLLM serves (bf16, `head_dim` 512, `rope_dim` 64, 8, 16, 32, 64 or 128 heads), the forward
    is vLLM's own fused prefill kernel, so it matches serving bit for bit. Elsewhere an fp32 RMSNorm feeds
    the rotation, which differs from vLLM's on a few elements per million by one ulp. The
    backward is one kernel that reads `q` and the gradient once. Each direction is one op that autograd
    and Inductor cannot see into, so the backward needs no fp32 intermediate and Inductor cannot reorder
    the norm's reduction.

    Args:
        q: `(..., heads, head_dim)`, one entry of `position_ids` per token; `head_dim` a power of two.
        cos_sin_cache: `(max_position, rope_dim)` fp32 and contiguous, cos then sin, one entry per pair each.
        position_ids: int32 or int64, one per token, each in `[0, max_position)`.
        eps: added to the mean square before the reciprocal square root.
    """
    out = _vllm_q_norm_rope(q, cos_sin_cache, position_ids, eps)
    if out is not None:
        return out
    rows = q.reshape(-1, q.shape[-1])
    if get_quack_rmsnorm() is not None:
        from quack.rmsnorm import rmsnorm_fwd

        normed = rmsnorm_fwd(rows, out_dtype=torch.float32, eps=eps)[0]
    else:
        normed = rows.float() * torch.rsqrt(rows.float().square().mean(-1, keepdim=True) + eps)
    return _triton_rope(normed.view(q.shape), cos_sin_cache, position_ids, False, out_dtype=q.dtype)


@dsv4_q_norm_rope.register_fake
def _dsv4_q_norm_rope_fake(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, eps: float
) -> torch.Tensor:
    return q.new_empty(q.shape)


@torch.library.custom_op("prime_rl::dsv4_q_norm_rope_backward", mutates_args=())
def _dsv4_q_norm_rope_backward(
    grad: torch.Tensor, q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, eps: float
) -> torch.Tensor:
    grad = grad.contiguous()
    q = q.contiguous()
    grad_q = torch.empty_like(q)
    if grad_q.numel() == 0:
        return grad_q
    num_heads, head_dim = q.shape[-2:]
    _q_norm_rope_backward_kernel[(position_ids.numel(), triton.cdiv(num_heads, Q_NORM_ROPE_BACKWARD_BLOCK_H))](
        grad,
        q,
        grad_q,
        cos_sin_cache,
        position_ids.contiguous(),
        num_heads,
        eps,
        head_dim,
        cos_sin_cache.shape[-1],
        BLOCK_H=Q_NORM_ROPE_BACKWARD_BLOCK_H,
        num_warps=Q_NORM_ROPE_BACKWARD_NUM_WARPS,
    )
    return grad_q


@_dsv4_q_norm_rope_backward.register_fake
def _dsv4_q_norm_rope_backward_fake(
    grad: torch.Tensor, q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, eps: float
) -> torch.Tensor:
    return q.new_empty(q.shape)


def _dsv4_q_norm_rope_setup_context(ctx, inputs, output) -> None:
    q, cos_sin_cache, position_ids, eps = inputs
    ctx.save_for_backward(q, cos_sin_cache, position_ids)
    ctx.eps = eps


def _dsv4_q_norm_rope_autograd_backward(ctx, grad: torch.Tensor):
    q, cos_sin_cache, position_ids = ctx.saved_tensors
    return _dsv4_q_norm_rope_backward(grad, q, cos_sin_cache, position_ids, ctx.eps), None, None, None


dsv4_q_norm_rope.register_autograd(_dsv4_q_norm_rope_autograd_backward, setup_context=_dsv4_q_norm_rope_setup_context)


@torch.library.custom_op("prime_rl::dsv4_indexer_q_rope_quant", mutates_args=())
def dsv4_indexer_q_rope_quant(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer query's RoPE and per-head UE8M0 FP8 quantization, each head's scale folded into `w`.

    On bf16 CUDA queries this is vLLM's fused kernel, bit for bit with the unfused `dsv4_rope` +
    `per_token_group_quant_fp8` pair that runs elsewhere. Both floor each head's absolute maximum at
    `VLLM_INDEXER_FP8_AMAX_FLOOR`.

    Args:
        q: `(tokens, heads, head_dim)`, unrotated.
        cos_sin_cache: `(max_position, rope_dim)` fp32 and contiguous, cos then sin, one entry per pair each.
        position_ids: int32 or int64, one per token, each in `[0, max_position)`.
        w: `(tokens, heads)` bf16 per-head weights.

    Returns:
        The float8_e4m3fn query, shaped like `q`, and the fp32 weights times each head's query scale.
    """
    if q.is_cuda and q.dtype == torch.bfloat16:
        if fused_indexer_q_rope_quant is None:
            raise ImportError("vLLM's fused indexer q RoPE + quant kernel failed to import; install the `gpu` extra")
        return fused_indexer_q_rope_quant(
            position_ids.reshape(-1).long(),
            q.contiguous(),
            cos_sin_cache,
            w,
            index_weights_softmax_scale=1.0,
            index_weights_head_scale=1.0,
        )
    return _unfused_indexer_q_rope_quant(q, cos_sin_cache, position_ids, w)


def _unfused_indexer_q_rope_quant(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`dsv4_indexer_q_rope_quant` as the `dsv4_rope` kernel, `per_token_group_quant_fp8` and the fold into `w`."""
    rotated = _triton_rope(q, cos_sin_cache, position_ids, False)
    q_fp8, q_scales = per_token_group_quant_fp8(
        rotated.reshape(-1, q.shape[-1]), group_size=q.shape[-1], use_ue8m0=True, eps=VLLM_INDEXER_FP8_AMAX_FLOOR
    )
    return q_fp8.view(q.shape), w * q_scales.view(q.shape[:-1])


@dsv4_indexer_q_rope_quant.register_fake
def _dsv4_indexer_q_rope_quant_fake(
    q: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return q.new_empty(q.shape, dtype=torch.float8_e4m3fn), w.new_empty(w.shape, dtype=torch.float32)


@triton.jit
def _grouped_o_rope_backward_kernel(GRAD, OUT, COS_SIN, POS, TOKENS):
    # Each program handles all eight heads of one output group. dX from
    # GroupedLinear's BMM is physically [group, batch*token, head*dim].
    pid = tl.program_id(0).to(tl.int64)
    group, token = pid % 8, pid // 8
    src = (group * TOKENS + token) * 4096
    dst = (token * 8 + group) * 4096
    table = COS_SIN + tl.load(POS + token).to(tl.int64) * 64
    cos = tl.load(table + tl.arange(0, 32))
    sin = tl.load(table + 32 + tl.arange(0, 32))
    row = tl.arange(0, 8)[:, None] * 512
    tail = row + 448 + tl.arange(0, 64)[None, :]
    x = tl.load(GRAD + src + tail).to(tl.float32)
    # Copy the leading channels without widening to fp32.
    for block in tl.static_range(7):
        off = row + block * 64 + tl.arange(0, 64)[None, :]
        tl.store(OUT + dst + off, tl.load(GRAD + src + off))
    x1, x2 = tl.split(tl.reshape(x, (8, 32, 2)))
    # Backprop through inverse RoPE uses the positive angle. Keep the
    # same explicit FP32 contraction order as _triton_rope_kernel.
    y1 = tl.fma(x1, cos, -(x2 * sin))
    y2 = tl.fma(x1, sin, x2 * cos)
    y = tl.reshape(tl.join(y1, y2), (8, 64))
    tl.store(OUT + dst + tail, y.to(OUT.dtype.element_ty))


@torch.library.custom_op("prime_rl::dsv4_grouped_o_rope_backward", mutates_args=())
def dsv4_grouped_o_rope_backward(
    grad: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    groups, batch, seq, width = grad.shape
    assert (groups, width) == (8, 4096) and cos_sin_cache.shape[-1] == 64
    assert position_ids.numel() == batch * seq
    out = grad.new_empty((batch, seq, 64, 512))
    if out.numel():
        _grouped_o_rope_backward_kernel[(batch * seq * groups,)](
            grad.contiguous(),
            out,
            cos_sin_cache,
            position_ids.contiguous(),
            batch * seq,
            num_warps=4,
        )
    return out


@dsv4_grouped_o_rope_backward.register_fake
def _grouped_o_rope_backward_fake(grad, cos_sin_cache, position_ids):
    return grad.new_empty((*grad.shape[1:3], 64, 512))


@torch.library.custom_op("prime_rl::dsv4_grouped_o_rope", mutates_args=())
def dsv4_grouped_o_rope(x: torch.Tensor, cos_sin_cache: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Flash inverse RoPE with the group boundary visible to autograd."""
    assert x.ndim == 4 and x.shape[2:] == (64, 512) and cos_sin_cache.shape[-1] == 64
    return _triton_rope(x, cos_sin_cache, position_ids, True).view(*x.shape[:2], 8, 4096)


@dsv4_grouped_o_rope.register_fake
def _grouped_o_rope_fake(x, cos_sin_cache, position_ids):
    return x.new_empty((*x.shape[:2], 8, 4096))


def _grouped_o_setup(ctx, inputs, output):
    _, cos_sin_cache, position_ids = inputs
    ctx.save_for_backward(cos_sin_cache, position_ids)


def _grouped_o_backward(ctx, grad):
    cos_sin_cache, position_ids = ctx.saved_tensors
    # The BMM returns contiguous [G, B*T, K]. Moving G to the front
    # recovers that layout before any view merges the group/head axes.
    return dsv4_grouped_o_rope_backward(grad.movedim(2, 0), cos_sin_cache, position_ids), None, None


dsv4_grouped_o_rope.register_autograd(_grouped_o_backward, setup_context=_grouped_o_setup)
