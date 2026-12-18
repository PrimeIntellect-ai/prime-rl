"""Outside the relative window, q-k >= extent, use an ordinary shifted causal FA4."""

import torch
from torch import Tensor


@torch.library.custom_op("ink2::causal_tail", mutates_args=())
def _tail(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd

    out, lse, *_ = _flash_attn_fwd(q, k, v, softmax_scale=scale, causal=True, return_lse=True)
    return out, lse


@_tail.register_fake
def _(q, k, v, scale):
    return torch.empty_like(q), q.new_empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)


@torch.library.custom_op("ink2::causal_tail_bwd", mutates_args=())
def _tail_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    do: Tensor,
    dlse: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd

    dq, dk, dv = _flash_attn_bwd(
        q,
        k,
        v,
        out,
        do.contiguous(),
        lse,
        softmax_scale=scale,
        causal=True,
        dlse=dlse.contiguous(),
    )
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


@_tail_bwd.register_fake
def _(q, k, v, out, lse, do, dlse, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3], *output)
    ctx.scale = inputs[3]


def _grads(ctx, do, dlse):
    return (*_tail_bwd(*ctx.saved_tensors, do, dlse, ctx.scale), None)


_tail.register_autograd(_grads, setup_context=_save)


def add_causal_tail(
    out: Tensor, lse: Tensor, q: Tensor, k: Tensor, v: Tensor, extent: int, scale: float
) -> tuple[Tensor, Tensor]:
    """Merge the causal prefix with the recent window, keeping gradients through both LSEs."""
    far, far_lse = _tail(
        q[:, extent:].contiguous(),
        k[:, :-extent].contiguous(),
        v[:, :-extent].contiguous(),
        scale,
    )
    far_lse = far_lse.transpose(1, 2)
    local_lse = lse[:, extent:]
    weights = torch.sigmoid(far_lse - local_lse).unsqueeze(-1)
    mixed = torch.lerp(out[:, extent:].float(), far.float(), weights)
    return (
        torch.cat((out[:, :extent], mixed.to(out.dtype)), dim=1),
        torch.cat((lse[:, :extent], torch.logaddexp(local_lse, far_lse)), dim=1),
    )


@torch.library.custom_op("ink2::packed_tail", mutates_args=())
def _packed_tail(q: Tensor, k: Tensor, v: Tensor, cu: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd

    out, lse, *_ = _flash_attn_fwd(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, softmax_scale=scale, causal=True, return_lse=True
    )
    return out, lse


@_packed_tail.register_fake
def _(q, k, v, cu, scale):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ink2::packed_tail_bwd", mutates_args=())
def _packed_bwd(
    q: Tensor, k: Tensor, v: Tensor, cu: Tensor, o: Tensor, lse: Tensor, do: Tensor, dlse: Tensor, scale: float
) -> tuple[Tensor, Tensor, Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd

    dq, dk, dv = _flash_attn_bwd(
        q,
        k,
        v,
        o,
        do.contiguous(),
        lse,
        softmax_scale=scale,
        causal=True,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        dlse=dlse.contiguous(),
    )
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


@_packed_bwd.register_fake
def _(q, k, v, cu, o, lse, do, dlse, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _save_packed(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4], *output)
    ctx.scale = inputs[-1]


def _grads_packed(ctx, do, dlse):
    return (*_packed_bwd(*ctx.saved_tensors, do, dlse, ctx.scale), None, None)


_packed_tail.register_autograd(_grads_packed, setup_context=_save_packed)


def add_packed_tail(out, lse, q, k, v, extent, scale, cu, valid):
    """Shift Q left inside each document and pad with zero queries to keep the original cumulative lengths.
    Variable-length FA4 keeps KV independent across documents. A document shorter than the window
    contributes no distant keys and no gradients to this branch.
    """
    shifted = torch.nn.functional.pad(torch.where(valid[:, None, None], q[0, extent:], 0.0), (0, 0, 0, 0, 0, extent))
    far, far_lse = _packed_tail(shifted, k[0].contiguous(), v[0].contiguous(), cu, scale)
    far_lse = far_lse[:, :-extent].transpose(0, 1).masked_fill(~valid[:, None], -torch.inf)[None]
    local_lse = lse[:, extent:]
    weights = torch.sigmoid(far_lse - local_lse).unsqueeze(-1)
    mixed = torch.lerp(out[:, extent:].float(), far[None, :-extent].float(), weights)
    return torch.cat((out[:, :extent], mixed.to(out.dtype)), dim=1), torch.cat(
        (lse[:, :extent], torch.logaddexp(local_lse, far_lse)), dim=1
    )
