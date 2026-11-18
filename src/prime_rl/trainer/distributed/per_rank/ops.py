"""Custom ops of the fused-gather dispatch with their fake implementations and autograd: `sum_slots` and its
transpose `scatter_slots` over a `SlotMap`. Each one's backward is the other one. Off CUDA the ops run as plain
PyTorch."""

from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.per_rank import kernels


@dataclass(frozen=True)
class SlotMap:
    """Pairs the ``W`` slots of each of ``S`` segments with the rows of a ``[num_rows, C]`` tensor: slot (s, w) owns
    row ``index[s, w]`` (int32, ``[S, W]``), or none if it is -1. Every row belongs to one slot."""

    index: Tensor
    num_rows: int


def _sum(src: Tensor, index: Tensor) -> Tensor:
    if src.is_cuda:
        return kernels.sum_slots(src, index)
    padded = torch.cat((src.float(), src.new_zeros((1, src.shape[1]), dtype=torch.float32)))
    return padded[torch.where(index >= 0, index.long(), src.shape[0])].sum(dim=1).to(src.dtype)


def _scatter(src: Tensor, index: Tensor, num_rows: int) -> Tensor:
    if src.is_cuda:
        return kernels.scatter_slots(src, index, num_rows)
    valid = index >= 0
    out = src.new_zeros((num_rows, src.shape[1]))
    out[index[valid].long()] = src.unsqueeze(1).expand(-1, index.shape[1], -1)[valid]
    return out


@torch.library.custom_op("prime_rl::sum_slots", mutates_args=())
def _sum_slots(src: Tensor, index: Tensor) -> Tensor:
    return _sum(src, index)


@_sum_slots.register_fake
def _sum_slots_fake(src: Tensor, index: Tensor) -> Tensor:
    return src.new_empty((index.shape[0], src.shape[1]))


@torch.library.custom_op("prime_rl::scatter_slots", mutates_args=())
def _scatter_slots(src: Tensor, index: Tensor, num_rows: int) -> Tensor:
    return _scatter(src, index, num_rows)


@_scatter_slots.register_fake
def _scatter_slots_fake(src: Tensor, index: Tensor, num_rows: int) -> Tensor:
    return src.new_empty((num_rows, src.shape[1]))


def _sum_slots_setup_context(ctx, inputs, output) -> None:
    src, index = inputs
    ctx.num_rows = src.shape[0]
    ctx.save_for_backward(index)


def _sum_slots_backward(ctx, grad_out: Tensor):
    (index,) = ctx.saved_tensors
    return _scatter_slots(grad_out.contiguous(), index, ctx.num_rows), None


def _scatter_slots_setup_context(ctx, inputs, output) -> None:
    _, index, _ = inputs
    ctx.save_for_backward(index)


def _scatter_slots_backward(ctx, grad_out: Tensor):
    (index,) = ctx.saved_tensors
    return _sum_slots(grad_out.contiguous(), index), None, None


_sum_slots.register_autograd(_sum_slots_backward, setup_context=_sum_slots_setup_context)
_scatter_slots.register_autograd(_scatter_slots_backward, setup_context=_scatter_slots_setup_context)


def sum_slots(src: Tensor, slots: SlotMap) -> Tensor:
    """``out[s] = sum(src[slots.index[s, w]] for the slots w that own a row)``, ``[S, C]`` from the
    ``[slots.num_rows, C]`` rows ``src``, accumulated in fp32."""
    return _sum_slots(src.contiguous(), slots.index)


def scatter_slots(src: Tensor, slots: SlotMap) -> Tensor:
    """``out[slots.index[s, w]] = src[s]`` for the slots that own a row, ``[slots.num_rows, C]`` from the ``[S, C]``
    rows ``src``."""
    return _scatter_slots(src.contiguous(), slots.index, slots.num_rows)
