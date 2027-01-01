"""The interface between the gathered dispatcher (`gathered_dispatcher`) and the routed experts' math.

A `GatheredCompute` runs the routed experts on the tokens the per-rank dispatch delivered, in place: it knows the
math and nothing about transfers. The dispatcher knows the order of operations and the transfers (`transport`) and
nothing about formats. The four transfers are the dispatch, the combine and their gradients:

- the dispatch and the combine's gradient carry rows the dispatcher scatters from token rows: the compute says how
  they are encoded on the wire (`encoding`, e.g. bf16 rows, or FP8 values and their scales);
- the combine and the dispatch's gradient carry rows the compute writes itself, straight into the send buffer it is
  given (`down`, `up_backward_input`), so that nothing is copied there afterwards.

``hidden`` and ``grad_hidden`` belong to the compute: the dispatcher only carries them between calls, so each format
keeps there whatever its kernels need (bf16 the pre-activation, FP8 its casts and their transposes). Every other
argument has a fixed meaning: ``received`` the dispatch's received rows as `encoding("dispatch")` decodes them,
``rows`` the compute's own layout of the grouped rows (`layout`), ``scores`` the received routing weights ``[S, W]``.

``up_backward_input`` is a separate step from ``up_backward_weight`` so that the dispatcher starts the dispatch
gradient's transfer between the two, and the up-projection's weight gradient runs while its rows travel.
"""

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor

from prime_rl.trainer.distributed.per_rank.ops import OwnRows, write_scatter

Transfer = Literal["dispatch", "combine_grad"]


class RowEncoding(Protocol):
    """How a transfer's rows travel: the receive tensors of ``rows`` rows of a ``[*, cols]`` input, and the scatter
    that writes an input's rows into the send rows (``outs``, one per receive tensor) by a slot map."""

    def payloads(self, rows: int, cols: int, dtype: torch.dtype, device: torch.device) -> list[Tensor]: ...

    def scatter(self, x: Tensor, index: Tensor, outs: list[Tensor], owns: list[OwnRows | None]) -> None: ...


class PlainRows:
    """Rows sent as they are."""

    def payloads(self, rows: int, cols: int, dtype: torch.dtype, device: torch.device) -> list[Tensor]:
        return [torch.empty((rows, cols), dtype=dtype, device=device)]

    def scatter(self, x: Tensor, index: Tensor, outs: list[Tensor], owns: list[OwnRows | None]) -> None:
        write_scatter(x, index, outs[0], owns[0])


@dataclass(frozen=True)
class GatheredRoutes:
    """The packed grouped rows of the received tokens: the slot map ``[S, W]`` of their rows (-1: no local expert),
    every row's token and flat slot, and the rows of each local expert (``cu_seqlens``, int32 ``[E + 1]``). Rows are
    packed by local expert, each expert's routes in receive order."""

    slots: Tensor
    token_of_row: Tensor
    slot_of_row: Tensor
    cu_seqlens: Tensor


def gathered_routes(slots: Tensor, rows_per_expert: Tensor, num_rows: int) -> GatheredRoutes:
    """The grouped rows' maps from the slot map ``slots`` (``[S, W]``, the row of every slot or -1) of ``num_rows``
    packed rows, ``rows_per_expert`` of them per local expert."""
    flat = slots.reshape(-1)
    # Slots without a row all write the extra entry, which is dropped.
    slot_of_row = torch.empty(num_rows + 1, dtype=torch.int64, device=slots.device)
    slot_of_row[torch.where(flat >= 0, flat.long(), num_rows)] = torch.arange(flat.numel(), device=slots.device)
    slot_of_row = slot_of_row[:num_rows]
    cu_seqlens = torch.cat((rows_per_expert.new_zeros(1), torch.cumsum(rows_per_expert, dim=0))).to(torch.int32)
    return GatheredRoutes(slots, (slot_of_row // slots.shape[1]).to(torch.int32), slot_of_row, cu_seqlens)


class GatheredCompute(ABC):
    """Routed SwiGLU experts on the per-rank dispatch's received tokens (see the module docstring). Every method but
    `validate`, `weights` and `layout` runs inside a custom op, eagerly."""

    token_group_alignment = 1
    # Whether `layout` reads the rows per local expert on the host.
    needs_host_rows = False

    def __init__(self) -> None:
        self.name = _register(self)

    def validate(self, experts) -> None:
        if experts.gate_up_proj is None:
            raise ValueError("The gathered expert compute needs the gate_up fusion (fused gate and up projections).")
        self.validate_activation(experts.activation)
        if any(bias is not None for bias in (experts.gate_proj_bias, experts.up_proj_bias, experts.down_proj_bias)):
            raise ValueError("The gathered expert compute supports bias-free experts only.")
        if experts.output_norm is not None:
            raise ValueError("The gathered expert compute does not support expert output norms.")

    def validate_activation(self, activation) -> None:
        from prime_rl.trainer.models.layers.activations import Silu

        if activation is not Silu:
            raise ValueError(f"{type(self).__name__} supports SwiGLU (silu) experts only.")

    @abstractmethod
    def encoding(self, transfer: Transfer) -> RowEncoding:
        """How the dispatch's tokens and the combine's gradient travel."""

    @abstractmethod
    def weights(self, experts) -> tuple["ExpertWeight", "ExpertWeight"]:
        """The up (gate_up) and down weights as the GEMMs read them, each with the link its gradient returns by."""

    @abstractmethod
    def layout(self, routes: GatheredRoutes, host_rows_per_expert: Tensor | None) -> list[Tensor]:
        """The grouped rows as this compute's kernels read them (``rows`` of the other methods), from the packed
        rows; ``host_rows_per_expert`` is the rows per local expert on the host if `needs_host_rows`."""

    @abstractmethod
    def up(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        """``hidden``: the up-projection and activation of every grouped row. Pure, so that activation checkpointing
        may replay it."""

    @abstractmethod
    def up_fake(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        """Empty tensors shaped like `up`'s."""

    def saved_hidden(self, hidden: list[Tensor]) -> list[Tensor]:
        """The part of ``hidden`` the backward reads (`down_backward`'s ``hidden``)."""
        return hidden

    @abstractmethod
    def down(
        self,
        hidden: list[Tensor],
        w_down: list[Tensor],
        scores: Tensor,
        rows: list[Tensor],
        out: Tensor,
        own: OwnRows | None,
    ) -> None:
        """The down-projection and every received token's routing-weighted sum over its local slots, ``[S, D]``,
        written into ``out`` (the combine's send rows), its rows ``own`` selects to their destination instead."""

    @abstractmethod
    def down_backward(
        self, grad_out: list[Tensor], hidden: list[Tensor], w_down: list[Tensor], scores: Tensor, rows: list[Tensor]
    ) -> tuple[object, Tensor | None, Tensor]:
        """``grad_hidden``, the down weight's gradient and the routing weights' gradient from the gradient of every
        received token's sum (``grad_out``, as `encoding("combine_grad")` decodes it)."""

    @abstractmethod
    def up_backward_input(
        self,
        grad_hidden: object,
        received: list[Tensor],
        w_up: list[Tensor],
        rows: list[Tensor],
        out: Tensor,
        own: OwnRows | None,
    ) -> None:
        """The gradient of every received token, ``grad[s] = sum_w grad_hidden[row(s, w)] W_up[e(s, w)]``, written
        into ``out`` (the dispatch gradient's send rows), its rows ``own`` selects to their destination instead."""

    @abstractmethod
    def up_backward_weight(
        self, grad_hidden: object, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]
    ) -> Tensor:
        """The up weight's gradient; runs while the dispatch gradient travels."""


_COMPUTES: dict[str, GatheredCompute] = {}


def _register(compute: GatheredCompute) -> str:
    name = f"{type(compute).__name__}:{len(_COMPUTES)}"
    _COMPUTES[name] = compute
    return name


def compute_named(name: str) -> GatheredCompute:
    return _COMPUTES[name]


# ------------------------------------------------------------------------------------------------------------- links
# Values the backward hands between custom ops that have no autograd edge of their own type (``grad_hidden``, the
# weights' gradients) go through a link: a CPU float64 scalar that is the gradient of a zero scalar output and holds
# the value's key.

_HANDED_OVER: dict[int, object] = {}
_KEYS = itertools.count(1)


def new_link() -> Tensor:
    return torch.zeros((), dtype=torch.float64)


def link_fake() -> Tensor:
    return torch.empty((), dtype=torch.float64)


def hand_over(value: object) -> Tensor:
    key = next(_KEYS)
    _HANDED_OVER[key] = value
    return torch.tensor(float(key), dtype=torch.float64)


def take_over(link: Tensor) -> object:
    return _HANDED_OVER.pop(int(link.item()))


@torch.library.custom_op("prime_rl_moe::take_over_weight_grad", mutates_args=())
def take_over_weight_grad(link: Tensor, shape: list[int], dtype: torch.dtype, device: torch.device) -> Tensor:
    """The weight gradient handed over as ``link``."""
    return take_over(link).to(dtype)


@take_over_weight_grad.register_fake
def _(link, shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


class _WeightLink(torch.autograd.Function):
    """A zero link scalar whose gradient carries ``weight``'s gradient back to it."""

    @staticmethod
    def forward(ctx, weight: Tensor) -> Tensor:
        ctx.shape, ctx.dtype, ctx.device = list(weight.shape), weight.dtype, weight.device
        return new_link()

    @staticmethod
    def backward(ctx, grad_link: Tensor) -> Tensor:
        return take_over_weight_grad(grad_link, ctx.shape, ctx.dtype, ctx.device)


@dataclass(frozen=True)
class ExpertWeight:
    """An expert weight as the GEMMs read it (``operands``, no gradient) and the link its gradient returns by."""

    operands: list[Tensor]
    link: Tensor

    @staticmethod
    def of(weight: Tensor, operands: list[Tensor]) -> "ExpertWeight":
        """``operands`` read from ``weight``, whose gradient the link returns to it."""
        return ExpertWeight([t.detach() for t in operands], _WeightLink.apply(weight))
