"""The fused-gather dispatch over the copy-engine all-to-all (``model.moe.dispatch.type = "copy_engine"``): the same
rows, kernels and sums as `FusedGatherPerRankTokenDispatcher`, with every all-to-all moved by copy engines on a
transfer stream (`distributed.copy_engine`) and waited for where its result is first needed, so that independent
compute runs while the rows travel:

- forward: the dispatch (`dispatch`; its routes arrive first, `dispatch_routes`, so that the expert slots are computed
  while the tokens travel; `gate_up` waits for the tokens) and the combine (`down`, waited for by `combine`), with the
  shared expert queued between the combine's start and its wait;
- backward: the combine's gradient (started by `combine`'s backward, waited for by `down`'s), with the shared expert's
  backward in between (autograd runs it there, since its forward ran between the two), and the dispatch's gradient
  (started in `gate_up`'s backward right after the input gradient, waited for by `dispatch`'s backward), with the
  gate_up weight gradient in between.

The producer of every transfer's rows writes them straight into the sender's symmetric-memory slot (the dispatch's
scatters, the experts' weighted sum, the scatter of the combine's gradient, the input gradient's sum over expert
slots), and the rows a rank sends to itself straight to their destination. A transfer is a CPU ticket (a float64
scalar holding its id) from the op that starts it to the op that waits for it; the reverse transfer's ticket is the
ticket's gradient.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from prime_rl.trainer.distributed.copy_engine import Copy, engine
from prime_rl.trainer.distributed.host_copy import host_copy_start, host_copy_wait
from prime_rl.trainer.distributed.per_rank import kernels
from prime_rl.trainer.distributed.per_rank.dispatcher import (
    FusedDispatchPlan,
    FusedGatherPerRankTokenDispatcher,
    _check_scores_after_experts,
    fused_gather_routes,
)
from prime_rl.trainer.distributed.per_rank.fused_gather import (
    _gate_up_forward,
    _gemm,
    fused_gather_down_backward,
    fused_gather_gate_up_wgrad,
    launches,
)
from prime_rl.trainer.models.layers.expert_compute import to_local

_ALIGN = 16

# A producer: ``write(k, view, own)`` writes payload k's rows into ``view`` (``[rows, row bytes]`` bytes of the
# sender's slot), except the rows the rank sends to itself: ``own = (dst, lo, hi, shift)`` sends rows ``lo:hi`` to
# rows ``shift:`` of the payload's destination instead.
Writer = Callable[[int, Tensor, tuple[Tensor, int, int, int]], None]


def _matrix(host: Tensor, ranks: int) -> list[list[int]]:
    """``[source][destination]`` token rows: the last ``ranks * ranks`` host values."""
    flat = host[-ranks * ranks :].tolist()
    return [flat[s * ranks : (s + 1) * ranks] for s in range(ranks)]


def _transpose(matrix: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*matrix)]


def _ticket(value: int) -> Tensor:
    return torch.tensor(float(value), dtype=torch.float64)


def _ticket_fake() -> Tensor:
    return torch.empty((), dtype=torch.float64)


def _id(ticket: Tensor) -> int:
    return int(ticket.item())


def _start(group_name: str, send: list[list[int]], groups: list[list[Tensor]], write: Writer) -> Tensor:
    """Start a transfer of ``send[s][d]`` rows from every rank s to every rank d of each payload; the payloads come in
    copy groups (``groups``: the destination tensors, ``[rows received, ...]`` contiguous), each group's rows complete
    before the next group's. The rows this rank sends (destination-major) are written by ``write``; the rows it
    receives arrive source-major. A sender's payloads have their regions in its slot one after the other, 16-byte
    aligned. Returns the ticket."""
    eng = engine(group_name)
    rank, world = eng.rank, eng.world
    payloads = [p for group in groups for p in group]
    row_bytes = [p.shape[1] * p.element_size() for p in payloads]

    def regions(sender: int) -> list[int]:
        rows, offsets, offset = sum(send[sender]), [], 0
        for b in row_bytes:
            offsets.append(offset)
            offset += -(-rows * b // _ALIGN) * _ALIGN
        if offset > eng.slot_bytes:
            raise RuntimeError(
                f"copy-engine all-to-all: a transfer needs {offset} bytes, a slot holds {eng.slot_bytes}"
            )
        return offsets

    epoch, slot = eng.acquire()
    rows = sum(send[rank])
    own_lo = sum(send[rank][:rank])
    own = (own_lo, own_lo + send[rank][rank], sum(send[q][rank] for q in range(rank)))
    for k, (b, offset, dst) in enumerate(zip(row_bytes, regions(rank), payloads)):
        write(k, slot[offset : offset + rows * b].view(rows, b), (dst, *own))
    offsets = [regions(src) for src in range(world)]
    # Rotated: the i-th copies of all ranks read from i different ranks, so no rank's links serve two readers at once.
    sources = [(rank + i) % world for i in range(1, world)]
    copy_groups, k = [], 0
    for group in groups:
        copies = []
        for src in sources:
            for j, dst in enumerate(group):
                b = row_bytes[k + j]
                dst_offset = sum(send[q][rank] for q in range(src)) * b
                src_offset = offsets[src][k + j] + sum(send[src][:rank]) * b
                copies.append(Copy(dst, dst_offset, src, src_offset, send[src][rank] * b))
        copy_groups.append((copies, tuple(group)))
        k += len(group)
    return _ticket(eng.start(epoch, copy_groups))


@torch.library.custom_op("prime_rl_ep::dispatch", mutates_args=())
def dispatch(
    x: Tensor, scores: Tensor, routes: Tensor, home_index: Tensor, host: Tensor, group_name: str, num_received: int
) -> Tensor:
    """Start sending every token (its row of ``x``, its routing weights ``scores`` and its travelling ``routes``)
    once to each rank that holds one of its experts: home slot (t, r) owns the token's row among the rows sent to rank
    r (``home_index``). The routes arrive first (`dispatch_routes`), then the tokens and weights (`gate_up`)."""
    ranks = torch.distributed.distributed_c10d._resolve_process_group(group_name).size()
    matrix = _matrix(host, ranks)
    # The dispatch moves the most bytes per row, and a rank sends at most the rows of a row or a column of the split
    # matrix in any of the layer's transfers. Every rank sees the same matrix, so all of them size the slots alike, to
    # a power of two of rows so that they grow a few times at most.
    row_bytes = sum(t.shape[1] * t.element_size() for t in (x, scores, routes))
    most_rows = max(max(map(sum, matrix)), max(map(sum, _transpose(matrix))), 1)
    eng = engine(group_name, (1 << (most_rows - 1).bit_length()) * row_bytes + 3 * _ALIGN)
    num_rows = sum(matrix[eng.rank])
    sources = (routes, x, scores)
    groups = [[routes.new_empty((num_received, routes.shape[1]))]]
    groups.append([t.new_empty((num_received, t.shape[1])) for t in (x, scores)])

    def write(k: int, view: Tensor, own) -> None:
        src = sources[k]
        kernels.scatter_slots(src, home_index, num_rows, None, None, None, out=view.view(src.dtype), own=own)

    return _start(group_name, matrix, groups, write)


@dispatch.register_fake
def _(x, scores, routes, home_index, host, group_name, num_received):
    return _ticket_fake()


@torch.library.custom_op("prime_rl_ep::dispatch_routes", mutates_args=())
def dispatch_routes(ticket: Tensor, group_name: str, num_received: int, top_k: int) -> Tensor:
    """The dispatch's received travelling routes (``[received tokens, top_k]`` int32), as soon as they have arrived."""
    (routes,) = engine(group_name).peek(_id(ticket), 0)
    return routes


@dispatch_routes.register_fake
def _(ticket, group_name, num_received, top_k):
    return torch.empty((num_received, top_k), dtype=torch.int32, device="cuda")


@torch.library.custom_op("prime_rl_ep::dispatch_backward", mutates_args=())
def dispatch_backward(
    grad_ticket: Tensor, home_index: Tensor, group_name: str, cols: int, score_cols: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """The gradients of the dispatched tokens and of their routing weights: each token's sum over its home slots of
    the rows the reverse transfer (``grad_ticket``, from `gate_up`'s backward) returned."""
    grad_rows, grad_scores = engine(group_name).wait(_id(grad_ticket))
    return (
        kernels.sum_slots(grad_rows, home_index, None, None)[0],
        kernels.sum_slots(grad_scores, home_index, None, None)[0],
    )


@dispatch_backward.register_fake
def _(grad_ticket, home_index, group_name, cols, score_cols, dtype):
    tokens = home_index.shape[0]
    return (
        home_index.new_empty((tokens, cols), dtype=dtype),
        home_index.new_empty((tokens, score_cols), dtype=torch.float32),
    )


def _dispatch_setup_context(ctx, inputs, output) -> None:
    x, scores, routes, home_index, host, group_name, num_received = inputs
    if scores.dtype != torch.float32:
        raise ValueError(f"the copy-engine dispatch sends fp32 routing weights, not {scores.dtype}")
    ctx.save_for_backward(home_index)
    ctx.group_name, ctx.cols, ctx.score_cols, ctx.dtype = group_name, x.shape[1], scores.shape[1], x.dtype


def _dispatch_autograd(ctx, grad_ticket: Tensor):
    (home_index,) = ctx.saved_tensors
    grad_x, grad_scores = dispatch_backward(
        grad_ticket, home_index, ctx.group_name, ctx.cols, ctx.score_cols, ctx.dtype
    )
    return grad_x, grad_scores, None, None, None, None, None


dispatch.register_autograd(_dispatch_autograd, setup_context=_dispatch_setup_context)


@torch.library.custom_op("prime_rl_ep::gate_up", mutates_args=())
def gate_up(
    ticket: Tensor,
    w1: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    cu_seqlens: Tensor,
    host: Tensor,
    group_name: str,
    num_received: int,
    num_home_rows: int,
    cols: int,
    score_cols: int,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Wait for the dispatch's tokens (``ticket``) and run the fused-gather gate_up GEMM on them
    (`fused_gather_gate_up`): the received tokens, their routing weights, the pre-activation and its SwiGLU (no
    gradient). The backward sends the input gradient (summed over ``slots``) back over ``host``'s split matrix
    (``num_home_rows`` rows to this rank)."""
    *_routes, tokens, scores = engine(group_name).wait(_id(ticket))
    preact, act = _gate_up_forward(tokens, w1, token_of_row, cu_seqlens)
    return tokens, scores, preact, act


@gate_up.register_fake
def _(
    ticket,
    w1,
    slots,
    token_of_row,
    cu_seqlens,
    host,
    group_name,
    num_received,
    num_home_rows,
    cols,
    score_cols,
    dtype,
):
    rows = token_of_row.shape[0]
    return (
        w1.new_empty((num_received, cols), dtype=dtype),
        w1.new_empty((slots.shape[0], score_cols), dtype=torch.float32),
        w1.new_empty((rows, w1.shape[1])),
        w1.new_empty((rows, w1.shape[1] // 2)),
    )


@torch.library.custom_op("prime_rl_ep::gate_up_dgrad", mutates_args=())
def gate_up_dgrad(
    grad_preact: Tensor,
    grad_scores: Tensor,
    tokens: Tensor,
    w1: Tensor,
    slots: Tensor,
    cu_seqlens: Tensor,
    host: Tensor,
    group_name: str,
    num_home_rows: int,
) -> Tensor:
    """The gate_up input gradient per received token (the input-gradient GEMM of `fused_gather_gate_up`'s backward and
    the sum over the token's expert slots, written into the slot) and the routing weights' gradient, started back to
    the tokens' home ranks. Returns the transfer's ticket (`dispatch`'s backward waits for it)."""
    grad_rows = _gemm(
        grad_preact,
        w1,
        tokens.new_empty((grad_preact.shape[0], w1.shape[2])),
        launches()["gate_up_dgrad"],
        cu_seqlens_m=cu_seqlens,
        concat_layout=("B",),
    )
    received = [
        tokens.new_empty((num_home_rows, tokens.shape[1])),
        grad_scores.new_empty((num_home_rows, grad_scores.shape[1])),
    ]

    def write(k: int, view: Tensor, own) -> None:
        if k == 0:
            kernels.sum_slots(grad_rows, slots, None, None, out=view.view(tokens.dtype), own=own)
        else:
            dst, lo, hi, shift = own
            view.view(grad_scores.dtype).copy_(grad_scores)
            dst[shift : shift + hi - lo].copy_(grad_scores[lo:hi])

    return _start(group_name, _transpose(_matrix(host, engine(group_name).world)), [received], write)


@gate_up_dgrad.register_fake
def _(grad_preact, grad_scores, tokens, w1, slots, cu_seqlens, host, group_name, num_home_rows):
    return _ticket_fake()


def _gate_up_setup_context(ctx, inputs, output) -> None:
    ticket, w1, slots, token_of_row, cu_seqlens, host, group_name, num_received, num_home_rows, *_ = inputs
    tokens, scores, preact, act = output
    ctx.mark_non_differentiable(tokens, act)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(tokens, w1, slots, token_of_row, cu_seqlens, host)
    ctx.group_name, ctx.num_home_rows = group_name, num_home_rows


def _gate_up_autograd(ctx, _grad_tokens, grad_scores, grad_preact, _grad_act):
    tokens, w1, slots, token_of_row, cu_seqlens, host = ctx.saved_tensors
    grad_preact = grad_preact.contiguous()
    if grad_scores is None:
        grad_scores = torch.zeros(slots.shape, dtype=torch.float32, device=tokens.device)
    grad_ticket = gate_up_dgrad(
        grad_preact,
        grad_scores.contiguous(),
        tokens,
        w1,
        slots,
        cu_seqlens,
        host,
        ctx.group_name,
        ctx.num_home_rows,
    )
    # After the input gradient's transfer has started, so that the transfer runs beside this GEMM.
    grad_w1 = fused_gather_gate_up_wgrad(grad_preact, tokens, w1, token_of_row, cu_seqlens)
    return grad_ticket, grad_w1, *([None] * 10)


gate_up.register_autograd(_gate_up_autograd, setup_context=_gate_up_setup_context)


@torch.library.custom_op("prime_rl_ep::down", mutates_args=())
def down(
    act: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    host: Tensor,
    group_name: str,
    num_home_rows: int,
) -> Tensor:
    """The down GEMM and every received token's weighted sum over its expert slots (`fused_gather_down`), written into
    the slot and started back to the tokens' home ranks. Returns the transfer's ticket (`combine` waits for it); the
    backward recomputes the SwiGLU from ``preact`` as `fused_gather_down`'s does."""
    y = _gemm(act, w2.mT, act.new_empty((act.shape[0], w2.shape[1])), launches()["down"], cu_seqlens_m=cu_seqlens)
    received = [act.new_empty((num_home_rows, w2.shape[1]))]

    def write(k: int, view: Tensor, own) -> None:
        kernels.sum_slots(y, slots, scores, None, out=view.view(act.dtype), own=own)

    return _start(group_name, _transpose(_matrix(host, engine(group_name).world)), [received], write)


@down.register_fake
def _(
    act,
    preact,
    w2,
    scores,
    slots,
    token_of_row,
    slot_of_row,
    cu_seqlens,
    host,
    group_name,
    num_home_rows,
):
    return _ticket_fake()


@torch.library.custom_op("prime_rl_ep::down_grad", mutates_args=())
def down_grad(grad_ticket: Tensor, preact: Tensor, group_name: str, num_received: int, cols: int) -> Tensor:
    """The gradient of every received token's expert sum: the rows the combine's reverse transfer (``grad_ticket``,
    from `combine`'s backward) delivered. ``preact`` is not read: taking it puts the wait after an activation
    checkpointing replay of the gate_up GEMM, which then runs while the rows travel."""
    (grad_out,) = engine(group_name).wait(_id(grad_ticket))
    return grad_out


@down_grad.register_fake
def _(grad_ticket, preact, group_name, num_received, cols):
    return preact.new_empty((num_received, cols))


def _down_setup_context(ctx, inputs, output) -> None:
    act, preact, w2, scores, slots, token_of_row, slot_of_row, cu_seqlens, host, group_name, *_ = inputs
    ctx.save_for_backward(preact, w2, scores, token_of_row, slot_of_row, cu_seqlens)
    ctx.group_name, ctx.num_received, ctx.cols = group_name, scores.shape[0], w2.shape[1]


def _down_autograd(ctx, grad_ticket: Tensor):
    preact, w2, scores, token_of_row, slot_of_row, cu_seqlens = ctx.saved_tensors
    grad_out = down_grad(grad_ticket, preact, ctx.group_name, ctx.num_received, ctx.cols)
    grad_preact, grad_w2, grad_scores = fused_gather_down_backward(
        grad_out, preact, w2, scores, token_of_row, slot_of_row, cu_seqlens
    )
    return None, grad_preact, grad_w2, grad_scores, *([None] * 7)


down.register_autograd(_down_autograd, setup_context=_down_setup_context)


@torch.library.custom_op("prime_rl_ep::combine", mutates_args=())
def combine(
    ticket: Tensor,
    dispatch_ticket: Tensor,
    home_index: Tensor,
    host: Tensor,
    group_name: str,
    num_received: int,
    cols: int,
    dtype: torch.dtype,
) -> Tensor:
    """Wait for the combine (``ticket``) and sum every token's expert sums from the ranks it was sent to over its home
    slots (the NCCL dispatch's final `sum_slots`). The backward sends the gradient over ``host``'s split matrix
    (``num_received`` rows to this rank). ``dispatch_ticket`` (the layer's dispatch) is not read: the backward takes it
    so that activation checkpointing replays the dispatch before the backward starts, where its rows travel beside the
    backward of the layers' work after the experts, instead of right before the replayed gate_up GEMM."""
    (partials,) = engine(group_name).wait(_id(ticket))
    return kernels.sum_slots(partials, home_index, None, None)[0]


@combine.register_fake
def _(ticket, dispatch_ticket, home_index, host, group_name, num_received, cols, dtype):
    return home_index.new_empty((home_index.shape[0], cols), dtype=dtype)


@torch.library.custom_op("prime_rl_ep::combine_backward", mutates_args=())
def combine_backward(
    grad: Tensor,
    dispatch_ticket: Tensor,
    home_index: Tensor,
    host: Tensor,
    group_name: str,
    num_received: int,
) -> Tensor:
    """Start the combine's gradient back to the experts' ranks: every token's gradient scattered to its home slots'
    rows (`sum_slots`' backward), written into the slot. Returns the transfer's ticket (`down`'s backward waits).
    ``dispatch_ticket`` is not read (see `combine`)."""
    received = [grad.new_empty((num_received, grad.shape[1]))]

    def write(k: int, view: Tensor, own) -> None:
        rows = view.shape[0]
        kernels.scatter_slots(grad, home_index, rows, None, None, None, out=view.view(grad.dtype), own=own)

    return _start(group_name, _matrix(host, engine(group_name).world), [received], write)


@combine_backward.register_fake
def _(grad, dispatch_ticket, home_index, host, group_name, num_received):
    return _ticket_fake()


def _combine_setup_context(ctx, inputs, output) -> None:
    ticket, dispatch_ticket, home_index, host, group_name, num_received, cols, dtype = inputs
    ctx.save_for_backward(dispatch_ticket, home_index, host)
    ctx.group_name, ctx.num_received = group_name, num_received


def _combine_autograd(ctx, grad: Tensor):
    dispatch_ticket, home_index, host = ctx.saved_tensors
    grad_ticket = combine_backward(
        grad.contiguous(), dispatch_ticket, home_index, host, ctx.group_name, ctx.num_received
    )
    # No gradient for the dispatch's ticket: its reverse transfer is `gate_up`'s backward's.
    return grad_ticket, *([None] * 7)


combine.register_autograd(_combine_autograd, setup_context=_combine_setup_context)


class CopyEngineFusedGatherTokenDispatcher(FusedGatherPerRankTokenDispatcher):
    """`FusedGatherPerRankTokenDispatcher` over the copy-engine all-to-all (see the module docstring). The routed
    experts' weights come from ``experts`` (the layer's `GroupedExperts`), and `run` queues ``between`` (the shared
    expert) while the combine's rows travel. The counts exchange also delivers every rank's rows per destination (the
    split matrix), so that a rank knows where its rows sit in its peers' slots."""

    def __init__(self, num_experts: int, top_k: int, group, experts) -> None:
        super().__init__(num_experts, top_k, group)
        self.experts = experts

    def plan(self, selected_experts_indices: Tensor) -> FusedDispatchPlan:
        *counts, host = self._counts(selected_experts_indices, with_matrix=True)
        return FusedDispatchPlan(*counts, host_copy_start(host))

    def run(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        experts,
        *,
        score_before_experts: bool,
        plan: FusedDispatchPlan | None = None,
        between: Callable[[], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """The combined routed output and ``between()``'s, which runs while the combine's rows travel."""
        _check_scores_after_experts(score_before_experts)
        if x.dtype != torch.bfloat16:
            raise ValueError(f"The copy-engine dispatch sends bf16 tokens, not {x.dtype}.")
        if plan is None:
            plan = self.plan(selected_experts_indices)
        host = host_copy_wait(plan.host)
        ranks, experts_per_rank = self.group.size(), self.num_experts // self.group.size()
        num_home_rows = int(host[:ranks].sum())
        num_received = int(host[ranks : 2 * ranks].sum())
        num_rows = int(host[2 * ranks : 2 * ranks + experts_per_rank].sum())
        name = self.group.group_name
        w1 = to_local(self.experts.gate_up_proj).bfloat16().contiguous()
        w2 = to_local(self.experts.down_proj).bfloat16().contiguous()
        routes = plan.travelling_routes.to(torch.int32)
        dispatch_ticket = ticket = dispatch(x, top_scores, routes, plan.home_rows, host, name, num_received)
        received_routes = dispatch_routes(ticket, name, num_received, self.top_k)
        with torch.no_grad():
            slots = self._expert_slots(received_routes, plan.received, plan.rows_per_expert, num_rows).index
            maps = fused_gather_routes(slots, plan.rows_per_expert, num_rows)
        tokens, scores, preact, act = gate_up(
            ticket,
            w1,
            maps.slots,
            maps.token_of_row,
            maps.cu_seqlens,
            host,
            name,
            num_received,
            num_home_rows,
            x.shape[1],
            top_scores.shape[1],
            x.dtype,
        )
        ticket = down(act, preact, w2, scores, *maps.as_args(), host, name, num_home_rows)
        shared = between() if between is not None else None
        out = combine(ticket, dispatch_ticket, plan.home_rows, host, name, num_received, w2.shape[1], x.dtype)
        return out, shared
