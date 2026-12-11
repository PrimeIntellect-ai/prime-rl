"""The gathered dispatcher's custom ops: one set for every expert compute (`compute.GatheredCompute`) and every
transport (`transport.Transport`), each named by the ``compute`` and ``transport`` strings. The ops own the four
transfers and the order of operations; the compute owns the math:

forward
  `dispatch`          starts the tokens, their routing weights and their routes toward the experts' ranks
  `dispatch_routes`   the received routes, as soon as they have arrived (they travel first)
  `up`                waits for the tokens and runs ``compute.up``
  `down`              runs ``compute.down`` into the combine's send rows and starts the combine
  `combine`           waits for the combine and sums every token's rows from the ranks it was sent to

backward (in this order)
  `combine`'s         starts the combine's gradient, encoded as ``compute.encoding("combine_grad")``
  `down`'s            waits for it and runs ``compute.down_backward``
  `up`'s              runs ``compute.up_backward_input`` into the dispatch gradient's send rows, starts that transfer,
                      then runs ``compute.up_backward_weight`` while it travels
  `dispatch`'s        waits for it and sums every token's gradient from the ranks it was sent to

A transfer's start and the op that waits for it hand over its ticket (`transport`); the reverse transfer's ticket is
the ticket's gradient. ``hidden``'s gradient and the expert weights' gradients travel through links (`compute`).
Activation checkpointing saves or replays a transfer's start together with the ops that take it
(`activation_checkpointing.TRANSFER_GROUPS`).

``host`` holds the dispatch's split matrix on the host (`transport.splits`).
"""

import torch
from torch import Tensor

from prime_rl.trainer.distributed.per_rank.compute import (
    compute_named,
    hand_over,
    link_fake,
    new_link,
    take_over,
)
from prime_rl.trainer.distributed.per_rank.ops import write_rows, write_scatter, write_sum
from prime_rl.trainer.distributed.per_rank.transport import splits, ticket_fake, transport_named

_ALIGN = 16


def _row_bytes(tensors: list[Tensor]) -> int:
    return sum(-(-t.shape[1] * t.element_size() // _ALIGN) * _ALIGN for t in tensors)


# ----------------------------------------------------------------------------------------------------------- dispatch


@torch.library.custom_op("prime_rl_moe::dispatch", mutates_args=())
def dispatch(
    x: Tensor,
    scores: Tensor,
    routes: Tensor,
    home_index: Tensor,
    host: Tensor,
    transport: str,
    compute: str,
    num_received: int,
) -> Tensor:
    """Start sending every token (its row of ``x``, encoded as ``compute.encoding("dispatch")``, its fp32 routing
    weights ``scores`` and its travelling ``routes``) once to each rank that holds one of its experts:
    home slot (t, r) owns the token's row among the rows sent to rank r (``home_index``). The routes travel as a group
    of their own, before the rest. Returns the ticket."""
    t, encoding = transport_named(transport), compute_named(compute).encoding("dispatch")
    tokens = encoding.payloads(num_received, x.shape[1], x.dtype, x.device)
    groups = [
        [routes.new_empty((num_received, routes.shape[1]))],
        [*tokens, scores.new_empty((num_received, scores.shape[1]))],
    ]
    n = len(tokens)

    def write(outs: list[Tensor], owns: list) -> None:
        write_scatter(routes, home_index, outs[0], owns[0])
        encoding.scatter(x, home_index, outs[1 : 1 + n], owns[1 : 1 + n])
        write_scatter(scores, home_index, outs[1 + n], owns[1 + n])

    # Slots for the layer's largest transfer, so that none of the four grows them: the dispatch, or its gradient
    # (input and routing-weight gradient rows), which is larger when the dispatch's encoding is narrower.
    grad_rows = [x.new_empty((1, x.shape[1])), scores.new_empty((1, scores.shape[1]))]
    row_bytes = max(_row_bytes([p for group in groups for p in group]), _row_bytes(grad_rows))
    reserve = t.world * x.shape[0] * row_bytes
    return t.start(splits(host, t.rank, to_experts=True), groups, write, reserve)


@dispatch.register_fake
def _(x, scores, routes, home_index, host, transport, compute, num_received):
    return ticket_fake()


@torch.library.custom_op("prime_rl_moe::dispatch_backward", mutates_args=())
def dispatch_backward(
    grad_ticket: Tensor, home_index: Tensor, transport: str, cols: int, score_cols: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """The gradients of the dispatched tokens and of their routing weights: each token's sum over its home slots of
    the rows the dispatch's gradient (``grad_ticket``, from `up`'s backward) returned."""
    grad_rows, grad_scores = transport_named(transport).wait(grad_ticket)
    tokens = home_index.shape[0]
    grad_x = grad_rows.new_empty((tokens, cols))
    grad_s = grad_scores.new_empty((tokens, score_cols))
    write_sum(grad_rows, home_index, grad_x)
    write_sum(grad_scores, home_index, grad_s)
    return grad_x, grad_s


@dispatch_backward.register_fake
def _(grad_ticket, home_index, transport, cols, score_cols, dtype):
    tokens = home_index.shape[0]
    return (
        home_index.new_empty((tokens, cols), dtype=dtype),
        home_index.new_empty((tokens, score_cols), dtype=torch.float32),
    )


def _dispatch_setup_context(ctx, inputs, output) -> None:
    x, scores, routes, home_index, host, transport, compute, num_received = inputs
    if scores.dtype != torch.float32:
        raise ValueError(f"the gathered dispatch sends fp32 routing weights, not {scores.dtype}")
    ctx.save_for_backward(home_index)
    ctx.transport, ctx.cols, ctx.score_cols, ctx.dtype = transport, x.shape[1], scores.shape[1], x.dtype


def _dispatch_autograd(ctx, grad_ticket: Tensor):
    (home_index,) = ctx.saved_tensors
    grad_x, grad_scores = dispatch_backward(grad_ticket, home_index, ctx.transport, ctx.cols, ctx.score_cols, ctx.dtype)
    return grad_x, grad_scores, *([None] * 6)


dispatch.register_autograd(_dispatch_autograd, setup_context=_dispatch_setup_context)


@torch.library.custom_op("prime_rl_moe::dispatch_routes", mutates_args=())
def dispatch_routes(ticket: Tensor, transport: str, num_received: int, top_k: int, device: torch.device) -> Tensor:
    """The dispatch's received travelling routes (``[received tokens, top_k]`` int32), as soon as they have arrived."""
    (routes,) = transport_named(transport).peek(ticket, 0)
    return routes


@dispatch_routes.register_fake
def _(ticket, transport, num_received, top_k, device):
    return torch.empty((num_received, top_k), dtype=torch.int32, device=device)


# ----------------------------------------------------------------------------------------------------------------- up


@torch.library.custom_op("prime_rl_moe::up", mutates_args=())
def up(
    ticket: Tensor,
    w_up: list[Tensor],
    w_up_link: Tensor,
    rows: list[Tensor],
    host: Tensor,
    transport: str,
    compute: str,
    num_received: int,
    num_home_rows: int,
    cols: int,
    score_cols: int,
    dtype: torch.dtype,
) -> tuple[list[Tensor], Tensor, list[Tensor], Tensor]:
    """Wait for the dispatch's tokens (``ticket``) and run ``compute.up`` on them: the received tokens (as the
    dispatch encoded them), their routing weights, ``hidden`` and the link ``hidden``'s gradient returns by. Only the
    routing weights and the link carry gradients."""
    received = transport_named(transport).wait(ticket)
    c = compute_named(compute)
    n = len(c.encoding("dispatch").payloads(0, cols, dtype, received[-1].device))
    tokens, scores = list(received[-1 - n : -1]), received[-1]
    return tokens, scores, c.up(tokens, w_up, rows), new_link()


@up.register_fake
def _(ticket, w_up, w_up_link, rows, host, transport, compute, num_received, num_home_rows, cols,
      score_cols, dtype):  # fmt: skip
    c = compute_named(compute)
    tokens = c.encoding("dispatch").payloads(num_received, cols, dtype, w_up[0].device)
    scores = w_up[0].new_empty((num_received, score_cols), dtype=torch.float32)
    return tokens, scores, c.up_fake(tokens, w_up, rows), link_fake()


@torch.library.custom_op("prime_rl_moe::up_backward", mutates_args=())
def up_backward(
    grad_link: Tensor,
    grad_scores: Tensor,
    tokens: list[Tensor],
    w_up: list[Tensor],
    rows: list[Tensor],
    host: Tensor,
    transport: str,
    compute: str,
    num_home_rows: int,
    cols: int,
    dtype: torch.dtype,
    weight_grad: bool,
) -> tuple[Tensor, Tensor]:
    """Start the dispatch's gradient back to the tokens' home ranks: every received token's input gradient
    (``compute.up_backward_input``, written into the send rows) and its routing weights' gradient. Then, while it
    travels, the up weight's gradient (``compute.up_backward_weight``) if ``weight_grad``. Returns the transfer's
    ticket and the weight gradient's link."""
    t, c = transport_named(transport), compute_named(compute)
    grad_hidden = take_over(grad_link)
    received = [
        torch.empty((num_home_rows, cols), dtype=dtype, device=grad_scores.device),
        grad_scores.new_empty((num_home_rows, grad_scores.shape[1])),
    ]

    def write(outs: list[Tensor], owns: list) -> None:
        c.up_backward_input(grad_hidden, tokens, w_up, rows, outs[0], owns[0])
        write_rows(grad_scores, outs[1], owns[1])

    ticket = t.start(splits(host, t.rank, to_experts=False), [received], write)
    if not weight_grad:
        return ticket, link_fake()
    return ticket, hand_over(c.up_backward_weight(grad_hidden, tokens, w_up, rows))


@up_backward.register_fake
def _(grad_link, grad_scores, tokens, w_up, rows, host, transport, compute, num_home_rows, cols, dtype,
      weight_grad):  # fmt: skip
    return ticket_fake(), link_fake()


def _up_setup_context(ctx, inputs, output) -> None:
    (ticket, w_up, w_up_link, rows, host, transport, compute, num_received, num_home_rows, cols,
     score_cols, dtype) = inputs  # fmt: skip
    tokens, scores, hidden, link = output
    ctx.mark_non_differentiable(*tokens, *hidden)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*tokens, *w_up, *rows, host)
    ctx.sizes = (len(tokens), len(w_up), len(rows))
    ctx.weight_grad = w_up_link.requires_grad
    ctx.args = (transport, compute, num_home_rows, cols, dtype)
    ctx.num_received, ctx.score_cols = num_received, score_cols


def _up_autograd(ctx, _grad_tokens, grad_scores, _grad_hidden, grad_link):
    saved = list(ctx.saved_tensors)
    n_tokens, n_w, n_rows = ctx.sizes
    tokens, saved = saved[:n_tokens], saved[n_tokens:]
    w_up, saved = saved[:n_w], saved[n_w:]
    rows, (host,) = saved[:n_rows], saved[n_rows:]
    if grad_link is None:
        raise RuntimeError("the gathered experts' up-projection got no gradient from their down-projection")
    if grad_scores is None:
        grad_scores = torch.zeros((ctx.num_received, ctx.score_cols), dtype=torch.float32, device=tokens[0].device)
    grad_ticket, w_up_link = up_backward(
        grad_link, grad_scores.contiguous(), tokens, w_up, rows, host, *ctx.args, ctx.weight_grad
    )
    return (
        grad_ticket,
        [None] * n_w,
        w_up_link if ctx.weight_grad else None,
        [None] * n_rows,
        *([None] * 8),
    )


up.register_autograd(_up_autograd, setup_context=_up_setup_context)


# --------------------------------------------------------------------------------------------------------------- down


@torch.library.custom_op("prime_rl_moe::down", mutates_args=())
def down(
    hidden: list[Tensor],
    hidden_link: Tensor,
    w_down: list[Tensor],
    w_down_link: Tensor,
    scores: Tensor,
    rows: list[Tensor],
    host: Tensor,
    transport: str,
    compute: str,
    num_home_rows: int,
    cols: int,
    dtype: torch.dtype,
) -> Tensor:
    """Run ``compute.down`` into the combine's send rows (every received token's routing-weighted sum over its local
    slots) and start the combine back to the tokens' home ranks. Returns the ticket."""
    t, c = transport_named(transport), compute_named(compute)
    received = [torch.empty((num_home_rows, cols), dtype=dtype, device=scores.device)]

    def write(outs: list[Tensor], owns: list) -> None:
        c.down(hidden, w_down, scores, rows, outs[0], owns[0])

    return t.start(splits(host, t.rank, to_experts=False), [received], write)


@down.register_fake
def _(hidden, hidden_link, w_down, w_down_link, scores, rows, host, transport, compute, num_home_rows,
      cols, dtype):  # fmt: skip
    return ticket_fake()


@torch.library.custom_op("prime_rl_moe::down_backward", mutates_args=())
def down_backward(
    grad_ticket: Tensor,
    hidden: list[Tensor],
    w_down: list[Tensor],
    scores: Tensor,
    rows: list[Tensor],
    transport: str,
    compute: str,
    weight_grad: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Wait for the combine's gradient (``grad_ticket``, from `combine`'s backward) and run ``compute.down_backward``:
    the links of ``hidden``'s gradient and of the down weight's (if ``weight_grad``), and the routing weights'
    gradient. Taking ``hidden`` puts the wait after an activation checkpointing replay of `up`, which then runs while
    the rows travel."""
    grad_out = list(transport_named(transport).wait(grad_ticket))
    grad_hidden, grad_w, grad_scores = compute_named(compute).down_backward(grad_out, hidden, w_down, scores, rows)
    return hand_over(grad_hidden), hand_over(grad_w) if weight_grad else link_fake(), grad_scores


@down_backward.register_fake
def _(grad_ticket, hidden, w_down, scores, rows, transport, compute, weight_grad):
    return link_fake(), link_fake(), torch.empty_like(scores)


def _down_setup_context(ctx, inputs, output) -> None:
    (hidden, hidden_link, w_down, w_down_link, scores, rows, host, transport, compute, num_home_rows, cols,
     dtype) = inputs  # fmt: skip
    saved_hidden = compute_named(compute).saved_hidden(hidden)
    ctx.save_for_backward(*saved_hidden, *w_down, scores, *rows)
    ctx.sizes = (len(hidden), len(saved_hidden), len(w_down), len(rows))
    ctx.weight_grad = w_down_link.requires_grad
    ctx.transport, ctx.compute = transport, compute


def _down_autograd(ctx, grad_ticket: Tensor):
    saved = list(ctx.saved_tensors)
    n_hidden, n_saved, n_w, n_rows = ctx.sizes
    hidden, saved = saved[:n_saved], saved[n_saved:]
    w_down, saved = saved[:n_w], saved[n_w:]
    scores, rows = saved[0], saved[1:]
    hidden_link, w_down_link, grad_scores = down_backward(
        grad_ticket, hidden, w_down, scores, rows, ctx.transport, ctx.compute, ctx.weight_grad
    )
    return (
        [None] * n_hidden,
        hidden_link,
        [None] * n_w,
        w_down_link if ctx.weight_grad else None,
        grad_scores,
        [None] * n_rows,
        *([None] * 6),
    )


down.register_autograd(_down_autograd, setup_context=_down_setup_context)


# ------------------------------------------------------------------------------------------------------------ combine


@torch.library.custom_op("prime_rl_moe::combine", mutates_args=())
def combine(
    ticket: Tensor,
    dispatch_ticket: Tensor,
    home_index: Tensor,
    host: Tensor,
    transport: str,
    compute: str,
    num_received: int,
    cols: int,
    dtype: torch.dtype,
) -> Tensor:
    """Wait for the combine (``ticket``) and sum every token's rows from the ranks it was sent to over its home
    slots. ``dispatch_ticket`` (the layer's dispatch) is not read: the backward takes it so that activation
    checkpointing replays the dispatch before the backward starts, where its rows travel beside the backward of the
    layers' work after the experts, instead of right before the replayed `up`."""
    (partials,) = transport_named(transport).wait(ticket)
    out = partials.new_empty((home_index.shape[0], cols))
    write_sum(partials, home_index, out)
    return out


@combine.register_fake
def _(ticket, dispatch_ticket, home_index, host, transport, compute, num_received, cols, dtype):
    return home_index.new_empty((home_index.shape[0], cols), dtype=dtype)


@torch.library.custom_op("prime_rl_moe::combine_backward", mutates_args=())
def combine_backward(
    grad: Tensor,
    dispatch_ticket: Tensor,
    home_index: Tensor,
    host: Tensor,
    transport: str,
    compute: str,
    num_received: int,
) -> Tensor:
    """Start the combine's gradient back to the experts' ranks: every token's gradient scattered to its home slots'
    rows, encoded as ``compute.encoding("combine_grad")``. Returns the ticket (`down`'s backward waits for it)."""
    t, encoding = transport_named(transport), compute_named(compute).encoding("combine_grad")
    received = encoding.payloads(num_received, grad.shape[1], grad.dtype, grad.device)

    def write(outs: list[Tensor], owns: list) -> None:
        encoding.scatter(grad, home_index, outs, owns)

    return t.start(splits(host, t.rank, to_experts=True), [received], write)


@combine_backward.register_fake
def _(grad, dispatch_ticket, home_index, host, transport, compute, num_received):
    return ticket_fake()


def _combine_setup_context(ctx, inputs, output) -> None:
    ticket, dispatch_ticket, home_index, host, transport, compute, num_received, cols, dtype = inputs
    ctx.save_for_backward(dispatch_ticket, home_index, host)
    ctx.args = (transport, compute, num_received)


def _combine_autograd(ctx, grad: Tensor):
    dispatch_ticket, home_index, host = ctx.saved_tensors
    grad_ticket = combine_backward(grad.contiguous(), dispatch_ticket, home_index, host, *ctx.args)
    # No gradient for the dispatch's ticket: its reverse transfer is `up`'s backward's.
    return grad_ticket, *([None] * 8)


combine.register_autograd(_combine_autograd, setup_context=_combine_setup_context)
