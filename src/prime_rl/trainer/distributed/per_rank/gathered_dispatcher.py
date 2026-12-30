"""The gathered per-rank dispatch: every token travels once to each rank that holds one of its experts, with its
routing, and the routed experts (`compute.GatheredCompute`) read the received tokens in place; each rank returns one
routing-weighted sum per received token. One dispatcher for every transport (`transport`) and every compute, making
the same calls in the same order (`gathered_ops`):

    forward                                              backward
    dispatch.start(tokens)                               combine_grad.start(grad_out)
    slots = layout(dispatch.routes())                    shared expert backward    (while the combine grad travels)
    hidden = compute.up(dispatch.wait())                 compute.down_backward(combine_grad.wait())
    compute.down(hidden) -> combine send rows            compute.up_backward_input() -> dispatch grad send rows
    combine.start()                                      dispatch_grad.start()
    shared = shared_expert(x)  (while the combine travels) compute.up_backward_weight()  (while the dispatch grad travels)
    out = sum_per_token(combine.wait())                  grad_tokens = sum_per_token(dispatch_grad.wait())

Home slots: token t's slot r owns its row among the rows sent to rank r. Expert slots: received token q's slot k owns
the grouped row of its k-th selected expert if that expert is local. Every route travels as ``rank * num_experts +
expert`` (int32), with its rank among the sending rank's routes to the same expert, in token order; the receiving rank
places it in its expert's rows after the routes from lower ranks, so its rows need no sort. The grouped rows are packed
by local expert (no alignment padding); a compute that needs padding lays them out again (`GatheredCompute.layout`).

`plan` counts the rows and starts their copy to the host before the experts' input exists; the dispatch waits for that
copy alone (`host_copy_wait`), while the GPU runs the work queued in between.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.collectives import all_to_all_counts
from prime_rl.trainer.distributed.host_copy import host_copy_start, host_copy_wait
from prime_rl.trainer.distributed.per_rank import gathered_ops as ops
from prime_rl.trainer.distributed.per_rank.compute import (
    ExpertWeight,
    GatheredCompute,
    GatheredRoutes,
    gathered_routes,
)
from prime_rl.trainer.distributed.per_rank.dispatcher import _rank_by_key, _send_buffer_rows, route_words
from prime_rl.trainer.distributed.per_rank.transport import Transport


@dataclass(frozen=True)
class GatheredPlan:
    """What `GatheredTokenDispatcher.plan` computes from the routing alone: every token's rows in the send buffer, its
    travelling routes, the counts every rank sends here (``[ranks, 1 + experts per rank]``: rows, then routes per
    local expert), the rows per local expert, and the host values on their way (`host_copy_start`): the split matrix,
    then the rows per local expert."""

    home_rows: Tensor
    travelling_routes: Tensor
    received: Tensor
    rows_per_expert: Tensor
    host: Tensor | None


@dataclass(frozen=True)
class StartedDispatch:
    """A started dispatch: its ticket, the send-buffer rows, the split matrix the ops read (`transport.splits`), the
    rows this rank sends and receives, the grouped rows and their count per local expert on the host (None if the
    compute does not read it)."""

    ticket: Tensor
    home_rows: Tensor
    host: Tensor
    num_home_rows: int
    num_received: int
    routes: GatheredRoutes
    host_rows_per_expert: Tensor | None


def expert_slots(
    received_routes: Tensor,
    rows_from: Tensor,
    routes_from: Tensor,
    rows_per_expert: Tensor,
    rank: int,
    num_experts: int,
) -> Tensor:
    """Every received route's grouped row, -1 for routes to other ranks' experts (int32 ``[received, top_k]``): its
    expert's first row, plus the routes to that expert from lower source ranks, plus its rank among its source's routes
    to the expert. ``rows_from[s]`` tokens and ``routes_from[s, e]`` routes per local expert came from rank s, packed
    back to back."""
    ranks, experts_per_rank = routes_from.shape
    device = received_routes.device
    group_start = torch.cumsum(rows_per_expert, dim=0) - rows_per_expert
    first_row = group_start + torch.cumsum(routes_from, dim=0) - routes_from
    position = torch.arange(received_routes.shape[0], device=device)
    source = torch.searchsorted(torch.cumsum(rows_from, dim=0), position, right=True)
    expert = received_routes % num_experts - rank * experts_per_rank
    local = (expert >= 0) & (expert < experts_per_rank)
    rank_in_source = received_routes // num_experts
    rows = first_row[source.unsqueeze(1), expert.clamp(0, experts_per_rank - 1)] + rank_in_source
    return torch.where(local, rows, -1).to(torch.int32)


class GatheredTokenDispatcher:
    """The gathered per-rank dispatch over ``transport`` with the routed experts of ``compute`` (see the module
    docstring). ``group`` is the expert-parallel group, None without expert parallelism. `run` queues ``between`` (the
    shared expert) while the combine's rows travel."""

    overlaps_shared_expert = True

    def __init__(self, num_experts: int, top_k: int, group, transport: Transport, compute: GatheredCompute) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.group = group
        self.transport = transport
        self.compute = compute
        self.ranks = 1 if group is None else group.size()
        self.rank = 0 if group is None else group.rank()

    def plan(self, selected_experts_indices: Tensor) -> GatheredPlan:
        ranks, num_experts = self.ranks, self.num_experts
        experts_per_rank = num_experts // ranks
        num_tokens = selected_experts_indices.shape[0]
        with torch.no_grad():
            sends = torch.zeros((num_tokens, ranks), dtype=torch.bool, device=selected_experts_indices.device)
            sends.scatter_(1, selected_experts_indices // experts_per_rank, True)
            pairs, home_rows = _send_buffer_rows(sends)
            routes_per_expert, route_ranks = _rank_by_key(selected_experts_indices.view(-1), num_experts)
            travelling_routes = route_words(route_ranks, selected_experts_indices, num_experts).to(torch.int32)
            if self.group is None:
                received = torch.cat((pairs.unsqueeze(1), routes_per_expert.unsqueeze(0)), dim=1)
                rows_per_expert = routes_per_expert
                # One rank sends every token to itself, once: nothing to count on the host but the experts' rows.
                host = host_copy_start(rows_per_expert) if self.compute.needs_host_rows else None
                return GatheredPlan(home_rows, travelling_routes, received, rows_per_expert, host)
            # Per destination rank: the pairs sent there, the routes per local expert, then this rank's pairs to every
            # rank (so that every rank receives the whole split matrix).
            counts = torch.cat(
                (pairs.unsqueeze(1), routes_per_expert.view(ranks, experts_per_rank), pairs.expand(ranks, ranks)), dim=1
            )
            received = all_to_all_counts(counts.reshape(-1), self.group).view(counts.shape)
            matrix = received[:, 1 + experts_per_rank :]
            received = received[:, : 1 + experts_per_rank]
            rows_per_expert = received[:, 1:].sum(dim=0)
            host = host_copy_start(torch.cat((matrix.reshape(-1), rows_per_expert)))
        return GatheredPlan(home_rows, travelling_routes, received, rows_per_expert, host)

    def start_dispatch(self, x: Tensor, top_scores: Tensor, plan: GatheredPlan) -> StartedDispatch:
        """Start the dispatch of ``x`` and its routing weights and lay out the grouped rows from the received
        routes, which arrive first."""
        ranks, name = self.ranks, self.transport.name
        if self.group is None:
            num_tokens = x.shape[0]
            host_rows = None if plan.host is None else host_copy_wait(plan.host)
            # One rank has no split matrix (`transport.splits`), and every route is to a local expert.
            host, num_home_rows, num_received = torch.empty(0, dtype=torch.int64), num_tokens, num_tokens
            num_rows = plan.travelling_routes.numel()
        else:
            host_values = host_copy_wait(plan.host)
            host = host_values[: ranks * ranks].view(ranks, ranks)
            host_rows = host_values[ranks * ranks :]
            num_home_rows = int(host[self.rank].sum())
            num_received = int(host[:, self.rank].sum())
            num_rows = int(host_rows.sum())
        ticket = ops.dispatch(
            x, top_scores.float(), plan.travelling_routes, plan.home_rows, host, name, self.compute.name,
            num_received,
        )  # fmt: skip
        received_routes = ops.dispatch_routes(ticket, name, num_received, self.top_k, x.device)
        with torch.no_grad():
            slots = expert_slots(
                received_routes,
                plan.received[:, 0],
                plan.received[:, 1:],
                plan.rows_per_expert,
                self.rank,
                self.num_experts,
            )
            routes = gathered_routes(slots, plan.rows_per_expert, num_rows)
        host_rows = host_rows if self.compute.needs_host_rows else None
        return StartedDispatch(ticket, plan.home_rows, host, num_home_rows, num_received, routes, host_rows)

    def dispatch_experts(
        self, x: Tensor, top_scores: Tensor, plan: GatheredPlan, w_up: ExpertWeight, w_down: ExpertWeight
    ) -> tuple[StartedDispatch, list[Tensor]]:
        """Start the dispatch and lay out the grouped rows the compute reads (its ``rows``)."""
        started = self.start_dispatch(x, top_scores, plan)
        with torch.no_grad():
            rows = self.compute.layout(started.routes, started.host_rows_per_expert)
        return started, rows

    def run(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        experts,
        *,
        score_before_experts: bool,
        plan: GatheredPlan | None = None,
        between: Callable[[], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """The combined routed output and ``between()``'s, which runs while the combine's rows travel. ``experts`` is
        the layer's `GroupedExperts`, whose weights the compute reads."""
        if score_before_experts:
            raise ValueError("The gathered experts apply the routing weights after the experts (score_before_experts).")
        compute, name = self.compute, self.transport.name
        w_up, w_down = compute.weights(experts)
        if plan is None:
            plan = self.plan(selected_experts_indices)
        started, rows = self.dispatch_experts(x, top_scores, plan, w_up, w_down)
        host, cols = started.host, x.shape[1]
        _tokens, scores, hidden, hidden_link = ops.up(
            started.ticket, w_up.operands, w_up.link, rows, host, name, compute.name, started.num_received,
            started.num_home_rows, cols, top_scores.shape[1], x.dtype,
        )  # fmt: skip
        ticket = ops.down(
            hidden, hidden_link, w_down.operands, w_down.link, scores, rows, host, name, compute.name,
            started.num_home_rows, cols, x.dtype,
        )  # fmt: skip
        shared = between() if between is not None else None
        out = ops.combine(
            ticket, started.ticket, started.home_rows, host, name, compute.name, started.num_received, cols,
            x.dtype,
        )  # fmt: skip
        return out, shared
