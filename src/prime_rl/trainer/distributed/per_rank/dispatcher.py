"""The fused-gather dispatchers: every token is sent once to each rank that holds one of its experts (not once per
expert), and the expert compute (`fused_gather.FusedGatherExpertCompute`) reads the received tokens in place through
the grouped rows' maps (`FusedGatherRoutes`). The rows move through the slot-map ops, one pass per direction, and the
expert compute returns every received token's weighted sum, so the combine is one all-to-all and one sum."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.collectives import all_to_all_counts, all_to_all_single
from prime_rl.trainer.distributed.host_copy import host_copy_start, host_copy_wait
from prime_rl.trainer.distributed.per_rank.ops import SlotMap, scatter_slots, sum_slots
from prime_rl.trainer.distributed.token_dispatcher import ExpertFunction, stable_argsort


@dataclass(frozen=True)
class FusedDispatchPlan:
    """What `FusedGatherPerRankTokenDispatcher.plan` computes from the routing alone: every token's rows in the send
    buffer, its routes as they travel, the counts every rank receives, the expert input's rows per local expert, and
    the split sizes and rows per expert on their way to the host (`host_copy_start`)."""

    home_rows: Tensor
    travelling_routes: Tensor
    received: Tensor
    rows_per_expert: Tensor
    host: Tensor


@dataclass(frozen=True)
class ReceivedTokens:
    """What the dispatch's all-to-alls deliver: the received tokens and their routing weights (per slot), the home and
    expert slot maps, the split sizes and the expert input's rows per local expert."""

    input_splits: Tensor
    output_splits: Tensor
    home: SlotMap
    tokens: Tensor
    scores: Tensor
    expert: SlotMap
    rows_per_expert: Tensor


def _send_buffer_rows(sends: Tensor) -> tuple[Tensor, Tensor]:
    """The pairs per destination rank (``[ranks]``) and every token's row in the send buffer per destination rank, -1
    where it is not sent (int32, ``[tokens, ranks]``). The send buffer is rank-major, with the tokens in order within a
    rank."""
    pairs = sends.sum(dim=0)
    first_row = torch.cumsum(pairs, dim=0) - pairs
    return pairs, torch.where(sends, torch.cumsum(sends, dim=0) - 1 + first_row, -1).to(torch.int32)


def _rank_by_key(keys: Tensor, num_keys: int) -> tuple[Tensor, Tensor]:
    """The count of every key (``[num_keys]``) and each entry's rank among the entries with its key, in order (a stable
    sort)."""
    # histc has a static output size; bincount's depends on the largest key.
    counts = torch.histc(keys.float(), bins=num_keys, min=0, max=num_keys).to(torch.int64)
    order = stable_argsort(keys.to(torch.int32))
    ranks = torch.empty_like(keys)
    ranks[order] = torch.arange(keys.numel(), device=keys.device) - (torch.cumsum(counts, dim=0) - counts)[keys[order]]
    return counts, ranks


@dataclass(frozen=True)
class FusedGatherRoutes:
    """The grouped rows of a fused-gather dispatch: the slot map ``[S, W]`` of their rows (-1: no local expert), every
    row's token and flat slot, and the rows of each local expert (``cu_seqlens``)."""

    slots: Tensor
    token_of_row: Tensor
    slot_of_row: Tensor
    cu_seqlens: Tensor

    def as_args(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.slots, self.token_of_row, self.slot_of_row, self.cu_seqlens


def fused_gather_routes(slots: Tensor, rows_per_expert: Tensor, num_rows: int) -> FusedGatherRoutes:
    """The grouped rows' maps from the slot map ``slots`` (``[S, W]``, the row of every slot or -1) of ``num_rows``
    packed rows, ``rows_per_expert`` of them per local expert."""
    flat = slots.reshape(-1)
    # Slots without a row all write the extra entry, which is dropped.
    slot_of_row = torch.empty(num_rows + 1, dtype=torch.int64, device=slots.device)
    slot_of_row[torch.where(flat >= 0, flat.long(), num_rows)] = torch.arange(flat.numel(), device=slots.device)
    slot_of_row = slot_of_row[:num_rows]
    cu_seqlens = torch.cat((rows_per_expert.new_zeros(1), torch.cumsum(rows_per_expert, dim=0))).to(torch.int32)
    return FusedGatherRoutes(slots, (slot_of_row // slots.shape[1]).to(torch.int32), slot_of_row, cu_seqlens)


def _check_scores_after_experts(score_before_experts: bool) -> None:
    if score_before_experts:
        raise ValueError("The fused-gather experts apply the routing weights after the experts (score_before_experts).")


class FusedGatherLocalTokenDispatcher:
    """The fused-gather experts without expert parallelism: token t's slot k owns the row of its k-th selected
    expert, rows packed by expert with each expert's routes in token order. The expert compute returns the weighted
    sum per token: there is no separate combine, and no count reaches the host."""

    overlaps_shared_expert = False

    def __init__(self, num_experts: int, top_k: int) -> None:
        self.num_experts = num_experts
        self.top_k = top_k

    def plan(self, selected_experts_indices: Tensor) -> None:
        return None

    def run(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        experts: ExpertFunction,
        *,
        score_before_experts: bool,
        plan: None = None,
    ) -> Tensor:
        _check_scores_after_experts(score_before_experts)
        with torch.no_grad():
            routes_per_expert, route_ranks = _rank_by_key(selected_experts_indices.reshape(-1), self.num_experts)
            group_start = torch.cumsum(routes_per_expert, dim=0) - routes_per_expert
            slots = (group_start[selected_experts_indices] + route_ranks.view_as(selected_experts_indices)).to(
                torch.int32
            )
            routes = fused_gather_routes(slots, routes_per_expert, selected_experts_indices.numel())
        return experts(x, top_scores, *routes.as_args())


class FusedGatherPerRankTokenDispatcher:
    """The fused-gather dispatch over NCCL all-to-alls. Home slots: token t's slot r owns its row in the send buffer to
    rank r, so the send buffer is a scatter of the tokens and the final combine a sum over their slots. Expert slots:
    received token q's slot k owns the expert-input row of its k-th selected expert if that expert is local, so the
    routing weights are read by slot. Every route travels as ``rank * num_experts + expert`` (int32), with its rank
    among the sending rank's routes to the same expert, in token order; the receiving rank places it in its expert's
    rows after the routes from lower ranks.

    `plan` computes the counts and starts their copy to the host before the experts' input exists, and the dispatch
    waits for that copy alone (`host_copy_wait`), not for everything queued before it. `run` queues ``between`` (the
    shared expert) after the experts and before the combine, where the copy-engine dispatch runs it beside the
    combine's transfer, so that both dispatches compute the same sums in the same order."""

    overlaps_shared_expert = True

    def __init__(self, num_experts: int, top_k: int, group) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.group = group

    def plan(self, selected_experts_indices: Tensor) -> FusedDispatchPlan:
        *counts, host = self._counts(selected_experts_indices)
        return FusedDispatchPlan(*counts, host_copy_start(host))

    def _counts(
        self, selected_experts_indices: Tensor, with_matrix: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """The send-buffer rows, the travelling routes, the received counts (``[ranks, 1 + experts per rank]``), the
        expert input's rows per local expert, and the split sizes with the rows per expert in one tensor for the host.
        With ``with_matrix``, the host tensor ends with every rank's rows per destination rank (``[source,
        destination]``)."""
        ranks, num_experts = self.group.size(), self.num_experts
        experts_per_rank = num_experts // ranks
        num_tokens = selected_experts_indices.shape[0]
        selected_experts_indices = selected_experts_indices.contiguous()
        with torch.no_grad():
            sends = torch.zeros((num_tokens, ranks), dtype=torch.bool, device=selected_experts_indices.device)
            sends.scatter_(1, selected_experts_indices // experts_per_rank, True)
            pairs, home_rows = _send_buffer_rows(sends)
            routes_per_expert, route_ranks = _rank_by_key(selected_experts_indices.reshape(-1), num_experts)
            travelling_routes = route_ranks.view_as(selected_experts_indices) * num_experts + selected_experts_indices
            # Per destination rank: the pairs sent there, the routes per local expert and, with the matrix, this rank's
            # pairs to every rank (so that every rank receives every rank's row of the matrix).
            columns = [pairs.unsqueeze(1), routes_per_expert.view(ranks, experts_per_rank)]
            if with_matrix:
                columns.append(pairs.expand(ranks, ranks))
            counts = torch.cat(columns, dim=1)
            received = all_to_all_counts(counts.reshape(-1), self.group).view(counts.shape)
            matrix = received[:, 1 + experts_per_rank :]
            received = received[:, : 1 + experts_per_rank]
            rows_per_expert = received[:, 1:].sum(dim=0)
            # One transfer: the split sizes and the expert input's rows per local expert.
            host = torch.cat((pairs, received[:, 0], rows_per_expert, matrix.reshape(-1)))
        return home_rows, travelling_routes, received, rows_per_expert, host

    def _receive(self, x: Tensor, top_scores: Tensor, plan: FusedDispatchPlan) -> ReceivedTokens:
        """Sends the tokens with their routing and lays out the received routes' expert-input rows, each local
        expert's routes back to back."""
        host = host_copy_wait(plan.host)
        ranks, experts_per_rank = self.group.size(), self.num_experts // self.group.size()
        input_splits, output_splits = host[:ranks], host[ranks : 2 * ranks]
        num_rows = int(host[2 * ranks : 2 * ranks + experts_per_rank].sum())
        num_received = int(output_splits.sum())

        home = SlotMap(plan.home_rows, int(input_splits.sum()))
        tokens_send = scatter_slots(x, home)
        scores_send = scatter_slots(top_scores, home)
        received_tokens = all_to_all_single(tokens_send, output_splits, input_splits, self.group, num_received)
        received_scores = all_to_all_single(scores_send, output_splits, input_splits, self.group, num_received)
        with torch.no_grad():
            routes_send = scatter_slots(plan.travelling_routes.to(torch.int32), home)
            received_routes = all_to_all_single(routes_send, output_splits, input_splits, self.group, num_received)
            expert = self._expert_slots(received_routes, plan.received, plan.rows_per_expert, num_rows)
        return ReceivedTokens(
            input_splits=input_splits,
            output_splits=output_splits,
            home=home,
            tokens=received_tokens,
            scores=received_scores,
            expert=expert,
            rows_per_expert=plan.rows_per_expert,
        )

    def _expert_slots(
        self, received_routes: Tensor, received_counts: Tensor, rows_per_expert: Tensor, num_rows: int
    ) -> SlotMap:
        """Every received route's row in the expert input: its expert's first row, plus the routes to that expert
        from lower source ranks, plus its rank among its source's routes to the expert."""
        experts_per_rank = self.num_experts // self.group.size()
        routes_from, device = received_counts[:, 1:], received_routes.device
        group_start = torch.cumsum(rows_per_expert, dim=0) - rows_per_expert
        first_row = group_start + torch.cumsum(routes_from, dim=0) - routes_from
        source = torch.searchsorted(
            torch.cumsum(received_counts[:, 0], dim=0),
            torch.arange(received_routes.shape[0], device=device),
            right=True,
        )
        expert = received_routes % self.num_experts - self.group.rank() * experts_per_rank
        local = (expert >= 0) & (expert < experts_per_rank)
        rank_in_source = received_routes // self.num_experts
        rows = first_row[source.unsqueeze(1), expert.clamp(0, experts_per_rank - 1)] + rank_in_source
        return SlotMap(torch.where(local, rows, -1).to(torch.int32), num_rows)

    def run(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        experts: ExpertFunction,
        *,
        score_before_experts: bool,
        plan: FusedDispatchPlan | None = None,
        between: Callable[[], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """The combined routed output and ``between()``'s."""
        _check_scores_after_experts(score_before_experts)
        if plan is None:
            plan = self.plan(selected_experts_indices)
        received = self._receive(x, top_scores, plan)
        with torch.no_grad():
            routes = fused_gather_routes(received.expert.index, received.rows_per_expert, received.expert.num_rows)
        partial = experts(received.tokens, received.scores, *routes.as_args())
        shared = between() if between is not None else None
        partial = all_to_all_single(
            partial, received.input_splits, received.output_splits, self.group, received.home.num_rows
        )
        return sum_slots(partial, received.home), shared
