"""The fused per-rank dispatch (``model.moe.dispatch.fused``): `PerRankTorchTokenDispatcher` with its indices built
without sorting the routes on the receiving rank and its rows moved by the slot-map ops, one pass per direction, and
its single-rank counterpart without expert parallelism."""

from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.collectives import all_to_all_counts, all_to_all_single
from prime_rl.trainer.distributed.host_copy import host_copy_start, host_copy_wait
from prime_rl.trainer.distributed.per_rank.ops import SlotMap, scatter_slots, sum_slots
from prime_rl.trainer.distributed.token_dispatcher import PerRankTorchTokenDispatcher, TokenDispatcherBase


@dataclass(frozen=True)
class FusedDispatchState:
    input_splits: Tensor
    output_splits: Tensor
    home: SlotMap
    expert: SlotMap
    expert_weights: Tensor | None
    host_aligned_rows_per_expert: Tensor


@dataclass(frozen=True)
class ReceivedTokens:
    """What the fused per-rank dispatch's all-to-alls deliver: the received tokens and their routing weights (per slot),
    the home and expert slot maps, the split sizes and the expert input's rows per local expert (on the device and on
    the host)."""

    input_splits: Tensor
    output_splits: Tensor
    home: SlotMap
    tokens: Tensor
    scores: Tensor
    expert: SlotMap
    rows_per_expert: Tensor
    host_rows_per_expert: Tensor


@dataclass(frozen=True)
class FusedDispatchPlan:
    """What `FusedPerRankTokenDispatcher.plan` computes from the routing alone: every token's rows in the send buffer,
    its routes as they travel, the counts every rank receives, the expert input's rows per local expert, and the split
    sizes and rows per expert on their way to the host (`host_copy_start`)."""

    home_rows: Tensor
    travelling_routes: Tensor
    received: Tensor
    rows_per_expert: Tensor
    host: Tensor


def route_words(route_ranks: Tensor, selected_experts_indices: Tensor, num_experts: int) -> Tensor:
    """Every route as one int32 word, ``rank * num_experts + expert``, with ``rank`` its rank among the routes to its
    expert (``route_ranks``, below the token count). Raises if a word could pass int32."""
    num_tokens = selected_experts_indices.shape[0]
    if num_tokens * num_experts > torch.iinfo(torch.int32).max:
        raise ValueError(
            f"the per-rank dispatch packs routes into int32 words: {num_tokens} tokens on one rank with "
            f"{num_experts} experts can pass it, use fewer tokens per micro-batch"
        )
    return route_ranks.view_as(selected_experts_indices) * num_experts + selected_experts_indices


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
    order = torch.argsort(keys.to(torch.int32), stable=True)
    ranks = torch.empty_like(keys)
    ranks[order] = torch.arange(keys.numel(), device=keys.device) - (torch.cumsum(counts, dim=0) - counts)[keys[order]]
    return counts, ranks


class FusedPerRankTokenDispatcher(PerRankTorchTokenDispatcher):
    """``token_copies = "per_rank"`` with the slot-map kernels. Home slots: token t's slot r owns its row in the send
    buffer to rank r, so the send buffer is a scatter of the tokens and the final combine a sum over their slots.
    Expert slots: received token q's slot k owns the expert-input row of its k-th selected expert if that expert is
    local, so the routing weights are read by slot. Every route travels as ``rank * num_experts + expert`` (int32), with
    its rank among the sending rank's routes to the same expert, in token order; the receiving rank places it in its
    expert's group after the routes from lower ranks, the same order as the reference `PerRankTorchTokenDispatcher`.

    With ``async_counts``, `plan` computes the counts and starts their copy to the host before the experts' input
    exists, and the dispatch waits for that copy alone (`host_copy_wait`): the work queued in between (the experts'
    input projection, the shared expert) runs while the host waits, so the GPU still has work queued when the host
    resumes."""

    # The expert input's rows: aligned groups, or each local expert's routes back to back.
    packed_rows = False

    def __init__(
        self, num_experts: int, top_k: int, token_group_alignment: int, group, async_counts: bool = False
    ) -> None:
        super().__init__(num_experts, top_k, token_group_alignment, group)
        self.async_counts = async_counts

    def plan(self, selected_experts_indices: Tensor) -> FusedDispatchPlan | None:
        if not self.async_counts:
            return None
        *counts, host = self._counts(selected_experts_indices, self.packed_rows)
        return FusedDispatchPlan(*counts, host_copy_start(host))

    def dispatch_planned(
        self, plan: FusedDispatchPlan, x: Tensor, top_scores: Tensor, *, score_before_experts: bool
    ) -> tuple[Tensor, Tensor, FusedDispatchState]:
        return self._dispatch(self._receive(x, top_scores, None, plan=plan), score_before_experts)

    def dispatch(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        *,
        score_before_experts: bool,
    ) -> tuple[Tensor, Tensor, FusedDispatchState]:
        return self._dispatch(self._receive(x, top_scores, selected_experts_indices), score_before_experts)

    def _dispatch(
        self, received: "ReceivedTokens", score_before_experts: bool
    ) -> tuple[Tensor, Tensor, FusedDispatchState]:
        routed_input = scatter_slots(
            received.tokens, received.expert, received.scores if score_before_experts else None
        )
        state = FusedDispatchState(
            input_splits=received.input_splits,
            output_splits=received.output_splits,
            home=received.home,
            expert=received.expert,
            expert_weights=None if score_before_experts else received.scores,
            host_aligned_rows_per_expert=received.host_rows_per_expert,
        )
        return routed_input, received.rows_per_expert.to(torch.int32), state

    def _counts(self, selected_experts_indices: Tensor, packed: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """The send-buffer rows, the travelling routes, the received counts, the expert input's rows per local expert
        (aligned groups or, with ``packed``, each local expert's routes back to back), and the split sizes with the rows
        per expert in one tensor for the host."""
        ranks, num_experts = self.group.size(), self.num_experts
        experts_per_rank, alignment = num_experts // ranks, self.token_group_alignment
        num_tokens = selected_experts_indices.shape[0]
        with torch.no_grad():
            sends = torch.zeros((num_tokens, ranks), dtype=torch.bool, device=selected_experts_indices.device)
            sends.scatter_(1, selected_experts_indices // experts_per_rank, True)
            pairs, home_rows = _send_buffer_rows(sends)
            routes_per_expert, route_ranks = _rank_by_key(selected_experts_indices.view(-1), num_experts)
            travelling_routes = route_words(route_ranks, selected_experts_indices, num_experts)
            # Per destination rank: the pairs sent there, then the routes per local expert.
            counts = torch.cat((pairs.unsqueeze(1), routes_per_expert.view(ranks, experts_per_rank)), dim=1)
            received = all_to_all_counts(counts.reshape(-1), self.group).view(counts.shape)
            routes_per_local_expert = received[:, 1:].sum(dim=0)
            if packed:
                rows_per_expert = routes_per_local_expert
            else:
                rows_per_expert = ((routes_per_local_expert + alignment - 1) // alignment).clamp(min=1) * alignment
            # One transfer: the split sizes and the expert input's rows per local expert.
            host = torch.cat((pairs, received[:, 0], rows_per_expert))
        return home_rows, travelling_routes, received, rows_per_expert, host

    def _receive(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor | None,
        *,
        packed: bool = False,
        plan: FusedDispatchPlan | None = None,
    ) -> ReceivedTokens:
        """Sends the tokens with their routing and lays out the received routes' expert-input rows: aligned groups or,
        with ``packed``, each local expert's routes back to back. With ``plan`` (`plan`), the counts are the plan's."""
        if plan is None:
            home_rows, travelling_routes, received, rows_per_expert, host = self._counts(
                selected_experts_indices, packed
            )
            host = host.cpu()
        else:
            home_rows, travelling_routes, received, rows_per_expert = (
                plan.home_rows,
                plan.travelling_routes,
                plan.received,
                plan.rows_per_expert,
            )
            host = host_copy_wait(plan.host)
        ranks = self.group.size()
        input_splits, output_splits, host_rows_per_expert = host[:ranks], host[ranks : 2 * ranks], host[2 * ranks :]
        num_received = int(output_splits.sum())

        home = SlotMap(home_rows, int(input_splits.sum()))
        tokens_send = scatter_slots(x, home)
        scores_send = scatter_slots(top_scores, home)
        received_tokens = all_to_all_single(tokens_send, output_splits, input_splits, self.group, num_received)
        received_scores = all_to_all_single(scores_send, output_splits, input_splits, self.group, num_received)
        with torch.no_grad():
            routes_send = scatter_slots(travelling_routes.to(torch.int32), home)
            received_routes = all_to_all_single(routes_send, output_splits, input_splits, self.group, num_received)
            expert = self._expert_slots(received_routes, received, rows_per_expert, int(host_rows_per_expert.sum()))
        return ReceivedTokens(
            input_splits=input_splits,
            output_splits=output_splits,
            home=home,
            tokens=received_tokens,
            scores=received_scores,
            expert=expert,
            rows_per_expert=rows_per_expert,
            host_rows_per_expert=host_rows_per_expert,
        )

    def _expert_slots(
        self, received_routes: Tensor, received_counts: Tensor, rows_per_expert: Tensor, num_rows: int
    ) -> SlotMap:
        """Every received route's row in the expert input: its expert's first row, plus the routes to that expert
        from lower source ranks, plus its rank among its source's routes to the expert. The rows of a group after its
        routes (alignment) are padding."""
        experts_per_rank, alignment = self.num_experts // self.group.size(), self.token_group_alignment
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
        offset = routes_from.sum(dim=0).unsqueeze(1) + torch.arange(alignment, device=device)
        padding = torch.where(offset < rows_per_expert.unsqueeze(1), group_start.unsqueeze(1) + offset, -1)
        index = torch.where(local, rows, -1).to(torch.int32)
        return SlotMap(index, num_rows, padding.view(-1).to(torch.int32))

    def combine(self, routed_output: Tensor, state: FusedDispatchState) -> Tensor:
        # Per received token: the weighted sum of its outputs from this rank's experts.
        partial = sum_slots(routed_output, state.expert, state.expert_weights)
        partial = all_to_all_single(partial, state.input_splits, state.output_splits, self.group, state.home.num_rows)
        return sum_slots(partial, state.home)


@dataclass(frozen=True)
class FusedLocalDispatchState:
    expert: SlotMap
    expert_weights: Tensor | None


class FusedLocalTokenDispatcher(TokenDispatcherBase[FusedLocalDispatchState]):
    """Dispatch without expert parallelism through the slot-map ops: token t's slot k owns the expert-input row of its
    k-th selected expert, so the expert input is one scatter of the tokens and the combine one weighted sum over each
    token's slots, accumulated in fp32. The groups are aligned and in expert order with each expert's routes in token
    order, as `LocalTokenDispatcher` lays them out. The expert input has a static number of rows (every route plus the
    most padding the alignment can add), so no count reaches the host; the rows after the last group are zero like the
    alignment padding, in the input and in its gradient, for expert computes that do not stop at the last group."""

    def __init__(self, num_experts: int, top_k: int, token_group_alignment: int) -> None:
        super().__init__(num_experts, token_group_alignment)
        self.top_k = top_k

    def dispatch(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        *,
        score_before_experts: bool,
    ) -> tuple[Tensor, Tensor, FusedLocalDispatchState]:
        num_experts, alignment = self.num_experts, self.token_group_alignment
        with torch.no_grad():
            routes_per_expert, route_ranks = _rank_by_key(selected_experts_indices.view(-1), num_experts)
            aligned_counts = ((routes_per_expert + alignment - 1) // alignment).clamp(min=1) * alignment
            group_start = torch.cumsum(aligned_counts, dim=0) - aligned_counts
            rows = group_start[selected_experts_indices] + route_ranks.view_as(selected_experts_indices)
            offset = routes_per_expert.unsqueeze(1) + torch.arange(alignment, device=x.device)
            padding = torch.where(offset < aligned_counts.unsqueeze(1), group_start.unsqueeze(1) + offset, -1)
            num_rows = selected_experts_indices.numel() + num_experts * alignment
            num_rows = (num_rows + alignment - 1) // alignment * alignment
            # At most num_experts * alignment rows follow the last group.
            trailing = aligned_counts.sum() + torch.arange(num_experts * alignment, device=x.device)
            trailing = torch.where(trailing < num_rows, trailing, -1)
            padding = torch.cat((padding.view(-1), trailing)).to(torch.int32)
            expert = SlotMap(rows.to(torch.int32), num_rows, padding)
        routed_input = scatter_slots(x, expert, top_scores if score_before_experts else None)
        state = FusedLocalDispatchState(expert=expert, expert_weights=None if score_before_experts else top_scores)
        return routed_input, aligned_counts.to(torch.int32), state

    def combine(self, routed_output: Tensor, state: FusedLocalDispatchState) -> Tensor:
        return sum_slots(routed_output, state.expert, state.expert_weights)
