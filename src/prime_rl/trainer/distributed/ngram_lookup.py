from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from prime_rl.trainer.distributed.engram_kernels import (
    chunked_segmented_reduce_triton,
    fast_deduplicate_sorted,
    gather_rows_triton,
)


def count_ids_per_rank(sorted_ids: Int[Tensor, "ids"], rows_per_rank: int, num_ranks: int) -> Int[Tensor, "ranks"]:
    """How many of `sorted_ids` fall in each rank's rows [rank * rows_per_rank, (rank + 1) * rows_per_rank)."""
    first_rows = torch.arange(num_ranks + 1, device=sorted_ids.device) * rows_per_rank
    return torch.searchsorted(sorted_ids, first_rows).diff()


class NGramLookup[PlanT, RowsT](Protocol):
    """Looks rows of a table up in three phases, so a model can start every table's lookup before its first layer:

    - `plan`, once for all tables of a forward: what each table's ids need (for a row-sharded mesh, one host sync,
      and the ids on their way to their rows' owners);
    - `send`, inside each table's own forward (where FSDP's hooks see the weight): start the table's lookup,
      returning the rows in flight;
    - `receive`, at the layer that reads the rows: wait for them, in the ids' order.
    """

    def plan(self, num_rows: Sequence[int], ids: Sequence[Tensor]) -> list[PlanT]: ...

    def send(self, weight: Tensor, plan: PlanT) -> RowsT: ...

    def receive(self, rows: RowsT, plan: PlanT) -> Tensor: ...


class LocalLookup:
    def plan(self, num_rows: Sequence[int], ids: Sequence[Tensor]) -> list[Tensor]:
        return list(ids)

    def send(self, weight: Tensor, plan: Tensor) -> Tensor:
        return F.embedding(plan, weight)

    def receive(self, rows: Tensor, plan: Tensor) -> Tensor:
        return rows


@dataclass(frozen=True)
class RowDispatchState:
    owned_ids: Int[Tensor, "owned_ids"]
    """The ids this rank receives to look up, in flight."""
    original_positions: Int[Tensor, "ids"] | None
    """Where each sorted id sits in the ids; None when the ids are the sorted ids."""
    send_splits: list[int]
    recv_splits: list[int]
    ids_shape: torch.Size
    rows_per_rank: int


class RowShardedLookup:
    """Look up a table sharded `Shard(0)` over a 1-D mesh by sending each id to the rank that owns its row."""

    def __init__(self, mesh: DeviceMesh) -> None:
        self.mesh = mesh

    def plan(self, num_rows: Sequence[int], ids: Sequence[Int[Tensor, "..."]]) -> list[RowDispatchState]:
        """Sort every table's ids by owner and exchange the per-rank counts of all tables at once: one count
        all-to-all and one host sync per call, however many tables. Then send every table's ids to their owners, so
        that no table's ids wait behind an earlier table's rows on the mesh's stream."""
        num_ranks = self.mesh.size()
        rows_per_rank = [(rows + num_ranks - 1) // num_ranks for rows in num_rows]
        sorted_ids, original_positions, send_counts = [], [], []
        for table_ids, table_rows_per_rank in zip(ids, rows_per_rank, strict=True):
            table_sorted_ids, table_positions = table_ids.flatten().sort(stable=True)
            sorted_ids.append(table_sorted_ids)
            original_positions.append(table_positions)
            send_counts.append(count_ids_per_rank(table_sorted_ids, table_rows_per_rank, num_ranks))
        send_splits, recv_splits = self.exchange_counts(send_counts)
        owned_ids = [
            funcol.all_to_all_single(table_sorted_ids, recv, send, self.mesh)
            for table_sorted_ids, send, recv in zip(sorted_ids, send_splits, recv_splits, strict=True)
        ]
        return [
            RowDispatchState(*state)
            for state in zip(
                owned_ids, original_positions, send_splits, recv_splits, (i.shape for i in ids), rows_per_rank
            )
        ]

    def exchange_counts(self, send_counts: Sequence[Int[Tensor, "ranks"]]) -> tuple[list[list[int]], list[list[int]]]:
        """Every table's ids sent to each rank, and received from it, on the host: one all-to-all and one host sync
        for all tables."""
        # (ranks, tables): row r goes to rank r, and comes back as how many ids rank r sends us for each table.
        send_counts = torch.stack(list(send_counts), dim=1)
        recv_counts = funcol.all_to_all_single(send_counts, None, None, self.mesh)
        send_splits, recv_splits = torch.stack((send_counts.T, recv_counts.T)).cpu().tolist()
        return send_splits, recv_splits

    def send(
        self, weight: DTensor, plan: RowDispatchState
    ) -> tuple[Float[Tensor, "owned_ids head_dim"], Float[Tensor, "ids head_dim"]]:
        """Gather the owned rows and start their way back.

        Returns the owned rows (the autograd link to the weight) and the rows on their way back (an in-flight
        all-to-all outside autograd), which `receive` joins at the layer that reads them."""
        local_weight = weight.to_local(grad_placements=weight.placements)
        owned_rows = F.embedding(plan.owned_ids - self.mesh.get_local_rank() * plan.rows_per_rank, local_weight)
        sorted_rows = funcol.all_to_all_single(owned_rows.detach(), plan.send_splits, plan.recv_splits, self.mesh)
        return owned_rows, sorted_rows

    def receive(
        self,
        rows: tuple[Float[Tensor, "owned_ids head_dim"], Float[Tensor, "ids head_dim"]],
        plan: RowDispatchState,
    ) -> Float[Tensor, "... head_dim"]:
        """The rows back in the ids' order; the first read of the returned rows waits for their all-to-all."""
        owned_rows, sorted_rows = rows
        return _ReturnRows.apply(owned_rows, sorted_rows, plan, self.mesh)


class _ReturnRows(torch.autograd.Function):
    """The owners' rows, returned by `RowShardedLookup.send`'s all-to-all, in the ids' order.

    The backward sends the rows' gradients back to their owners without waiting for them: autograd runs this
    node right after the backward of the layer that read the rows, but runs the owners' embedding backward, recorded
    before the first layer, only after every later-recorded node. The gradients travel while the layers below
    run their backward, and only the embedding backward waits for them."""

    @staticmethod
    def forward(
        ctx,
        owned_rows: Float[Tensor, "owned_ids head_dim"],
        sorted_rows: Float[Tensor, "ids head_dim"],
        plan: RowDispatchState,
        mesh: DeviceMesh,
    ) -> Float[Tensor, "... head_dim"]:
        ctx.plan, ctx.mesh = plan, mesh
        head_dim = sorted_rows.shape[-1]
        if plan.original_positions is None:
            # Already in the ids' order: wait for the all-to-all on the GPU stream, as the reordering would.
            if isinstance(sorted_rows, funcol.AsyncCollectiveTensor):
                sorted_rows = sorted_rows.wait()
            return sorted_rows.view(*plan.ids_shape, head_dim)
        output = sorted_rows.new_empty((*plan.ids_shape, head_dim))
        output.view(-1, head_dim)[plan.original_positions] = sorted_rows
        return output

    @staticmethod
    def backward(
        ctx, grad: Float[Tensor, "... head_dim"]
    ) -> tuple[Float[Tensor, "owned_ids head_dim"], None, None, None]:
        plan = ctx.plan
        sorted_grad = grad.reshape(-1, grad.shape[-1])
        if plan.original_positions is not None:
            sorted_grad = sorted_grad[plan.original_positions]
        # An in-flight all-to-all: its first reader, the embedding backward, waits for it on the GPU stream.
        owned_grad = funcol.all_to_all_single(sorted_grad, plan.recv_splits, plan.send_splits, ctx.mesh)
        return owned_grad, None, None, None


class _ExpandRows(torch.autograd.Function):
    """`rows[inverse]`, whose backward sums the gradients of repeated ids in fp32."""

    @staticmethod
    def forward(
        ctx, rows: Float[Tensor, "unique head_dim"], inverse: Int[Tensor, "..."]
    ) -> Float[Tensor, "... head_dim"]:
        ctx.save_for_backward(inverse)
        ctx.num_rows = rows.shape[0]
        return rows[inverse]

    @staticmethod
    def backward(ctx, grad: Float[Tensor, "... head_dim"]) -> tuple[Float[Tensor, "unique head_dim"], None]:
        (inverse,) = ctx.saved_tensors
        grad_rows = grad.new_zeros((ctx.num_rows, grad.shape[-1]), dtype=torch.float32)
        grad_rows.index_add_(0, inverse.flatten(), grad.reshape(-1, grad.shape[-1]).float())
        return grad_rows.to(grad.dtype), None


@dataclass(frozen=True)
class DeduplicatedPlan:
    unique: RowDispatchState
    inverse: Int[Tensor, "..."]


class DeduplicatingRowShardedLookup(RowShardedLookup):
    """`RowShardedLookup` that sends each distinct id once, for tables whose ids repeat a lot (DeepSeek-V4.1's engram).

    Finds the distinct ids without `torch.unique`, whose output size makes it wait for the GPU: the per-rank counts
    of distinct ids go through `RowShardedLookup`'s count exchange, whose one host sync serves every table."""

    def plan(self, num_rows: Sequence[int], ids: Sequence[Int[Tensor, "..."]]) -> list[DeduplicatedPlan]:
        num_ranks = self.mesh.size()
        rows_per_rank = [(rows + num_ranks - 1) // num_ranks for rows in num_rows]
        tables = [
            deduplicate_sorted(table_ids, table_rows_per_rank, num_ranks)
            for table_ids, table_rows_per_rank in zip(ids, rows_per_rank, strict=True)
        ]
        send_splits, recv_splits = self.exchange_counts([send_counts for _, _, send_counts in tables])
        plans = []
        for (unique_ids, inverse, _), send, recv, table_rows_per_rank in zip(
            tables, send_splits, recv_splits, rows_per_rank, strict=True
        ):
            # The distinct ids fill the front of `unique_ids`, already sorted by owner.
            unique_ids = unique_ids[: sum(send)]
            owned_ids = funcol.all_to_all_single(unique_ids, recv, send, self.mesh)
            unique = RowDispatchState(owned_ids, None, send, recv, unique_ids.shape, table_rows_per_rank)
            plans.append(DeduplicatedPlan(unique, inverse))
        return plans

    def receive(self, rows: tuple[Tensor, Tensor], plan: DeduplicatedPlan) -> Float[Tensor, "... head_dim"]:
        return _ExpandRows.apply(super().receive(rows, plan.unique), plan.inverse)

    def send(self, weight: DTensor, plan: DeduplicatedPlan) -> tuple[Tensor, Tensor]:
        return super().send(weight, plan.unique)


def deduplicate_sorted(
    ids: Int[Tensor, "..."], rows_per_rank: int, num_ranks: int
) -> tuple[Int[Tensor, "ids"], Int[Tensor, "..."], Int[Tensor, "ranks"]]:
    """`torch.unique(ids, sorted=True, return_inverse=True)` without waiting for the GPU: every size stays that of
    ``ids``. Returns a buffer whose first `sum(counts)` elements are the distinct ids in ascending order (the rest is
    unspecified), the inverse (each id's index among the distinct ids, in ``ids``'s shape), and how many distinct ids
    fall in each rank's rows."""
    sorted_ids, positions = ids.flatten().sort()
    is_first = torch.ones_like(sorted_ids, dtype=torch.bool)
    is_first[1:] = sorted_ids[1:] != sorted_ids[:-1]
    distinct_before = F.pad(is_first.cumsum(0), (1, 0))
    unique_index = distinct_before[1:] - 1
    # Every copy of an id writes the same value to its distinct id's slot.
    unique_ids = torch.empty_like(sorted_ids).index_put_((unique_index,), sorted_ids)
    inverse = torch.empty_like(unique_index).index_put_((positions,), unique_index).view(ids.shape)
    first_rows = torch.arange(num_ranks + 1, device=ids.device) * rows_per_rank
    counts = distinct_before[torch.searchsorted(sorted_ids, first_rows)].diff()
    return unique_ids, inverse, counts


class _FastExpandRows(torch.autograd.Function):
    """`rows[inverse]` as a coalesced int32 gather, whose backward sums the gradients of repeated ids in fp32 with a
    deterministic, atomic-free segmented reduction (`chunked_segmented_reduce_triton`)."""

    @staticmethod
    def forward(
        ctx,
        rows: Float[Tensor, "unique head_dim"],
        inverse: Int[Tensor, "..."],
        positions: Int[Tensor, "ids"],
        unique_idx: Int[Tensor, "ids"],
    ) -> Float[Tensor, "... head_dim"]:
        ctx.save_for_backward(positions, unique_idx)
        ctx.num_rows = rows.shape[0]
        return gather_rows_triton(rows, inverse)

    @staticmethod
    def backward(ctx, grad: Float[Tensor, "... head_dim"]) -> tuple[Float[Tensor, "unique head_dim"], None, None, None]:
        positions, unique_idx = ctx.saved_tensors
        grad_rows = chunked_segmented_reduce_triton(grad, positions, unique_idx, ctx.num_rows, out_dtype=grad.dtype)
        return grad_rows, None, None, None


@dataclass(frozen=True)
class FastDeduplicatedPlan:
    unique: RowDispatchState
    inverse: Int[Tensor, "..."]
    positions: Int[Tensor, "ids"]
    """The permutation that sorts the ids."""
    unique_idx: Int[Tensor, "ids"]
    """Each sorted id's index among the distinct ids."""


class FastDeduplicatingRowShardedLookup(RowShardedLookup):
    """`DeduplicatingRowShardedLookup` on int32 ids with Triton kernels (`model.engram_fast_lookup`).

    The ids travel as int32, halving the ids all-to-all; the distinct ids come from a conflict-free Triton
    compaction, the rows expand with a coalesced gather, and the backward sums repeated ids with a deterministic
    segmented reduction instead of atomics, so hot n-gram rows do not serialize. Tables must have fewer than 2**31
    rows."""

    def plan(self, num_rows: Sequence[int], ids: Sequence[Int[Tensor, "..."]]) -> list[FastDeduplicatedPlan]:
        if max(num_rows, default=0) > torch.iinfo(torch.int32).max:
            raise ValueError(f"FastDeduplicatingRowShardedLookup needs tables of < 2**31 rows, got {max(num_rows)}")
        num_ranks = self.mesh.size()
        rows_per_rank = [(rows + num_ranks - 1) // num_ranks for rows in num_rows]
        tables = [
            fast_deduplicate_sorted(table_ids, table_rows_per_rank, num_ranks)
            for table_ids, table_rows_per_rank in zip(ids, rows_per_rank, strict=True)
        ]
        send_splits, recv_splits = self.exchange_counts([counts for *_, counts in tables])
        plans = []
        for (unique_ids, inverse, positions, unique_idx, _), send, recv, table_rows_per_rank in zip(
            tables, send_splits, recv_splits, rows_per_rank, strict=True
        ):
            # The distinct ids fill the front of `unique_ids`, already sorted by owner.
            unique_ids = unique_ids[: sum(send)].contiguous()
            owned_ids = funcol.all_to_all_single(unique_ids, recv, send, self.mesh)
            unique = RowDispatchState(owned_ids, None, send, recv, unique_ids.shape, table_rows_per_rank)
            plans.append(FastDeduplicatedPlan(unique, inverse, positions, unique_idx))
        return plans

    def send(self, weight: DTensor, plan: FastDeduplicatedPlan) -> tuple[Tensor, Tensor]:
        return super().send(weight, plan.unique)

    def receive(self, rows: tuple[Tensor, Tensor], plan: FastDeduplicatedPlan) -> Float[Tensor, "... head_dim"]:
        unique_rows = super().receive(rows, plan.unique)
        return _FastExpandRows.apply(unique_rows, plan.inverse, plan.positions, plan.unique_idx)


__all__ = [
    "DeduplicatingRowShardedLookup",
    "FastDeduplicatedPlan",
    "FastDeduplicatingRowShardedLookup",
    "LocalLookup",
    "NGramLookup",
    "RowShardedLookup",
    "count_ids_per_rank",
    "deduplicate_sorted",
]
