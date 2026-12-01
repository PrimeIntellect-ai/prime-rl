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


def count_ids_per_rank(sorted_ids: Int[Tensor, "ids"], rows_per_rank: int, num_ranks: int) -> Int[Tensor, "ranks"]:
    """How many of `sorted_ids` fall in each rank's rows [rank * rows_per_rank, (rank + 1) * rows_per_rank)."""
    first_rows = torch.arange(num_ranks + 1, device=sorted_ids.device) * rows_per_rank
    return torch.searchsorted(sorted_ids, first_rows).diff()


class NGramLookup[PlanT, RowsT](Protocol):
    """Looks rows of a table up in three phases, so a model can start every table's lookup before its first layer:

    - `plan`, once for all tables of a forward: what each table's ids need (for a row-sharded mesh, one host sync);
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
    """The ids this rank owns, received from every rank (an all-to-all started in `plan`)."""
    original_positions: Int[Tensor, "ids"]
    send_splits: list[int]
    recv_splits: list[int]
    ids_shape: torch.Size
    rows_per_rank: int


class RowShardedLookup:
    """Look up a table sharded `Shard(0)` over a 1-D mesh by sending each id to the rank that owns its row."""

    def __init__(self, mesh: DeviceMesh) -> None:
        self.mesh = mesh

    def plan(self, num_rows: Sequence[int], ids: Sequence[Int[Tensor, "..."]]) -> list[RowDispatchState]:
        """Sort every table's ids by owner, exchange the per-rank counts of all tables at once (one count all-to-all
        and one host sync per call, however many tables), then send every table's ids to their owners. The ids
        don't need the weight, so their all-to-alls start here, all together, instead of each queueing behind the
        previous table's rows in `send`."""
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
        """Gather the owned rows of the ids `plan` sent here and start their way back.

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
        output = sorted_rows.new_empty((*plan.ids_shape, head_dim))
        output.view(-1, head_dim)[plan.original_positions] = sorted_rows
        return output

    @staticmethod
    def backward(
        ctx, grad: Float[Tensor, "... head_dim"]
    ) -> tuple[Float[Tensor, "owned_ids head_dim"], None, None, None]:
        plan = ctx.plan
        sorted_grad = grad.reshape(-1, grad.shape[-1])[plan.original_positions]
        # An in-flight all-to-all: its first reader, the embedding backward, waits for it on the GPU stream.
        owned_grad = funcol.all_to_all_single(sorted_grad, plan.recv_splits, plan.send_splits, ctx.mesh)
        return owned_grad, None, None, None


__all__ = ["LocalLookup", "NGramLookup", "RowShardedLookup", "count_ids_per_rank"]
