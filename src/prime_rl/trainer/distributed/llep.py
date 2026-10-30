"""Least-loaded expert parallelism (LLEP, https://arxiv.org/abs/2601.17111).

LLEP keeps every token's expert choice and moves work instead: when an expert's rank is overloaded, part
of that expert's routes are computed by less-loaded ranks, which receive a copy of the expert's weights.

Here the plan never leaves the GPU. Each rank all-gathers the per-expert route counts, runs the same
least-loaded assignment (`prime_kernels.llep.lla_plan`), and maps each of its routes to a *virtual expert*:
rank ``r`` owns ``experts_per_rank + max_foreign`` virtual slots, its native experts first, then the foreign
experts it computes for others. Any expert-parallel dispatch over ``num_ranks * (experts_per_rank +
max_foreign)`` experts then executes LLEP unchanged; only the expert weights of the foreign slots have to be
staged, which `ForeignSlots` does with an NVLink push driven by the device-side plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed import ProcessGroup


@dataclass(frozen=True)
class LLEPOptions:
    alpha: float = 1.0
    """A rank counts as full at ``alpha`` times the mean routes per rank."""
    min_chunk: int = 1024
    """Fewest routes worth a weight copy to a helper rank."""
    lam: float = 1.3
    """Below this max/mean native load the plan keeps every expert native (standard EP)."""
    max_foreign: int = 8
    """Foreign expert slots per rank; bounds the extra weight memory."""


class LLEPPlan(NamedTuple):
    vids: torch.Tensor
    """``[num_tokens, top_k]`` virtual expert of each route."""
    foreign: torch.Tensor
    """``[num_ranks, max_foreign]`` global expert in each foreign slot, -1 if empty."""
    rank_load: torch.Tensor
    """``[num_ranks]`` routes each rank computes."""
    counts: torch.Tensor
    """``[num_ranks, num_experts]`` routes from each source rank to each expert."""


def _kernels():
    import prime_kernels

    return prime_kernels.load("llep")


def plan_routes(topk_idx: torch.Tensor, num_experts: int, group: ProcessGroup, options: LLEPOptions) -> LLEPPlan:
    llep = _kernels()
    num_ranks, rank = group.size(), group.rank()
    flat = topk_idx.reshape(-1).to(torch.int64).contiguous()
    warp_hist, local_counts = llep.route_hist(flat, num_experts)
    counts = local_counts.new_empty((num_ranks, num_experts))
    dist.all_gather_into_tensor(counts, local_counts, group=group)
    _, seg_end, seg_vid, foreign, rank_load = llep.lla_plan(
        counts, num_experts // num_ranks, options.max_foreign, options.alpha, options.min_chunk, options.lam
    )
    vids = llep.route_assign(flat, rank, counts, warp_hist, seg_end, seg_vid).view(topk_idx.shape)
    return LLEPPlan(vids, foreign, rank_load, counts)


class _SymmetricSlots:
    """``[max_foreign, *shape]`` in symmetric memory, plus the table of every rank's base address."""

    def __init__(self, group: ProcessGroup, max_foreign: int, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.buffer = symm_mem.empty((max_foreign, *shape), dtype=dtype, device="cuda")
        self.handle = symm_mem.rendezvous(self.buffer, group)
        self.peer_table = torch.tensor(self.handle.buffer_ptrs, dtype=torch.int64, device="cuda")
        self.slot_stride = self.buffer[0].numel() * self.buffer.element_size()


class ForeignSlots:
    """Foreign expert weights (forward) and their gradients (backward) of one rank, one tensor per weight part.

    The buffers are shared by every MoE layer with the same part shapes; a barrier before each push keeps a
    rank from overwriting slots a peer is still reading."""

    def __init__(
        self, group: ProcessGroup, max_foreign: int, shapes: list[tuple[int, ...]], dtype: torch.dtype
    ) -> None:
        self.group = group
        self.max_foreign = max_foreign
        self.weights = [_SymmetricSlots(group, max_foreign, shape, dtype) for shape in shapes]
        self.grads = [_SymmetricSlots(group, max_foreign, shape, dtype) for shape in shapes]
        # `ready[f]` reaches `epoch` once this call's foreign expert `f` has fully landed
        self.ready = _SymmetricSlots(group, max_foreign, (), torch.int32)
        self.ready.buffer.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.task_counters = torch.zeros(group.size() * max_foreign, dtype=torch.int32, device="cuda")
        self.push_stream = torch.cuda.Stream()
        self.num_pushes = 0
        """Host count of pushes, to tell whether the slots still hold a given call's foreign experts."""
        self.barrier()

    def barrier(self) -> None:
        self.weights[0].handle.barrier(channel=0)

    def push(self, foreign: torch.Tensor, locals: list[torch.Tensor], num_blocks: int = 32) -> list[torch.Tensor]:
        """Copy this rank's spilled experts into their helpers' slots; returns this rank's foreign weights."""
        experts_per_rank = locals[0].shape[0]
        self.num_pushes += 1
        self.barrier()
        _kernels().push_experts(
            foreign,
            self.group.rank(),
            experts_per_rank,
            [local.contiguous() for local in locals],
            [slots.peer_table for slots in self.weights],
            [slots.slot_stride for slots in self.weights],
            num_blocks,
        )
        self.barrier()
        return [slots.buffer for slots in self.weights]

    def push_async(self, foreign: torch.Tensor, locals: list[torch.Tensor], num_blocks: int = 16) -> list[torch.Tensor]:
        """Start pushing this rank's spilled experts on a side stream and return this rank's foreign weights.

        Consumers must wait for ``ready[f] >= epoch`` before reading slot ``f``. The caller orders this after a
        collective over the group that follows every peer's last read of its slots (the routing all-gather)."""
        self.epoch.add_(1)
        self.num_pushes += 1
        main = torch.cuda.current_stream()
        self.push_stream.wait_stream(main)
        locals = [local.contiguous() for local in locals]
        with torch.cuda.stream(self.push_stream):
            _kernels().push_experts(
                foreign,
                self.group.rank(),
                locals[0].shape[0],
                locals,
                [slots.peer_table for slots in self.weights],
                [slots.slot_stride for slots in self.weights],
                num_blocks,
                self.ready.peer_table,
                self.epoch,
                self.task_counters,
            )
        for tensor in (foreign, *locals):
            tensor.record_stream(self.push_stream)
        return [slots.buffer for slots in self.weights]

    def join_push(self) -> None:
        torch.cuda.current_stream().wait_stream(self.push_stream)

    def gather_grads(self, foreign: torch.Tensor, local_grads: list[torch.Tensor], num_blocks: int = 132) -> None:
        """Add the gradients helpers left in ``self.grads`` to this rank's spilled experts, in place."""
        experts_per_rank = local_grads[0].shape[0]
        self.barrier()
        _kernels().gather_grads(
            foreign,
            self.group.rank(),
            experts_per_rank,
            local_grads,
            [slots.peer_table for slots in self.grads],
            [slots.slot_stride for slots in self.grads],
            num_blocks,
        )
        self.barrier()
