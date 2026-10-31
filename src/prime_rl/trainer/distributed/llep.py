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

from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed import ProcessGroup

from prime_rl.configs.trainer import LLEPConfig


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


class CountsExchange:
    """NVLink all-gather of the per-expert route counts (a symmetric buffer and flags, no NCCL kernel)."""

    def __init__(self, group: ProcessGroup, num_experts: int) -> None:
        self.rank = group.rank()
        self.buffer = symm_mem.empty((2, group.size(), num_experts), dtype=torch.int32, device="cuda")
        self.flags = symm_mem.empty(group.size(), dtype=torch.int32, device="cuda")
        self.flags.zero_()
        handles = [symm_mem.rendezvous(tensor, group) for tensor in (self.buffer, self.flags)]
        self.buffer_table, self.flag_table = (
            torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device="cuda") for handle in handles
        )
        self.epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        handles[1].barrier(channel=0)

    def __call__(self, local_counts: torch.Tensor) -> torch.Tensor:
        return _kernels().exchange_counts(local_counts, self.rank, self.buffer_table, self.flag_table, self.epoch)


def plan_routes(
    topk_idx: torch.Tensor,
    num_experts: int,
    group: ProcessGroup,
    options: LLEPConfig,
    exchange: CountsExchange | None = None,
) -> LLEPPlan:
    """Plan this call on the GPU. The counts exchange (``exchange``, else an NCCL all-gather) completes only once every
    rank has reached it, so every rank's earlier kernels, including its last reads of its foreign slots, are done."""
    llep = _kernels()
    num_ranks, rank = group.size(), group.rank()
    flat = topk_idx.reshape(-1).to(torch.int64).contiguous()
    warp_hist, local_counts = llep.route_hist(flat, num_experts)
    if exchange is not None:
        counts = exchange(local_counts)
    else:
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
        self.shapes = shapes
        self.weights = [_SymmetricSlots(group, max_foreign, shape, dtype) for shape in shapes]
        # Partial gradients stay fp32 until the owner sums them, so splitting an expert adds no rounding
        self.grads = [_SymmetricSlots(group, max_foreign, shape, torch.float32) for shape in shapes]
        # `ready[f]` reaches `epoch` once this call's foreign expert `f` has fully landed
        self.ready = _SymmetricSlots(group, max_foreign, (), torch.int32)
        self.ready.buffer.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.task_counters = torch.zeros(group.size() * max_foreign, dtype=torch.int32, device="cuda")
        self.push_stream = torch.cuda.Stream()
        self.plan_id: int | None = None
        """Host id of the plan whose foreign experts the slots hold, so a backward can tell whether to push again."""
        self.barrier()

    def barrier(self) -> None:
        self.weights[0].handle.barrier(channel=0)

    def push(self, foreign: torch.Tensor, locals: list[torch.Tensor], num_blocks: int = 32) -> list[torch.Tensor]:
        """Copy this rank's spilled experts into their helpers' slots; returns this rank's foreign weights."""
        experts_per_rank = locals[0].shape[0]
        self.plan_id = None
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

    def kernel_push_args(
        self,
        foreign: torch.Tensor,
        locals: list[torch.Tensor],
        plan_id: int,
        early_slots: int = 1,
        early_max_slots: int = 4,
        num_blocks: int = 16,
    ) -> dict:
        """Start a call whose foreign weights the Mega MoE kernel pushes; returns the kernel's keyword arguments.

        The kernel's dispatch warps push once their token pulls are done. A rank with at most ``early_max_slots``
        slots to push sends every helper's first ``early_slots`` of them right away from a side-stream kernel on
        ``num_blocks`` SMs, so helpers short of native work start early; a rank with more would only slow the token
        pulls it also serves. Call ``join_push`` after the kernel."""
        self.epoch.add_(1)
        self.plan_id = plan_id
        if early_slots > 0:
            main = torch.cuda.current_stream()
            self.push_stream.wait_stream(main)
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
                    early_slots,
                    early_max_slots,
                )
            for tensor in (foreign, *locals):
                tensor.record_stream(self.push_stream)
        return dict(
            foreign_l1_weights=self.weights[0].buffer,
            foreign_l2_weights=self.weights[1].buffer,
            foreign_ready=self.ready.buffer,
            foreign_epoch=self.epoch,
            push_foreign=foreign,
            push_l1_peers=self.weights[0].peer_table,
            push_l2_peers=self.weights[1].peer_table,
            push_ready_peers=self.ready.peer_table,
            push_counters=self.task_counters,
            push_first_slot=early_slots,
            push_early_max_slots=early_max_slots,
        )

    def push_async(self, foreign: torch.Tensor, locals: list[torch.Tensor], plan_id: int, num_blocks: int = 16) -> dict:
        """Push this rank's spilled experts from a side-stream kernel on ``num_blocks`` SMs, after a barrier (nothing
        else orders it after the peers' last reads of their slots); returns the consuming kernel's keyword
        arguments, whose foreign weight loads wait on the ready flags. Call ``join_push`` after that kernel."""
        self.barrier()
        self.epoch.add_(1)
        self.plan_id = plan_id
        self.push_stream.wait_stream(torch.cuda.current_stream())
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
        return dict(
            foreign_l1_weights=self.weights[0].buffer,
            foreign_l2_weights=self.weights[1].buffer,
            foreign_ready=self.ready.buffer,
            foreign_epoch=self.epoch,
        )

    def wait_args(self) -> dict:
        """Keyword arguments of a further call reading the last push's slots, waiting on its ready flags."""
        return dict(
            foreign_l1_weights=self.weights[0].buffer,
            foreign_l2_weights=self.weights[1].buffer,
            foreign_ready=self.ready.buffer,
            foreign_epoch=self.epoch,
        )

    def join_push(self) -> None:
        torch.cuda.current_stream().wait_stream(self.push_stream)

    def spill_slots(self, foreign: torch.Tensor, experts_per_rank: int) -> torch.Tensor:
        """``[experts_per_rank]`` fp32 partial-gradient slot of each of this rank's experts that has copies on
        helpers (the first ``max_foreign`` of them, by expert), -1 otherwise."""
        flat = foreign.reshape(-1)
        mine = (flat >= 0) & (flat // experts_per_rank == self.group.rank())
        local = torch.where(mine, flat % experts_per_rank, experts_per_rank).long()
        spilled = torch.zeros(experts_per_rank + 1, dtype=torch.int32, device=flat.device)
        spilled = spilled.scatter(0, local, 1)[:experts_per_rank]
        slots = torch.cumsum(spilled, 0, dtype=torch.int32) - 1
        return torch.where((spilled > 0) & (slots < self.max_foreign), slots, -1).to(torch.int32)

    def new_spills(self) -> list[torch.Tensor]:
        return [torch.empty((self.max_foreign, *shape), dtype=torch.float32, device="cuda") for shape in self.shapes]

    def gather_grads(
        self,
        foreign: torch.Tensor,
        spill_slots: torch.Tensor,
        local_grads: list[torch.Tensor],
        spills: list[torch.Tensor],
        num_blocks: int = 132,
    ) -> None:
        """Complete, in place, the gradients of this rank's experts that helpers also computed."""
        experts_per_rank = local_grads[0].shape[0]
        self.barrier()
        _kernels().gather_grads(
            foreign,
            self.group.rank(),
            experts_per_rank,
            spill_slots,
            local_grads,
            spills,
            [slots.peer_table for slots in self.grads],
            [slots.slot_stride for slots in self.grads],
            num_blocks,
        )
        self.barrier()
