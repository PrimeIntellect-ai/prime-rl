"""FSDP2's collective buffers from the compute stream's memory pool (`model.fsdp_buffers_on_compute_stream`).

FSDP2 allocates each reduce-scatter's output (a parameter group's sharded gradients, kept until the optimizer step) on
its reduce-scatter stream and each all-gather's output on its copy-in stream. The caching allocator keeps the memory a
stream frees for that stream's later allocations, so those pools stay reserved through the next step's forwards and
backwards, where only the compute stream allocates, out of the activations' reach. Taken from the compute stream's
pool instead, the same bytes serve the activations once FSDP is done with them.

A block from the compute pool may have been freed by compute kernels still queued, so the collective's stream waits for
the compute stream before writing it. FSDP drops these buffers only after the compute stream has waited for their
collective (an all-gather output after its copy-out, a reduce-scatter input once its reduce-scatter is done, a
reduce-scatter output at the optimizer step), so the compute stream never reuses one that a collective still reads or
writes. Only where the bytes live changes: the values are the same bit for bit."""

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllGather, DefaultReduceScatter


class _ComputePoolAlloc:
    def __init__(self, compute_stream: torch.cuda.Stream):
        self.compute_stream = compute_stream

    def allocate(self, size, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        with torch.cuda.stream(self.compute_stream):
            buffer = torch.empty(*size, dtype=dtype, device=device)
        torch.cuda.current_stream().wait_stream(self.compute_stream)
        return buffer


class ComputePoolAllGather(_ComputePoolAlloc, DefaultAllGather):
    pass


class ComputePoolReduceScatter(_ComputePoolAlloc, DefaultReduceScatter):
    pass


def fsdp_buffers_on_compute_stream(model: nn.Module) -> None:
    """Every FSDP parameter group of ``model`` takes its all-gather and reduce-scatter buffers from the current
    (compute) stream's pool. Set per parameter group because `FSDPModule.set_custom_all_gather` and
    `set_custom_reduce_scatter` refuse modules with several groups (e.g. MoE experts sharded over their own mesh); the
    comms take their process group per call, so one pair serves every group."""
    compute_stream = torch.cuda.current_stream()
    all_gather, reduce_scatter = ComputePoolAllGather(compute_stream), ComputePoolReduceScatter(compute_stream)
    for module in model.modules():
        if isinstance(module, FSDPModule):
            for param_group in module._get_fsdp_state()._fsdp_param_groups:
                param_group._all_gather_comm = all_gather
                param_group._reduce_scatter_comm = reduce_scatter
