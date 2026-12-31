"""FSDP gradient reduce-scatter that sends BF16 gradients as BF16 and sums them in FP32 on the receiving rank.

FSDP casts each rank's BF16 gradient to FP32 (exact) and reduce-scatters it with NCCL, which passes partial sums from rank
to rank. Sending each rank's BF16 chunks straight to the rank that owns them (an all-to-all) and summing there in FP32 adds
the same values in the same precision at half the bytes; only the summation order differs. For a group with one rank per
node, the all-to-all moves the same chunks across the network as NCCL's reduce-scatter.

It relies on two FSDP2 behaviors, which the bitwise FSDP test checks: FSDP divides FP32 gradients through the reduce op,
never before it, so the reduce-scatter input holds BF16 values; and it does not read that input after the reduce-scatter,
which overwrites it.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import nn
from torch.distributed import ReduceOp
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup


@triton.jit
def _scaled_sum_kernel(chunks, out, numel, scale, first, WORLD: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    total = tl.zeros((BLOCK,), tl.float32)
    for step in tl.static_range(WORLD):
        rank = (first + step) % WORLD
        chunk = tl.load(chunks + rank.to(tl.int64) * numel + offsets, mask=mask).to(tl.float32)
        if SCALE:
            total = tl.fma(chunk, scale, total)
        else:
            total = total + chunk
    tl.store(out + offsets, total, mask=mask)


def scaled_sum(chunks: torch.Tensor, out: torch.Tensor, scale: float | None, own_rank: int) -> None:
    """``out = sum_r chunks[r] * scale`` in FP32 as NCCL's ring reduce-scatter computes it: starting from the next
    rank's chunk and ending with ``own_rank``'s, each pre-multiplied chunk added with one fused multiply-add."""
    world, numel = chunks.shape
    block = 1024
    _scaled_sum_kernel[(triton.cdiv(numel, block),)](
        chunks,
        out,
        numel,
        scale or 1.0,
        (own_rank + 1) % world,
        WORLD=world,
        SCALE=scale is not None,
        BLOCK=block,
    )


def _scale(op, world_size: int) -> float | None:
    """The factor NCCL multiplies each rank's contribution by for ``op``."""
    if getattr(op, "op", None) == ReduceOp.PREMUL_SUM:
        return op.factor
    if op == ReduceOp.AVG:
        return 1.0 / world_size
    if op == ReduceOp.SUM:
        return None
    raise ValueError(f"BF16 gradient transport does not support {op}")


class BF16TransportReduceScatter(DefaultReduceScatter):
    """Exchange BF16 chunks and sum in FP32. Optionally pack aligned inputs directly as BF16."""

    def __init__(self, input_numel: int | None = None):
        self.input_numel = input_numel

    def allocate(self, size, *, dtype, device):
        # FSDP allocates both the packed input and the local output here. Only
        # the full input matches this size, since there are at least two shards.
        if dtype == torch.float32 and len(size) == 1 and size[0] == self.input_numel:
            dtype = torch.bfloat16
        return super().allocate(size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        # NCCL's all-to-all loses most of its speed unless the BF16 chunks start 16-byte aligned
        if output_tensor.numel() % 8:
            return super().__call__(output_tensor, input_tensor, group, op, async_op)
        if async_op:
            raise NotImplementedError("BF16 gradient transport runs synchronously on the reduce-scatter stream")
        world_size = group.size()
        if input_tensor.dtype == torch.bfloat16:
            send = input_tensor
            received = torch.empty_like(send)
        else:
            send = input_tensor.to(torch.bfloat16)
            # FSDP keeps the FP32 input alive and does not read it again.
            received = input_tensor.view(torch.bfloat16)[: send.numel()]
        dist.all_to_all_single(received, send, group=group)
        scaled_sum(received.view(world_size, -1), output_tensor, _scale(op, world_size), group.rank())


def _distinct_nodes(group: dist.ProcessGroup, ranks_per_node: int) -> bool:
    nodes = [rank // ranks_per_node for rank in dist.get_process_group_ranks(group)]
    return len(set(nodes)) == len(nodes)


def use_bf16_grad_transport(model: nn.Module, ranks_per_node: int) -> list[FSDPParamGroup]:
    """Switches every FSDP parameter group of ``model`` that reduce-scatters BF16 gradients in FP32 over ranks on
    different nodes to ``BF16TransportReduceScatter``. Groups with several ranks per node keep NCCL's reduce-scatter,
    which carries most of their traffic over NVLink. Returns the switched groups."""
    switched = []
    # Modules sharded together as one unit share their FSDP state
    states = dict.fromkeys(module._get_fsdp_state() for module in model.modules() if isinstance(module, FSDPModule))
    for state in states:
        for group in state._fsdp_param_groups:
            mesh_info = group.mesh_info
            if not isinstance(mesh_info, FSDPMeshInfo) or mesh_info.shard_mesh_size == 1:
                continue
            if group.mp_policy.param_dtype != torch.bfloat16 or group.mp_policy.reduce_dtype != torch.float32:
                continue
            if not _distinct_nodes(mesh_info.shard_process_group, ranks_per_node):
                continue
            if type(group._reduce_scatter_comm) is not DefaultReduceScatter:
                raise ValueError(f"{type(group._reduce_scatter_comm).__name__} already replaces the reduce-scatter")
            # Limit direct packing to groups of whole expert matrices. Smaller or
            # uneven groups keep the FP32 staging buffer and the NCCL fallback.
            shards = [param._sharded_local_tensor for param in group.fsdp_params]
            shard_numel = sum(t.numel() for t in shards)
            direct = (
                shard_numel > 0
                and shard_numel % 8 == 0
                and all(
                    t.ndim == 3
                    and p.fsdp_placement.dim == 0
                    and p._orig_size[0] == t.size(0) * mesh_info.shard_mesh_size
                    for p, t in zip(group.fsdp_params, shards, strict=True)
                )
            )
            input_numel = shard_numel * mesh_info.shard_mesh_size if direct else None
            group._reduce_scatter_comm = BF16TransportReduceScatter(input_numel)
            switched.append(group)
    return switched
