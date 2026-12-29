"""Gather only the forward operands of resharded Mega MoE MXFP8 experts."""

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllGather
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master


class ForwardRowGather(DefaultAllGather):
    def __init__(self, params: FSDPParamGroup):
        self.params = params
        # FSDP packs each weight as [rows, row scales, columns, column scales].
        # Each layout has one E4M3 byte per element and one scale byte per 32.
        self.sizes = []
        for param in params.fsdp_params:
            weight = param._sharded_local_tensor
            if (
                weight.ndim != 3
                or weight.numel() % 128
                or param.fsdp_placement.dim != 0
                or param._orig_size[0] % param.mesh_info.shard_mesh_size
            ):
                raise ValueError(
                    "MXFP8 forward row gathering requires evenly sharded whole experts and whole scale packs"
                )
            self.sizes.append(weight.numel() + weight.numel() // 32)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        g = self.params
        stride = 2 * sum(self.sizes)
        if (
            async_op
            or g._training_state != TrainingState.FORWARD
            or not g._reshard_after_forward
            or g._use_post_forward_mesh
            or not g.unshard_in_backward
            or input_tensor.dtype != torch.uint8
            or input_tensor.shape != (stride,)
            or output_tensor.shape != (group.size() * stride,)
        ):
            return super().__call__(output_tensor, input_tensor, group, async_op=async_op)

        # The input can alias the local rank's slice of output. Pack before writing any rows.
        chunks = input_tensor.split([2 * n for n in self.sizes])
        payload = torch.cat([chunk[:n] for chunk, n in zip(chunks, self.sizes, strict=True)])
        rows = payload.new_empty((group.size(), payload.numel()))
        super().__call__(rows.flatten(), payload, group, async_op=False)

        # Keep FSDP's layout and views. Forward only reads rows. The backward
        # unshard fills both orientations before recomputation and input gradients.
        target = output_tensor.view(group.size(), stride)
        offset = 0
        for part in rows.split(self.sizes, dim=1):
            target.narrow(1, offset, part.size(1)).copy_(part)
            offset += 2 * part.size(1)


def use_forward_row_gather(model: torch.nn.Module) -> int:
    states = dict.fromkeys(m._get_fsdp_state() for m in model.modules() if isinstance(m, FSDPModule))
    groups = [
        group
        for state in states
        for group in state._fsdp_param_groups
        if group.fsdp_params
        and all(type(param._sharded_local_tensor) is MegaMoeMXFP8Master for param in group.fsdp_params)
    ]
    if not groups:
        raise ValueError("Forward row gathering requires sharded Mega MoE MXFP8 expert weights")
    for group in groups:
        if type(group._all_gather_comm) is not DefaultAllGather:
            raise ValueError("Forward row gathering requires the default FSDP all-gather")
        group._all_gather_comm = ForwardRowGather(group)
    return len(groups)
