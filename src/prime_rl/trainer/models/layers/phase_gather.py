"""Forward-only MXFP8 operands through FSDP2's per-weight gather extensions."""

from dataclasses import dataclass

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam


@dataclass
class ForwardRows:
    """Keep the four persistent views while FSDP packs and copies out only two."""

    param: FSDPParam
    outputs: list[torch.Tensor]

    @classmethod
    def select(cls, module: torch.nn.Module, weight: torch.Tensor) -> "ForwardRows | None":
        group = getattr(module, "_mxfp8_row_group", None)
        if (
            group is None
            or group._training_state != TrainingState.FORWARD
            or not group._reshard_after_forward
            or group._use_post_forward_mesh
            or not group.unshard_in_backward
        ):
            return None
        for param in group.fsdp_params:
            if param._sharded_local_tensor is weight:
                outputs = param.all_gather_outputs
                # The first gather establishes all four views on the unsharded weight.
                if len(outputs) != 4:
                    return None
                param.all_gather_outputs = outputs[:2]
                return cls(param, outputs)
        return None

    def restore(self) -> None:
        self.param.all_gather_outputs = self.outputs
        # Compiled forwards can still receive both views as arguments. Keep their storage valid.
        self.param.alloc_all_gather_outputs()


def use_forward_row_gather(model: torch.nn.Module) -> int:
    from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master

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
        for param in group.fsdp_params:
            weight = param._sharded_local_tensor
            if (
                weight.ndim != 3
                or param.fsdp_placement.dim != 0
                or param._orig_size[0] % group.mesh_info.shard_mesh_size
            ):
                raise ValueError("MXFP8 forward row gathering requires evenly sharded whole experts")
            # Full offload can replace the local master during setup. The owning module survives that cast.
            param._module_info.module._mxfp8_row_group = group
    return len(groups)
