"""FSDP all-gather of MXFP8 weights.

MXFP8 scales cover 1 x 32 blocks, so a weight's cast along its rows (the forward GEMM operand, scaled along the input
dim) is not the transpose of its cast along its columns (the input-gradient operand, scaled along the output dim).
FSDP's forward all-gather casts and sends only the row cast, and its backward all-gather both (the
activation-checkpoint recompute reads the row cast, the input gradient the column cast): about 1 and 2 bytes per
element instead of 2 and 2. The gathered weight (`MXFP8LinearWeight`, `MXFP8ExpertWeight`) holds buffers for both
casts, the same tensors in every all-gather, so compiled backward graphs read the refilled buffers; the column buffers
hold no memory between backward all-gathers. Only opaque custom ops read the column cast, so no compiled graph reads it
in the forward.

The casts start from the master's rounding to the FSDP param dtype, so they are bitwise those the GEMMs cast from the
bf16 all-gathered weight. Each rank casts its own blocks, so a dense weight's rows split into whole 32-row blocks on
every rank, and an expert weight's experts split evenly.
"""

import functools
import importlib
from types import ModuleType

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, free_storage
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats import ScaleCalculationMode
from torchao.prototype.mx_formats.config import MXFP8Dim0CastKernelChoice, MXFP8Dim1CastKernelChoice
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
from torchao.quantization.quantize_.common import KernelPreference

from prime_rl.trainer.models.layers.quantized_weights import QuantizedMaster, QuantizedWeight, wrap_master

BLOCK = 32


def mx_rows(t: Tensor, kernel_preference: KernelPreference, scaling_mode: ScaleCalculationMode) -> MXTensor:
    """``t`` cast to MXFP8 along its rows (1 x 32 blocks), as torchao's `mx_mm` casts its dim-0 operands."""
    return MXTensor.to_mx(
        t,
        torch.float8_e4m3fn,
        BLOCK,
        scaling_mode,
        kernel_preference,
        mxfp8_dim0_cast_kernel_choice=MXFP8Dim0CastKernelChoice.TRITON,
    )


def mx_columns(t: Tensor, kernel_preference: KernelPreference, scaling_mode: ScaleCalculationMode) -> MXTensor:
    """``t.t()`` cast to MXFP8 along its columns (32 x 1 blocks), as torchao's `mx_mm` casts its dim-1 operands."""
    return _to_mxfp8_dim1_kernel_wrapper(
        t, BLOCK, torch.float8_e4m3fn, t.dtype, kernel_preference, MXFP8Dim1CastKernelChoice.CUDA, scaling_mode
    )


@functools.cache
def grouped_gemm_module() -> ModuleType:
    """prime-kernels' MXFP8 grouped GEMM: its quantizers, scale layouts and weight gradient."""
    import prime_kernels

    return importlib.import_module(f"{prime_kernels.load('mxfp8_moe').__name__}.grouped_gemm")


class _MXFP8Weight(QuantizedWeight):
    """An all-gathered weight ``[..., out, in]`` as its row cast (the forward operand) and its column cast (the
    input-gradient operand). The column cast holds data only after a backward all-gather."""

    INNER = ("_row_data", "_row_scale", "_column_data", "_column_scale")


class MXFP8LinearWeight(_MXFP8Weight):
    """An all-gathered `MXFP8Linear` weight ``[out, in]``: its row cast (data ``[out, in]``, scales ``[out, in / 32]``)
    and its column cast stored by rows (data ``[out, in]``, scales ``[out / 32, in]``)."""


class MXFP8ExpertWeight(_MXFP8Weight):
    """An all-gathered expert weight ``[E, N, K]``: its cast along K (data ``[E, N, K]``) and its cast along N (data
    ``[E, K, N]``), each with its scales in the per-expert block layout of prime-kernels' grouped GEMM."""


class MegaMoeMXFP8Weight(_MXFP8Weight):
    """An all-gathered Mega MoE expert weight, as `MegaMoeMXFP8ExpertWeights` builds it: gate/up ``[E, 2I, H]`` as l1
    (rows) and l1_t (columns), or down ``[E, H, I]`` as l2 and l2_t. Each MN-major scale is held as its contiguous
    ``[E, K / 128, MN]`` storage."""


class _GatherState:
    """What a weight's master shards share: the FSDP parameter whose all-gather buffers they switch between phases,
    its group (which knows whether the backward all-gathers again), the row and column cast buffers, and the gathered
    operands' shapes after dim 0."""

    def __init__(self):
        self.fsdp_param: FSDPParam | None = None
        self.group: FSDPParamGroup | None = None
        self.row_outputs: list[Tensor] = []
        self.column_outputs: list[Tensor] = []
        self.shapes: tuple[torch.Size, ...] = ()

    def __repr__(self):  # in the master's compile cache key
        return "_GatherState()"


class _PhasedMaster(QuantizedMaster):
    """A master shard whose cast is its two row-cast operands followed by its two column-cast operands
    (``_operands``). A multi-rank mesh all-gathers the row cast in the forward and both casts in the backward
    (`link_phased_masters` gives the shard the FSDP parameter whose all-gather buffers it switches); a one-rank mesh
    copies both every time.

    The column cast holds data only after a backward all-gather, so only opaque custom ops may read it: a compiled
    backward's pure ops on it could be moved into the forward graph, which would read the unfilled buffers."""

    def __init__(self, tensor: Tensor, gather: _GatherState, *state):
        super().__init__(tensor)
        self._gather = gather

    def _state(self) -> tuple:
        return (self._gather,)

    def _operands(self, shard: Tensor, columns: bool) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor] | None]:
        """The row cast of ``shard`` and, if ``columns``, its column cast (else None)."""
        raise NotImplementedError

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        rows, columns = self._operands(shard, columns=True)
        return (*rows, *columns)

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        if mesh.size() == 1:  # FSDP copies the shard: no bytes to save
            return super().fsdp_pre_all_gather(mesh, outer_size, outer_stride, module, mp_policy)
        self._check_even_shard(mesh, outer_size)
        gather = self._gather
        if gather.fsdp_param is None:
            raise RuntimeError("The MXFP8 all-gather needs link_phased_masters(model) after fully_shard")
        # The backward all-gather, or a forward one that the backward does not repeat (FSDP's root unit and units
        # without reshard_after_forward)
        both = torch._C._current_graph_task_id() != -1 or gather.group.post_forward_mesh_info is None
        shard = self._tensor.to(mp_policy.param_dtype or self.dtype)
        # The first all-gather sizes the buffers of both casts
        rows, columns = self._operands(shard, columns=both or not gather.row_outputs)
        if not gather.row_outputs:
            gather.row_outputs = [_empty_output(t, mesh.size()) for t in rows]
            gather.column_outputs = [_empty_output(t, mesh.size()) for t in columns]
            gather.shapes = tuple(t.shape[1:] for t in (*rows, *columns))
        gather.fsdp_param.all_gather_outputs = gather.row_outputs + (gather.column_outputs if both else [])
        return ((*rows, *columns) if both else rows), gather.shapes

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        gather = self._gather
        if out is None and gather.row_outputs:  # the gathered weight views the buffers of both casts
            buffers = gather.row_outputs + gather.column_outputs
            all_gather_outputs, metadata = [buffer.view(-1, *shape) for buffer, shape in zip(buffers, metadata)], None
        return super().fsdp_post_all_gather(all_gather_outputs, metadata, param_dtype, out=out)


def _empty_output(operand: Tensor, mesh_size: int) -> Tensor:
    """A gathered-operand buffer that holds no memory until FSDP allocates it for an all-gather."""
    output = operand.new_empty(operand.numel() * mesh_size)
    free_storage(output)
    return output


class MXFP8LinearMaster(_PhasedMaster):
    """The master shard ``[rows, in]`` of an `MXFP8Linear` weight."""

    def __init__(
        self,
        tensor: Tensor,
        gather: _GatherState,
        kernel_preference: KernelPreference,
        scaling_mode: ScaleCalculationMode,
    ):
        super().__init__(tensor, gather)
        self._kernel_preference, self._scaling_mode = kernel_preference, scaling_mode

    def _state(self) -> tuple:
        return (self._gather, self._kernel_preference, self._scaling_mode)

    def _operands(self, shard, columns):
        rows = mx_rows(shard, self._kernel_preference, self._scaling_mode)
        row_operands = (rows.qdata, rows.scale.view(shard.shape[0], -1))
        if not columns:
            return row_operands, None
        cast = mx_columns(shard, self._kernel_preference, self._scaling_mode)
        # The column cast's data is stored [in, rows] and its scales [rows / 32, in]: gather both by rows
        return row_operands, (cast.qdata.t().contiguous(), cast.scale.t())

    def gathered(self, operands, dtype: torch.dtype) -> MXFP8LinearWeight:
        return MXFP8LinearWeight(*operands, dtype)


class MXFP8ExpertMaster(_PhasedMaster):
    """The master shard ``[experts, N, K]`` of a routed-expert weight of `MXFP8ExpertCompute`."""

    def _operands(self, shard, columns):
        mx = grouped_gemm_module()
        row_data, row_scales = mx._quantize_rows(shard)
        rows = (row_data, mx.triton_mx_block_rearrange_per_group_3d(row_scales))
        if not columns:
            return rows, None
        column_data, column_scales = mx._quantize_rows(shard.transpose(-2, -1).contiguous())
        return rows, (column_data, mx.triton_mx_block_rearrange_per_group_3d(column_scales))

    def gathered(self, operands, dtype: torch.dtype) -> MXFP8ExpertWeight:
        return MXFP8ExpertWeight(*operands, dtype)


class MegaMoeMXFP8Master(_PhasedMaster):
    """The master shard of a Mega MoE expert weight: gate/up ``[experts, 2I, H]`` or down ``[experts, H, I]``."""

    def __init__(self, tensor: Tensor, gather: _GatherState, gate_up: bool):
        super().__init__(tensor, gather)
        self._gate_up = gate_up

    def _state(self) -> tuple:
        return (self._gather, self._gate_up)

    def _operands(self, shard, columns):
        from prime_rl.trainer.models.layers.mega_moe import mxfp8_down_operands, mxfp8_gate_up_operands

        if self._gate_up:
            row, column = mxfp8_gate_up_operands(shard, transposed=columns)
        else:
            row, column = mxfp8_down_operands(shard, forward=True, transposed=columns)
        return (row[0], row[1].transpose(1, 2)), None if column is None else (column[0], column[1].transpose(1, 2))

    def gathered(self, operands, dtype: torch.dtype) -> MegaMoeMXFP8Weight:
        return MegaMoeMXFP8Weight(*operands, dtype)


def all_gather_linear_weight_in_mxfp8(linear: nn.Module, shard_size: int) -> bool:
    """Make FSDP all-gather an `MXFP8Linear`'s weight in MXFP8 if its rows split into whole 32-row blocks over the
    ``shard_size`` ranks that shard it. Call before ``fully_shard``. Returns whether it did."""
    if linear.weight.shape[0] % (BLOCK * shard_size):
        return False
    linear.weight = wrap_master(
        linear.weight,
        lambda t: MXFP8LinearMaster(t, _GatherState(), linear.kernel_preference, linear.scale_calculation_mode),
    )
    return True


def all_gather_expert_weights_in_mxfp8(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights in MXFP8. Call before ``fully_shard``, which shards them on the
    expert dimension over ``shard_size`` ranks: each rank casts whole experts, so the experts must split evenly."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        local = param.to_local() if isinstance(param, DTensor) else param
        if local.shape[0] % shard_size:
            raise ValueError(
                f"model.moe.compute.fp8_all_gather needs this rank's {local.shape[0]} experts to split evenly over the "
                f"{shard_size} FSDP ranks that shard them"
            )
        if local.shape[1] % 128 or local.shape[2] % 128:
            raise ValueError(
                f"model.moe.compute.fp8_all_gather needs expert weights of whole 128 x 128 scale tiles, got "
                f"{tuple(local.shape[1:])}"
            )
        experts.register_parameter(name, wrap_master(param, lambda t: MXFP8ExpertMaster(t, _GatherState())))


def all_gather_mega_moe_weights_in_mxfp8(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather a Mega MoE layer's fused gate/up and down weights as their MXFP8 Mega MoE operands. Call
    before ``fully_shard``, which shards them on the expert dimension over ``shard_size`` ranks: each rank casts whole
    experts, so each rank's experts must split evenly."""
    if experts.gate_up_proj is None:
        raise ValueError("model.moe.dispatch.fp8_all_gather needs the gate_up fusion")
    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts, name)
        local = param.to_local() if isinstance(param, DTensor) else param
        if local.shape[0] % shard_size:
            raise ValueError(
                f"model.moe.dispatch.fp8_all_gather needs this rank's {local.shape[0]} experts to split evenly over "
                f"the {shard_size} FSDP ranks that shard them"
            )
        gate_up = name == "gate_up_proj"
        experts.register_parameter(
            name, wrap_master(param, lambda t, gate_up=gate_up: MegaMoeMXFP8Master(t, _GatherState(), gate_up))
        )


def link_phased_masters(model: nn.Module) -> None:
    """Give each MXFP8 master shard the FSDP parameter that all-gathers it and its group. Call after ``fully_shard``."""
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        for group in module._get_fsdp_state()._fsdp_param_groups:
            for fsdp_param in group.fsdp_params:
                local = fsdp_param.sharded_param._local_tensor
                if isinstance(local, _PhasedMaster):
                    local._gather.fsdp_param, local._gather.group = fsdp_param, group
