"""FSDP all-gather of MXFP8 weights.

MXFP8 scales cover 1 x 32 blocks, so a weight's cast along its rows (the forward GEMM operand, scaled along the input
dim) is not the transpose of its cast along its columns (the input-gradient operand, scaled along the output dim), and
cannot give it. By default an all-gather sends both casts, about as many bytes as bf16. The GEMMs it serves (the
forward, the activation-checkpoint recompute, the input gradient) read them instead of casting the weight themselves.

The casts start from the master's rounding to the FSDP param dtype, with the casts the GEMMs make from a bf16 weight
(`linear_rows`, `linear_columns`, `expert_rows`, `expert_columns`), so they are bitwise those of the bf16 all-gathered
weight. Each rank casts its own blocks, so a dense weight's rows split into whole 32-row blocks on every rank, and an
expert weight's experts split evenly.
"""

import functools
import importlib
from types import ModuleType

import torch
from torch import Tensor, nn
from torchao.prototype.mx_formats import ScaleCalculationMode
from torchao.prototype.mx_formats.config import MXFP8Dim0CastKernelChoice, MXFP8Dim1CastKernelChoice
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
from torchao.quantization.quantize_.common import KernelPreference

from prime_rl.trainer.models.layers.phase_gather import ForwardRows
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


def linear_rows(
    weight: Tensor, kernel_preference: KernelPreference, scaling_mode: ScaleCalculationMode
) -> tuple[Tensor, Tensor]:
    """The forward operand of a linear weight ``[out, in]``: data ``[out, in]``, scales ``[out, in / 32]``."""
    cast = mx_rows(weight, kernel_preference, scaling_mode)
    return cast.qdata, cast.scale.view(weight.shape[0], -1)


def linear_columns(
    weight: Tensor, kernel_preference: KernelPreference, scaling_mode: ScaleCalculationMode
) -> tuple[Tensor, Tensor]:
    """The input-gradient operand of a linear weight ``[out, in]``, as torchao lays out ``weight.t()``'s cast: data
    ``[in, out]``, scales ``[in, out / 32]``."""
    cast = mx_columns(weight, kernel_preference, scaling_mode)
    return cast.qdata, cast.scale


@functools.cache
def grouped_gemm_module() -> ModuleType:
    """prime-kernels' MXFP8 grouped GEMM: its quantizers, scale layouts and weight gradient."""
    import prime_kernels

    return importlib.import_module(f"{prime_kernels.load('mxfp8_moe').__name__}.grouped_gemm")


def expert_rows(weight: Tensor, gemm_module: ModuleType) -> tuple[Tensor, Tensor]:
    """The forward operand of an expert weight ``[E, N, K]``: data ``[E, N, K]`` and its scales in the per-expert block
    layout of prime-kernels' grouped GEMM."""
    data, scales = gemm_module._quantize_rows(weight)
    return data, gemm_module.triton_mx_block_rearrange_per_group_3d(scales)


def expert_columns(weight: Tensor, gemm_module: ModuleType) -> tuple[Tensor, Tensor]:
    """The input-gradient operand of an expert weight ``[E, N, K]``: ``[E, K, N]`` cast along N."""
    return expert_rows(weight.transpose(-2, -1).contiguous(), gemm_module)


class _MXFP8Weight(QuantizedWeight):
    """An all-gathered weight ``[..., out, in]`` as its row cast (the forward operand) and its column cast (the
    input-gradient operand)."""

    INNER = ("_row_data", "_row_scale", "_column_data", "_column_scale")


class MXFP8LinearWeight(_MXFP8Weight):
    """An all-gathered `MXFP8Linear` weight ``[out, in]``: `linear_rows`, and `linear_columns` transposed to ``[out,
    in]`` data and ``[out / 32, in]`` scales, so that both split by rows."""


class MXFP8ExpertWeight(_MXFP8Weight):
    """An all-gathered expert weight ``[E, N, K]``: `expert_rows` and `expert_columns`."""


class MXFP8LinearMaster(QuantizedMaster):
    """The master shard ``[rows, in]`` of an `MXFP8Linear` weight."""

    def __init__(self, tensor: Tensor, kernel_preference: KernelPreference, scaling_mode: ScaleCalculationMode):
        super().__init__(tensor)
        self._kernel_preference, self._scaling_mode = kernel_preference, scaling_mode

    def _state(self) -> tuple:
        return (self._kernel_preference, self._scaling_mode)

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        column_data, column_scale = linear_columns(shard, self._kernel_preference, self._scaling_mode)
        return (
            *linear_rows(shard, self._kernel_preference, self._scaling_mode),
            column_data.t().contiguous(),
            column_scale.t(),
        )

    def gathered(self, operands, dtype: torch.dtype) -> MXFP8LinearWeight:
        return MXFP8LinearWeight(*operands, dtype)


class MXFP8ExpertMaster(QuantizedMaster):
    """The master shard ``[experts, N, K]`` of a routed-expert weight of `MXFP8ExpertCompute`."""

    @classmethod
    def expert_master(cls, experts: nn.Module, name: str, num_shards: int):
        weight = getattr(experts, name)
        if weight.shape[1] % 128 or weight.shape[2] % 128:
            raise ValueError(
                "model.moe.compute.quantized_all_gather needs MXFP8 expert weights of whole 128 x 128 scale tiles, "
                f"got {name} of shape {tuple(weight.shape)}"
            )
        # A one-rank mesh copies the weight: nothing to save, and both casts on every copy cost more than the GEMMs'
        return cls if num_shards > 1 else None

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        gemm_module = grouped_gemm_module()
        return (*expert_rows(shard, gemm_module), *expert_columns(shard, gemm_module))

    def gathered(self, operands, dtype: torch.dtype) -> MXFP8ExpertWeight:
        return MXFP8ExpertWeight(*operands, dtype)


def all_gather_linear_weight_in_mxfp8(linear: nn.Module, num_shards: int) -> bool:
    """Make FSDP all-gather an `MXFP8Linear`'s weight in MXFP8 if its rows split into whole 32-row blocks over the
    ``num_shards`` ranks that shard it. Call before ``fully_shard``. Returns whether it did."""
    if linear.weight.shape[0] % (BLOCK * num_shards):
        return False
    linear.weight = wrap_master(
        linear.weight, lambda t: MXFP8LinearMaster(t, linear.kernel_preference, linear.scale_calculation_mode)
    )
    return True


class MegaMoeMXFP8Weight(_MXFP8Weight):
    """An all-gathered Mega MoE expert weight, as `MegaMoeMXFP8ExpertWeights` builds it: gate/up ``[E, 2I, H]`` as l1
    (rows) and l1_t (columns), or down ``[E, H, I]`` as l2 and l2_t. Each MN-major scale is held as its contiguous
    ``[E, K / 128, MN]`` storage."""


class MegaMoeMXFP8Master(QuantizedMaster):
    """The master shard of a Mega MoE expert weight: gate/up ``[experts, 2I, H]`` or down ``[experts, H, I]``."""

    def __init__(self, tensor: Tensor, gate_up: bool):
        super().__init__(tensor)
        self._gate_up = gate_up

    def _state(self) -> tuple:
        return (self._gate_up,)

    @classmethod
    def expert_master(cls, experts: nn.Module, name: str, num_shards: int):
        if experts.gate_up_proj is None:
            raise ValueError("model.moe.dispatch.quantized_all_gather needs the gate_up fusion")
        # A one-rank mesh copies the weight: nothing to save, and both casts on every copy cost more than the kernels'
        return (lambda t: cls(t, name == "gate_up_proj")) if num_shards > 1 else None

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        from prime_rl.trainer.models.layers.mega_moe import mxfp8_down_operands, mxfp8_gate_up_operands

        if self._gate_up:
            row, column = mxfp8_gate_up_operands(shard, transposed=True)
        else:
            row, column = mxfp8_down_operands(shard, forward=True, transposed=True)
        # MN-major scales travel as their contiguous storage
        return row[0], row[1].transpose(1, 2), column[0], column[1].transpose(1, 2)

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        operands, metadata = super().fsdp_pre_all_gather(mesh, outer_size, outer_stride, module, mp_policy)
        # Slice after the optional per-step cache so backward still gets both orientations.
        if metadata is None and (rows := ForwardRows.select(module, self)) is not None:
            return operands[:2], rows
        return operands, metadata

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if isinstance(metadata, ForwardRows):
            metadata.restore()
            metadata = None
        return super().fsdp_post_all_gather(all_gather_outputs, metadata, param_dtype, out=out)

    def gathered(self, operands, dtype: torch.dtype) -> MegaMoeMXFP8Weight:
        return MegaMoeMXFP8Weight(*operands, dtype)
