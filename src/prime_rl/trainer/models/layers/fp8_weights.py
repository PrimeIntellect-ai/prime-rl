"""The 128 x 128-block FP8 format of `quantized_weights`, read by the DeepGEMM GEMMs of `Float8BlockwiseLinear` and
`DeepGemmFP8ExpertCompute`.

Each rank casts its own blocks, so a shard must hold whole blocks: a dense weight's rows split into whole 128-row
blocks on every rank, an expert weight's experts split evenly.
"""

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.kernels.fp8_utils import (
    GROUP_ALIGNMENT,
    grouped_per_block_cast_to_fp8_triton,
    ue8m0_for_device,
)
from prime_rl.trainer.models.layers.quantized_weights import QuantizedWeight, QuantizedWeightShard, wrap_parameter

BLOCK = GROUP_ALIGNMENT


class Fp8Weight(QuantizedWeight):
    """An all-gathered weight ``[..., out, in]`` as FP8 data and its 128 x 128-block scales ``[..., out / 128, in /
    128]``."""

    INNER = ("_data", "_scale")

    @staticmethod
    def __new__(cls, data: Tensor, scale: Tensor, dtype: torch.dtype, transposed: bool = False):
        shape, stride = data.shape, data.stride()
        if transposed:
            shape = (*shape[:-2], shape[-1], shape[-2])
            stride = (*stride[:-2], stride[-1], stride[-2])
        return torch.Tensor._make_wrapper_subclass(cls, shape, strides=stride, dtype=dtype, device=data.device)

    def __init__(self, data: Tensor, scale: Tensor, dtype: torch.dtype, transposed: bool = False):
        self._data = data
        self._scale = scale
        self._transposed = transposed


def blocks(weight: Fp8Weight) -> tuple[Tensor, Tensor]:
    """The FP8 blocks of ``weight`` as the GEMM operand of its current orientation: the gathered ones, or their
    transpose (a block's scale is the same either way, so the transpose is the same quantization)."""
    if not weight._transposed:
        return weight._data, weight._scale
    data, scale = weight._data, weight._scale
    data_t = data.view(torch.uint8).transpose(-2, -1).contiguous().view(data.dtype)
    return data_t, scale.transpose(-2, -1).contiguous()


class Fp8WeightShard(QuantizedWeightShard):
    def cast(self, shard: Tensor) -> tuple[Tensor, Tensor]:
        data, scale = grouped_per_block_cast_to_fp8_triton(
            shard if shard.ndim == 3 else shard.unsqueeze(0), ue8m0_for_device(shard.device), BLOCK
        )
        return data.view(shard.shape), scale.view(*shard.shape[:-2], *scale.shape[-2:])

    def gathered(self, operands: tuple[Tensor, Tensor], dtype: torch.dtype) -> Fp8Weight:
        return Fp8Weight(*operands, dtype)


def all_gather_dense_weight_in_fp8(linear: nn.Linear, shard_size: int) -> bool:
    """Make FSDP all-gather ``linear``'s weight in FP8 if its rows split into whole 128-row blocks over the
    ``shard_size`` ranks that shard it. Call before ``fully_shard``. Returns whether it did."""
    if linear.weight.shape[0] % (BLOCK * shard_size):
        return False
    linear.weight = wrap_parameter(linear.weight, Fp8WeightShard)
    return True


def all_gather_expert_weights_in_fp8(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' 3-D weights in FP8. Call before ``fully_shard``, which shards them on the
    expert dimension over ``shard_size`` ranks: each rank casts whole experts, so the experts must split evenly."""
    for name, param in list(experts.named_parameters(recurse=False)):
        if param.ndim != 3:
            continue
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % shard_size:
            raise ValueError(
                f"model.moe.compute.quantized_all_gather needs the {local_experts} experts of each rank to split "
                f"evenly over the {shard_size} FSDP ranks that shard them"
            )
        experts.register_parameter(name, wrap_parameter(param, Fp8WeightShard))
