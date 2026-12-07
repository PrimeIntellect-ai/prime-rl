"""FSDP all-gather of NVFP4 expert weights, quantized once per optimizer step.

An expert weight's local shard is wrapped in `NVFP4ExpertShard`, which FSDP all-gathers as vLLM's load-time NVFP4
quantization of it (packed E2M1 values, E4M3 scales per 16 values, one FP32 scale per expert) instead of as a bf16
copy: about 0.56 bytes per element instead of 2. The gathered weight (`NVFP4ExpertWeight`) goes straight into the
NVFP4 grouped GEMMs, and the backward requantizes it to MXFP8 as it requantizes a weight quantized in the GEMM call.
Each rank quantizes whole experts, whose scales depend on nothing else, from the master's rounding to the FSDP param
dtype, so the operands are bitwise those of the bf16 all-gathered weight.
"""

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.layers.quantized_weights import QuantizedWeight, QuantizedWeightShard, wrap_parameter


def quantize_weights(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """vLLM's load-time quantizer for ``[E, N, K]`` expert weights: packed E2M1, E4M3 block scales, and one FP32
    decode scale per expert."""
    from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_moe_weight_to_nvfp4

    packed, block_scales, expert_scales = _quantize_moe_weight_to_nvfp4(weight.bfloat16())
    num_experts, n, k = weight.shape
    return (
        packed.view(torch.uint8).view(num_experts, n, k // 2),
        block_scales.view(torch.float8_e4m3fn).view(num_experts, n, k // 16),
        expert_scales,
    )


class NVFP4ExpertWeight(QuantizedWeight):
    """An all-gathered expert weight ``[E, N, K]`` as its NVFP4 operands: packed values ``[E, N, K / 2]``, block scales
    ``[E, N, K / 16]`` and per-expert scales ``[E]``."""

    INNER = ("_packed", "_block_scales", "_expert_scales")

    @staticmethod
    def __new__(
        cls, packed: Tensor, block_scales: Tensor, expert_scales: Tensor, dtype: torch.dtype, transposed: bool = False
    ):
        num_experts, n, half_k = packed.shape
        shape = (num_experts, 2 * half_k, n) if transposed else (num_experts, n, 2 * half_k)
        return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=packed.device)

    def __init__(
        self, packed: Tensor, block_scales: Tensor, expert_scales: Tensor, dtype: torch.dtype, transposed: bool = False
    ):
        self._packed, self._block_scales, self._expert_scales = packed, block_scales, expert_scales
        self._transposed = transposed


class NVFP4ExpertShard(QuantizedWeightShard):
    """The master shard ``[experts, N, K]`` of a routed-expert weight of `NVFP4ExpertCompute`."""

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        return quantize_weights(shard)

    def gathered(self, operands, dtype: torch.dtype) -> NVFP4ExpertWeight:
        return NVFP4ExpertWeight(*operands, dtype)


def all_gather_expert_weights_in_nvfp4(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' fused gate/up and down weights in NVFP4. Call before ``fully_shard``, which
    shards them on the expert dimension over ``shard_size`` ranks: each rank quantizes whole experts, so the experts
    must split evenly."""
    if experts.gate_up_proj is None:
        raise ValueError(
            "model.moe.compute.quantized_all_gather needs the gate_up fusion: gate and up share each expert's NVFP4 "
            "scale"
        )
    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts, name)
        local = param.to_local() if isinstance(param, DTensor) else param
        if local.shape[0] % shard_size:
            raise ValueError(
                f"model.moe.compute.quantized_all_gather needs the {local.shape[0]} experts of each rank to split "
                f"evenly over the {shard_size} FSDP ranks that shard them"
            )
        experts.register_parameter(name, wrap_parameter(param, NVFP4ExpertShard))
