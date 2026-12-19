"""FSDP all-gather of NVFP4 expert weights.

An expert weight's local master shard is wrapped in `NVFP4ExpertMaster`, which FSDP all-gathers as vLLM's load-time
NVFP4 quantization of it (packed E2M1 values, E4M3 scales per 16 values, one FP32 scale per expert) instead of as a
bf16 copy: about 0.56 bytes per element instead of 2. The gathered weight (`NVFP4ExpertWeight`) goes straight into the
NVFP4 grouped GEMMs, and the backward requantizes it to MXFP8 as it requantizes a weight quantized in the GEMM call.
Each rank quantizes whole experts, whose scales depend on nothing else, from the master's rounding to the FSDP param
dtype, so the operands are bitwise those of the bf16 all-gathered weight.
"""

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.models.layers.quantized_weights import QuantizedMaster, QuantizedWeight, wrap_master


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

    @classmethod
    def _outer(cls, inner: tuple[Tensor, ...]) -> tuple[torch.Size, tuple[int, ...]]:
        num_experts, n, half_k = inner[0].shape
        return torch.Size((num_experts, n, 2 * half_k)), (n * 2 * half_k, 2 * half_k, 1)


class NVFP4ExpertMaster(QuantizedMaster):
    """The local master shard ``[experts, N, K]`` of a routed-expert weight of `NVFP4ExpertCompute`."""

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        return quantize_weights(shard)

    def gathered(self, operands: tuple[Tensor, ...], dtype: torch.dtype) -> NVFP4ExpertWeight:
        return NVFP4ExpertWeight(*operands, dtype)


def all_gather_expert_weights_in_nvfp4(experts: nn.Module, shard_size: int) -> None:
    """Make FSDP all-gather ``experts``' fused gate/up and down weights in NVFP4. Call before ``fully_shard``, which
    shards them on the expert dimension over ``shard_size`` ranks: each rank quantizes whole experts, so the experts
    must split evenly."""
    if experts.gate_up_proj is None:
        raise ValueError(
            "model.moe.compute.nvfp4_all_gather needs the gate_up fusion: gate and up share each expert's NVFP4 scale"
        )
    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts, name)
        local_experts = param.to_local().shape[0] if isinstance(param, DTensor) else param.shape[0]
        if local_experts % shard_size:
            raise ValueError(
                f"model.moe.compute.nvfp4_all_gather needs this rank's {local_experts} experts to split evenly over "
                f"the {shard_size} FSDP ranks that shard them"
            )
        experts.register_parameter(name, wrap_master(param, NVFP4ExpertMaster))
