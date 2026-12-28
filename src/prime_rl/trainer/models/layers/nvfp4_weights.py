"""FSDP all-gather of NVFP4 expert weights.

An expert weight's local master shard is wrapped in `NVFP4ExpertMaster`, which FSDP all-gathers as vLLM's load-time
NVFP4 quantization of it (packed E2M1 values, E4M3 scales per 16 values, one FP32 scale per expert) instead of as a
bf16 copy: about 0.56 bytes per element instead of 2. The gathered weight (`NVFP4ExpertWeight`) goes straight into the
NVFP4 grouped GEMMs, and the backward requantizes it to MXFP8 as it requantizes a weight quantized in the GEMM call.
Each rank quantizes whole experts, whose scales depend on nothing else, from the master's rounding to the FSDP param
dtype, so the operands are bitwise those of the bf16 all-gathered weight.
"""

import functools

import torch
from torch import Tensor, nn

from prime_rl.trainer.models.layers.quantized_weights import QuantizedMaster, QuantizedWeight


@functools.cache
def hopper_kernels():
    """prime-kernels' sm90 NVFP4 kernels: the engines' quantizers, bit-exact with Blackwell's."""
    import prime_kernels

    if reason := prime_kernels.unavailable_reason("hopper_nvfp4"):
        raise RuntimeError(f"NVFP4 experts on SM90 need prime-kernels' hopper_nvfp4 kernels: {reason}")
    return prime_kernels.load("hopper_nvfp4")


@torch.library.custom_op("prime_rl::nvfp4_sm90_quantize_weights", mutates_args=())
def _sm90_quantize_weights(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The sm90 quantizer with vLLM's per-expert scale ``448 * 6 / amax``. An op, so that a compiled region computes
    the scales as vLLM does."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax

    amax = weight_amax(weight.flatten(1), dim=-1).to(torch.float32).clamp_min(1e-8)
    global_scale = (6.0 * 448.0) / amax
    packed, block_scales = hopper_kernels().quantize_weight(weight, global_scale)
    return packed, block_scales, 1.0 / global_scale


@_sm90_quantize_weights.register_fake
def _sm90_quantize_weights_fake(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    num_experts, n, k = weight.shape
    return (
        weight.new_empty(num_experts, n, k // 2, dtype=torch.uint8),
        weight.new_empty(num_experts, n, k // 16, dtype=torch.uint8),
        weight.new_empty(num_experts, dtype=torch.float32),
    )


def quantize_weights(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """vLLM's load-time quantizer for ``[E, N, K]`` expert weights: packed E2M1, E4M3 block scales, and one FP32
    decode scale per expert. On SM90, vLLM's quantizer is SM100-only: the sm90 one, with vLLM's per-expert scale
    ``448 * 6 / amax``, gives the same bits."""
    num_experts, n, k = weight.shape
    if torch.cuda.get_device_capability(weight.device)[0] == 9:
        packed, block_scales, expert_scales = _sm90_quantize_weights(weight.bfloat16().contiguous())
    else:
        from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_moe_weight_to_nvfp4

        packed, block_scales, expert_scales = _quantize_moe_weight_to_nvfp4(weight.bfloat16())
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

    @classmethod
    def expert_master(cls, experts: nn.Module, name: str, num_shards: int):
        if experts.gate_up_proj is None:
            raise ValueError(
                "model.moe.compute.quantized_all_gather with NVFP4 experts needs the gate_up fusion: gate and up share "
                "each expert's NVFP4 scale"
            )
        # A one-rank mesh copies the weight: nothing to save, and a quantization on every copy costs as much as the
        # GEMMs' own
        return cls if num_shards > 1 else None

    def cast(self, shard: Tensor) -> tuple[Tensor, ...]:
        return quantize_weights(shard)

    def gathered(self, operands: tuple[Tensor, ...], dtype: torch.dtype) -> NVFP4ExpertWeight:
        return NVFP4ExpertWeight(*operands, dtype)
