"""MXFP4 routed experts on Hopper with the numerics the trainer reproduces.

vLLM's online MXFP4 method quantizes expert weights with its Triton quantizer, whose E8M0 scale rounds the block max
to the nearest power of two (so the largest values can saturate) and which keeps negative zeros. On sm90 this swaps in
prime-kernels' quantizer: the smallest power-of-two scale that holds the block max, round to nearest even, every zero
stored as +0. The trainer's MXFP4 experts quantize the same way, byte for byte.
"""

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def patch_mxfp4_expert_quantizer() -> None:
    from vllm.model_executor.layers.quantization.online import mxfp4 as online_mxfp4

    original = online_mxfp4._quantize_mxfp4_moe_weight
    if getattr(original, "_prime_rl_hopper", False):
        return

    def quantize_mxfp4_moe_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import prime_kernels

        if weight.is_cuda and prime_kernels.is_available("hopper_mxfp4", weight.device.index):
            return prime_kernels.load("hopper_mxfp4").quantize_mxfp4(weight.to(torch.bfloat16).contiguous())
        if weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (9, 0):
            reason = prime_kernels.unavailable_reason("hopper_mxfp4", weight.device.index)
            logger.warning_once(f"MXFP4 experts use vLLM's quantizer, which the trainer does not reproduce: {reason}")
        return original(weight)

    quantize_mxfp4_moe_weight._prime_rl_hopper = True
    online_mxfp4._quantize_mxfp4_moe_weight = quantize_mxfp4_moe_weight
