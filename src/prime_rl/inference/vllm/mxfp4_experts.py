"""MXFP4 routed experts on Hopper with the numerics the trainer reproduces.

vLLM's online MXFP4 method quantizes expert weights with a Triton kernel per expert, and its codes keep negative zeros.
On sm90 this swaps in prime-kernels' quantizer: the same scales and decoded values as vLLM, every zero stored as +0,
all experts in one launch. The trainer's MXFP4 experts quantize the same way, byte for byte.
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

        # A prime-kernels release without the kernel does not know its name, and asking about it raises.
        known = "hopper_mxfp4" in prime_kernels.KERNELS
        if weight.is_cuda and known and prime_kernels.is_available("hopper_mxfp4", weight.device.index):
            return prime_kernels.load("hopper_mxfp4").quantize_mxfp4(weight.to(torch.bfloat16).contiguous())
        if weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (9, 0):
            if known:
                reason = prime_kernels.unavailable_reason("hopper_mxfp4", weight.device.index)
            else:
                reason = "this prime-kernels has no hopper_mxfp4"
            logger.warning_once(
                f"MXFP4 experts use vLLM's quantizer (same values, but zeros keep their sign): {reason}"
            )
        return original(weight)

    quantize_mxfp4_moe_weight._prime_rl_hopper = True
    online_mxfp4._quantize_mxfp4_moe_weight = quantize_mxfp4_moe_weight


def patch_humming_locks_across_reloads() -> None:
    """Keep the Humming MoE kernels' lock tensor across weight reloads.

    Every post-load rerun (a weight update) builds a new experts object, and captured CUDA graphs read the tensors of
    the first one. Humming's experts allocate a lock tensor for their split-K kernels but do not list it in
    `kept_constants`, so after a reload the graphs spin on the freed locks and the engine hangs. Listed, the rerun
    refills the first lock tensor in place (all zeros, as between kernels).
    """
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingExpertsBase

    if "locks" not in HummingExpertsBase.kept_constants:
        HummingExpertsBase.kept_constants = (*HummingExpertsBase.kept_constants, "locks")
