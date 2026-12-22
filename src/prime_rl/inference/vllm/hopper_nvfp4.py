"""vLLM's online ``moe="nvfp4_per_token"`` / ``linear="mxfp8"`` quantization on Hopper, with Blackwell numerics.

On Blackwell vLLM runs these with FlashInfer: trtllm-gen NVFP4 MoE (per-token 4/6 activation quantization) and
cute-dsl MXFP8 GEMMs. vLLM refuses NVFP4 MoE below sm100 and runs MXFP8 linears there as W8A16. These methods
reproduce the Blackwell quantized operands, routing and finalize bit for bit with prime-kernels' ``hopper_nvfp4``
and multiply the exactly dequantized operands on tensor cores; only the FP32 accumulation order differs.
"""

import prime_kernels
import torch
import torch.nn.functional as F
from torch.nn import Module
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, RoutingMethodType
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_moe_weight_quant,
    kNvfp4DynamicToken,
    weight_amax,
)
from vllm.model_executor.utils import replace_parameter


def _kernels():
    return prime_kernels.load("hopper_nvfp4")


def _quantize_moe_weight(weight: torch.Tensor, moe_tp_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """vLLM's ``_quantize_moe_weight_to_nvfp4`` with the sm90 quantizer (per-expert global scale 448 * 6 / amax),
    repacked into the expert GEMM's operand layout."""
    amax = weight_amax(weight.flatten(1), dim=-1).to(torch.float32)
    amax = amax_for_moe_weight_quant(amax, moe_tp_size).clamp_min(1e-8)
    global_scale = (6.0 * 448.0) / amax
    kernels = _kernels()
    codes, block_scale = kernels.repack_weight(*kernels.quantize_weight(weight.contiguous(), global_scale))
    return codes, block_scale, (1.0 / global_scale).to(torch.float32)


def _block_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    """Rows per expert block: 8-32 stream NVFP4 activations (decode), 64 / 128 run WGMMA on FP16 activations."""
    rows_per_expert = num_tokens * top_k / num_experts
    for block_m, max_rows in ((8, 4), (16, 12), (32, 24), (64, 96)):
        if rows_per_expert <= max_rows:
            return block_m
    return 128


class HopperNvfp4OnlineMoEMethod(OnlineMoEMethodBase):
    """``Nvfp4OnlineMoEMethod`` + FlashInfer trtllm-gen MoE semantics on sm90: renormalize routing, per-token 4/6
    NVFP4 activations for both GEMMs (the GEMM2 input is the BF16 SwiGLU output), BF16 expert outputs, FP32 finalize."""

    activation_quant_key = kNvfp4DynamicToken

    def __init__(self, *, moe: FusedMoEConfig):
        super().__init__(moe)
        unsupported = {
            "expert parallelism": moe.use_ep,
            "biases": moe.has_bias,
            f"activation {moe.activation}": moe.activation != MoEActivation.SILU,
            f"routing {moe.routing_method}": moe.routing_method != RoutingMethodType.RenormalizeNaive,
            f"top-{moe.experts_per_token} of {moe.num_experts}": moe.experts_per_token != 8 or moe.num_experts > 256,
            f"router logits {moe.router_logits_dtype}": moe.router_logits_dtype not in (torch.bfloat16, torch.float32),
        }
        bad = [name for name, hit in unsupported.items() if hit]
        if bad:
            raise ValueError(f"Hopper nvfp4_per_token MoE does not support {', '.join(bad)}")

    @property
    def is_monolithic(self) -> bool:
        return True

    def get_fused_moe_quant_config(self, layer: Module) -> None:
        return None

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        w13, w2 = self.get_weights_for_quantization(layer)
        for name, weight in (("w13", w13), ("w2", w2)):
            codes, block_scale, decode_scale = _quantize_moe_weight(weight, self.moe.tp_size)
            replace_parameter(layer, f"{name}_weight", codes)
            replace_parameter(layer, f"{name}_weight_scale", block_scale)
            replace_parameter(layer, f"{name}_weight_scale_2", decode_scale)
        self.release_requantization_source_weights(layer)
        layer._already_called_process_weights_after_loading = True

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kernels = _kernels()
        num_tokens, hidden = x.shape
        top_k = self.moe.experts_per_token
        topk_ids, topk_weights = kernels.route(router_logits.contiguous(), top_k)
        block_m = _block_m(num_tokens, top_k, layer.local_num_experts)
        sorted_ids, expert_ids, num_padded = moe_align_block_size(topk_ids, block_m, layer.local_num_experts)
        w13 = (layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2)
        w2 = (layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2)
        routing = (sorted_ids, expert_ids, num_padded, top_k)

        intermediate = x.new_empty(num_tokens * top_k, layer.w13_weight.shape[1] * 8)
        kernels.moe_gemm(kernels.quantize_act(x.contiguous()), w13, intermediate, *routing, True, True, block_m)
        expert_out = x.new_empty(num_tokens * top_k, hidden)
        kernels.moe_gemm(kernels.quantize_act(intermediate), w2, expert_out, *routing, False, False, block_m)
        return kernels.moe_finalize(expert_out, topk_weights, x.new_empty(num_tokens, hidden))


_E4M3_GEMM_MAX_ROWS = 32


def _linear_block_m(num_rows: int, k: int) -> int:
    """Input rows per CTA of ``mxfp8_linear`` (tuned on the Qwen3.6 dense shapes)."""
    if num_rows <= 8 or k >= 4096:
        return 8
    if k <= 1024 or num_rows > 24:
        return 16
    return 16 if num_rows <= 16 else 24


def _e4m3_gemm_supported(n: int, k: int) -> bool:
    chunks = k // 64
    return (
        k % 64 == 0
        and n % 16 == 0
        and (chunks % 16 == 0 or 16 % chunks == 0)
        and (n // 16) % (16 // min(chunks, 16)) == 0
    )


@torch.library.custom_op("prime_rl::hopper_mxfp8_linear", mutates_args=())
def hopper_mxfp8_linear(
    x: torch.Tensor, weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """``mxfp8(x) @ mxfp8(W)^T``: decode-sized inputs run the E4M3 GEMM on the repacked weight, larger ones the BF16
    GEMM on the quantize-dequantized operands."""
    kernels = _kernels()
    if x.shape[0] <= _E4M3_GEMM_MAX_ROWS and codes.numel() > 0:
        out = x.new_empty(x.shape[0], weight.shape[0])
        kernels.mxfp8_linear(x, (codes, scales), out, _linear_block_m(x.shape[0], x.shape[1]))
        return out
    return F.linear(kernels.mxfp8_fake_quant(x), weight)


@hopper_mxfp8_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])


class HopperMxfp8OnlineLinearMethod(OnlineLinearBase):
    """``Mxfp8OnlineLinearMethod`` on sm90: MXFP8 x MXFP8 with exact products and FP32 accumulation. The weight is
    kept as repacked E4M3 for decode and as its exact BF16 dequantization for larger inputs. Layers FlashInfer's MXFP8
    GEMM rejects on Blackwell (N or K < 128) run there as Marlin W8A16, so their input stays BF16 here too."""

    activation_quant_key = None

    def create_weights(
        self,
        layer: Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if input_size_per_partition % 32 != 0:
            raise ValueError(f"MXFP8 requires input_size_per_partition ({input_size_per_partition}) divisible by 32.")
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        self.quantize_input = sum(output_partition_sizes) >= 128 and input_size_per_partition >= 128

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        kernels = _kernels()
        weight = self.get_weight_for_quantization(layer).contiguous()
        layer.input_scale = None
        n, k = weight.shape
        if self.quantize_input and _e4m3_gemm_supported(n, k):
            codes, scales = kernels.repack_mxfp8_weight(*kernels.quantize_mxfp8(weight))
        else:
            codes, scales = weight.new_empty(0, dtype=torch.uint8), weight.new_empty(0, dtype=torch.uint8)
        replace_parameter(layer, "weight_codes", codes)
        replace_parameter(layer, "weight_scale", scales)
        replace_parameter(layer, "weight", kernels.mxfp8_fake_quant(weight))
        self.release_requantization_source_weights(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if not self.quantize_input:
            return F.linear(x, layer.weight, bias)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        out = hopper_mxfp8_linear(x2, layer.weight, layer.weight_codes, layer.weight_scale)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


def patch_hopper_nvfp4() -> None:
    """Route vLLM's online NVFP4 MoE and MXFP8 linear methods to the Hopper ones on sm90."""
    from vllm.model_executor.layers.quantization.online import base
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static, kNvfp4Static
    from vllm.platforms import current_platform

    if not (current_platform.is_cuda() and current_platform.is_device_capability_family(90)):
        return
    if "hopper_nvfp4" not in prime_kernels.KERNELS or not prime_kernels.is_available("hopper_nvfp4"):
        return
    base._ONLINE_MOE_METHODS[kNvfp4Static] = HopperNvfp4OnlineMoEMethod
    base._ONLINE_LINEAR_METHODS[kMxfp8Static] = HopperMxfp8OnlineLinearMethod
