"""Online NVFP4 linear layers with per-token activation scales: the numerics of the routed experts' `nvfp4_per_token`
MoE for dense layers, on the FP4 tensor cores.

vLLM's online quantizer runs NVFP4 linear weights only as W4A16. Selecting
`quantization_config.linear = {weight = "nvfp4", activation = "nvfp4_per_token"}` instead quantizes each activation row
with FlashInfer's per-token NVFP4 quantizer (the TRT-LLM MoE's, including `FLASHINFER_NVFP4_4OVER6`): decode scale
amax / (448 * 6) per row, E4M3 scales per 16 values. Weights go through vLLM's load-time NVFP4 quantizer (one FP32
scale per weight, shared by the TP ranks). FlashInfer's CuTe-DSL FP4 GEMM applies the per-row and per-weight scales
in its epilogue. An omitted or null activation keeps vLLM's W4A16 method.
"""

import torch

NVFP4_PER_TOKEN_GLOBAL_SCALE_INV = 1.0 / (448.0 * 6.0)


def _nvfp4_per_token_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, weight_global_scale: torch.Tensor, n: int
) -> torch.Tensor:
    from flashinfer import SfLayout, nvfp4_quantize
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import slice_nvfp4_output
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    packed, block_scales, token_scales = nvfp4_quantize(
        rows, NVFP4_PER_TOKEN_GLOBAL_SCALE_INV, sfLayout=SfLayout.layout_128x4, per_token_activation=True
    )
    alpha = token_scales.view(-1).float() * weight_global_scale
    out = flashinfer_scaled_fp4_mm(
        packed.view(torch.uint8), weight, block_scales, weight_scale, alpha, x.dtype, backend="cute-dsl"
    )
    return slice_nvfp4_output(out, n).reshape(*x.shape[:-1], n)


def _nvfp4_per_token_linear_fake(x, weight, weight_scale, weight_global_scale, n):
    return x.new_empty((*x.shape[:-1], n))


def patch_nvfp4_per_token_linear() -> None:
    from vllm.config import quantization as quantization_config
    from vllm.model_executor.layers.quantization.online import base as online_base
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase, _is_tp_sharded
    from vllm.model_executor.layers.quantization.online.nvfp4 import (
        Nvfp4WeightOnlyOnlineLinearMethod,
        _quantize_nvfp4,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        pad_nvfp4_weight_for_cutlass,
        swizzle_blockscale,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        amax_for_tp_weight_quant,
        kNvfp4DynamicToken,
        kNvfp4Static,
        weight_amax,
    )
    from vllm.model_executor.utils import replace_parameter
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="prime_rl_nvfp4_per_token_linear",
        op_func=_nvfp4_per_token_linear,
        fake_impl=_nvfp4_per_token_linear_fake,
    )

    class Nvfp4OnlineLinearMethod(Nvfp4WeightOnlyOnlineLinearMethod):
        """W4A16 as vLLM's, or W4A4 with per-token NVFP4 activations when the activation is `nvfp4_per_token`."""

        accepts_activation_override = True

        def __init__(self, activation_quant_key=None):
            super().__init__()
            self.activation_quant_key = activation_quant_key

        @classmethod
        def resolve_activation_quant_key(cls, activation_quant_key, explicit):
            if activation_quant_key not in (None, kNvfp4DynamicToken):
                raise NotImplementedError(
                    f"online NVFP4 linear supports activation nvfp4_per_token or null, got {activation_quant_key}"
                )
            return activation_quant_key

        @property
        def per_token(self) -> bool:
            return self.activation_quant_key == kNvfp4DynamicToken

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, *args, **kwargs):
            if not self.per_token:
                return super().create_weights(layer, input_size_per_partition, output_partition_sizes, *args, **kwargs)
            if input_size_per_partition % 64:
                raise ValueError(f"NVFP4 per-token linear needs K divisible by 64, got {input_size_per_partition}.")
            OnlineLinearBase.create_weights(
                self, layer, input_size_per_partition, output_partition_sizes, *args, **kwargs
            )

        def process_weights_after_loading(self, layer) -> None:
            if not self.per_token:
                return super().process_weights_after_loading(layer)
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            weight = self.get_weight_for_quantization(layer)
            amax = amax_for_tp_weight_quant(weight_amax(weight).float().reshape(1), _is_tp_sharded(layer))
            packed, scales, global_scale = _quantize_nvfp4(weight, amax)
            padded, _ = pad_nvfp4_weight_for_cutlass(packed)
            replace_parameter(layer, "weight", padded)
            replace_parameter(layer, "weight_scale", swizzle_blockscale(scales))
            replace_parameter(layer, "weight_global_scale", global_scale.reshape(()).float())
            self.release_requantization_source_weights(layer)
            layer._already_called_process_weights_after_loading = True

        def apply(self, layer, x, bias=None):
            if not self.per_token:
                return super().apply(layer, x, bias)
            out = torch.ops.vllm.prime_rl_nvfp4_per_token_linear(
                x, layer.weight, layer.weight_scale, layer.weight_global_scale, layer.output_size_per_partition
            )
            return out if bias is None else out + bias

    online_base._ONLINE_LINEAR_METHODS[kNvfp4Static] = Nvfp4OnlineLinearMethod
    # `weight = "nvfp4"` names the static NVFP4 weight key, as `"mxfp8"` does for MXFP8.
    quantization_config._WEIGHT_QUANT_KEY_NAMES.setdefault("nvfp4", kNvfp4Static)
