"""Dense linears with the numerics of the engines' online NVFP4 per-token linear (``quantization_config.linear =
{weight = "nvfp4", activation = "nvfp4_per_token"}``, prime-rl's vLLM patch).

Forward: activations through FlashInfer's per-token NVFP4 quantizer, the weight through vLLM's load-time NVFP4
quantizer, the GEMM on the FP4 tensor cores with an FP32 result, and the per-token times per-weight scale applied before
the single BF16 rounding: the NVFP4 routed experts' path with one group. vLLM fuses some linears into one (q, k and v;
gate and up; a Gated DeltaNet's qkv and z) and quantizes the fused weight with one scale, so the linears of a scale
group share the scale of their joint absolute maximum.

Backward: MXFP8 dgrad and wgrad on the forward's NVFP4 operands, as the NVFP4 experts.
"""

import importlib
import os
import re
from collections.abc import Sequence

import torch
from torch import nn

from prime_rl.trainer.models.kernels.nvfp4_epilogue import nvfp4_epilogue
from prime_rl.trainer.models.layers.nvfp4_experts import _mxfp8_backward, _nvfp4_grouped_mm, quantize_activations
from prime_rl.utils.logger import get_logger


def quantize_weight(weight: torch.Tensor, amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """vLLM's load-time NVFP4 quantization of a dense ``[N, K]`` weight with the scale of ``amax``, as the engines'
    online linear method runs it: packed E2M1 ``[1, N, K / 2]``, E4M3 block scales ``[1, N, K / 16]`` and the FP32
    decode scale ``[1]``."""
    from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4

    packed, block_scales, decode_scale = _quantize_nvfp4(weight.bfloat16().contiguous(), amax)
    return packed.unsqueeze(0), block_scales.view(torch.float8_e4m3fn).unsqueeze(0), decode_scale.reshape(1).float()


class _NVFP4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, amax, four_over_six, mxfp8):
        rows = x.shape[0]
        x_quantized = quantize_activations(x, four_over_six)
        w_quantized = quantize_weight(weight, amax)
        out = x.new_empty(rows, weight.shape[0])
        token_scales, weight_scale = x_quantized[2], w_quantized[2]

        def epilogue(result, expert, start):
            block = slice(start, start + len(result))
            nvfp4_epilogue(result, token_scales[block], weight_scale, expert, out[block])

        _nvfp4_grouped_mm(x_quantized, w_quantized, [0, rows], epilogue)
        ctx.save_for_backward(*x_quantized, *w_quantized)
        ctx.mxfp8 = mxfp8
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x_packed, x_block_scales, token_scales, *w_quantized = ctx.saved_tensors
        offsets = torch.tensor([x_packed.shape[0]], dtype=torch.int32, device=grad_output.device)
        grad_input, grad_weight = _mxfp8_backward(
            grad_output.bfloat16().contiguous(),
            (x_packed, x_block_scales, token_scales),
            tuple(w_quantized),
            offsets,
            ctx.mxfp8,
            *ctx.needs_input_grad[:2],
        )
        return grad_input, None if grad_weight is None else grad_weight[0], None, None, None


class NVFP4Linear(nn.Linear):
    """``nn.Linear`` on NVFP4 operands; ``scale_group`` holds the linears it shares its weight scale with, itself
    included."""

    def __init__(self, in_features: int, out_features: int, bias: bool, *, four_over_six: bool, mxfp8, **kwargs):
        super().__init__(in_features, out_features, bias, **kwargs)
        self.four_over_six = four_over_six
        self.mxfp8 = mxfp8
        self.scale_group: tuple[nn.Linear, ...] = (self,)

    def __setattr__(self, name, value):
        # Siblings are referenced, not registered as submodules.
        if name == "scale_group":
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    # Eager kernels with host-side sizes: nothing for the compiler to fuse.
    @torch.compiler.disable
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax

        amax = torch.stack([weight_amax(linear.weight.detach()).float() for linear in self.scale_group]).amax()
        x = input.reshape(-1, self.in_features).bfloat16()
        rows = x.shape[0]
        # The MXFP8 backward takes whole groups of TOKEN_GROUP_ALIGNMENT rows.
        padded = -(-rows // self.mxfp8.TOKEN_GROUP_ALIGNMENT) * self.mxfp8.TOKEN_GROUP_ALIGNMENT
        if padded != rows:
            x = torch.nn.functional.pad(x, (0, 0, 0, padded - rows))
        out = _NVFP4Linear.apply(x, self.weight, amax.reshape(1), self.four_over_six, self.mxfp8)[:rows]
        out = out.reshape(*input.shape[:-1], self.out_features).type_as(input)
        return out if self.bias is None else out + self.bias

    @classmethod
    def from_linear(cls, mod: nn.Linear, *, four_over_six: bool, mxfp8) -> "NVFP4Linear":
        with torch.device("meta"):
            new_mod = cls(
                mod.in_features, mod.out_features, mod.bias is not None, four_over_six=four_over_six, mxfp8=mxfp8
            )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


def replace_linear_with_nvfp4_linear(
    model: nn.Module,
    *,
    four_over_six: bool,
    flashinfer_env: dict[str, str],
    ignore_modules: list[str],
    scale_groups: Sequence[Sequence[str]],
) -> None:
    import prime_kernels

    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("NVFP4 dense linears require a Blackwell (SM100/SM103) GPU.")
    # FlashInfer's quantizer reads its division mode from the environment, as on the engines.
    os.environ.update(flashinfer_env)
    mxfp8 = importlib.import_module(f"{prime_kernels.load('mxfp8_moe').__name__}.grouped_gemm")
    replaced: list[str] = []
    skipped: list[str] = []
    for name, module in dict(model.named_modules()).items():
        if not isinstance(module, nn.Linear) or isinstance(module, NVFP4Linear):
            continue
        # Whole 128x4 scale tiles for the weight, whole 64-value tiles for the MXFP8 requantization
        if (
            any(re.search(pattern, name) for pattern in ignore_modules)
            or module.in_features % 64
            or module.out_features % 128
        ):
            skipped.append(name)
            continue
        parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr_name, NVFP4Linear.from_linear(module, four_over_six=four_over_six, mxfp8=mxfp8))
        replaced.append(name)

    grouped = 0
    for parent in model.modules():
        for group in scale_groups:
            members = [getattr(parent, attr, None) for attr in group]
            if all(isinstance(member, NVFP4Linear) for member in members):
                for member in members:
                    member.scale_group = tuple(members)
                grouped += 1
    get_logger().info(
        f"Replaced {len(replaced)} linear layers with NVFP4 linear (four_over_six={four_over_six}, {grouped} scale "
        f"groups, skipped {len(skipped)}); first replaced={replaced[:3]}, first skipped={skipped[:3]}"
    )
