from __future__ import annotations

import re

import torch
from torch import nn
from torchao.prototype.moe_training.mxfp8_linear import _to_mxfp8_then_scaled_mm
from torchao.prototype.mx_formats import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.quantization.quantize_.common import KernelPreference

from prime_rl.configs.components.trainer.moe import MXFP8Recipe
from prime_rl.trainer.models.layers.mxfp8_weights import BLOCK, MXFP8LinearWeight, mx_columns, mx_rows
from prime_rl.utils.logger import get_logger


def _mx(data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, kernel_preference: str) -> MXTensor:
    return MXTensor(data, scale, torch.float8_e4m3fn, BLOCK, dtype, KernelPreference(kernel_preference), None, False)


@torch.library.custom_op("prime_rl::mxfp8_prequant_mm", mutates_args=())
def _mxfp8_prequant_mm(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, kernel_preference: str, scaling_mode: str
) -> torch.Tensor:
    x_mx = mx_rows(x.reshape(-1, x.shape[-1]), KernelPreference(kernel_preference), ScaleCalculationMode(scaling_mode))
    out = torch.mm(x_mx, _mx(weight_data, weight_scale, x.dtype, kernel_preference).t())
    return out.reshape(*x.shape[:-1], out.shape[-1])


@_mxfp8_prequant_mm.register_fake
def _(x, weight_data, weight_scale, kernel_preference, scaling_mode):
    return x.new_empty((*x.shape[:-1], weight_data.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("prime_rl::mxfp8_prequant_mm_backward", mutates_args=())
def _mxfp8_prequant_mm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_dtype: torch.dtype,
    kernel_preference: str,
    scaling_mode: str,
    wgrad_with_hp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """torchao `mx_mm.backward` on the column cast of the weight: rows ``weight_data`` ``[out, in]`` and scales
    ``weight_scale`` ``[out / 32, in]``, the layout `mx_columns` stores transposed."""
    preference, mode = KernelPreference(kernel_preference), ScaleCalculationMode(scaling_mode)
    grad_output = grad_output.contiguous()
    grad_output_r = grad_output.reshape(-1, grad_output.shape[-1])
    x_r = x.reshape(-1, x.shape[-1])
    weight_mx_dim1 = _mx(weight_data.t().contiguous(), weight_scale.t(), weight_dtype, kernel_preference)
    grad_x = torch.mm(mx_rows(grad_output_r, preference, mode), weight_mx_dim1.t()).reshape(x.shape)
    if wgrad_with_hp:
        grad_weight = torch.mm(grad_output_r.t(), x_r)
    else:
        grad_weight = torch.mm(mx_columns(grad_output_r, preference, mode), mx_columns(x_r, preference, mode).t())
    return grad_x, grad_weight


@_mxfp8_prequant_mm_backward.register_fake
def _(grad_output, x, weight_data, weight_scale, weight_dtype, kernel_preference, scaling_mode, wgrad_with_hp):
    return x.new_empty(x.shape), x.new_empty(weight_data.shape, dtype=grad_output.dtype)


class _MXFP8PrequantLinear(torch.autograd.Function):
    """torchao's `mx_mm` on an MXFP8 all-gathered weight (`MXFP8LinearWeight`): the GEMMs read its casts."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: MXFP8LinearWeight, kernel_preference: str, scaling_mode: str, wgrad_with_hp: bool
    ):
        ctx.save_for_backward(x)
        ctx.weight, ctx.options = weight, (kernel_preference, scaling_mode, wgrad_with_hp)
        return _mxfp8_prequant_mm(x, weight._row_data, weight._row_scale, kernel_preference, scaling_mode)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        weight = ctx.weight
        grad_x, grad_weight = _mxfp8_prequant_mm_backward(
            grad_output, x, weight._column_data, weight._column_scale, weight.dtype, *ctx.options
        )
        return grad_x, grad_weight, None, None, None


class MXFP8Linear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        wgrad_with_hp: bool = False,
        scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        self.kernel_preference = kernel_preference
        self.wgrad_with_hp = wgrad_with_hp
        self.scale_calculation_mode = scale_calculation_mode

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if isinstance(self.weight, MXFP8LinearWeight):
            output = _MXFP8PrequantLinear.apply(
                input,
                self.weight,
                self.kernel_preference.value,
                self.scale_calculation_mode.value,
                self.wgrad_with_hp,
            )
            return output if self.bias is None else output + self.bias
        output = _to_mxfp8_then_scaled_mm(
            input,
            self.weight,
            self.kernel_preference,
            self.scale_calculation_mode,
            wgrad_with_hp=self.wgrad_with_hp,
        )
        if self.bias is not None:
            output = output + self.bias
        return output

    @classmethod
    def from_linear(
        cls,
        mod: nn.Linear,
        *,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        wgrad_with_hp: bool = False,
        scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
    ) -> "MXFP8Linear":
        with torch.device("meta"):
            new_mod = cls(
                mod.in_features,
                mod.out_features,
                bias=mod.bias is not None,
                kernel_preference=kernel_preference,
                wgrad_with_hp=wgrad_with_hp,
                scale_calculation_mode=scale_calculation_mode,
            )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


def replace_linear_with_mxfp8_linear(model: nn.Module, recipe: MXFP8Recipe, ignore_modules: list[str]) -> None:
    wgrad_with_hp = recipe == "mxfp8_rceil_wgrad_with_hp"
    logger = get_logger()
    logger.info(f"Replacing linear layers with MXFP8 linear layers (recipe={recipe}, ignore={ignore_modules})")
    replaced_modules: list[str] = []
    skipped_modules: list[str] = []
    skipped_unaligned: list[str] = []
    for name, module in dict(model.named_modules()).items():
        if not isinstance(module, nn.Linear):
            continue
        if any(re.search(pattern, name) for pattern in ignore_modules):
            skipped_modules.append(name)
            continue
        if (module.in_features & 31) != 0 or (module.out_features & 31) != 0:
            skipped_unaligned.append(f"{name}({module.in_features}->{module.out_features})")
            continue
        parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            attr_name,
            MXFP8Linear.from_linear(module, kernel_preference=KernelPreference.AUTO, wgrad_with_hp=wgrad_with_hp),
        )
        replaced_modules.append(name)

    logger.info(
        f"Replaced {len(replaced_modules)} linear layers with MXFP8 linear "
        f"(skipped {len(skipped_modules)} by name, {len(skipped_unaligned)} by 32-div); "
        f"first replaced={replaced_modules[:3]}, "
        f"first skipped(name)={skipped_modules[:3]}, "
        f"first skipped(unaligned)={skipped_unaligned[:3]}"
    )
