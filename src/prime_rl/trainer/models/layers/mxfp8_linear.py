from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn
from torchao.prototype.mx_formats import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.quantization.quantize_.common import KernelPreference

from prime_rl.configs.components.trainer.moe import MXFP8Recipe
from prime_rl.trainer.models.layers.mxfp8_weights import (
    BLOCK,
    MXFP8LinearWeight,
    linear_columns,
    linear_rows,
    mx_columns,
    mx_rows,
)
from prime_rl.utils.logger import get_logger


def _mx(data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, kernel_preference: str) -> MXTensor:
    return MXTensor(data, scale, torch.float8_e4m3fn, BLOCK, dtype, KernelPreference(kernel_preference), None, False)


@torch.library.custom_op("prime_rl::mxfp8_mm", mutates_args=())
def _mxfp8_mm(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, kernel_preference: str, scaling_mode: str
) -> torch.Tensor:
    """torchao `mx_mm` forward (on `linear_rows`) and input gradient (on `linear_columns`)."""
    x_2d = x.contiguous().reshape(-1, x.shape[-1])
    x_mx = mx_rows(x_2d, KernelPreference(kernel_preference), ScaleCalculationMode(scaling_mode))
    out = torch.mm(x_mx, _mx(weight_data, weight_scale, x.dtype, kernel_preference).t())
    return out.reshape(*x.shape[:-1], out.shape[-1])


@_mxfp8_mm.register_fake
def _(x, weight_data, weight_scale, kernel_preference, scaling_mode):
    dtype = x.dtype if kernel_preference == KernelPreference.EMULATED.value else torch.bfloat16
    return x.new_empty((*x.shape[:-1], weight_data.shape[0]), dtype=dtype)


@torch.library.custom_op("prime_rl::mxfp8_mm_wgrad", mutates_args=())
def _mxfp8_mm_wgrad(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    kernel_preference: str,
    scaling_mode: str,
) -> torch.Tensor:
    """torchao `mx_mm` MXFP8 weight gradient."""
    preference, mode = KernelPreference(kernel_preference), ScaleCalculationMode(scaling_mode)
    grad_output_r = grad_output.contiguous().reshape(-1, grad_output.shape[-1])
    x_r = x.contiguous().reshape(-1, x.shape[-1])
    # The casts take blocks of 32 tokens; a zero row adds nothing to the gradient or to a block's scale
    if pad := -x_r.shape[0] % BLOCK:
        grad_output_r, x_r = F.pad(grad_output_r, (0, 0, 0, pad)), F.pad(x_r, (0, 0, 0, pad))
    return torch.mm(mx_columns(grad_output_r, preference, mode), mx_columns(x_r, preference, mode).t())


@_mxfp8_mm_wgrad.register_fake
def _(grad_output, x, kernel_preference, scaling_mode):
    dtype = grad_output.dtype if kernel_preference == KernelPreference.EMULATED.value else torch.bfloat16
    return x.new_empty((grad_output.shape[-1], x.shape[-1]), dtype=dtype)


def _weight_rows(weight: torch.Tensor, options: tuple[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward operand of ``weight``: an all-gathered weight's, or cast here."""
    if isinstance(weight, MXFP8LinearWeight):
        return weight._row_data, weight._row_scale
    return linear_rows(weight, KernelPreference(options[0]), ScaleCalculationMode(options[1]))


def _weight_columns(weight: torch.Tensor, options: tuple[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
    """The input-gradient operand of ``weight``: an all-gathered weight's, or cast here."""
    if isinstance(weight, MXFP8LinearWeight):
        return weight._column_data.t().contiguous(), weight._column_scale.t()
    return linear_columns(weight, KernelPreference(options[0]), ScaleCalculationMode(options[1]))


class _MXFP8Linear(torch.autograd.Function):
    """torchao's `mx_mm`: the forward and input-gradient GEMMs in MXFP8, the weight-gradient GEMM in MXFP8 or bf16.
    The weight's operands are an MXFP8 all-gathered weight's (`MXFP8LinearWeight`), or cast from the bf16 weight."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, kernel_preference: str, scaling_mode: str, wgrad: bool):
        # An all-gathered weight stays on ctx, since FSDP gathers it again for the backward
        ctx.weight = weight if ctx.needs_input_grad[0] and isinstance(weight, MXFP8LinearWeight) else None
        ctx.save_for_backward(
            x if ctx.needs_input_grad[1] else None,
            weight if ctx.needs_input_grad[0] and ctx.weight is None else None,
        )
        ctx.options = (kernel_preference, scaling_mode)
        ctx.wgrad_with_hp = wgrad
        return _mxfp8_mm(x, *_weight_rows(weight, ctx.options), kernel_preference, scaling_mode)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, saved_weight = ctx.saved_tensors
        weight = ctx.weight if ctx.weight is not None else saved_weight
        needs_grad_x, needs_grad_weight = ctx.needs_input_grad[:2]
        grad_x = grad_weight = None
        if needs_grad_x or needs_grad_weight:
            grad_output = grad_output.contiguous()
        if needs_grad_x:
            grad_x = _mxfp8_mm(grad_output, *_weight_columns(weight, ctx.options), *ctx.options)
        if needs_grad_weight:
            if ctx.wgrad_with_hp:
                grad_weight = torch.mm(grad_output.reshape(-1, grad_output.shape[-1]).t(), x.reshape(-1, x.shape[-1]))
            else:
                grad_weight = _mxfp8_mm_wgrad(grad_output, x, *ctx.options)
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
        output = _MXFP8Linear.apply(
            input, self.weight, self.kernel_preference.value, self.scale_calculation_mode.value, self.wgrad_with_hp
        )
        return output if self.bias is None else output + self.bias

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
