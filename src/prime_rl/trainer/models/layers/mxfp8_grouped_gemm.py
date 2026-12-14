from __future__ import annotations

from types import ModuleType

import torch

from prime_rl.trainer.models.layers.mxfp8_weights import MXFP8ExpertWeight, grouped_gemm_module


def _scaled_grouped_mm(
    a: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``a @ weight[e].T`` per token group, ``a`` quantized along its rows and ``weight_data`` ``[E, N, K]`` with its
    per-group block-layout scales: the GEMM of prime-kernels' forward and dgrad."""
    mx = grouped_gemm_module()
    a_data, a_scales = mx.quantize_rows(a)
    return torch._scaled_grouped_mm(
        a_data,
        weight_data.transpose(-2, -1),
        mx._rearrange_token_scales(a_scales, offsets),
        weight_scale,
        offs=offsets,
        out_dtype=torch.bfloat16,
    )


@torch.library.custom_op("prime_rl::mxfp8_prequant_grouped_mm", mutates_args=())
def _mxfp8_prequant_grouped_mm(
    a: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    return _scaled_grouped_mm(a, weight_data, weight_scale, offsets)


@_mxfp8_prequant_grouped_mm.register_fake
def _(a, weight_data, weight_scale, offsets):
    return a.new_empty((a.shape[0], weight_data.shape[1]), dtype=torch.bfloat16)


class _MXFP8PrequantGroupedGemm(torch.autograd.Function):
    """prime-kernels' MXFP8 grouped GEMM on an MXFP8 all-gathered expert weight (`MXFP8ExpertWeight`), given as its
    ``(E, K, N)`` view: the forward reads its K-scaled cast, the dgrad its N-scaled cast."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: MXFP8ExpertWeight,
        offsets: torch.Tensor,
        high_precision_wgrad: bool,
        gemm_module: ModuleType,
    ):
        ctx.save_for_backward(x, offsets)
        ctx.weight, ctx.high_precision_wgrad, ctx.gemm_module = weight, high_precision_wgrad, gemm_module
        return _mxfp8_prequant_grouped_mm(x, weight._row_data, weight._row_scale, offsets)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, offsets = ctx.saved_tensors
        weight = ctx.weight
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = _mxfp8_prequant_grouped_mm(grad_output, weight._column_data, weight._column_scale, offsets)
        if ctx.needs_input_grad[1]:
            grad_weight = ctx.gemm_module._wgrad(grad_output, x, offsets, high_precision=ctx.high_precision_wgrad)
        return grad_x, grad_weight, None, None, None


def mxfp8_grouped_gemm(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    offsets: torch.Tensor,
    *,
    gemm_module: ModuleType,
    high_precision_wgrad: bool,
) -> torch.Tensor:
    """prime-kernels' MXFP8 grouped GEMM ``x @ weight_t[e]`` (``gemm_module``, resolved outside compiled code), on an
    MXFP8 all-gathered weight's casts if it is one."""
    if isinstance(weight_t, MXFP8ExpertWeight):
        assert weight_t._transposed, "expected the (E, K, N) view of an MXFP8 all-gathered expert weight"
        return _MXFP8PrequantGroupedGemm.apply(x, weight_t, offsets, high_precision_wgrad, gemm_module)
    return gemm_module.grouped_gemm(x, weight_t, offsets, high_precision_wgrad=high_precision_wgrad)
