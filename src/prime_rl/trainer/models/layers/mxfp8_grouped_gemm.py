from __future__ import annotations

from types import ModuleType

import torch

from prime_rl.trainer.models.layers.mxfp8_weights import (
    MXFP8ExpertWeight,
    expert_columns,
    expert_rows,
    grouped_gemm_module,
)


@torch.library.custom_op("prime_rl::mxfp8_grouped_mm", mutates_args=())
def _mxfp8_grouped_mm(
    a: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``a @ weight[e].T`` per token group, ``a`` quantized along its rows and ``weight_data`` ``[E, N, K]`` with its
    per-group block-layout scales: the GEMM of prime-kernels' forward and dgrad."""
    gemm_module = grouped_gemm_module()
    a_data, a_scales = gemm_module.quantize_rows(a)
    return torch._scaled_grouped_mm(
        a_data,
        weight_data.transpose(-2, -1),
        gemm_module._rearrange_token_scales(a_scales, offsets),
        weight_scale,
        offs=offsets,
        out_dtype=torch.bfloat16,
    )


@_mxfp8_grouped_mm.register_fake
def _(a, weight_data, weight_scale, offsets):
    return a.new_empty((a.shape[0], weight_data.shape[1]), dtype=torch.bfloat16)


def _weight_rows(weight_t: torch.Tensor, gemm_module: ModuleType) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward operand of an expert weight given as its ``[E, K, N]`` view: an all-gathered weight's, or cast
    here."""
    if isinstance(weight_t, MXFP8ExpertWeight):
        return weight_t._row_data, weight_t._row_scale
    return expert_rows(weight_t.transpose(-2, -1), gemm_module)


def _weight_columns(weight_t: torch.Tensor, gemm_module: ModuleType) -> tuple[torch.Tensor, torch.Tensor]:
    """The input-gradient operand of an expert weight given as its ``[E, K, N]`` view: an all-gathered weight's, or
    cast here."""
    if isinstance(weight_t, MXFP8ExpertWeight):
        return weight_t._column_data, weight_t._column_scale
    return expert_columns(weight_t.transpose(-2, -1), gemm_module)


class _MXFP8GroupedGemm(torch.autograd.Function):
    """prime-kernels' MXFP8 grouped GEMM ``x @ weight_t[e]``, ``weight_t`` the ``[E, K, N]`` view of the expert weight:
    the forward reads the weight's K-scaled operand, the dgrad its N-scaled operand, both an MXFP8 all-gathered
    weight's (`MXFP8ExpertWeight`) or cast from the bf16 weight."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_t: torch.Tensor,
        offsets: torch.Tensor,
        high_precision_wgrad: bool,
        gemm_module: ModuleType,
    ):
        # An all-gathered weight stays on ctx, since FSDP gathers it again for the backward
        ctx.weight = weight_t if isinstance(weight_t, MXFP8ExpertWeight) else None
        ctx.save_for_backward(x, offsets, *(() if ctx.weight is not None else (weight_t,)))
        ctx.high_precision_wgrad, ctx.gemm_module = high_precision_wgrad, gemm_module
        return _mxfp8_grouped_mm(x, *_weight_rows(weight_t, gemm_module), offsets)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, offsets, *saved = ctx.saved_tensors
        weight_t = ctx.weight if ctx.weight is not None else saved[0]
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = _mxfp8_grouped_mm(grad_output, *_weight_columns(weight_t, ctx.gemm_module), offsets)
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
    """prime-kernels' MXFP8 grouped GEMM ``x @ weight_t[e]`` (``gemm_module``, resolved outside compiled code)."""
    if isinstance(weight_t, MXFP8ExpertWeight):
        assert weight_t._transposed, "expected the (E, K, N) view of an MXFP8 all-gathered expert weight"
    return _MXFP8GroupedGemm.apply(x, weight_t, offsets, high_precision_wgrad, gemm_module)
