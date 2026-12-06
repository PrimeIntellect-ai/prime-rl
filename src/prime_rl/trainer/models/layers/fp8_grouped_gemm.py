from __future__ import annotations

from collections.abc import Callable

import torch

from prime_rl.trainer.models.kernels.fp8_utils import (
    GROUP_ALIGNMENT,
    build_grouped_layout,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_rowmajor_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
    ue8m0_for_device,
)
from prime_rl.trainer.models.layers.fp8_weights import Fp8Weight, blocks


def _is_transposed_contiguous(weight: torch.Tensor) -> bool:
    return not weight.is_contiguous() and weight.transpose(1, 2).is_contiguous()


def _empty_grad_weight(
    x: torch.Tensor, weight_shape: torch.Size, weight_dtype: torch.dtype, grad_weight_transposed: bool
) -> torch.Tensor:
    if grad_weight_transposed:
        groups, rows, cols = weight_shape
        return x.new_empty((groups, cols, rows), dtype=weight_dtype).transpose(1, 2)
    return x.new_empty(weight_shape, dtype=weight_dtype)


def _grouped_layout(x: torch.Tensor, offs: torch.Tensor):
    assert x.size(0) % GROUP_ALIGNMENT == 0, f"expected rows padded to {GROUP_ALIGNMENT}, got {x.size(0)}"
    torch._assert_async(torch.all(offs % GROUP_ALIGNMENT == 0))
    return build_grouped_layout(offs, x.size(0))


def _compute_grad_weight(
    x: torch.Tensor,
    grad_output: torch.Tensor,
    weight_shape: torch.Size,
    weight_dtype: torch.dtype,
    padded_total_m: int,
    block_to_group: torch.Tensor,
    ks_tensor: torch.Tensor,
    starts_tensor: torch.Tensor,
    actual_ms_tensor: torch.Tensor,
    block_starts_tensor: torch.Tensor,
    aligned_ms: list[int],
    grad_weight_transposed: bool,
) -> torch.Tensor:
    from vllm.third_party import deep_gemm

    is_sm100 = torch.cuda.get_device_capability(x.device)[0] >= 10
    if is_sm100:
        x_fp8 = grouped_per_channel_cast_to_fp8_rowmajor_triton(
            x,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
            True,
            GROUP_ALIGNMENT,
        )
        dy_fp8 = grouped_per_channel_cast_to_fp8_rowmajor_triton(
            grad_output,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
            True,
            GROUP_ALIGNMENT,
        )
        grouped_weight_grad = deep_gemm.k_grouped_fp8_gemm_tn_contiguous
    else:
        x_fp8 = grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
            x,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
            False,
            GROUP_ALIGNMENT,
        )
        dy_fp8 = grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
            grad_output,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
            False,
            GROUP_ALIGNMENT,
        )
        grouped_weight_grad = deep_gemm.k_grouped_fp8_gemm_nt_contiguous

    groups, rows, cols = weight_shape
    if grad_weight_transposed:
        lhs, rhs, grad_shape = dy_fp8, x_fp8, (groups, cols, rows)
    else:
        lhs, rhs, grad_shape = x_fp8, dy_fp8, weight_shape
    grad_weight = torch.zeros(grad_shape, device=x.device, dtype=torch.float32)
    grouped_weight_grad(
        lhs,
        rhs,
        grad_weight,
        aligned_ms,
        ks_tensor,
        grad_weight,
    )
    grad_weight = grad_weight.to(weight_dtype)
    return grad_weight.transpose(1, 2) if grad_weight_transposed else grad_weight


def _gemm(x: torch.Tensor, weight_fp8: tuple[torch.Tensor, torch.Tensor], offs: torch.Tensor) -> torch.Tensor:
    """The grouped ``x @ weight`` from the FP8 128 x 128 blocks ``weight_fp8`` of ``weight.transpose(1, 2)``."""
    from vllm.third_party import deep_gemm

    (
        grouped_layout,
        block_to_group,
        _,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
    ) = _grouped_layout(x, offs)

    use_ue8m0 = ue8m0_for_device(x.device)
    x_fp8 = grouped_per_token_cast_to_fp8_triton(
        x,
        x.size(0),
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
        use_ue8m0,
        GROUP_ALIGNMENT,
    )
    out = torch.empty((x.size(0), weight_fp8[0].size(1)), device=x.device, dtype=x.dtype)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        x_fp8,
        weight_fp8,
        out,
        grouped_layout,
        use_psum_layout=False,
    )
    return out


@torch.library.custom_op("prime_rl::grouped_fp8_gemm", mutates_args=())
def _grouped_fp8_gemm(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    weight_fp8 = grouped_per_block_cast_to_fp8_triton(
        weight.transpose(1, 2), ue8m0_for_device(x.device), GROUP_ALIGNMENT
    )
    return _gemm(x, weight_fp8, offs)


@_grouped_fp8_gemm.register_fake
def _grouped_fp8_gemm_fake(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[2]))


def _backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_dx_fp8: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    weight_shape: torch.Size,
    weight_dtype: torch.dtype,
    offs: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_weight: bool,
    grad_weight_transposed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input and weight gradients of `_gemm` for a weight of ``weight_shape``; ``weight_dx_fp8`` gives the FP8
    blocks of the weight itself."""
    (
        grouped_layout,
        block_to_group,
        ks_tensor,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
    ) = _grouped_layout(x, offs)
    grad_output = grad_output.contiguous()

    if needs_grad_weight:
        aligned_ms = ks_tensor.tolist()
        grouped_total_m = sum(aligned_ms)
        grad_weight = _compute_grad_weight(
            x,
            grad_output,
            weight_shape,
            weight_dtype,
            grouped_total_m,
            block_to_group[: grouped_total_m // GROUP_ALIGNMENT],
            ks_tensor,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
            aligned_ms,
            grad_weight_transposed,
        )
    else:
        grad_weight = _empty_grad_weight(x, weight_shape, weight_dtype, grad_weight_transposed)

    if needs_grad_x:
        from vllm.third_party import deep_gemm

        use_ue8m0 = ue8m0_for_device(grad_output.device)
        dy_fp8 = grouped_per_token_cast_to_fp8_triton(
            grad_output,
            x.size(0),
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
            use_ue8m0,
            GROUP_ALIGNMENT,
        )
        grad_x = torch.empty(x.shape, device=grad_output.device, dtype=grad_output.dtype)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            dy_fp8,
            weight_dx_fp8(),
            grad_x,
            grouped_layout,
            use_psum_layout=False,
        )
    else:
        grad_x = x.new_empty(x.shape)

    return grad_x, grad_weight


@torch.library.custom_op("prime_rl::grouped_fp8_gemm_backward", mutates_args=())
def _grouped_fp8_gemm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_weight: bool,
    grad_weight_transposed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _backward(
        grad_output,
        x,
        lambda: grouped_per_block_cast_to_fp8_triton(weight, ue8m0_for_device(x.device), GROUP_ALIGNMENT),
        weight.shape,
        weight.dtype,
        offs,
        needs_grad_x,
        needs_grad_weight,
        grad_weight_transposed,
    )


@_grouped_fp8_gemm_backward.register_fake
def _grouped_fp8_gemm_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_weight: bool,
    grad_weight_transposed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), _empty_grad_weight(x, weight.shape, weight.dtype, grad_weight_transposed)


def _grouped_fp8_gemm_setup_context(ctx, inputs, output) -> None:
    x, weight, offs = inputs
    ctx.save_for_backward(x, weight, offs)
    ctx.grad_weight_transposed = _is_transposed_contiguous(weight)


def _grouped_fp8_gemm_autograd_backward(ctx, grad_output: torch.Tensor):
    x, weight, offs = ctx.saved_tensors
    needs_grad_x, needs_grad_weight, _ = ctx.needs_input_grad
    grad_x, grad_weight = _grouped_fp8_gemm_backward(
        grad_output,
        x.detach(),
        weight.detach(),
        offs,
        needs_grad_x,
        needs_grad_weight,
        ctx.grad_weight_transposed,
    )
    return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None


_grouped_fp8_gemm.register_autograd(
    _grouped_fp8_gemm_autograd_backward,
    setup_context=_grouped_fp8_gemm_setup_context,
)


@torch.library.custom_op("prime_rl::grouped_fp8_gemm_prequant", mutates_args=())
def _grouped_fp8_gemm_prequant(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    return _gemm(x, (weight_data, weight_scale), offs)


@_grouped_fp8_gemm_prequant.register_fake
def _grouped_fp8_gemm_prequant_fake(
    x: torch.Tensor, weight_data: torch.Tensor, weight_scale: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight_data.shape[1]))


def _transposed_shape(weight_data: torch.Tensor) -> torch.Size:
    groups, rows, cols = weight_data.shape
    return torch.Size((groups, cols, rows))


@torch.library.custom_op("prime_rl::grouped_fp8_gemm_prequant_backward", mutates_args=())
def _grouped_fp8_gemm_prequant_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_dtype: torch.dtype,
    offs: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _backward(
        grad_output,
        x,
        lambda: blocks(Fp8Weight(weight_data, weight_scale, weight_dtype, transposed=True)),
        _transposed_shape(weight_data),
        weight_dtype,
        offs,
        needs_grad_x,
        needs_grad_weight,
        True,
    )


@_grouped_fp8_gemm_prequant_backward.register_fake
def _grouped_fp8_gemm_prequant_backward_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_dtype: torch.dtype,
    offs: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), _empty_grad_weight(x, _transposed_shape(weight_data), weight_dtype, True)


class _PrequantGroupedGemm(torch.autograd.Function):
    """`_grouped_fp8_gemm` on an FP8 all-gathered expert weight (`Fp8Weight`), given as its ``(G, K, N)`` view: the
    GEMMs read its blocks."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Fp8Weight, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, offs)
        ctx.weight = weight
        return _grouped_fp8_gemm_prequant(x, weight._data, weight._scale, offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, offs = ctx.saved_tensors
        needs_grad_x, needs_grad_weight, _ = ctx.needs_input_grad
        grad_x, grad_weight = _grouped_fp8_gemm_prequant_backward(
            grad_output,
            x,
            ctx.weight._data,
            ctx.weight._scale,
            ctx.weight.dtype,
            offs,
            needs_grad_x,
            needs_grad_weight,
        )
        return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None


def grouped_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """FP8 grouped GEMM, drop-in replacement for torch._grouped_mm.

    Args:
        x: (M, K) concatenated token activations in bfloat16, M a multiple of 128.
        weight: (G, K, N) expert weights in bfloat16.
        offs: (G,) int32 cumulative token counts per expert, each group a multiple of 128 rows.

    Returns:
        (M, N) output tensor in bfloat16. Rows past offs[-1] are left uninitialized.
    """
    if isinstance(weight, Fp8Weight):
        assert weight._transposed, "expected the (G, K, N) view of an FP8 all-gathered expert weight"
        return _PrequantGroupedGemm.apply(x, weight, offs)
    return _grouped_fp8_gemm(x, weight, offs)
