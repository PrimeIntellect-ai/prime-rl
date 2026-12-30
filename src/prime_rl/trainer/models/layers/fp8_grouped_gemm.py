from __future__ import annotations

from collections.abc import Callable

import torch

from prime_rl.trainer.models.kernels.fp8_utils import (
    ACTIVATION_AMAX_FLOOR,
    GRAD_AMAX_FLOOR,
    GROUP_ALIGNMENT,
    build_grouped_layout,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_rowmajor_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
    ue8m0_for_device,
)


def _is_transposed_contiguous(weight: torch.Tensor) -> bool:
    return not weight.is_contiguous() and weight.transpose(1, 2).is_contiguous()


def _empty_grad_weight(
    weight_shape: torch.Size, weight_dtype: torch.dtype, device: torch.device, grad_weight_transposed: bool
) -> torch.Tensor:
    if grad_weight_transposed:
        groups, rows, cols = weight_shape
        return torch.empty((groups, cols, rows), dtype=weight_dtype, device=device).transpose(1, 2)
    return torch.empty(weight_shape, dtype=weight_dtype, device=device)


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
            amax_floor=GRAD_AMAX_FLOOR,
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
            amax_floor=GRAD_AMAX_FLOOR,
        )
        grouped_weight_grad = deep_gemm.k_grouped_fp8_gemm_nt_contiguous

    if grad_weight_transposed:
        lhs, rhs, grad_shape = dy_fp8, x_fp8, (weight_shape[0], weight_shape[2], weight_shape[1])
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


def _gemm(
    x: torch.Tensor,
    weight_fp8: tuple[torch.Tensor, torch.Tensor],
    out_features: int,
    grouped_layout: torch.Tensor,
    block_to_group: torch.Tensor,
    starts_tensor: torch.Tensor,
    actual_ms_tensor: torch.Tensor,
    block_starts_tensor: torch.Tensor,
    amax_floor: float = ACTIVATION_AMAX_FLOOR,
) -> torch.Tensor:
    """``x @ weight.T`` per group, with ``x`` cast per token (its amax floored at ``amax_floor``) and ``weight_fp8``
    ``(G, N, K)`` blocks with scales."""
    from vllm.third_party import deep_gemm

    x_fp8 = grouped_per_token_cast_to_fp8_triton(
        x,
        x.size(0),
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
        ue8m0_for_device(x.device),
        GROUP_ALIGNMENT,
        amax_floor=amax_floor,
    )
    out = torch.empty((x.size(0), out_features), device=x.device, dtype=x.dtype)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(x_fp8, weight_fp8, out, grouped_layout, use_psum_layout=False)
    return out


@torch.library.custom_op("prime_rl::grouped_fp8_gemm", mutates_args=())
def _grouped_fp8_gemm(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, host_aligned_rows_per_expert: torch.Tensor | None
) -> torch.Tensor:
    grouped_layout, block_to_group, _, starts_tensor, actual_ms_tensor, block_starts_tensor = _grouped_layout(x, offs)
    weight_fp8 = grouped_per_block_cast_to_fp8_triton(
        weight.transpose(1, 2), ue8m0_for_device(x.device), GROUP_ALIGNMENT
    )
    return _gemm(
        x,
        weight_fp8,
        weight.size(2),
        grouped_layout,
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
    )


@_grouped_fp8_gemm.register_fake
def _grouped_fp8_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, host_aligned_rows_per_expert: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[2]))


def _backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight_dx_fp8: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    weight_shape: torch.Size,
    weight_dtype: torch.dtype,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None,
    needs_grad_x: bool,
    needs_grad_weight: bool,
    grad_weight_transposed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of the grouped GEMM for a ``(G, K, N)`` weight; ``weight_dx_fp8`` gives its ``(G, K, N)`` FP8 blocks."""
    grouped_layout, block_to_group, ks_tensor, starts_tensor, actual_ms_tensor, block_starts_tensor = _grouped_layout(
        x, offs
    )
    grad_output = grad_output.contiguous()

    if needs_grad_weight:
        # The host needs every group's rows; from the dispatch's host copy if it has one, otherwise a device sync.
        aligned_ms = (host_aligned_rows_per_expert if host_aligned_rows_per_expert is not None else ks_tensor).tolist()
        grouped_total_m = sum(aligned_ms)
        # Host sizes that are not diff(offs) (raw token counts, a different rounding) would give a wrong weight
        # gradient: check their total on the device, without a sync.
        torch._assert_async(offs[-1] == grouped_total_m)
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
        grad_weight = _empty_grad_weight(weight_shape, weight_dtype, x.device, grad_weight_transposed)

    if needs_grad_x:
        grad_x = _gemm(
            grad_output,
            weight_dx_fp8(),
            weight_shape[1],
            grouped_layout,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
            amax_floor=GRAD_AMAX_FLOOR,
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
    host_aligned_rows_per_expert: torch.Tensor | None,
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
        host_aligned_rows_per_expert,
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
    host_aligned_rows_per_expert: torch.Tensor | None,
    needs_grad_x: bool,
    needs_grad_weight: bool,
    grad_weight_transposed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), _empty_grad_weight(weight.shape, weight.dtype, weight.device, grad_weight_transposed)


def _grouped_fp8_gemm_setup_context(ctx, inputs, output) -> None:
    x, weight, offs, host_aligned_rows_per_expert = inputs
    ctx.save_for_backward(x, weight, offs, host_aligned_rows_per_expert)
    ctx.grad_weight_transposed = _is_transposed_contiguous(weight)


def _grouped_fp8_gemm_autograd_backward(ctx, grad_output: torch.Tensor):
    x, weight, offs, host_aligned_rows_per_expert = ctx.saved_tensors
    needs_grad_x, needs_grad_weight, _, _ = ctx.needs_input_grad
    grad_x, grad_weight = _grouped_fp8_gemm_backward(
        grad_output,
        x.detach(),
        weight.detach(),
        offs,
        host_aligned_rows_per_expert,
        needs_grad_x,
        needs_grad_weight,
        ctx.grad_weight_transposed,
    )
    return grad_x if needs_grad_x else None, grad_weight if needs_grad_weight else None, None, None


_grouped_fp8_gemm.register_autograd(
    _grouped_fp8_gemm_autograd_backward,
    setup_context=_grouped_fp8_gemm_setup_context,
)


def grouped_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    host_aligned_rows_per_expert: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP8 grouped GEMM, drop-in replacement for torch._grouped_mm.

    Args:
        x: (M, K) concatenated token activations in bfloat16, M a multiple of 128.
        weight: (G, K, N) expert weights in bfloat16.
        offs: (G,) int32 cumulative token counts per expert, each group a multiple of 128 rows.
        host_aligned_rows_per_expert: ``diff(offs)`` as a CPU tensor (each a multiple of 128), if the caller has it on
            the host. The weight gradient's grouped GEMM takes the sizes per group on the host; without them the
            backward copies them there and waits.

    Returns:
        (M, N) output tensor in bfloat16. Rows past offs[-1] are left uninitialized.
    """
    return _grouped_fp8_gemm(x, weight, offs, host_aligned_rows_per_expert)
