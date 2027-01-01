"""Fused per-expert RMSNorm on grouped MoE outputs.

Replaces the unfused ``F.rms_norm(output.float(), ...) * repeat_interleave(weight, ...)`` path, which materialized
multiple ``(M, D)`` float32 tensors in forward and backward (up to ~19 GiB each under heavy EP routing skew on 1T+
models). Forward and backward keep all variance/scaling math in fp32 registers while storing only ``(M,)`` ``rstd``
and BF16 activations/gradients.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_CPU_CHUNK_ROWS = 8192


if _TRITON_AVAILABLE:

    @triton.jit
    def _expert_output_rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        offsets_ptr,
        out_ptr,
        rstd_ptr,
        D,
        E,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_off = row * D

        # Smallest expert e in [0, E) with row < offsets[e]; E means trailing padding row.
        lo = 0
        hi = E
        while lo < hi:
            mid = (lo + hi) // 2
            if row < tl.load(offsets_ptr + mid):
                hi = mid
            else:
                lo = mid + 1
        e = lo

        if e >= E:
            tl.store(rstd_ptr + row, 0.0)
            zeros = tl.zeros([BLOCK_D], dtype=tl.float32).to(out_ptr.dtype.element_ty)
            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                tl.store(out_ptr + row_off + cols.to(tl.int64), zeros, mask=cols < D)
        else:
            sum_sq = tl.zeros([BLOCK_D], dtype=tl.float32)
            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                x = tl.load(x_ptr + row_off + cols.to(tl.int64), mask=cols < D, other=0.0).to(tl.float32)
                sum_sq += x * x
            r = (1.0 / tl.sqrt(tl.sum(sum_sq, axis=0) / D + eps)).to(tl.float32)
            tl.store(rstd_ptr + row, r)

            w_row_off = e.to(tl.int64) * D
            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                mask = cols < D
                cols_i64 = cols.to(tl.int64)
                x = tl.load(x_ptr + row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + w_row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + row_off + cols_i64, (x * r * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _expert_output_rmsnorm_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        offsets_ptr,
        rstd_ptr,
        dx_ptr,
        D,
        E,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_off = row * D

        lo = 0
        hi = E
        while lo < hi:
            mid = (lo + hi) // 2
            if row < tl.load(offsets_ptr + mid):
                hi = mid
            else:
                lo = mid + 1
        e = lo

        if e >= E:
            zeros = tl.zeros([BLOCK_D], dtype=tl.float32).to(dx_ptr.dtype.element_ty)
            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                tl.store(dx_ptr + row_off + cols.to(tl.int64), zeros, mask=cols < D)
        else:
            r = tl.load(rstd_ptr + row)
            w_row_off = e.to(tl.int64) * D

            dot_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                mask = cols < D
                cols_i64 = cols.to(tl.int64)
                x = tl.load(x_ptr + row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + w_row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                dot_acc += dy * w * (x * r)
            mean_dot = tl.sum(dot_acc, axis=0) / D

            for col_start in range(0, D, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D)
                mask = cols < D
                cols_i64 = cols.to(tl.int64)
                x = tl.load(x_ptr + row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + w_row_off + cols_i64, mask=mask, other=0.0).to(tl.float32)
                dx = r * (dy * w - (x * r) * mean_dot)
                tl.store(dx_ptr + row_off + cols_i64, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _expert_output_rmsnorm_bwd_dw_kernel(
        dy_ptr,
        x_ptr,
        offsets_ptr,
        rstd_ptr,
        partial_ptr,
        M,
        D,
        E,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        col_blk = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2).to(tl.int64)

        cols = col_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = cols < D

        start = tl.load(offsets_ptr + e - 1, mask=e > 0, other=0).to(tl.int64)
        end = tl.load(offsets_ptr + e).to(tl.int64)
        M_i64 = tl.cast(M, tl.int64)
        start = tl.minimum(start, M_i64)
        end = tl.minimum(end, M_i64)

        count = end - start
        chunk = (count + SPLIT_M - 1) // SPLIT_M
        s = tl.minimum(start + split_id * chunk, end)
        t = tl.minimum(s + chunk, end)

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for row_start in range(s, t, BLOCK_M):
            rows = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < t
            mask = row_mask[:, None] & col_mask[None, :]
            ptrs = rows[:, None] * D + cols[None, :]
            r = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(dy * x * r[:, None], axis=0)

        tl.store(partial_ptr + (split_id * E + e) * D + cols, acc, mask=col_mask)


def _fwd_cpu(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    offsets: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = output.shape
    E = output_norm.shape[0]
    out = torch.empty_like(output)
    rstd = torch.empty((M,), device=output.device, dtype=torch.float32)
    w_fp32 = output_norm.float()
    total_active = int(min(int(offsets[-1].item()), M))

    for e in range(E):
        s = int(offsets[e - 1].item()) if e > 0 else 0
        t = min(int(offsets[e].item()), M)
        if s >= t:
            continue
        w_e = w_fp32[e]
        for start in range(s, t, _CPU_CHUNK_ROWS):
            end = min(start + _CPU_CHUNK_ROWS, t)
            x_c = output[start:end].float()
            r_c = torch.rsqrt(x_c.square().mean(dim=-1) + eps)
            rstd[start:end] = r_c
            out[start:end] = (x_c * r_c[:, None] * w_e).to(output.dtype)

    if total_active < M:
        out[total_active:].zero_()
        rstd[total_active:].zero_()
    return out, rstd


def _bwd_cpu(
    grad_out: torch.Tensor,
    output: torch.Tensor,
    output_norm: torch.Tensor,
    offsets: torch.Tensor,
    rstd: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_w: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = output.shape
    E = output_norm.shape[0]
    grad_x = torch.empty_like(output) if needs_grad_x else output.new_empty((0, 0))
    grad_w_fp32 = (
        torch.zeros((E, D), device=output_norm.device, dtype=torch.float32)
        if needs_grad_w
        else output_norm.new_empty((0, 0), dtype=torch.float32)
    )
    w_fp32 = output_norm.float()
    total_active = int(min(int(offsets[-1].item()), M))

    for e in range(E):
        s = int(offsets[e - 1].item()) if e > 0 else 0
        t = min(int(offsets[e].item()), M)
        if s >= t:
            continue
        w_e = w_fp32[e]
        for start in range(s, t, _CPU_CHUNK_ROWS):
            end = min(start + _CPU_CHUNK_ROWS, t)
            x_c = output[start:end].float()
            dy_c = grad_out[start:end].float()
            r_c = rstd[start:end][:, None]
            x_hat = x_c * r_c
            if needs_grad_x:
                g = dy_c * w_e
                mean_dot = (g * x_hat).mean(dim=-1, keepdim=True)
                grad_x[start:end] = (r_c * (g - x_hat * mean_dot)).to(output.dtype)
            if needs_grad_w:
                grad_w_fp32[e] += (dy_c * x_hat).sum(dim=0)

    if needs_grad_x and total_active < M:
        grad_x[total_active:].zero_()
    grad_w = grad_w_fp32.to(output_norm.dtype) if needs_grad_w else output_norm.new_empty((0, 0))
    return grad_x, grad_w


def _validate_shapes(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
) -> tuple[int, int, int]:
    if output.ndim != 2:
        raise ValueError(f"Expected 2D output tensor, got shape {tuple(output.shape)}")
    if output_norm.ndim != 2:
        raise ValueError(f"Expected 2D output_norm tensor, got shape {tuple(output_norm.shape)}")
    if num_tokens_per_expert.ndim != 1:
        raise ValueError(f"Expected 1D num_tokens_per_expert tensor, got shape {tuple(num_tokens_per_expert.shape)}")
    M, D = output.shape
    E = output_norm.shape[0]
    if output_norm.shape != (num_tokens_per_expert.shape[0], D):
        raise ValueError(
            f"Incompatible shapes: output={tuple(output.shape)}, output_norm={tuple(output_norm.shape)}, "
            f"num_tokens_per_expert={tuple(num_tokens_per_expert.shape)}"
        )
    return M, D, E


@torch.library.custom_op("prime_rl::expert_output_rmsnorm", mutates_args=())
def _expert_output_rmsnorm(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D, E = _validate_shapes(output, output_norm, num_tokens_per_expert)
    if M == 0 or D == 0:
        return output.new_empty(output.shape), output.new_zeros((M,), dtype=torch.float32)
    if E == 0:
        return torch.zeros_like(output), output.new_zeros((M,), dtype=torch.float32)

    output = output.contiguous()
    output_norm = output_norm.contiguous()
    offsets = torch.cumsum(num_tokens_per_expert.to(torch.int64).clamp_min(0), dim=0).contiguous()

    if not _TRITON_AVAILABLE or not output.is_cuda:
        return _fwd_cpu(output, output_norm, offsets, eps)

    out = torch.empty_like(output)
    rstd = torch.empty((M,), device=output.device, dtype=torch.float32)
    block_d = max(32, min(4096, triton.next_power_of_2(D)))
    _expert_output_rmsnorm_fwd_kernel[(M,)](
        output,
        output_norm,
        offsets,
        out,
        rstd,
        D,
        E,
        eps,
        BLOCK_D=block_d,
        num_warps=8 if block_d >= 2048 else 4,
    )
    return out, rstd


@_expert_output_rmsnorm.register_fake
def _expert_output_rmsnorm_fake(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_shapes(output, output_norm, num_tokens_per_expert)
    return output.new_empty(output.shape), output.new_empty((output.shape[0],), dtype=torch.float32)


@torch.library.custom_op("prime_rl::expert_output_rmsnorm_backward", mutates_args=())
def _expert_output_rmsnorm_backward(
    grad_out: torch.Tensor,
    output: torch.Tensor,
    output_norm: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    rstd: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_w: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D, E = _validate_shapes(output, output_norm, num_tokens_per_expert)
    if grad_out.shape != output.shape:
        raise ValueError(f"Expected grad_out shape {tuple(output.shape)}, got {tuple(grad_out.shape)}")
    if rstd.shape != (M,):
        raise ValueError(f"Expected rstd shape {(M,)}, got {tuple(rstd.shape)}")
    if M == 0 or D == 0:
        grad_x = output.new_empty(output.shape) if needs_grad_x else output.new_empty((0, 0))
        grad_w = torch.zeros_like(output_norm) if needs_grad_w else output_norm.new_empty((0, 0))
        return grad_x, grad_w
    if E == 0:
        grad_x = torch.zeros_like(output) if needs_grad_x else output.new_empty((0, 0))
        grad_w = torch.zeros_like(output_norm) if needs_grad_w else output_norm.new_empty((0, 0))
        return grad_x, grad_w

    grad_out = grad_out.contiguous()
    output = output.contiguous()
    output_norm = output_norm.contiguous()
    rstd = rstd.contiguous()
    offsets = torch.cumsum(num_tokens_per_expert.to(torch.int64).clamp_min(0), dim=0).contiguous()

    if not _TRITON_AVAILABLE or not output.is_cuda:
        return _bwd_cpu(grad_out, output, output_norm, offsets, rstd, needs_grad_x, needs_grad_w)

    if needs_grad_x:
        grad_x = torch.empty_like(output)
        block_d = max(32, min(4096, triton.next_power_of_2(D)))
        _expert_output_rmsnorm_bwd_dx_kernel[(M,)](
            grad_out,
            output,
            output_norm,
            offsets,
            rstd,
            grad_x,
            D,
            E,
            BLOCK_D=block_d,
            num_warps=8 if block_d >= 2048 else 4,
        )
    else:
        grad_x = output.new_empty((0, 0))

    if needs_grad_w:
        split_m = 16 if E <= 64 else (4 if E <= 256 else 1)
        block_d = 128
        partial = torch.empty((split_m, E, D), device=output.device, dtype=torch.float32)
        _expert_output_rmsnorm_bwd_dw_kernel[(triton.cdiv(D, block_d), E, split_m)](
            grad_out,
            output,
            offsets,
            rstd,
            partial,
            M,
            D,
            E,
            SPLIT_M=split_m,
            BLOCK_M=64,
            BLOCK_D=block_d,
            num_warps=4,
        )
        grad_w = partial.sum(dim=0).to(output_norm.dtype)
    else:
        grad_w = output_norm.new_empty((0, 0))

    return grad_x, grad_w


@_expert_output_rmsnorm_backward.register_fake
def _expert_output_rmsnorm_backward_fake(
    grad_out: torch.Tensor,
    output: torch.Tensor,
    output_norm: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    rstd: torch.Tensor,
    needs_grad_x: bool,
    needs_grad_w: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = output.new_empty(output.shape) if needs_grad_x else output.new_empty((0, 0))
    grad_w = output_norm.new_empty(output_norm.shape) if needs_grad_w else output_norm.new_empty((0, 0))
    return grad_x, grad_w


def _expert_output_rmsnorm_setup_context(ctx, inputs, output) -> None:
    x, weight, num_tokens_per_expert, _ = inputs
    _, rstd = output
    ctx.save_for_backward(x, weight, num_tokens_per_expert, rstd)


def _expert_output_rmsnorm_autograd_backward(ctx, grad_out: torch.Tensor, _grad_rstd: torch.Tensor | None):
    x, weight, num_tokens_per_expert, rstd = ctx.saved_tensors
    needs_grad_x, needs_grad_w, _, _ = ctx.needs_input_grad
    grad_x, grad_w = _expert_output_rmsnorm_backward(
        grad_out,
        x.detach(),
        weight.detach(),
        num_tokens_per_expert,
        rstd,
        needs_grad_x,
        needs_grad_w,
    )
    return grad_x if needs_grad_x else None, grad_w if needs_grad_w else None, None, None


_expert_output_rmsnorm.register_autograd(
    _expert_output_rmsnorm_autograd_backward,
    setup_context=_expert_output_rmsnorm_setup_context,
)


def expert_output_rmsnorm(
    output: torch.Tensor,
    output_norm: torch.Tensor,
    eps: float,
    num_tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Apply per-expert RMSNorm to grouped expert outputs without materializing ``(M, D)`` float32 intermediates."""
    out, _ = _expert_output_rmsnorm(output, output_norm, num_tokens_per_expert, float(eps))
    return out
