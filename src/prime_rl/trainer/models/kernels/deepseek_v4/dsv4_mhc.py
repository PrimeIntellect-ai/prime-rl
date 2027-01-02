# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Triton kernels vendored from NVIDIA/Megatron-LM under the BSD-3-clause license
# reproduced above, megatron/core/fusions/fused_mhc_kernels.py at commit bb5dfd08f,
# trimmed to the Sinkhorn-Knopp and h_post_bda forward fusions and rewrapped as the
# `prime_rl::dsv4_mhc_*` custom ops. The h_post_bda backward is prime-rl's own.

import math

import torch
import triton
import triton.language as tl

LOG2E = math.log2(math.e)
TLOG2E = tl.constexpr(LOG2E)


@triton.autotune(configs=[triton.Config({}, num_warps=nw) for nw in (1, 2, 4, 8)], key=["HC", "NUM_ITERS"])
@triton.jit
def _triton_sinkhorn_fwd_kernel(inp_ptr, out_ptr, M_init_ptr, N_batch, eps, HC: tl.constexpr, NUM_ITERS: tl.constexpr):
    """Grid: (N_batch,). Each program handles one [HC, HC] matrix."""
    pid = tl.program_id(0)
    if pid >= N_batch:
        return

    base = pid * HC * HC
    offs_r = tl.arange(0, HC)
    offs_c = tl.arange(0, HC)
    mat_ptrs = base + offs_r[:, None] * HC + offs_c[None, :]

    logits = tl.load(inp_ptr + mat_ptrs).to(tl.float32)
    row_max = tl.max(logits, axis=1)
    # Subtract row_max before exp to keep the exponent numerically stable.
    M = tl.exp2((logits - row_max[:, None]) * TLOG2E)
    tl.store(M_init_ptr + mat_ptrs, M.to(M_init_ptr.dtype.element_ty))

    row_sum = tl.sum(M, axis=1)
    M = M / row_sum[:, None] + eps
    col_sum = tl.sum(M, axis=0)
    M = M / (col_sum[None, :] + eps)
    for _ in range(NUM_ITERS - 1):
        row_sum = tl.sum(M, axis=1)
        M = M / (row_sum[:, None] + eps)
        col_sum = tl.sum(M, axis=0)
        M = M / (col_sum[None, :] + eps)

    tl.store(out_ptr + mat_ptrs, M.to(out_ptr.dtype.element_ty))


@triton.autotune(configs=[triton.Config({}, num_warps=nw) for nw in (1, 2, 4, 8)], key=["HC", "NUM_ITERS"])
@triton.jit
def _triton_sinkhorn_bwd_kernel(
    grad_out_ptr,
    M_init_ptr,
    grad_inp_ptr,
    ws_M_ptr,
    ws_rs_ptr,
    ws_cs_ptr,
    N_batch,
    eps,
    HC: tl.constexpr,
    NUM_ITERS: tl.constexpr,
):
    """Grid: (N_batch,). Each program handles one [HC, HC] backward."""
    pid = tl.program_id(0)
    if pid >= N_batch:
        return

    base = pid * HC * HC
    M_ws_base = pid * 2 * NUM_ITERS * HC * HC
    v_ws_base = pid * NUM_ITERS
    offs_r = tl.arange(0, HC)
    offs_c = tl.arange(0, HC)
    mat_ptrs = base + offs_r[:, None] * HC + offs_c[None, :]

    M = tl.load(M_init_ptr + mat_ptrs).to(tl.float32)
    for t in range(NUM_ITERS):
        ws_off = M_ws_base + (2 * t) * HC * HC
        tl.store(ws_M_ptr + ws_off + offs_r[:, None] * HC + offs_c[None, :], M)

        row_sum = tl.sum(M, axis=1)
        tl.store(ws_rs_ptr + (v_ws_base + t) * HC + offs_r, row_sum)
        if t == 0:
            M = M / row_sum[:, None] + eps
        else:
            M = M / (row_sum[:, None] + eps)

        ws_off = M_ws_base + (2 * t + 1) * HC * HC
        tl.store(ws_M_ptr + ws_off + offs_r[:, None] * HC + offs_c[None, :], M)

        col_sum = tl.sum(M, axis=0)
        tl.store(ws_cs_ptr + (v_ws_base + t) * HC + offs_c, col_sum)
        M = M / (col_sum[None, :] + eps)

    # M is the final forward output. It is the right value for the first VJP
    # through the last column-normalization step.
    grad = tl.load(grad_out_ptr + mat_ptrs).to(tl.float32)
    for t_rev in range(NUM_ITERS):
        t = NUM_ITERS - 1 - t_rev

        col_s = tl.load(ws_cs_ptr + (v_ws_base + t) * HC + offs_c).to(tl.float32)
        grad = grad / (col_s[None, :] + eps)
        col_corr = tl.sum(grad * M, axis=0)
        grad = grad - col_corr[None, :]
        M = tl.load(ws_M_ptr + M_ws_base + (2 * t + 1) * HC * HC + offs_r[:, None] * HC + offs_c[None, :]).to(
            tl.float32
        )

        row_s = tl.load(ws_rs_ptr + (v_ws_base + t) * HC + offs_r).to(tl.float32)
        if t == 0:
            grad = grad / row_s[:, None]
            row_corr = tl.sum(grad * (M - eps), axis=1)
        else:
            grad = grad / (row_s[:, None] + eps)
            row_corr = tl.sum(grad * M, axis=1)
        grad = grad - row_corr[:, None]
        M = tl.load(ws_M_ptr + M_ws_base + (2 * t) * HC * HC + offs_r[:, None] * HC + offs_c[None, :]).to(tl.float32)

    M_init = tl.load(M_init_ptr + mat_ptrs).to(tl.float32)
    grad = grad * M_init
    tl.store(grad_inp_ptr + mat_ptrs, grad.to(grad_inp_ptr.dtype.element_ty))


def _triton_sinkhorn_fwd(
    input_logits: torch.Tensor, num_iterations: int, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    original_shape = input_logits.shape
    hc = original_shape[-1]
    N_batch = input_logits.numel() // (hc * hc)
    dev = input_logits.device
    out = torch.empty(N_batch, hc, hc, dtype=input_logits.dtype, device=dev)
    M_init = torch.empty(N_batch, hc, hc, dtype=input_logits.dtype, device=dev)
    inp = input_logits.contiguous().view(N_batch, hc, hc)
    _triton_sinkhorn_fwd_kernel[(N_batch,)](inp, out, M_init, N_batch, eps, hc, num_iterations)
    return out.view(original_shape), M_init.view(original_shape)


def _triton_sinkhorn_bwd(
    grad_output: torch.Tensor, M_init: torch.Tensor, num_iterations: int, eps: float
) -> torch.Tensor:
    original_shape = grad_output.shape
    hc = original_shape[-1]
    N_batch = grad_output.numel() // (hc * hc)
    dev = grad_output.device
    grad_input = torch.empty(N_batch, hc, hc, dtype=grad_output.dtype, device=dev)
    go = grad_output.contiguous().view(N_batch, hc, hc)
    mi = M_init.contiguous().view(N_batch, hc, hc)
    ws_M = torch.empty(N_batch * 2 * num_iterations * hc * hc, dtype=torch.float32, device=dev)
    ws_rs = torch.empty(N_batch * num_iterations * hc, dtype=torch.float32, device=dev)
    ws_cs = torch.empty(N_batch * num_iterations * hc, dtype=torch.float32, device=dev)
    _triton_sinkhorn_bwd_kernel[(N_batch,)](go, mi, grad_input, ws_M, ws_rs, ws_cs, N_batch, eps, hc, num_iterations)
    return grad_input.view(original_shape)


def _post_bda_block_c(C: int) -> int:
    """Hidden tile of the post-BDA kernels. The tiles are fixed rather than autotuned: they set the order of
    the backward's reductions over the hidden dim and the forward's FMA contraction, so a timing-picked tile
    would make the result depend on the process."""
    return min(512, triton.next_power_of_2(C))


@triton.jit
def _triton_hpb_fwd_kernel(
    hr_ptr,
    orig_ptr,
    hp_ptr,
    x_ptr,
    bias_ptr,
    out_ptr,
    sb,
    C: tl.constexpr,
    N: tl.constexpr,
    stride_hr_s,
    stride_hr_i,
    stride_hr_j,
    stride_orig_s,
    stride_orig_n,
    stride_orig_c,
    stride_out_s,
    stride_out_n,
    stride_out_c,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """out = hr.T @ orig + hp * (x + bias)."""
    pid_s = tl.program_id(0)
    pid_c = tl.program_id(1)
    # int64: a row's streams are N * C elements, so int32 offsets would wrap from 2**31 / (N * C) rows on.
    offs_s = (pid_s * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_s = offs_s < sb
    mask_c = offs_c < C
    mask_2d = mask_s[:, None] & mask_c[None, :]

    x_tile = tl.load(x_ptr + offs_s[:, None] * C + offs_c[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias_tile = tl.load(bias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x_tile += bias_tile[None, :]

    for i in tl.static_range(N):
        hp_i = tl.load(hp_ptr + offs_s * N + i, mask=mask_s, other=0.0).to(tl.float32)
        out_i = hp_i[:, None] * x_tile

        for j in tl.static_range(N):
            hr_ji = tl.load(
                hr_ptr + offs_s * stride_hr_s + j * stride_hr_i + i * stride_hr_j,
                mask=mask_s,
                other=0.0,
            ).to(tl.float32)
            orig_j = tl.load(
                orig_ptr + offs_s[:, None] * stride_orig_s + j * stride_orig_n + offs_c[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            out_i += hr_ji[:, None] * orig_j

        tl.store(
            out_ptr + offs_s[:, None] * stride_out_s + i * stride_out_n + offs_c[None, :],
            out_i.to(out_ptr.dtype.element_ty),
            mask=mask_2d,
        )


def _triton_h_post_bda_fwd(
    h_res: torch.Tensor, original_residual: torch.Tensor, h_post: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    s, b, n, C = original_residual.shape
    sb = s * b
    dev = h_res.device
    out = torch.empty(s, b, n, C, dtype=original_residual.dtype, device=dev)
    out_flat = out.view(sb, n, C)
    hr_flat = h_res.contiguous().view(sb, n, n)
    orig_flat = original_residual.contiguous().view(sb, n, C)
    hp_flat = h_post.contiguous().view(sb, n)
    x_flat = x.contiguous().view(sb, C)

    block_s, block_c = 2, _post_bda_block_c(C)
    _triton_hpb_fwd_kernel[(triton.cdiv(sb, block_s), triton.cdiv(C, block_c))](
        hr_flat,
        orig_flat,
        hp_flat,
        x_flat,
        x_flat,
        out_flat,
        sb,
        C,
        n,
        hr_flat.stride(0),
        hr_flat.stride(1),
        hr_flat.stride(2),
        orig_flat.stride(0),
        orig_flat.stride(1),
        orig_flat.stride(2),
        out_flat.stride(0),
        out_flat.stride(1),
        out_flat.stride(2),
        HAS_BIAS=False,
        BLOCK_C=block_c,
        BLOCK_S=block_s,
        num_warps=8,
    )
    return out


@triton.jit
def _post_bda_bwd_kernel(
    go_ptr,
    hr_ptr,
    orig_ptr,
    hp_ptr,
    x_ptr,
    g_hr_ptr,
    g_orig_ptr,
    g_hp_ptr,
    g_x_ptr,
    sb,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """All four gradients of `out = hr.T @ orig + hp * x` from one read of `go`, `orig` and `x`, the single-kernel
    design of DeepSeek's TileKernels `mhc_post_bwd`: `g_x = hp @ go`, `g_orig = hr @ go`, and the per-token
    reductions `g_hp = go . x` and `g_hr = orig @ go.T` accumulated over hidden chunks."""
    rows = (tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    mask_s = rows < sb
    offs_n = tl.arange(0, N)
    mix = rows[:, None, None] * N * N + offs_n[None, :, None] * N + offs_n[None, None, :]
    hr = tl.load(hr_ptr + mix, mask=mask_s[:, None, None], other=0.0).to(tl.float32)
    hp = tl.load(hp_ptr + rows[:, None] * N + offs_n[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
    acc_hr = tl.zeros((BLOCK_S, N, N), dtype=tl.float32)
    acc_hp = tl.zeros((BLOCK_S, N), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask_2d = mask_s[:, None] & (offs_c < C)[None, :]
        mask_3d = mask_2d[:, None, :]
        streams = rows[:, None, None] * N * C + offs_n[None, :, None] * C + offs_c[None, None, :]
        go = tl.load(go_ptr + streams, mask=mask_3d, other=0.0).to(tl.float32)
        orig = tl.load(orig_ptr + streams, mask=mask_3d, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + rows[:, None] * C + offs_c[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        g_x = tl.sum(hp[:, :, None] * go, axis=1)
        tl.store(g_x_ptr + rows[:, None] * C + offs_c[None, :], g_x.to(g_x_ptr.dtype.element_ty), mask=mask_2d)
        g_orig = tl.sum(hr[:, :, :, None] * go[:, None, :, :], axis=2)
        tl.store(g_orig_ptr + streams, g_orig.to(g_orig_ptr.dtype.element_ty), mask=mask_3d)
        acc_hp += tl.sum(go * x[:, None, :], axis=2)
        acc_hr += tl.sum(orig[:, :, None, :] * go[:, None, :, :], axis=3)
    tl.store(g_hp_ptr + rows[:, None] * N + offs_n[None, :], acc_hp.to(g_hp_ptr.dtype.element_ty), mask=mask_s[:, None])
    tl.store(g_hr_ptr + mix, acc_hr.to(g_hr_ptr.dtype.element_ty), mask=mask_s[:, None, None])


def _triton_h_post_bda_bwd(
    grad_output: torch.Tensor,
    h_res: torch.Tensor,
    original_residual: torch.Tensor,
    h_post: torch.Tensor,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s, b, n, C = original_residual.shape
    sb = s * b
    dev = h_res.device

    g_hr = torch.empty(sb, n, n, dtype=h_res.dtype, device=dev)
    g_res = torch.empty(sb, n, C, dtype=original_residual.dtype, device=dev)
    g_hp = torch.empty(sb, n, dtype=h_post.dtype, device=dev)
    g_x = torch.empty(sb, C, dtype=x.dtype, device=dev)

    _post_bda_bwd_kernel[(sb,)](
        grad_output.contiguous(),
        h_res.contiguous(),
        original_residual.contiguous(),
        h_post.contiguous(),
        x.contiguous(),
        g_hr,
        g_res,
        g_hp,
        g_x,
        sb,
        C,
        n,
        BLOCK_S=1,
        BLOCK_C=_post_bda_block_c(C),
        num_warps=2,
        num_stages=2,
    )

    return (
        g_hr.view(s, b, n, n),
        g_res.view(s, b, n, C),
        g_hp.view(s, b, n),
        g_x.view(s, b, C),
    )


@torch.library.custom_op("prime_rl::dsv4_mhc_sinkhorn", mutates_args=())
def _mhc_sinkhorn(logits: torch.Tensor, num_iterations: int, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _triton_sinkhorn_fwd(logits, num_iterations, eps)


@_mhc_sinkhorn.register_fake
def _mhc_sinkhorn_fake(logits: torch.Tensor, num_iterations: int, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(logits), torch.empty_like(logits)


@torch.library.custom_op("prime_rl::dsv4_mhc_sinkhorn_backward", mutates_args=())
def _mhc_sinkhorn_backward(
    grad_output: torch.Tensor, m_init: torch.Tensor, num_iterations: int, eps: float
) -> torch.Tensor:
    return _triton_sinkhorn_bwd(grad_output, m_init, num_iterations, eps)


@_mhc_sinkhorn_backward.register_fake
def _mhc_sinkhorn_backward_fake(
    grad_output: torch.Tensor, m_init: torch.Tensor, num_iterations: int, eps: float
) -> torch.Tensor:
    return torch.empty_like(grad_output)


def _mhc_sinkhorn_setup_context(ctx, inputs, output) -> None:
    _, num_iterations, eps = inputs
    ctx.save_for_backward(output[1])
    ctx.num_iterations = num_iterations
    ctx.eps = eps


def _mhc_sinkhorn_autograd_backward(ctx, grad_output: torch.Tensor, grad_m_init: torch.Tensor):
    (m_init,) = ctx.saved_tensors
    grad_logits = _mhc_sinkhorn_backward(grad_output, m_init, ctx.num_iterations, ctx.eps)
    return grad_logits, None, None


_mhc_sinkhorn.register_autograd(_mhc_sinkhorn_autograd_backward, setup_context=_mhc_sinkhorn_setup_context)


def fused_sinkhorn(logits: torch.Tensor, num_iterations: int, eps: float) -> torch.Tensor:
    """Project logits onto the doubly stochastic manifold, one Triton program per matrix."""
    out, _ = _mhc_sinkhorn(logits, num_iterations, eps)
    return out


@torch.library.custom_op("prime_rl::dsv4_mhc_post_bda", mutates_args=())
def _mhc_post_bda(
    h_res: torch.Tensor, original_residual: torch.Tensor, h_post: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    return _triton_h_post_bda_fwd(h_res, original_residual, h_post, x)


@_mhc_post_bda.register_fake
def _mhc_post_bda_fake(
    h_res: torch.Tensor, original_residual: torch.Tensor, h_post: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(original_residual)


@torch.library.custom_op("prime_rl::dsv4_mhc_post_bda_backward", mutates_args=())
def _mhc_post_bda_backward(
    grad_output: torch.Tensor,
    h_res: torch.Tensor,
    original_residual: torch.Tensor,
    h_post: torch.Tensor,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _triton_h_post_bda_bwd(grad_output, h_res, original_residual, h_post, x)


@_mhc_post_bda_backward.register_fake
def _mhc_post_bda_backward_fake(
    grad_output: torch.Tensor,
    h_res: torch.Tensor,
    original_residual: torch.Tensor,
    h_post: torch.Tensor,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(h_res),
        torch.empty_like(original_residual),
        torch.empty_like(h_post),
        torch.empty_like(x),
    )


def _mhc_post_bda_setup_context(ctx, inputs, output) -> None:
    h_res, original_residual, h_post, x = inputs
    ctx.save_for_backward(h_res, original_residual, h_post, x)


def _mhc_post_bda_autograd_backward(ctx, grad_output: torch.Tensor):
    h_res, original_residual, h_post, x = ctx.saved_tensors
    needs = ctx.needs_input_grad
    g_hr, g_res, g_hp, g_x = _mhc_post_bda_backward(grad_output, h_res, original_residual, h_post, x)
    return (
        g_hr if needs[0] else None,
        g_res if needs[1] else None,
        g_hp if needs[2] else None,
        g_x if needs[3] else None,
    )


_mhc_post_bda.register_autograd(_mhc_post_bda_autograd_backward, setup_context=_mhc_post_bda_setup_context)


def fused_post_bda(
    h_res: torch.Tensor, original_residual: torch.Tensor, h_post: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """Fused stream write-back `h_res.T @ original_residual + h_post * x`.

    The kernel applies the transpose internally, so `h_res` is passed untransposed. The math runs
    in fp32 and the result takes `original_residual`'s dtype.
    """
    return _mhc_post_bda(h_res, original_residual, h_post, x)
