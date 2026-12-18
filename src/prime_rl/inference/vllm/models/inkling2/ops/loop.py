# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams (Hopper split-block optimized)."""

import torch
from vllm.triton_utils import tl, tldevice, triton

from .norm import rsqrt


@triton.jit
def _pair_rms_norm_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + (s * T + t) * D
    dest_a = tl.load(d_base + da, ma, other=0)
    dest_b = tl.load(d_base + db, mb, other=0)
    msg_a = tl.load(m_base + da, ma, other=0)
    msg_b = tl.load(m_base + db, mb, other=0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest_a * dest_a) + tl.sum(dest_b * dest_b), D) + eps)
    msg_rstd = rsqrt(tl.div_rn(tl.sum(msg_a * msg_a) + tl.sum(msg_b * msg_b), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + da, (dest_a * dest_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + db, (dest_b * dest_rstd).to(Out.dtype.element_ty), mb)
    tl.store(out + D + da, (msg_a * msg_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + D + db, (msg_b * msg_rstd).to(Out.dtype.element_ty), mb)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        block_a = triton.next_power_of_2(d + 1) // 2
        block_b = max(triton.next_power_of_2(max(d - block_a, 1)), 16)
        _pair_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            out,
            dest.stride(0),
            num_tokens,
            1e-6,
            D=d,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            num_warps=4,
        )
    return out


@triton.jit
def _blend_rms_norm_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    row = s * T + t
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + row * D
    gf_base = GainForget + row * (2 * D)
    dest_a = tl.load(d_base + da, ma, other=0)
    dest_b = tl.load(d_base + db, mb, other=0)
    msg_a = tl.load(m_base + da, ma, other=0)
    msg_b = tl.load(m_base + db, mb, other=0)
    ga = tldevice.tanh(tl.load(gf_base + da, ma, other=0).to(tl.float32))
    gb = tldevice.tanh(tl.load(gf_base + db, mb, other=0).to(tl.float32))
    fa = tldevice.tanh(tl.load(gf_base + D + da, ma, other=0).to(tl.float32))
    fb = tldevice.tanh(tl.load(gf_base + D + db, mb, other=0).to(tl.float32))
    xa = (1.0 - fa) * dest_a + ga * msg_a
    xb = (1.0 - fb) * dest_b + gb * msg_b
    rstd = rsqrt(tl.div_rn(tl.sum(xa * xa) + tl.sum(xb * xb), D) + norm_eps)
    nw_base = NormW + s * stride_w_s
    ya = xa * rstd * tl.load(nw_base + da, ma, other=0).to(tl.float32)
    yb = xb * rstd * tl.load(nw_base + db, mb, other=0).to(tl.float32)
    out = Out + row * D
    tl.store(out + da, ya.to(Out.dtype.element_ty), ma)
    tl.store(out + db, yb.to(Out.dtype.element_ty), mb)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype in (torch.float32, torch.bfloat16)
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        block_a = triton.next_power_of_2(d + 1) // 2
        block_b = max(triton.next_power_of_2(max(d - block_a, 1)), 16)
        _blend_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            gain_forget,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
