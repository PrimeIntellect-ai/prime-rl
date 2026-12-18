# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) FA3-far attention hybrid layered cleanly on top of vLLM 0.35.0 `attention_sm90`.

Strict no-op on Blackwell (SM100 — keeps native `tml_fa4` + `tcgen05`) and non-SM90 GPUs.

On full-attention layers (`window == 0`, `mode == MODE_OUT_LSE`), keys at distance >= `rel_extent`
have zero relative bias. Splitting them lets Hopper FlashAttention-3 handle the long far prefix
`[0, pos - rel_extent]` at full WGMMA throughput while `vLLM 0.35.0`'s `attention_sm90` handles
only the near `[pos - rel_extent + 1, pos]` relative-bias window, merged in exact FP32 log-sum-exp.
"""

from __future__ import annotations

import os
from functools import cache

import torch
from vllm.triton_utils import tl, triton


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@cache
def _get_fa3_varlen():
    if not _is_sm90() or os.environ.get("INKLING2_DISABLE_FA3_FAR", "0") == "1":
        return None
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except Exception:
        return None


@triton.jit
def _merge_near_far_lse_kernel(
    ONear,
    LseNear,
    OFar,
    LseFar,
    stride_on_t,
    stride_on_h,
    stride_ln_h,
    stride_ln_t,
    stride_of_t,
    stride_of_h,
    stride_lf_h,
    stride_lf_t,
    D: tl.constexpr,
):
    """Merge `(ONear, LseNear)` with `(OFar, LseFar)` in place in exact FP32."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    lse_f = tl.load(LseFar + head * stride_lf_h + tok * stride_lf_t).to(tl.float32)
    if not ((lse_f > -1e30) and (lse_f < 1e30)):
        return
    lse_n = tl.load(LseNear + head * stride_ln_h + tok * stride_ln_t).to(tl.float32)
    offs_d = tl.arange(0, D)
    on_ptr = ONear + tok * stride_on_t + head * stride_on_h + offs_d
    of_ptr = OFar + tok * stride_of_t + head * stride_of_h + offs_d
    o_f = tl.load(of_ptr).to(tl.float32)
    if not (lse_n > -1e30):
        tl.store(on_ptr, o_f)
        tl.store(LseNear + head * stride_ln_h + tok * stride_ln_t, lse_f)
        return
    o_n = tl.load(on_ptr).to(tl.float32)
    m = tl.maximum(lse_n, lse_f)
    w_n = tl.math.exp(lse_n - m)
    w_f = tl.math.exp(lse_f - m)
    denom = w_n + w_f
    tl.store(on_ptr, (w_n * o_n + w_f * o_f) / denom)
    tl.store(LseNear + head * stride_ln_h + tok * stride_ln_t, m + tl.math.log(denom))


def install_hopper_attention_opt() -> None:
    """Install SM90-only FA3-far hybrid on vLLM 0.35.0 `attention_sm90`."""
    if not _is_sm90() or os.environ.get("INKLING2_DISABLE_HOPPER_ATTN", "0") == "1":
        return

    from vllm.models.inkling2.nvidia import attention as nv_att
    from vllm.models.inkling2.nvidia.ops import attention_sm90 as sm90

    if getattr(nv_att.rel_attention, "_prime_rl_hopper_opt", False):
        return

    orig_rel_attention = sm90.rel_attention

    def _hopper_rel_attention(
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        rel_logits: torch.Tensor | None,
        *,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_query_len: int,
        softmax_scale: float,
        window: int,
        num_splits: int,
        mode: int,
        gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        num_tokens, num_heads, head_dim = q.shape
        fa3 = (
            _get_fa3_varlen()
            if (
                window == 0
                and mode == sm90.MODE_OUT_LSE
                and num_splits == 1
                and rel_logits is not None
                and key_cache.dtype == torch.bfloat16
            )
            else None
        )
        if fa3 is not None:
            rel_extent = rel_logits.shape[2] - 256
            max_k_bound = block_table.shape[1] * key_cache.shape[1]
            if max_k_bound > rel_extent and num_tokens > 0:
                sl_far = (cache_seqlens - rel_extent).clamp(min=0)
                o_far, lse_far = fa3(
                    q,
                    key_cache,
                    value_cache,
                    max_seqlen_q=max_query_len,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_k=max_k_bound - rel_extent,
                    seqused_k=sl_far,
                    block_table=block_table,
                    softmax_scale=softmax_scale,
                    causal=True,
                    window_size=[-1, -1],
                    return_softmax_lse=True,
                    fa_version=3,
                )
                orig_rel_attention(
                    q,
                    key_cache,
                    value_cache,
                    out,
                    lse,
                    rel_logits,
                    block_table=block_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    max_query_len=max_query_len,
                    softmax_scale=softmax_scale,
                    window=rel_extent,
                    num_splits=1,
                    mode=sm90.MODE_OUT_LSE,
                )
                _merge_near_far_lse_kernel[(num_tokens, num_heads)](
                    out,
                    lse,
                    o_far,
                    lse_far,
                    out.stride(0),
                    out.stride(1),
                    lse.stride(0),
                    lse.stride(1),
                    o_far.stride(0),
                    o_far.stride(1),
                    lse_far.stride(0),
                    lse_far.stride(1),
                    D=head_dim,
                )
                return

        orig_rel_attention(
            q,
            key_cache,
            value_cache,
            out,
            lse,
            rel_logits,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max_query_len,
            softmax_scale=softmax_scale,
            window=window,
            num_splits=num_splits,
            mode=mode,
            gate=gate,
            sinks=sinks,
        )

    _hopper_rel_attention._prime_rl_hopper_opt = True
    nv_att.rel_attention = _hopper_rel_attention
    sm90.rel_attention = _hopper_rel_attention
