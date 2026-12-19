# SPDX-License-Identifier: Apache-2.0
"""Next-level Hopper (SM90) kernels & backends for Inkling-2-Mini on vLLM 0.35.0.

All features are cleanly env-gated for controlled benchmarking and strict no-ops on Blackwell (SM100):
1. `INKLING2_FA3_FAR_DECODE=1`:
   Extends Hopper FA3-far to pure DSpark verify/decode (`rel_decode_attention`, full-attention layers)
   using a single fused `_merge_near_far_gate_sink_kernel` (avoids split-K partial buffers and
   applies `sigmoid(gate) * sigmoid(lse - sink)` in one pass — works for both BF16 and FP8 KV).
2. `INKLING2_SM90_FP8_KV=1`:
   Unlocks `kv_cache_dtype="fp8"` (`float8_e4m3fn`, unit-scale E4M3) on Hopper SM90 in
   `Inkling2Attention` + hardware FA3 FP8 WGMMA on both prefill/mixed and decode/verify far keys
   (2x KV capacity + 1.50-1.66x faster 20k full-attention verify).
3. `INKLING2_FI1S_CUTEDSL=1` (+ optional `INKLING2_FI1S_SENTINEL_SM90=1`):
   Unlocks `FlashInferCuteDSLSm90Experts` with `all2all_backend="flashinfer_nvlink_one_sided"` (`FI1S`)
   and optional hybrid SM90 zero-fence Sentinel (`M <= 128`) + FP8 NVLink combine (`M > 128`).
"""

from __future__ import annotations

import os
from functools import cache, wraps

import torch
from vllm.triton_utils import tl, triton


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@cache
def _get_fa3_varlen():
    if not _is_sm90():
        return None
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except Exception:
        return None


@triton.jit
def _sigmoid_f32(x):
    return 1.0 / (1.0 + tl.math.exp2(-x * 1.4426950408889634))


@triton.jit
def _merge_near_far_gate_sink_kernel(
    ONear,
    LseNear,
    OFar,
    LseFar,
    Gate,
    Sink,
    Out,
    stride_on_t,
    stride_on_h,
    stride_ln_h,
    stride_ln_t,
    stride_of_t,
    stride_of_h,
    stride_lf_h,
    stride_lf_t,
    stride_gate,
    stride_sink,
    stride_out,
    H: tl.constexpr,
    D: tl.constexpr,
):
    """Fuse exact FP32 near+far LSE merge with Inkling2 `gate_sink` epilogue directly into BF16 `Out`."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, D)

    lse_n = tl.load(LseNear + head * stride_ln_h + tok * stride_ln_t).to(tl.float32)
    lse_f = tl.load(LseFar + head * stride_lf_h + tok * stride_lf_t).to(tl.float32)
    has_n = lse_n > -1e30
    has_f = (lse_f > -1e30) and (lse_f < 1e30)

    o_n = tl.load(ONear + tok * stride_on_t + head * stride_on_h + offs_d).to(tl.float32)
    if has_f:
        o_f = tl.load(OFar + tok * stride_of_t + head * stride_of_h + offs_d).to(tl.float32)
        if has_n:
            m = tl.maximum(lse_n, lse_f)
            w_n = tl.math.exp(lse_n - m)
            w_f = tl.math.exp(lse_f - m)
            denom = w_n + w_f
            o = (w_n * o_n + w_f * o_f) / denom
            lse = m + tl.math.log(denom)
        else:
            o = o_f
            lse = lse_f
    else:
        o = o_n
        lse = lse_n

    cols = head * D + offs_d
    gate = tl.load(Gate + tok * stride_gate + cols).to(tl.float32)
    sink = tl.load(Sink + tok * stride_sink + head).to(tl.float32)
    res = o * _sigmoid_f32(gate) * _sigmoid_f32(lse - sink)
    tl.store(Out + tok * stride_out + cols, res.to(Out.dtype.element_ty))


def _run_fa3_far(
    fa3,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    max_query_len: int,
    cu_seqlens_q: torch.Tensor,
    max_k_far: int,
    sl_far: torch.Tensor,
    block_table: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Hopper FA3 on far keys `[0, pos - rel_extent]`, supporting both BF16 and unit-scale FP8 KV."""
    if key_cache.dtype == torch.float8_e4m3fn:
        n_req = sl_far.shape[0]
        kv_heads = key_cache.shape[2]
        ones = torch.ones((n_req, kv_heads), dtype=torch.float32, device=q.device)
        return fa3(
            q.to(torch.float8_e4m3fn),
            key_cache,
            value_cache,
            max_seqlen_q=max_query_len,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=max_k_far,
            seqused_k=sl_far,
            block_table=block_table,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=[-1, -1],
            return_softmax_lse=True,
            q_descale=ones,
            k_descale=ones,
            v_descale=ones,
            fa_version=3,
        )
    return fa3(
        q,
        key_cache,
        value_cache,
        max_seqlen_q=max_query_len,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_k_far,
        seqused_k=sl_far,
        block_table=block_table,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=[-1, -1],
        return_softmax_lse=True,
        fa_version=3,
    )


def patch_sm90_fp8_kv() -> None:
    """Unlock unit-scale FP8 E4M3 KV cache on Hopper SM90 in vLLM 0.35.0 Inkling2Attention."""
    if not _is_sm90() or os.environ.get("INKLING2_SM90_FP8_KV", "0") != "1":
        return
    from vllm.config import get_current_vllm_config
    from vllm.models.inkling2.nvidia import attention as nv_att

    if getattr(nv_att.Inkling2Attention.__init__, "_inkling2_sm90_fp8_kv", False):
        return

    orig_init = nv_att.Inkling2Attention.__init__

    @wraps(orig_init)
    def _wrapped_init(self, *args, **kwargs):
        vc = get_current_vllm_config()
        orig_dt = vc.cache_config.cache_dtype
        want_fp8 = orig_dt in ("fp8", "fp8_e4m3")
        if want_fp8:
            vc.cache_config.cache_dtype = "auto"
        try:
            orig_init(self, *args, **kwargs)
        finally:
            if want_fp8:
                vc.cache_config.cache_dtype = orig_dt
        if want_fp8:
            self.fp8_kv = True

    _wrapped_init._inkling2_sm90_fp8_kv = True
    nv_att.Inkling2Attention.__init__ = _wrapped_init


def patch_fa3_far_decode_and_fp8() -> None:
    """Enable Hopper FA3-far on DSpark verify/decode (`rel_decode_attention`) and FP8 KV prefill."""
    want_dec = os.environ.get("INKLING2_FA3_FAR_DECODE", "0") == "1"
    want_fp8 = os.environ.get("INKLING2_SM90_FP8_KV", "0") == "1"
    if not _is_sm90() or not (want_dec or want_fp8):
        return

    from vllm.models.inkling2.nvidia import attention as nv_att
    from vllm.models.inkling2.nvidia.ops import attention as nv_ops_att
    from vllm.models.inkling2.nvidia.ops import attention_sm90 as sm90

    from .attention_sm90_opt import _merge_near_far_lse_kernel

    # 1. Extend prefill/mixed FA3-far (`MODE_OUT_LSE`) to also handle FP8 KV cache!
    if want_fp8 and not getattr(nv_att.rel_attention, "_inkling2_v2_fp8_prefill", False):
        prev_rel = nv_att.rel_attention

        # Find the unpatched sm90.rel_attention (base kernel)
        # If PR #5264 already wrapped sm90.rel_attention, grab original from closure or use prev_rel for window>0
        def _fp8_prefill_rel_attention(
            q,
            key_cache,
            value_cache,
            out,
            lse,
            rel_logits,
            *,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            max_query_len,
            softmax_scale,
            window,
            num_splits,
            mode,
            gate=None,
            sinks=None,
        ):
            if (
                window == 0
                and mode == sm90.MODE_OUT_LSE
                and num_splits == 1
                and rel_logits is not None
                and key_cache.dtype == torch.float8_e4m3fn
            ):
                fa3 = _get_fa3_varlen()
                rel_extent = rel_logits.shape[2] - 256
                max_k_bound = block_table.shape[1] * key_cache.shape[1]
                num_tokens, num_heads, head_dim = q.shape
                if fa3 is not None and max_k_bound > rel_extent and num_tokens > 0:
                    sl_far = (cache_seqlens - rel_extent).clamp(min=0)
                    o_far, lse_far = _run_fa3_far(
                        fa3,
                        q,
                        key_cache,
                        value_cache,
                        max_query_len=max_query_len,
                        cu_seqlens_q=cu_seqlens_q,
                        max_k_far=max_k_bound - rel_extent,
                        sl_far=sl_far,
                        block_table=block_table,
                        softmax_scale=softmax_scale,
                    )
                    prev_rel(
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
            return prev_rel(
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

        _fp8_prefill_rel_attention._inkling2_v2_fp8_prefill = True
        nv_att.rel_attention = _fp8_prefill_rel_attention

    # 2. Extend FA3-far to pure DSpark verify/decode (`rel_decode_attention`, full-attention layers)!
    if want_dec and not getattr(nv_att.rel_decode_attention, "_inkling2_fa3_far_decode", False):
        orig_dec = nv_att.rel_decode_attention
        # Note: nv_att.rel_attention handles window=rel_extent directly via stock attention_sm90!
        near_rel_fn = nv_att.rel_attention

        def _fa3_far_rel_decode_attention(
            q,
            key_cache,
            value_cache,
            rel_logits,
            gate,
            sinks,
            out,
            *,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            max_query_len,
            num_actual_tokens,
            softmax_scale,
            is_local,
            num_splits,
        ):
            if not is_local and num_actual_tokens > 0 and key_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn):
                fa3 = _get_fa3_varlen()
                rel_extent = rel_logits.shape[2] - 256
                max_k_bound = block_table.shape[1] * key_cache.shape[1]
                if fa3 is not None and max_k_bound > rel_extent:
                    nt = num_actual_tokens
                    num_heads, head_dim = q.shape[1], q.shape[2]
                    q_act = q[:nt]
                    sl_far = (cache_seqlens - rel_extent).clamp(min=0)
                    o_far, lse_far = _run_fa3_far(
                        fa3,
                        q_act,
                        key_cache,
                        value_cache,
                        max_query_len=max_query_len,
                        cu_seqlens_q=cu_seqlens_q,
                        max_k_far=max_k_bound - rel_extent,
                        sl_far=sl_far,
                        block_table=block_table,
                        softmax_scale=softmax_scale,
                    )
                    o_near = q_act.new_empty(q_act.shape, dtype=torch.float32)
                    lse_near = q_act.new_empty((num_heads, nt), dtype=torch.float32)
                    near_rel_fn(
                        q_act,
                        key_cache,
                        value_cache,
                        o_near,
                        lse_near,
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
                    _merge_near_far_gate_sink_kernel[(nt, num_heads)](
                        o_near,
                        lse_near,
                        o_far,
                        lse_far,
                        gate[:nt],
                        sinks[:nt],
                        out[:nt],
                        o_near.stride(0),
                        o_near.stride(1),
                        lse_near.stride(0),
                        lse_near.stride(1),
                        o_far.stride(0),
                        o_far.stride(1),
                        lse_far.stride(0),
                        lse_far.stride(1),
                        gate.stride(0),
                        sinks.stride(0),
                        out.stride(0),
                        H=num_heads,
                        D=head_dim,
                    )
                    if nt < out.shape[0]:
                        out[nt:].zero_()
                    return

            return orig_dec(
                q,
                key_cache,
                value_cache,
                rel_logits,
                gate,
                sinks,
                out,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_query_len=max_query_len,
                num_actual_tokens=num_actual_tokens,
                softmax_scale=softmax_scale,
                is_local=is_local,
                num_splits=num_splits,
            )

        _fa3_far_rel_decode_attention._inkling2_fa3_far_decode = True
        nv_att.rel_decode_attention = _fa3_far_rel_decode_attention
        nv_ops_att.rel_decode_attention = _fa3_far_rel_decode_attention


def patch_fi1s_cutedsl_and_sentinel() -> None:
    """Unlock FlashInfer NVLink One-Sided AlltoAll (`FI1S`) + Hybrid SM90 Sentinel & FP8 Combine
    for `FlashInferCuteDSLSm90Experts` on Hopper SM90."""
    if not _is_sm90():
        return
    if os.environ.get("INKLING2_FI1S_CUTEDSL", "0") == "1":
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
            FlashInferCuteDSLSm90Experts,
        )

        orig_sup = FlashInferCuteDSLSm90Experts._supports_parallel_config
        if not getattr(orig_sup, "_inkling2_fi1s", False):

            @staticmethod
            def _supports_parallel_config(moe_parallel_config) -> bool:
                return orig_sup(moe_parallel_config) or moe_parallel_config.use_fi_nvl_one_sided_kernels

            _supports_parallel_config._inkling2_fi1s = True
            FlashInferCuteDSLSm90Experts._supports_parallel_config = _supports_parallel_config

    if os.environ.get("INKLING2_FI1S_SENTINEL_SM90", "0") == "1":
        from dataclasses import replace

        from flashinfer.jit import comm as fi_jit_comm
        from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
            communication as nvl_comm,
        )
        from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
            config as nvl_cfg,
        )

        override_inc = os.environ.get(
            "INKLING2_SM90_SENTINEL_INC",
            "/home/prime-creetz/prime-rl-qwen4-h200/h200_bench/sm90_sentinel_inc",
        )
        if not os.path.isdir(override_inc):
            return
        hybrid_fp8 = os.environ.get("INKLING2_FI1S_HYBRID_FP8C", "1") == "1"
        nvl_cfg.AUTO_SENTINEL_MAX_TOKENS = int(os.environ.get("INKLING2_SENTINEL_MAX_TOKENS", "128"))

        orig_gen = fi_jit_comm.gen_nvlink_one_sided_alltoall_module
        if not getattr(orig_gen, "_sm90_sentinel", False):

            def _gen(*args, **kwargs):
                spec = orig_gen(*args, **kwargs)
                spec.name = "nvlink_one_sided_alltoall_sm90_sentinel"
                spec.extra_cuda_cflags = [f"-I{override_inc}", *list(spec.extra_cuda_cflags)]
                spec.extra_cflags = [f"-I{override_inc}", *list(spec.extra_cflags)]
                return spec

            _gen._sm90_sentinel = True
            fi_jit_comm.gen_nvlink_one_sided_alltoall_module = _gen

        if hybrid_fp8 and not getattr(nvl_comm._probe_sentinel_support, "_hybrid_fp8", False):
            orig_probe = nvl_comm._probe_sentinel_support

            def _probe(module, params, config, ep_size, index):
                if config.use_low_precision_combine:
                    config = replace(config, use_low_precision_combine=False)
                return orig_probe(module, params, config, ep_size, index)

            _probe._hybrid_fp8 = True
            nvl_comm._probe_sentinel_support = _probe

            cls = nvl_comm.NVLinkOneSidedAlltoAll
            orig_combine = cls.combine

            @wraps(orig_combine)
            def _combine(self, expert_output, *, output=None, active_rank_mask=None):
                state = self._round
                if state is not None and state.get("sentinel") and self.config.use_low_precision_combine:
                    self.config.use_low_precision_combine = False
                    try:
                        return orig_combine(self, expert_output, output=output, active_rank_mask=active_rank_mask)
                    finally:
                        self.config.use_low_precision_combine = True
                return orig_combine(self, expert_output, output=output, active_rank_mask=active_rank_mask)

            cls.combine = _combine


def install_hopper_v2_opts() -> None:
    """Install all enabled Hopper v2 optimizations (strictly scoped to Inkling2 on SM90)."""
    if not _is_sm90():
        return
    patch_sm90_fp8_kv()
    patch_fa3_far_decode_and_fp8()
    patch_fi1s_cutedsl_and_sentinel()
