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
import tempfile
from functools import cache, wraps
from pathlib import Path

import torch
from vllm.models.inkling2.nvidia.ops import attention_sm90 as _sm90
from vllm.models.inkling2.nvidia.ops.norm import rsqrt as _rsqrt
from vllm.triton_utils import tl, tldevice, triton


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
def _near_rel_with_far_gate_sink_kernel(
    Q,
    K,
    V,
    Rel,
    Gate,
    Sink,
    OFar,
    LseFar,
    Out,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_gate,
    stride_sink,
    stride_of_t,
    stride_of_h,
    stride_lf_h,
    stride_lf_t,
    stride_out_t,
    stride_bt,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-launch near-window relative attention initialized from FA3 far-key
    `(OFar, LseFar)` with fused `sigmoid(gate) * sigmoid(lse - sink)` epilogue.
    Eliminates intermediate FP32 `o_near` / `lse_near` allocations and the merge launch.
    Supports both BF16 and unit-scale E4M3 FP8 KV caches on SM90.
    """
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    n_lo = tl.maximum(pos_lo - (E - 1), 0) // BLOCK_N
    n_hi = (tl.minimum(pos_hi + 1, seqlen_k) + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo, 0)

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // 128 + 1) * 128, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    lse_far = tl.load(
        LseFar + head * stride_lf_h + token * stride_lf_t,
        mask=row_valid,
        other=float("-inf"),
    ).to(tl.float32)
    has_far = row_valid & (pos >= E) & (lse_far > -1e30) & (lse_far < 1e30)
    o_far = tl.load(
        OFar + token[:, None] * stride_of_t + head[:, None] * stride_of_h + offs_d[None, :],
        mask=has_far[:, None],
        other=0.0,
    ).to(tl.float32)
    m_i = tl.where(has_far, lse_far * LOG2E, float("-inf"))
    l_i = tl.where(has_far, 1.0, 0.0)
    acc = tl.where(has_far[:, None], o_far, 0.0)

    qk_scale = softmax_scale * LOG2E
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    for i in range(num_iters):
        n = n_lo + i
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _sm90._load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T
        else:
            k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None], mask=key_valid[None, :], other=0.0).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & (dist < E) & key_valid[None, :]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=visible & row_valid[:, None], other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _sm90._load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
        else:
            v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i))) * 0.6931471805599453
    cols = head[:, None] * D + offs_d[None, :]
    gate = tl.load(Gate + token[:, None] * stride_gate + cols, mask=row_valid[:, None], other=0.0).to(tl.float32)
    sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0).to(tl.float32)
    o = o * _sigmoid_f32(gate) * _sigmoid_f32(lse - sink)[:, None]
    tl.store(Out + token[:, None] * stride_out_t + cols, o.to(Out.dtype.element_ty), mask=row_valid[:, None])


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
                    num_kv_heads = key_cache.shape[2]
                    gqa_ratio = num_heads // num_kv_heads
                    page_size = key_cache.shape[1]
                    block_m = 32 if max_query_len * gqa_ratio <= 32 else 64
                    tokens_per_cta = max(1, block_m // gqa_ratio)
                    num_reqs = cache_seqlens.shape[0]
                    grid = (triton.cdiv(max_query_len, tokens_per_cta), num_kv_heads, num_reqs)
                    _near_rel_with_far_gate_sink_kernel[grid](
                        q_act,
                        key_cache,
                        value_cache,
                        rel_logits,
                        gate[:nt],
                        sinks[:nt],
                        o_far,
                        lse_far,
                        out[:nt],
                        block_table,
                        cache_seqlens,
                        cu_seqlens_q,
                        softmax_scale,
                        q_act.stride(0),
                        q_act.stride(1),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        key_cache.stride(2),
                        rel_logits.stride(0),
                        gate.stride(0),
                        sinks.stride(0),
                        o_far.stride(0),
                        o_far.stride(1),
                        lse_far.stride(0),
                        lse_far.stride(1),
                        out.stride(0),
                        block_table.stride(0),
                        H=num_heads,
                        G=gqa_ratio,
                        D=head_dim,
                        PAGE=page_size,
                        E=rel_extent,
                        BLOCK_M=block_m,
                        BLOCK_N=128,
                        num_warps=4,
                        num_stages=2,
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

        override_inc = _ensure_sm90_sentinel_inc()
        if not override_inc:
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


def _ensure_sm90_sentinel_inc() -> str | None:
    """Return an include directory patching FlashInfer's `moe_alltoall_sentinel.cuh`
    to compile on SM90 (`__CUDA_ARCH__ == 900`). Generated atomically from the active
    `flashinfer` install when `INKLING2_SM90_SENTINEL_INC` is not set."""
    explicit = os.environ.get("INKLING2_SM90_SENTINEL_INC")
    if explicit and os.path.isdir(explicit):
        return explicit
    try:
        import flashinfer
    except ImportError:
        return None
    src = Path(flashinfer.__file__).parent / "data/include/flashinfer/comm/moe_alltoall_sentinel.cuh"
    if not src.exists():
        return None
    inc_root = Path(tempfile.gettempdir()) / "prime_rl_fi_sm90_sentinel_inc"
    dst = inc_root / "flashinfer/comm/moe_alltoall_sentinel.cuh"
    if not dst.exists():
        orig = src.read_text()
        needle = "(__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1070)"
        if needle not in orig:
            return None
        patched = orig.replace(
            needle,
            "(__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1070)",
            1,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(patched)
        tmp.replace(dst)
    return str(inc_root)


@triton.jit
def _load_src_ar(Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND):
    if n < N_STACK:
        return tl.load(Stack + n * stride_s + row_off + offs, mask, other=0.0).to(tl.float32)
    x = tl.load(Last + row_off + offs, mask, other=0.0).to(tl.float32)
    if HAS_ADDEND:
        x = x + tl.load(Addend + row_off + offs, mask, other=0.0).to(tl.float32)
    return x


@triton.jit
def _attn_res_row_fast_kernel(
    Stack,
    Last,
    Addend,
    Queries,
    NormW,
    Out,
    stride_s,
    T,
    eps,
    norm_eps,
    D: tl.constexpr,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    t = tl.program_id(1).to(tl.int64)
    q_off = tl.program_id(0) * D
    row_off = t * D
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = da < D
    mask_b = db < D
    n_idx = tl.arange(0, BLOCK_N)
    qa = tl.load(Queries + q_off + da, mask_a, other=0.0)
    qb = tl.load(Queries + q_off + db, mask_b, other=0.0)

    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        xa = _load_src_ar(Stack, stride_s, Last, Addend, row_off, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_src_ar(Stack, stride_s, Last, Addend, row_off, db, mask_b, n, N_STACK, HAS_ADDEND)
        rstd = _rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        dot = tl.sum(qa * xa) + tl.sum(qb * xb)
        logits = tl.where(n_idx == n, dot * rstd, logits)

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms

    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        p = tl.sum(tl.where(n_idx == n, probs, 0.0))
        xa = _load_src_ar(Stack, stride_s, Last, Addend, row_off, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_src_ar(Stack, stride_s, Last, Addend, row_off, db, mask_b, n, N_STACK, HAS_ADDEND)
        acc_a = tl.fma(p, xa, acc_a)
        acc_b = tl.fma(p, xb, acc_b)
    acc_a = acc_a * inv_sum
    acc_b = acc_b * inv_sum
    out = Out + tl.program_id(0).to(tl.int64) * T * D + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(acc_a * acc_a) + tl.sum(acc_b * acc_b)
        out_rstd = _rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        wa = tl.load(NormW + q_off + da, mask_a, other=0.0).to(tl.float32)
        wb = tl.load(NormW + q_off + db, mask_b, other=0.0).to(tl.float32)
        acc_a = acc_a * out_rstd * wa
        acc_b = acc_b * out_rstd * wb
    tl.store(out + da, acc_a.to(Out.dtype.element_ty), mask_a)
    tl.store(out + db, acc_b.to(Out.dtype.element_ty), mask_b)


@triton.jit
def _attn_res_q3_fused_kernel(
    Stack,
    Last,
    Addend,
    Queries,
    NormW,
    Out,
    stride_s,
    T,
    eps,
    norm_eps,
    D: tl.constexpr,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused Q=3 single-program-per-token AttnRes: reads block stack 2x total instead of 9x."""
    t = tl.program_id(0).to(tl.int64)
    row_off = t * D
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = da < D
    mask_b = db < D
    n_idx = tl.arange(0, BLOCK_N)

    q0a = tl.load(Queries + 0 * D + da, mask_a, other=0.0)
    q0b = tl.load(Queries + 0 * D + db, mask_b, other=0.0)
    q1a = tl.load(Queries + 1 * D + da, mask_a, other=0.0)
    q1b = tl.load(Queries + 1 * D + db, mask_b, other=0.0)
    q2a = tl.load(Queries + 2 * D + da, mask_a, other=0.0)
    q2b = tl.load(Queries + 2 * D + db, mask_b, other=0.0)

    l0 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    l1 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    l2 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)

    for n in tl.static_range(N_STACK + 1):
        xa = _load_src_ar(Stack, stride_s, Last, Addend, row_off, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_src_ar(Stack, stride_s, Last, Addend, row_off, db, mask_b, n, N_STACK, HAS_ADDEND)
        rstd = _rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        l0 = tl.where(n_idx == n, (tl.sum(q0a * xa) + tl.sum(q0b * xb)) * rstd, l0)
        l1 = tl.where(n_idx == n, (tl.sum(q1a * xa) + tl.sum(q1b * xb)) * rstd, l1)
        l2 = tl.where(n_idx == n, (tl.sum(q2a * xa) + tl.sum(q2b * xb)) * rstd, l2)

    p0 = tldevice.exp(l0 - tl.max(l0))
    inv0 = tl.div_rn(1.0, tl.sum(p0))
    p1 = tldevice.exp(l1 - tl.max(l1))
    inv1 = tl.div_rn(1.0, tl.sum(p1))
    p2 = tldevice.exp(l2 - tl.max(l2))
    inv2 = tl.div_rn(1.0, tl.sum(p2))
    if NORMALIZE:
        p0 = p0 * inv_rms
        p1 = p1 * inv_rms
        p2 = p2 * inv_rms

    a0a = tl.zeros((BLOCK_A,), tl.float32)
    a0b = tl.zeros((BLOCK_B,), tl.float32)
    a1a = tl.zeros((BLOCK_A,), tl.float32)
    a1b = tl.zeros((BLOCK_B,), tl.float32)
    a2a = tl.zeros((BLOCK_A,), tl.float32)
    a2b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        w0 = tl.sum(tl.where(n_idx == n, p0, 0.0))
        w1 = tl.sum(tl.where(n_idx == n, p1, 0.0))
        w2 = tl.sum(tl.where(n_idx == n, p2, 0.0))
        xa = _load_src_ar(Stack, stride_s, Last, Addend, row_off, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_src_ar(Stack, stride_s, Last, Addend, row_off, db, mask_b, n, N_STACK, HAS_ADDEND)
        a0a = tl.fma(w0, xa, a0a)
        a0b = tl.fma(w0, xb, a0b)
        a1a = tl.fma(w1, xa, a1a)
        a1b = tl.fma(w1, xb, a1b)
        a2a = tl.fma(w2, xa, a2a)
        a2b = tl.fma(w2, xb, a2b)

    a0a = a0a * inv0
    a0b = a0b * inv0
    a1a = a1a * inv1
    a1b = a1b * inv1
    a2a = a2a * inv2
    a2b = a2b * inv2

    if APPLY_NORM:
        r0 = _rsqrt(tl.div_rn(tl.sum(a0a * a0a) + tl.sum(a0b * a0b), D) + norm_eps)
        r1 = _rsqrt(tl.div_rn(tl.sum(a1a * a1a) + tl.sum(a1b * a1b), D) + norm_eps)
        r2 = _rsqrt(tl.div_rn(tl.sum(a2a * a2a) + tl.sum(a2b * a2b), D) + norm_eps)
        a0a = a0a * r0 * tl.load(NormW + 0 * D + da, mask_a, other=0.0).to(tl.float32)
        a0b = a0b * r0 * tl.load(NormW + 0 * D + db, mask_b, other=0.0).to(tl.float32)
        a1a = a1a * r1 * tl.load(NormW + 1 * D + da, mask_a, other=0.0).to(tl.float32)
        a1b = a1b * r1 * tl.load(NormW + 1 * D + db, mask_b, other=0.0).to(tl.float32)
        a2a = a2a * r2 * tl.load(NormW + 2 * D + da, mask_a, other=0.0).to(tl.float32)
        a2b = a2b * r2 * tl.load(NormW + 2 * D + db, mask_b, other=0.0).to(tl.float32)

    tl.store(Out + 0 * T * D + row_off + da, a0a.to(Out.dtype.element_ty), mask_a)
    tl.store(Out + 0 * T * D + row_off + db, a0b.to(Out.dtype.element_ty), mask_b)
    tl.store(Out + 1 * T * D + row_off + da, a1a.to(Out.dtype.element_ty), mask_a)
    tl.store(Out + 1 * T * D + row_off + db, a1b.to(Out.dtype.element_ty), mask_b)
    tl.store(Out + 2 * T * D + row_off + da, a2a.to(Out.dtype.element_ty), mask_a)
    tl.store(Out + 2 * T * D + row_off + db, a2b.to(Out.dtype.element_ty), mask_b)


def patch_sm90_attn_res() -> None:
    """Fused Multi-Q register-resident `attn_res` on Hopper SM90 (`INKLING2_SM90_ATTN_RES=1`).
    Speeds up `Q=3` (`T > 85`, 1.07-1.28x) and `Q=1` (`256 < T <= 512`, 1.19x bit-exact)
    by keeping the full hidden row in registers and avoiding 3-pass HBM re-reads."""
    if not _is_sm90() or os.environ.get("INKLING2_SM90_ATTN_RES", "0") != "1":
        return
    import vllm.models.inkling2.nvidia.ops.attn_res as nv_ar

    import prime_rl.inference.vllm.models.inkling2.model as prl_ink_model

    if getattr(nv_ar.attn_res, "_inkling2_sm90_ar", False):
        return
    orig_ar = nv_ar.attn_res

    def _sm90_attn_res(stack, last, addend, queries, norm_weight, norm_eps, normalize_values, eps=1e-6):
        num_tokens, d = last.shape
        num_q = queries.shape[0]
        if (
            num_tokens > 0
            and d <= 4096
            and ((num_q == 3 and num_tokens > 85) or (num_q == 1 and 256 < num_tokens <= 512))
        ):
            num_stack = stack.shape[0]
            apply_norm = norm_weight is not None
            nw = norm_weight if apply_norm else queries
            out = torch.empty(
                (num_q, num_tokens, d), dtype=last.dtype if apply_norm else torch.float32, device=last.device
            )
            ba = triton.next_power_of_2(d + 1) // 2
            bb = max(triton.next_power_of_2(d - ba), 16)
            bn = triton.next_power_of_2(num_stack + 1)
            if num_q == 3:
                _attn_res_q3_fused_kernel[(num_tokens,)](
                    stack,
                    last,
                    addend,
                    queries,
                    nw,
                    out,
                    stack.stride(0),
                    num_tokens,
                    eps,
                    norm_eps,
                    D=d,
                    N_STACK=num_stack,
                    HAS_ADDEND=addend is not None,
                    NORMALIZE=normalize_values,
                    APPLY_NORM=apply_norm,
                    BLOCK_N=bn,
                    BLOCK_A=ba,
                    BLOCK_B=bb,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            else:
                _attn_res_row_fast_kernel[(num_q, num_tokens)](
                    stack,
                    last,
                    addend,
                    queries,
                    nw,
                    out,
                    stack.stride(0),
                    num_tokens,
                    eps,
                    norm_eps,
                    D=d,
                    N_STACK=num_stack,
                    HAS_ADDEND=addend is not None,
                    NORMALIZE=normalize_values,
                    APPLY_NORM=apply_norm,
                    BLOCK_N=bn,
                    BLOCK_A=ba,
                    BLOCK_B=bb,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            return out
        return orig_ar(stack, last, addend, queries, norm_weight, norm_eps, normalize_values, eps)

    _sm90_attn_res._inkling2_sm90_ar = True
    nv_ar.attn_res = _sm90_attn_res
    if hasattr(prl_ink_model, "attn_res"):
        prl_ink_model.attn_res = _sm90_attn_res


def install_hopper_v2_opts() -> None:
    """Install all enabled Hopper v2 optimizations (strictly scoped to Inkling2 on SM90)."""
    if not _is_sm90():
        return
    patch_sm90_fp8_kv()
    patch_fa3_far_decode_and_fp8()
    patch_fi1s_cutedsl_and_sentinel()
    patch_sm90_attn_res()
