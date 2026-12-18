# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 attention kernels: Hopper-optimized paged relative attention
(FA3-far + fused near-window Triton for long-context prefill/mixed, and
Hopper-tuned split-KV Triton with fused single-split gate/sink for decode).
"""

import os
from functools import cache

import torch
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units

_LOG2E = 1.4426950408889634
_BLOCK_N = 64
_DECODE_BLOCK_M = 64
_SPLIT_PROGRAMS_PER_CU = 4
_MAX_SPLITS = 128

_USE_HOPPER_OPT = os.environ.get("INKLING2_HOPPER_ATTN", "1") == "1"


@cache
def _is_sm90() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] == 9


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
def _sigmoid(x):
    return 1.0 / (1.0 + tl.math.exp2(-x * 1.4426950408889634))


@triton.jit
def _near_rel_with_far_init_kernel(
    Q,
    K,
    V,
    Bias,
    Gate,
    Sink,
    Out,
    OFar,
    LseFar,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    scale_log2,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_gate,
    stride_sink,
    stride_ot,
    stride_of_t,
    stride_of_h,
    stride_lf_h,
    stride_table,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_FAR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Hopper-optimized relative attention with packed GQA rows (no BLOCK_H padding!)
    and fused gate+sink epilogue.

    Packs `TOKENS_PER_TILE = BLOCK_M // GROUP` query tokens per tile (42 vs 32
    at BLOCK_M=128 for G=3). When HAS_FAR is True (full layers with ctx > extent),
    initializes online softmax from Hopper FA3's far-key output `(OFar, LseFar)`.
    """
    TOKENS_PER_TILE: tl.constexpr = BLOCK_M // GROUP
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    q0 = tl.program_id(0) * TOKENS_PER_TILE
    if q0 >= q_len:
        return
    seq_len = tl.load(SeqLens + req)
    past = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    tok_in_tile = rows // GROUP
    q_idx = q0 + tok_in_tile
    h_in_g = rows % GROUP
    head = kv_head * GROUP + h_in_g
    row_valid = (tok_in_tile < TOKENS_PER_TILE) & (q_idx < q_len)
    token = (q_start + q_idx).to(tl.int64)
    d = tl.arange(0, D)

    q = tl.load(
        Q + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    pos = past + q_idx
    first_pos = past + q0
    hi = tl.minimum(past + q0 + TOKENS_PER_TILE, seq_len)

    tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
    key0 = tl.cdiv(past + tile_end, 128) * 128 - E_PAD
    bias_rows = Bias + token * stride_bt + head * stride_bh - key0

    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(first_pos - WINDOW, 0) // BLOCK_N * BLOCK_N
    table = BlockTable + req * stride_table

    if HAS_FAR:
        lse_far = tl.load(LseFar + head * stride_lf_h + token, row_valid, other=float("-inf")).to(tl.float32)
        has_far = row_valid & (pos >= (WINDOW + 1)) & (lse_far > -1e30) & (lse_far < 1e30)
        o_far = tl.load(
            OFar + token[:, None] * stride_of_t + head[:, None] * stride_of_h + d[None, :],
            has_far[:, None],
            other=0.0,
        ).to(tl.float32)
        m_i = tl.where(has_far, lse_far * 1.4426950408889634, float("-inf"))
        l_i = tl.where(has_far, 1.0, 0.0)
        acc = tl.where(has_far[:, None], o_far, 0.0)
    else:
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

    # If full layer without FA3 (fallback), split far keys (no bias) vs near keys.
    if not HAS_FAR and WINDOW < 0:
        first_tile_end = tl.minimum((q0 // 128 + 1) * 128, q_len)
        min_key0 = tl.cdiv(past + first_tile_end, 128) * 128 - E_PAD
        far_hi = tl.maximum(tl.minimum(min_key0, first_pos), lo)
        far_blocks = (far_hi - lo) // BLOCK_N
        for bi in range(0, far_blocks):
            keys = lo + bi * BLOCK_N + tl.arange(0, BLOCK_N)
            page = tl.load(table + keys // PAGE).to(tl.int64)
            slot = keys % PAGE
            k = tl.load(K + page[:, None] * stride_kb + slot[:, None] * stride_kp + kv_head * stride_kh + d[None, :])
            s = tl.dot(q, tl.trans(k)) * scale_log2
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + page[:, None] * stride_vb + slot[:, None] * stride_vp + kv_head * stride_vh + d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        lo = lo + far_blocks * BLOCK_N

    num_iters = tl.maximum(tl.cdiv(hi - lo, BLOCK_N), 0)
    for bi in range(0, num_iters):
        keys = lo + bi * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < hi
        page = tl.load(table + keys // PAGE, key_valid, other=0).to(tl.int64)
        slot = keys % PAGE
        k = tl.load(
            K + page[:, None] * stride_kb + slot[:, None] * stride_kp + kv_head * stride_kh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        dist = pos[:, None] - keys[None, :]
        valid = row_valid[:, None] & key_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            valid &= dist <= WINDOW
        in_table = valid & (keys[None, :] >= key0[:, None])
        bias = tl.load(bias_rows[:, None] + keys[None, :], in_table, other=0.0)
        s = s + bias.to(tl.float32) * 1.4426950408889634
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + page[:, None] * stride_vb + slot[:, None] * stride_vp + kv_head * stride_vh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    lse_e = tl.where(has_keys, (m_i + tl.math.log2(l_i)) * 0.6931471805599453, float("-inf"))
    gate = tl.load(
        Gate + token[:, None] * stride_gate + head[:, None] * D + d[None, :],
        row_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    sink = tl.load(Sink + token * stride_sink + head, row_valid, other=0.0).to(tl.float32)
    out = out * _sigmoid(gate) * _sigmoid(lse_e - sink)[:, None]
    tl.store(
        Out + token[:, None] * stride_ot + head[:, None] * D + d[None, :],
        out.to(Out.dtype.element_ty),
        row_valid[:, None],
    )


@triton.jit(do_not_specialize=["num_splits", "num_tokens"])
def _hopper_rel_decode_kernel(
    Q,
    K,
    V,
    Bias,
    Gate,
    Sink,
    Out,
    Lse,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    scale_log2,
    num_splits,
    num_tokens,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_gate,
    stride_sink,
    stride_ot,
    stride_oh,
    stride_lh,
    stride_table,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    FUSED_SINGLE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Hopper-tuned packed-GQA split-KV decode/verify kernel with BLOCK_N=128,
    far-key bias skip, and fused gate+sink when num_splits == 1."""
    TOKENS_PER_TILE: tl.constexpr = BLOCK_M // GROUP
    split = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    d = tl.arange(0, D)

    if q_len == 0:
        if FUSED_SINGLE and req < num_tokens:
            rows0 = tl.arange(0, BLOCK_M)
            h0_m = rows0 < GROUP
            h_idx = kv_head * GROUP + tl.where(h0_m, rows0, 0)
            tl.store(
                Out + req.to(tl.int64) * stride_ot + h_idx[:, None] * stride_oh + d[None, :],
                tl.zeros([BLOCK_M, D], Out.dtype.element_ty),
                h0_m[:, None],
            )
        return

    seq_len = tl.load(SeqLens + req)
    past = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    q_idx = rows // GROUP
    h_in_g = rows % GROUP
    head = kv_head * GROUP + h_in_g
    row_valid = (q_idx < q_len) & (q_idx < TOKENS_PER_TILE)
    token = (q_start + q_idx).to(tl.int64)

    q = tl.load(
        Q + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    pos = past + q_idx
    first_pos = past
    hi = seq_len
    tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
    key0 = tl.cdiv(past + tile_end, 128) * 128 - E_PAD
    bias_rows = Bias + token * stride_bt + head * stride_bh - key0

    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(first_pos - WINDOW, 0) // BLOCK_N * BLOCK_N
    table = BlockTable + req * stride_table

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    total_blocks = tl.maximum(tl.cdiv(hi, BLOCK_N) - lo // BLOCK_N, 0)
    blocks_per_split = tl.cdiv(total_blocks, num_splits)
    b_start = lo // BLOCK_N + split * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, tl.cdiv(hi, BLOCK_N))

    first_tile_end = tl.minimum(128, q_len)
    min_key0 = tl.cdiv(past + first_tile_end, 128) * 128 - E_PAD
    far_b_end = tl.minimum(b_end, tl.minimum(min_key0, first_pos) // BLOCK_N)
    if WINDOW < 0:
        for b in range(b_start, far_b_end):
            keys = b * BLOCK_N + tl.arange(0, BLOCK_N)
            page = tl.load(table + keys // PAGE).to(tl.int64)
            slot = keys % PAGE
            k = tl.load(K + page[:, None] * stride_kb + slot[:, None] * stride_kp + kv_head * stride_kh + d[None, :])
            s = tl.dot(q, tl.trans(k)) * scale_log2
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + page[:, None] * stride_vb + slot[:, None] * stride_vp + kv_head * stride_vh + d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    near_b_start = tl.maximum(b_start, far_b_end) if WINDOW < 0 else b_start
    for b in range(near_b_start, b_end):
        keys = b * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < hi
        page = tl.load(table + keys // PAGE, key_valid, other=0).to(tl.int64)
        slot = keys % PAGE
        k = tl.load(
            K + page[:, None] * stride_kb + slot[:, None] * stride_kp + kv_head * stride_kh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        dist = pos[:, None] - keys[None, :]
        valid = row_valid[:, None] & key_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            valid &= dist <= WINDOW
        in_table = valid & (keys[None, :] >= key0[:, None])
        bias = tl.load(bias_rows[:, None] + keys[None, :], in_table, other=0.0)
        s = s + bias.to(tl.float32) * 1.4426950408889634
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + page[:, None] * stride_vb + slot[:, None] * stride_vp + kv_head * stride_vh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    if FUSED_SINGLE:
        lse_e = tl.where(has_keys, (m_i + tl.math.log2(l_i)) * 0.6931471805599453, float("-inf"))
        gate = tl.load(
            Gate + token[:, None] * stride_gate + head[:, None] * D + d[None, :],
            row_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        sink = tl.load(Sink + token * stride_sink + head, row_valid, other=0.0).to(tl.float32)
        out = out * _sigmoid(gate) * _sigmoid(lse_e - sink)[:, None]
        tl.store(
            Out + token[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
            out.to(Out.dtype.element_ty),
            row_valid[:, None],
        )
    else:
        out_token = token + split * num_tokens
        tl.store(
            Out + out_token[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
            out.to(Out.dtype.element_ty),
            row_valid[:, None],
        )
        lse = tl.where(has_keys, m_i + tl.math.log2(l_i), float("-inf"))
        tl.store(Lse + head * stride_lh + out_token, lse, row_valid)


@triton.jit(do_not_specialize=["num_splits", "num_tokens"])
def _rel_attention_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Lse,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    scale_log2,
    num_splits,
    num_tokens,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_ot,
    stride_oh,
    stride_lh,
    stride_table,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    BLOCK_M: tl.constexpr = BLOCK_Q * BLOCK_H
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    if SPLIT:
        split = tl.program_id(0)
        step = num_splits
        q0 = 0
    else:
        split = 0
        step = 1
        q0 = tl.program_id(0) * BLOCK_Q
    if q0 >= q_len:
        return
    seq_len = tl.load(SeqLens + req)
    past = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    q_idx = q0 + rows // BLOCK_H
    head = kv_head * GROUP + rows % BLOCK_H
    row_valid = (q_idx < q_len) & (rows % BLOCK_H < GROUP)
    token = (q_start + q_idx).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    if DRAFT:
        pos = tl.full([BLOCK_M], 0, tl.int32) + (seq_len - 1)
        first_pos = seq_len - 1
        hi = seq_len
    else:
        pos = past + q_idx
        first_pos = past + q0
        hi = tl.minimum(past + q0 + BLOCK_Q, seq_len)
        tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
        key0 = tl.cdiv(past + tile_end, 128) * 128 - E_PAD
        bias_rows = Bias + token * stride_bt + head * stride_bh - key0
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(first_pos - WINDOW, 0) // BLOCK_N * BLOCK_N
    table = BlockTable + req * stride_table
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    n_first = lo // BLOCK_N + split
    num_iters = tl.maximum(tl.cdiv(tl.cdiv(hi, BLOCK_N) - n_first, step), 0)
    for i in range(num_iters):
        keys = (n_first + i * step) * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < hi
        page = tl.load(table + keys // PAGE, key_valid, other=0).to(tl.int64)
        slot = keys % PAGE
        k = tl.load(
            K + page[:, None] * stride_kb + slot[:, None] * stride_kp + kv_head * stride_kh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        dist = pos[:, None] - keys[None, :]
        valid = row_valid[:, None] & key_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            valid &= dist <= WINDOW
        if not DRAFT:
            in_table = valid & (keys[None, :] >= key0[:, None])
            bias = tl.load(bias_rows[:, None] + keys[None, :], in_table, other=0.0)
            s = s + bias.to(tl.float32) * 1.4426950408889634
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + page[:, None] * stride_vb + slot[:, None] * stride_vp + kv_head * stride_vh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    out_token = token + split * num_tokens
    tl.store(
        Out + out_token[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
        out.to(Out.dtype.element_ty),
        row_valid[:, None],
    )
    if SPLIT or not DRAFT:
        lse = tl.where(has_keys, m_i + tl.math.log2(l_i), float("-inf"))
        if not SPLIT:
            lse *= 0.6931471805599453
        tl.store(Lse + head * stride_lh + out_token, lse, row_valid)


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window: int,
    sheared_bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    assert lse.stride(1) == 1
    _check_sheared_bias(sheared_bias, q)
    _launch(
        q,
        key_cache,
        value_cache,
        sheared_bias,
        out,
        lse,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        softmax_scale,
        window,
        draft=False,
    )


def gated_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sheared_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
) -> None:
    """Write the gated bf16 `(T, H * D)` attention output to `result`."""
    num_tokens, num_heads, head_dim = q.shape
    nt = num_actual_tokens
    if nt == 0:
        result.zero_()
        return
    if not _USE_HOPPER_OPT:
        out = q.new_empty(q.shape, dtype=torch.float32)
        lse = q.new_empty((num_heads, num_tokens), dtype=torch.float32)
        rel_attention(
            q[:nt],
            key_cache,
            value_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=softmax_scale,
            window=window,
            sheared_bias=sheared_bias[: nt + 128],
            out=out[:nt],
            lse=lse[:, :nt],
        )
        out[nt:].zero_()
        lse[:, nt:].zero_()
        gate_sink(out, gate, lse.t(), sinks, result)
        return

    _check_sheared_bias(sheared_bias, q)
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    rel_extent = sheared_bias.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]
    # Packed GQA tile sizing (tokens_per_tile = block_m // group, no BLOCK_H power-of-2 waste!)
    if max_seqlen_q <= 256 and num_reqs <= 2:
        block_m = 32 if max_seqlen_q * group > 16 else 16
        block_n = 128 if block_m <= 32 else 64
        num_warps = 4
        num_stages = 2
    elif num_reqs >= 8 and nt <= num_reqs * 24:
        # Mixed verify/decode + prefill batch: BLOCK_M=32 packs 10 verify tokens (exact fit for q_len=8, G=3!) with BLOCK_N=128
        block_m = 32
        block_n = 128
        num_warps = 4
        num_stages = 2
    else:
        rows_need = max_seqlen_q * group
        block_m = 16 if rows_need <= 16 else 32 if rows_need <= 32 else 64 if rows_need <= 64 else 128
        block_n = 128 if block_m <= 32 else 64
        num_warps = 8 if block_m >= 128 else 4
        num_stages = 2 if block_m <= 32 else 3
    tokens_per_tile = max(1, block_m // group)

    q_act = q[:nt]
    bias_act = sheared_bias[: nt + 128]
    gate_act = gate[:nt]
    sinks_act = sinks[:nt]
    res_act = result[:nt]

    fa3 = _get_fa3_varlen() if window < 0 else None
    max_k_bound = block_table.shape[1] * page
    if fa3 is not None and max_k_bound > rel_extent:
        sl_far = (cache_seqlens - rel_extent).clamp(min=0)
        o_far, lse_far = fa3(
            q_act,
            key_cache,
            value_cache,
            max_seqlen_q=max_seqlen_q,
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
        grid = (triton.cdiv(max_seqlen_q, tokens_per_tile), num_kv_heads, num_reqs)
        _near_rel_with_far_init_kernel[grid](
            q_act,
            key_cache,
            value_cache,
            bias_act,
            gate_act,
            sinks_act,
            res_act,
            o_far,
            lse_far,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            softmax_scale * _LOG2E,
            q_act.stride(0),
            q_act.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            bias_act.stride(0),
            bias_act.stride(1),
            gate_act.stride(0),
            sinks_act.stride(0),
            res_act.stride(0),
            o_far.stride(0),
            o_far.stride(1),
            lse_far.stride(0),
            block_table.stride(0),
            GROUP=group,
            D=head_dim,
            PAGE=page,
            E_PAD=bias_act.shape[2],
            WINDOW=rel_extent - 1,
            HAS_FAR=True,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        grid = (triton.cdiv(max_seqlen_q, tokens_per_tile), num_kv_heads, num_reqs)
        _near_rel_with_far_init_kernel[grid](
            q_act,
            key_cache,
            value_cache,
            bias_act,
            gate_act,
            sinks_act,
            res_act,
            q_act,
            sinks_act,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            softmax_scale * _LOG2E,
            q_act.stride(0),
            q_act.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            bias_act.stride(0),
            bias_act.stride(1),
            gate_act.stride(0),
            sinks_act.stride(0),
            res_act.stride(0),
            0,
            0,
            0,
            block_table.stride(0),
            GROUP=group,
            D=head_dim,
            PAGE=page,
            E_PAD=bias_act.shape[2],
            WINDOW=window,
            HAS_FAR=False,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if nt < num_tokens:
        result[nt:].zero_()


def plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
    *,
    min_splits: int = 0,
) -> int:
    block_h = triton.next_power_of_2(num_heads // num_kv_heads)
    if max_query_len * block_h > _DECODE_BLOCK_M:
        return min_splits
    work = max(1, num_reqs * num_kv_heads)
    num_cus = num_compute_units()
    max_splits = _MAX_SPLITS
    if is_local:
        max_splits = triton.cdiv(rel_extent - 1, _BLOCK_N) + 1
    progs_per_cu = _SPLIT_PROGRAMS_PER_CU if _USE_HOPPER_OPT else 2
    return max(1, min(max_splits, progs_per_cu * num_cus // work))


def rel_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    is_local: bool,
    num_splits: int,
) -> None:
    num_tokens, num_heads, head_dim = q.shape
    assert num_actual_tokens <= num_tokens
    assert gate.stride(1) == sinks.stride(1) == 1
    assert out.shape == gate.shape and out.is_contiguous()
    _check_sheared_bias(rel_logits, q)
    extent = rel_logits.shape[2] - 256
    window = extent - 1 if is_local else -1
    if num_tokens == 0:
        return

    if not _USE_HOPPER_OPT:
        o_part, lse_part = _launch(
            q,
            key_cache,
            value_cache,
            rel_logits,
            None,
            None,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            max_query_len,
            softmax_scale,
            window,
            draft=False,
            num_splits=num_splits,
        )
        _combine(o_part, lse_part, gate, sinks, out, cu_seqlens_q, num_splits, True)
        return

    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    rows_need = max_query_len * group
    block_m = 16 if rows_need <= 16 else 32 if rows_need <= 32 else 64 if rows_need <= 64 else 128
    block_n = 128 if block_m <= 32 else 64
    num_reqs = cache_seqlens.shape[0]
    num_warps = 8 if block_m >= 128 else 4
    num_stages = 2
    # For local SWA (1024 keys = 8 blocks of 128) with >= 192 CTAs (e.g. B>=24 x 8 KV heads),
    # a single fused split avoids fp32 partial HBM roundtrip and _split_combine_kernel launch!
    if is_local and num_reqs * num_kv_heads >= 192 and max_query_len <= 8:
        num_splits = 1

    if num_splits == 1 and max_query_len <= 8:
        # Fused single-split decode & DSpark verify: writes gated bf16 output directly, zero intermediate fp32 alloc!
        grid = (1, num_kv_heads, num_reqs)
        _hopper_rel_decode_kernel[grid](
            q,
            key_cache,
            value_cache,
            rel_logits,
            gate,
            sinks,
            out,
            out,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            softmax_scale * _LOG2E,
            1,
            num_tokens,
            q.stride(0),
            q.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            rel_logits.stride(0),
            rel_logits.stride(1),
            gate.stride(0),
            sinks.stride(0),
            out.stride(0),
            head_dim,
            0,
            block_table.stride(0),
            GROUP=group,
            D=head_dim,
            PAGE=page,
            E_PAD=rel_logits.shape[2],
            WINDOW=window,
            FUSED_SINGLE=True,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return

    o_part = q.new_empty((num_splits * num_tokens, num_heads, head_dim), dtype=torch.float32)
    lse_part = q.new_empty((num_heads, num_splits * num_tokens), dtype=torch.float32)
    grid = (num_splits, num_kv_heads, num_reqs)
    _hopper_rel_decode_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel_logits,
        gate,
        sinks,
        o_part,
        lse_part,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        softmax_scale * _LOG2E,
        num_splits,
        num_tokens,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        rel_logits.stride(0),
        rel_logits.stride(1),
        gate.stride(0),
        sinks.stride(0),
        o_part.stride(0),
        o_part.stride(1),
        lse_part.stride(0),
        block_table.stride(0),
        GROUP=group,
        D=head_dim,
        PAGE=page,
        E_PAD=rel_logits.shape[2],
        WINDOW=window,
        FUSED_SINGLE=False,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _combine(o_part, lse_part, gate, sinks, out, cu_seqlens_q, num_splits, True)


def block_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block: int,
    window: int,
    num_splits: int,
) -> None:
    num_tokens, num_heads, head_dim = q.shape
    assert out.is_contiguous()
    single = num_splits == 1
    out_3d = out.view(num_tokens, num_heads, head_dim)
    o_part, lse_part = _launch(
        q,
        key_cache,
        value_cache,
        q,
        out_3d if single else None,
        out_3d if single else None,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        block,
        head_dim**-0.5,
        window - 1 if window > 0 else -1,
        draft=True,
        num_splits=num_splits,
    )
    if not single:
        _combine(o_part, lse_part, out, out, out, cu_seqlens_q, num_splits, False)


def _check_sheared_bias(sheared_bias: torch.Tensor, q: torch.Tensor) -> None:
    assert sheared_bias.shape[1] == q.shape[1] and sheared_bias.stride(2) == 1
    assert sheared_bias.shape[2] % 128 == 0


def _launch(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window: int,
    draft: bool,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert q.stride(2) == key_cache.stride(3) == value_cache.stride(3) == 1
    block_h = triton.next_power_of_2(group)
    block_m = min(128, max(16, triton.next_power_of_2(max_seqlen_q * block_h)))
    block_q = max(1, block_m // block_h)
    num_reqs = cache_seqlens.shape[0]
    split = out is None or lse is None
    if split:
        assert max_seqlen_q <= block_q and num_splits > 0
        out = q.new_empty((num_splits * num_tokens, *q.shape[1:]), dtype=torch.float32)
        lse = q.new_empty((num_heads, num_splits * num_tokens), dtype=torch.float32)
        grid = (num_splits, num_kv_heads, num_reqs)
    else:
        grid = (triton.cdiv(max_seqlen_q, block_q), num_kv_heads, num_reqs)
    assert out is not None and lse is not None
    assert out.stride(2) == 1
    if num_tokens == 0:
        return out, lse
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        bias,
        out,
        lse,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        softmax_scale * _LOG2E,
        num_splits,
        num_tokens,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        bias.stride(0),
        bias.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        block_table.stride(0),
        GROUP=group,
        D=head_dim,
        PAGE=page,
        E_PAD=bias.shape[2],
        WINDOW=window,
        DRAFT=draft,
        SPLIT=split,
        BLOCK_Q=block_q,
        BLOCK_H=block_h,
        BLOCK_N=_BLOCK_N,
        num_warps=4 if block_m <= 64 else 8,
        num_stages=2 if (_USE_HOPPER_OPT and _is_sm90()) else 1,
    )
    return out, lse


@triton.jit(do_not_specialize=["num_reqs", "num_splits", "num_tokens"])
def _split_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    CuSeqlensQ,
    num_reqs,
    num_splits,
    num_tokens,
    stride_lh,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)
    y_ptrs = Y + row * H * D + head * D + offs_d
    if row >= tl.load(CuSeqlensQ + num_reqs):
        tl.store(y_ptrs, tl.zeros([D], Y.dtype.element_ty))
        return
    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for first in range(0, num_splits, BLOCK_S):
        splits = first + tl.arange(0, BLOCK_S)
        part = splits * num_tokens + row
        lse = tl.load(LsePart + head * stride_lh + part, splits < num_splits, other=float("-inf"))
        m_new = tl.maximum(m_i, tl.max(lse, 0))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        w = tl.math.exp2(lse - m_ref)
        o = tl.load(
            OPart + (part * H + head)[:, None] * D + offs_d[None, :],
            (w > 0.0)[:, None],
            other=0.0,
        )
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        l_i = l_i * alpha + tl.sum(w, 0)
        m_i = m_new
    has_keys = l_i > 0.0
    y = acc / tl.where(has_keys, l_i, 1.0)
    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
        lse_e = tl.where(has_keys, (m_i + tl.math.log2(l_i)) * 0.6931471805599453, float("-inf"))
        y = y * _sigmoid(gate)
        y = y * _sigmoid(lse_e - sink)
    tl.store(y_ptrs, y.to(Y.dtype.element_ty))


def _combine(
    o_part: torch.Tensor,
    lse_part: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_splits: int,
    gated: bool,
) -> None:
    num_heads, head_dim = o_part.shape[1:]
    num_tokens = o_part.shape[0] // num_splits
    if num_tokens == 0:
        return
    _split_combine_kernel[(num_tokens, num_heads)](
        o_part,
        lse_part,
        gate,
        sinks,
        out,
        cu_seqlens_q,
        cu_seqlens_q.shape[0] - 1,
        num_splits,
        num_tokens,
        lse_part.stride(0),
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        GATED=gated,
        BLOCK_S=4 if num_splits <= 4 else 64,
        num_warps=1,
        enable_fp_fusion=False,
    )


@triton.jit
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    stride_x,
    stride_gate,
    stride_lse_t,
    stride_lse_h,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0).to(tl.float32)
    result = x.to(tl.float32) * _sigmoid(gate)
    result = result * _sigmoid(lse.to(tl.float32) - sink)
    tl.store(Y + row * H * D + col, result, mask)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
) -> None:
    num_tokens, num_heads = sinks.shape
    assert lse.shape == (num_tokens, num_heads)
    assert output.shape[1] == num_heads and output.is_contiguous()
    assert gate.stride(1) == sinks.stride(1) == 1
    assert result.shape == gate.shape and result.is_contiguous()
    width = gate.shape[1]
    _gate_sink_kernel[(num_tokens, triton.cdiv(width, 512))](
        output,
        gate,
        lse,
        sinks,
        result,
        output.stride(0),
        gate.stride(0),
        lse.stride(0),
        lse.stride(1),
        sinks.stride(0),
        num_heads,
        width // num_heads,
        512,
        enable_fp_fusion=False,
    )


@triton.jit
def _log_scaling_tau_kernel(
    Pos,
    Out,
    n,
    FLOOR: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(Pos + i, i < n, other=0)
    ratio = tl.maximum((pos + 1).to(tl.float32) * (1.0 / FLOOR), 1.0)
    tau = 1.0 + ALPHA * tldevice.log(ratio)
    tl.store(Out + i, tau, i < n)


def compute_log_scaling_tau(positions: torch.Tensor, n_floor: int, alpha: float) -> torch.Tensor:
    output = torch.empty(positions.shape, device=positions.device, dtype=torch.float32)
    n = positions.numel()
    _log_scaling_tau_kernel[(triton.cdiv(n, 256),)](positions, output, n, n_floor, alpha, 256, enable_fp_fusion=False)
    return output
