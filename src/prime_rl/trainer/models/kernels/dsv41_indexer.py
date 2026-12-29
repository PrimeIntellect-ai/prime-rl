"""DeepSeek-V4.1 Lightning Indexer selection: fp8 scoring, optional two-level candidate filter, top-k.

V4.1's indexer scores every compressed entry a query may read, like V4's, and some layers then
narrow that in two levels. The candidate source layer ranks fixed-size blocks of entries by their
best score and keeps the top `candidate_topk_blocks` per query; later indexers score with their own
weights but only inside those blocks. Blocks are counted from the start of the query's document,
so a packed row gives each document what running it alone would.

Candidates travel between layers as doc-local block indices, so a consumer only gathers and ranks
its `candidate_topk_blocks * block_size` candidate entries rather than every entry of the row.

The score matrix is `(queries, entries)` fp32, so the queries are processed in chunks that keep
it near `CHUNK_BYTES`. The fp8 quantization is `fp8_indexer`'s. On SM100 the scores come from
DeepGEMM's MQA logits kernel, doc-local from column 0; elsewhere from the Triton kernel below, at
the entries' row positions. Either way the candidate source reduces them to per-block maxima
without padding or copying the score matrix.

The candidate source also takes its own top `topk` entries from inside its candidates rather than
from the whole row: each of those entries lies in a block that ranks among the best `topk + 1`
(the newest block is always kept), so with `candidate_topk_blocks > topk` they are the same entries,
up to ties, at a fraction of the cost of a top-k over every entry.
"""

import torch
import triton
import triton.language as tl

from prime_rl.trainer.models.kernels.fp8_indexer import KEY_ALIGNMENT, UNIT_UE8M0_X4, per_token_group_quant_fp8

CHUNK_BYTES = 1 << 30
NEG_INF = float("-inf")
BLOCK_M, BLOCK_N = 64, 128


@triton.jit
def _triton_fp8_indexer_kernel(
    Q_fp8,
    K_fp8,
    K_scales,
    W,
    Out,
    BlockMax,
    KS,
    KE,
    S_Q,
    S_K,
    stride_qh,
    stride_qs,
    stride_ks,
    stride_ws,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    WRITE_BLOCK_MAX: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    mask_m = offs_m < S_Q
    mask_n = offs_n < S_K

    ks_vals = tl.load(KS + offs_m, mask=mask_m, other=S_K)
    ke_vals = tl.load(KE + offs_m, mask=mask_m, other=0)

    offs_m_64 = offs_m.to(tl.int64)
    offs_n_64 = offs_n.to(tl.int64)
    out_ptrs = Out + offs_m_64[:, None] * S_K + offs_n_64[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]

    ks_min = tl.min(ks_vals)
    ke_max = tl.max(ke_vals)
    n_lo = pid_n * BLOCK_N

    # Each row's maximum over every `CAND_BLOCK` consecutive columns, `(S_Q, S_K // CAND_BLOCK)`.
    N_CB: tl.constexpr = BLOCK_N // CAND_BLOCK
    offs_cb = pid_n * N_CB + tl.arange(0, N_CB)
    cb_ptrs = BlockMax + offs_m_64[:, None] * (S_K // CAND_BLOCK) + offs_cb[None, :]
    cb_mask = mask_m[:, None] & (offs_cb[None, :] < S_K // CAND_BLOCK)

    if n_lo >= ke_max or n_lo + BLOCK_N <= ks_min:
        tl.store(out_ptrs, tl.full([BLOCK_M, BLOCK_N], float("-inf"), tl.float32), mask=out_mask)
        if WRITE_BLOCK_MAX:
            tl.store(cb_ptrs, tl.full([BLOCK_M, N_CB], float("-inf"), tl.float32), mask=cb_mask)
        return

    # Clamp indices for FP8 loads (can't use mask+other with fp8 dtype)
    offs_n_safe = tl.minimum(offs_n, S_K - 1)
    offs_m_safe = tl.minimum(offs_m, S_Q - 1)

    k_block = tl.load(K_fp8 + offs_n_safe[:, None] * stride_ks + offs_d[None, :])
    k_sc = tl.load(K_scales + offs_n_safe, mask=mask_n, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for h in range(H):
        q_h = tl.load(Q_fp8 + h * stride_qh + offs_m_safe[:, None] * stride_qs + offs_d[None, :])
        w_h = tl.load(W + offs_m * stride_ws + h, mask=mask_m, other=0.0).to(tl.float32)

        scores = tl.dot(q_h, tl.trans(k_block)).to(tl.float32)
        acc += tl.maximum(scores, 0.0) * w_h[:, None]

    # The keys' UE8M0 scales are positive, so they pass through the ReLU: apply them once.
    acc = acc * k_sc[None, :]
    valid = (offs_n[None, :] >= ks_vals[:, None]) & (offs_n[None, :] < ke_vals[:, None])
    acc = tl.where(valid, acc, float("-inf"))

    tl.store(out_ptrs, acc, mask=out_mask)
    if WRITE_BLOCK_MAX:
        block_max = tl.max(tl.reshape(acc, (BLOCK_M, N_CB, CAND_BLOCK)), axis=2)
        tl.store(cb_ptrs, block_max, mask=cb_mask)


def _score_chunk(q_fp8, k_fp8, k_scales, w, ks, ke, cand_block: int = 0):
    """`(rows, S_k)` fp32 indexer scores, `-inf` outside each row's `[ks, ke)`, and with
    `cand_block` also their `(rows, S_k // cand_block)` maxima over aligned groups of that many columns.

    `k_fp8` is padded to a multiple of `KEY_ALIGNMENT` rows, as `fp8_indexer` pads it; the padded
    columns lie past every row's `ke`, so they come back `-inf`.
    """
    H, S_q, D = q_fp8.shape
    S_k = k_fp8.shape[0]
    logits = torch.empty(S_q, S_k, dtype=torch.float32, device=q_fp8.device)
    write_block_max = cand_block > 0
    if write_block_max:
        assert BLOCK_N % cand_block == 0 and S_k % cand_block == 0, (BLOCK_N, S_k, cand_block)
        block_max = torch.empty(S_q, S_k // cand_block, dtype=torch.float32, device=q_fp8.device)
    else:
        cand_block, block_max = 1, logits
    grid = (triton.cdiv(S_q, BLOCK_M), triton.cdiv(S_k, BLOCK_N))
    _triton_fp8_indexer_kernel[grid](
        q_fp8,
        k_fp8,
        k_scales,
        w,
        logits,
        block_max,
        ks,
        ke,
        S_q,
        S_k,
        q_fp8.stride(0),
        q_fp8.stride(1),
        k_fp8.stride(0),
        w.stride(0),
        H=H,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        CAND_BLOCK=cand_block,
        WRITE_BLOCK_MAX=write_block_max,
        num_warps=4,
        num_stages=2,
    )
    return (logits, block_max) if write_block_max else logits


def _align_documents(k: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, block_size: int):
    """`k` with every document a row reads starting on a multiple of `block_size`, and the rows' new `[ks, ke)`.

    Candidate blocks are counted from each document's first entry, so once documents start on
    block boundaries a row's doc-local block `b` is the aligned key's block `ks // block_size + b`,
    and blocks never straddle two documents. The gaps are zero keys that no row reads. The usual
    long-document row, a single start at 0, is returned as it is.
    """
    starts = torch.unique(ks)
    if not bool((starts % block_size).any()):
        return k, ks, ke
    S_k = k.shape[0]
    seg_starts = torch.unique(torch.cat([starts.new_zeros(1), starts]))
    lengths = torch.diff(seg_starts, append=seg_starts.new_full((1,), S_k))
    padded = (lengths + block_size - 1) // block_size * block_size
    delta = torch.cumsum(padded, 0) - padded - seg_starts
    entries = torch.arange(S_k, device=k.device, dtype=seg_starts.dtype)
    dst = entries + delta[torch.searchsorted(seg_starts, entries, right=True) - 1]
    aligned = k.new_zeros(int(padded.sum()), k.shape[1])
    aligned[dst.long()] = k
    row_delta = delta[torch.searchsorted(seg_starts, ks, right=True) - 1]
    return aligned, ks + row_delta, ke + row_delta


def _select_candidate_blocks(
    block_max: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, block_size: int, topk_blocks: int
) -> torch.Tensor:
    """Doc-local `(rows, topk_blocks)` indices of each row's best blocks, -1 for unused picks.

    `block_max` holds each row's best score per aligned block of the key, `-inf` outside the row's
    `[ks, ke)`; `ks` is a multiple of `block_size` (`_align_documents`). The block holding the row's
    newest entry is only partly filled, so it is always kept: it holds the most recent tokens but
    could otherwise be outscored by an older, full block.
    """
    first = ks // block_size
    last = first + (ke - ks - 1).clamp_min(0) // block_size
    block_max.scatter_(1, last[:, None], float("inf"))
    k_eff = min(topk_blocks, block_max.shape[-1])
    top = block_max.topk(k_eff, dim=-1, sorted=False)
    blocks = torch.where(top.values > NEG_INF, top.indices - first[:, None], -1)
    return torch.nn.functional.pad(blocks, (0, topk_blocks - k_eff), value=-1).int()


def _sm100_deep_gemm(device: torch.device):
    """vLLM's DeepGEMM on SM100 / SM103, whose MQA logits kernel scores the candidate source; else None."""
    if torch.cuda.get_device_capability(device)[0] != 10:
        return None
    try:
        from vllm.third_party import deep_gemm
    except ImportError:
        return None
    return deep_gemm


@triton.jit
def _doc_block_max_kernel(Logits, NValid, Out, stride_row, n_blocks, BLOCK: tl.constexpr, TILE: tl.constexpr):
    """Each row's best score per doc-local block, `-inf` past its readable entries, `+inf` on its newest block."""
    row = tl.program_id(0).to(tl.int64)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    n_valid = tl.load(NValid + row)
    cols = blocks[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    values = tl.load(Logits + row * stride_row + cols, mask=cols < n_valid, other=float("-inf"))
    best = tl.max(values, axis=1)
    best = tl.where(blocks == tl.maximum(n_valid - 1, 0) // BLOCK, float("inf"), best)
    tl.store(Out + row * n_blocks + blocks, best, mask=blocks < n_blocks)


def _index_topk_deep_gemm(
    deep_gemm,
    q,
    k,
    w,
    ks,
    ke,
    topk,
    candidates,
    emit_candidates,
    max_entries_per_doc,
    block_size,
    topk_blocks,
    amax_floor,
):
    """`dsv41_index_topk` on SM100: DeepGEMM's doc-local fp32 MQA logits, then block maxima and top-k.

    DeepGEMM writes row `i`'s scores of entries `[ks[i], ke[i])` from column 0, so its columns are
    already the doc-local view the candidate blocks are counted in; columns past `ke - ks` hold
    garbage and are masked. It takes MX inputs on SM100: each key's UE8M0 scale repeated over the
    four 32-wide groups, unit query scales (folded into `w`), and fp32 weights for fp32 logits.
    """
    S_q, H, D = q.shape
    S_k = k.shape[0]
    q_fp8, q_scales = per_token_group_quant_fp8(
        q.reshape(S_q * H, D).contiguous(), group_size=D, use_ue8m0=True, eps=amax_floor
    )
    # At least one tile, as `fp8_indexer` pads it: a row whose documents are all shorter than the compress
    # ratio has no entries, and DeepGEMM rejects zero keys. The padded rows lie outside every `[ks, ke)`.
    S_k_aligned = triton.cdiv(max(S_k, 1), KEY_ALIGNMENT) * KEY_ALIGNMENT
    k = torch.nn.functional.pad(k, (0, 0, 0, S_k_aligned - S_k))
    k_fp8, k_scales = per_token_group_quant_fp8(k.contiguous(), group_size=D, use_ue8m0=True, eps=amax_floor)
    k_scales = (k_scales.reshape(-1).view(torch.int32) >> 23).to(torch.uint8)[:, None].expand(-1, 4)
    k_scales = k_scales.contiguous().view(torch.int32).squeeze(-1)
    q_fp8 = q_fp8.view(S_q, H, D)
    unit_q_scales = torch.full((S_q, H), UNIT_UE8M0_X4, dtype=torch.int32, device=q.device)
    w = (w.float() * q_scales.view(S_q, H)).contiguous()

    width = max(1, max_entries_per_doc)
    n_blocks = triton.cdiv(width, block_size)
    n_valid = (ke - ks).clamp_min(0)
    out = torch.full((S_q, topk), -1, dtype=torch.int64, device=q.device)
    cand_out = torch.full((S_q, topk_blocks) if emit_candidates else (0, 0), -1, dtype=torch.int32, device=q.device)
    block_offsets = torch.arange(block_size, device=q.device)
    tile = 128
    chunk = max(1, CHUNK_BYTES // (4 * width))
    for r0 in range(0, S_q, chunk):
        r1 = min(S_q, r0 + chunk)
        rows_valid = n_valid[r0:r1]
        logits = deep_gemm.fp8_fp4_mqa_logits(
            (q_fp8[r0:r1], unit_q_scales[r0:r1]),
            (k_fp8, k_scales),
            w[r0:r1],
            ks[r0:r1],
            ke[r0:r1],
            width,
            torch.float32,
        )
        if emit_candidates:
            block_max = torch.empty(r1 - r0, n_blocks, dtype=torch.float32, device=q.device)
            _doc_block_max_kernel[(r1 - r0, triton.cdiv(n_blocks, tile))](
                logits, rows_valid, block_max, logits.stride(0), n_blocks, BLOCK=block_size, TILE=tile
            )
            k_eff = min(topk_blocks, n_blocks)
            top = block_max.topk(k_eff, dim=-1, sorted=False)
            cand_out[r0:r1, :k_eff] = torch.where(top.values > NEG_INF, top.indices, -1).int()
        # See `dsv41_index_topk`: with `topk_blocks > topk` the picks lie inside the candidates.
        rank_in = candidates[r0:r1] if candidates is not None else None
        if rank_in is None and emit_candidates and topk_blocks > topk:
            rank_in = cand_out[r0:r1]
        if rank_in is not None:
            blocks = rank_in.long()
            local_pos = (blocks[:, :, None] * block_size + block_offsets).flatten(1)
            valid = (blocks[:, :, None] >= 0).expand(-1, -1, block_size).flatten(1)
            valid &= local_pos < rows_valid[:, None]
            scores = logits.gather(1, local_pos.clamp(0, width - 1)).masked_fill(~valid, NEG_INF)
            k_eff = min(topk, scores.shape[-1])
            values, picks = scores.topk(k_eff, dim=-1, sorted=False)
            picked = local_pos.gather(1, picks) + ks[r0:r1, None].long()
        else:
            cols = torch.arange(width, device=q.device)
            logits.masked_fill_(cols >= rows_valid[:, None], NEG_INF)
            k_eff = min(topk, width)
            values, picked = logits.topk(k_eff, dim=-1, sorted=False)
            picked = picked + ks[r0:r1, None].long()
        out[r0:r1, :k_eff] = torch.where(values > NEG_INF, picked, -1)
    return out, cand_out


@torch.library.custom_op("prime_rl::dsv41_index_topk", mutates_args=())
def dsv41_index_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    candidates: torch.Tensor | None,
    emit_candidates: bool,
    max_entries_per_doc: int,
    block_size: int,
    topk_blocks: int,
    amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k entries per query, plus the candidate blocks when `emit_candidates`.

    Args:
        q: `(S_q, H, D)` bf16 index queries. k: `(S_k, D)` bf16 index keys, shared across heads.
        w: `(S_q, H)` per-head weights.
        ks, ke: `(S_q,)` int32, each query's readable entries `[ks, ke)`; `ks` is its document's
            first entry.
        candidates: `(S_q, topk_blocks)` int32 doc-local block indices (-1 unused) restricting the
            scores, or None.
        emit_candidates: also return this layer's own candidate blocks.
        max_entries_per_doc: at least every query's `ke - ks`. On SM100 it is the width of
            DeepGEMM's doc-local logits, which DeepGEMM writes without checking it, so a smaller
            value corrupts memory. The Triton path ranks blocks over the whole (aligned) row and
            ignores it.
        amax_floor: lower bound on each query head's and key's absolute maximum before its UE8M0 scale is taken.

    Returns `(S_q, topk)` int64 entry indices, -1 where a query has fewer readable entries, and
    the candidate blocks (an empty tensor unless `emit_candidates`).
    """
    if (deep_gemm := _sm100_deep_gemm(q.device)) is not None:
        return _index_topk_deep_gemm(
            deep_gemm,
            q,
            k,
            w,
            ks,
            ke,
            topk,
            candidates,
            emit_candidates,
            max_entries_per_doc,
            block_size,
            topk_blocks,
            amax_floor,
        )
    S_q, H, D = q.shape
    q_fp8, q_scales = per_token_group_quant_fp8(
        q.reshape(S_q * H, D).contiguous(), group_size=D, use_ue8m0=True, eps=amax_floor
    )
    # Elsewhere the candidate source scores against a key whose documents start on block boundaries, so the
    # scoring kernel can reduce its tiles to per-block maxima; `row_shift` maps entries back.
    row_shift = None
    if emit_candidates:
        orig_ks = ks
        k, ks, ke = _align_documents(k, ks, ke, block_size)
        row_shift = (ks - orig_ks).long()
        # A spare block, so a row whose document starts at the very end still has a block to keep.
        k = torch.nn.functional.pad(k, (0, 0, 0, block_size))
    S_k_scored = k.shape[0]
    # At least one tile, so a row with no entries still has a score column to gather from (all `-inf`).
    S_k_padded = triton.cdiv(max(S_k_scored, 1), KEY_ALIGNMENT) * KEY_ALIGNMENT
    k = torch.nn.functional.pad(k, (0, 0, 0, S_k_padded - S_k_scored))
    k_fp8, k_scales = per_token_group_quant_fp8(k.contiguous(), group_size=D, use_ue8m0=True, eps=amax_floor)
    q_fp8 = q_fp8.view(S_q, H, D).permute(1, 0, 2).contiguous()
    w = (w.float() * q_scales.view(S_q, H)).contiguous()

    out = torch.full((S_q, topk), -1, dtype=torch.int64, device=q.device)
    cand_out = torch.full((S_q, topk_blocks) if emit_candidates else (0, 0), -1, dtype=torch.int32, device=q.device)
    block_offsets = torch.arange(block_size, device=q.device)
    chunk = max(1, CHUNK_BYTES // (4 * max(S_k_scored, 1)))
    for r0 in range(0, S_q, chunk):
        r1 = min(S_q, r0 + chunk)
        rows_ks, rows_ke = ks[r0:r1].long(), ke[r0:r1].long()
        if emit_candidates:
            logits, block_max = _score_chunk(
                q_fp8[:, r0:r1], k_fp8, k_scales, w[r0:r1], ks[r0:r1], ke[r0:r1], cand_block=block_size
            )
            cand_out[r0:r1] = _select_candidate_blocks(block_max, rows_ks, rows_ke, block_size, topk_blocks)
        else:
            logits = _score_chunk(q_fp8[:, r0:r1], k_fp8, k_scales, w[r0:r1], ks[r0:r1], ke[r0:r1])
        # Every one of a row's top `topk` entries lies in a block whose best score is at least the
        # `topk`-th best entry's, and at most `topk` blocks (plus the kept newest) are, so with
        # `topk_blocks > topk` the candidate source finds its own picks inside its candidates too.
        rank_in = candidates
        if rank_in is None and emit_candidates and topk_blocks > topk:
            rank_in = cand_out
        if rank_in is not None:
            # Rank only the candidate entries, gathered straight out of the row's scores.
            blocks = rank_in[r0:r1].long()
            local_pos = (blocks[:, :, None] * block_size + block_offsets).flatten(1)
            valid = (blocks[:, :, None] >= 0).expand(-1, -1, block_size).flatten(1)
            pos = rows_ks[:, None] + local_pos
            valid &= pos < rows_ke[:, None]
            scores = logits.gather(1, pos.clamp(0, S_k_padded - 1)).masked_fill(~valid, NEG_INF)
            k_eff = min(topk, scores.shape[-1])
            values, picks = scores.topk(k_eff, dim=-1, sorted=False)
            picked = pos.gather(1, picks)
            if row_shift is not None:
                picked = picked - row_shift[r0:r1, None]
            out[r0:r1, :k_eff] = torch.where(values > NEG_INF, picked, -1)
        else:
            k_eff = min(topk, S_k_scored)
            values, indices = logits[:, :S_k_scored].topk(k_eff, dim=-1, sorted=False)
            if row_shift is not None:
                indices = indices - row_shift[r0:r1, None]
            out[r0:r1, :k_eff] = torch.where(values > NEG_INF, indices, -1)
    return out, cand_out


@dsv41_index_topk.register_fake
def _dsv41_index_topk_fake(
    q, k, w, ks, ke, topk, candidates, emit_candidates, max_entries_per_doc, block_size, topk_blocks, amax_floor
):
    cand_shape = (q.shape[0], topk_blocks) if emit_candidates else (0, 0)
    return q.new_empty((q.shape[0], topk), dtype=torch.int64), q.new_empty(cand_shape, dtype=torch.int32)


__all__ = ["dsv41_index_topk"]
