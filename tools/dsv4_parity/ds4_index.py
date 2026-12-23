"""B200 C4 scoring with the trainer's FP32 top-k selection."""

import torch
import triton
import triton.language as tl


def _query(self, positions, q, rotary_emb, indexer_weights):
    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import (
        dsv4_indexer_q_rope_quant,
    )

    assert not self.use_fp4_kv
    return dsv4_indexer_q_rope_quant(q, rotary_emb.cos_sin_cache, positions, indexer_weights)


@triton.jit
def _gather(
    P,
    Table,
    Cum,
    Keys,
    Scale,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    TAB_STRIDE: tl.constexpr,
    NREQ: tl.constexpr,
    SEARCH: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA gathers TILE logical keys. The index page packs the data first,
    # then the four copies of the UE8M0 scale. Never expand a batch to BF16.
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    last = tl.load(Cum + NREQ)
    valid = row < last
    lo = tl.full([TILE], 0, tl.int32)
    for k in tl.static_range(SEARCH):
        nxt = lo + (1 << (SEARCH - k - 1))
        upto = tl.load(Cum + nxt, mask=nxt < NREQ, other=2147483647)
        lo = tl.where(row >= upto, nxt, lo)
    off = row - tl.load(Cum + lo)
    page = tl.load(Table + lo * TAB_STRIDE + off // PAGE, mask=valid, other=0)
    base = page.to(tl.int64) * STRIDE
    slot = off % PAGE
    col = tl.arange(0, 128)
    data = tl.load(P + base[:, None] + slot[:, None] * 128 + col[None, :], mask=valid[:, None], other=0)
    e = tl.load(P + base + PAGE * 128 + slot * 4, mask=valid, other=127).to(tl.int32)
    tl.store(Keys + row[:, None] * 128 + col[None, :], data)
    tl.store(Scale + row, (e << 23).to(tl.float32, bitcast=True))


def select(q, weights, positions, req, block_table, pool, seq_lens, topk):
    from prime_rl.trainer.models.kernels.fp8_indexer import _select_topk

    rows = (seq_lens // 4).int()
    cum = torch.nn.functional.pad(rows.cumsum(0, dtype=torch.int32), (1, 0))
    count = int(cum[-1])
    out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if count == 0:
        return out.fill_(-1)
    aligned = (count + 255) // 256 * 256
    raw = torch.empty((aligned, 128), dtype=torch.uint8, device=q.device)
    scales = torch.empty((aligned,), dtype=torch.float32, device=q.device)
    assert pool.dtype == torch.uint8 and pool.shape[-1] == 132 and block_table.stride(1) == 1
    _gather[(aligned // 16,)](
        pool,
        block_table,
        cum,
        raw,
        scales,
        pool.shape[1],
        pool.stride(0),
        block_table.stride(0),
        rows.numel(),
        (rows.numel() - 1).bit_length(),
        16,
    )
    start = cum[req]
    end = start + ((positions + 1) // 4).int()
    # A row only scores the prefix from its own sequence. 256K context
    # bounds this at 65,536 C4 keys even when other requests are packed.
    width = min(aligned, 65536)
    step = min(4096, 134217728 // width)
    _select_topk(
        q.contiguous(),
        raw.view(torch.float8_e4m3fn),
        scales,
        weights.contiguous(),
        start,
        end,
        count,
        step,
        out,
        [width] * triton.cdiv(len(q), step),
    )
    return torch.where((out >= start[:, None]) & (out < end[:, None]), out - start[:, None], -1)


def paged_select(q, weights, pool, decode, topk):
    """SM100 varlen decode. Use vLLM's per-token compressed lengths and page schedule."""
    from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits

    from prime_rl.trainer.models.kernels.fp8_indexer import UNIT_UE8M0_X4, select_topk

    assert decode.indices is not None and decode.seq_lens.shape == (q.shape[0], 1)
    assert decode.global_seq_lens is None and pool.dtype == torch.uint8 and pool.shape[-1] == 132
    q = q.contiguous().unsqueeze(1)
    scales = torch.full(q.shape[:-1], UNIT_UE8M0_X4, device=q.device, dtype=torch.int32)
    lengths = decode.seq_lens
    scores = fp8_fp4_paged_mqa_logits(
        (q, scales),
        pool.unsqueeze(2),
        weights.bfloat16().contiguous(),
        lengths,
        decode.block_table,
        decode.schedule_metadata,
        max_model_len=65536,  # 256K context / C4, also for padded graph replays.
        logits_dtype=torch.bfloat16,
        indices=decode.indices,
    )
    # BF16 DeepSelect breaks ties differently. Match the trainer's FP32 selection.
    picks = select_topk(scores.float(), lengths.flatten(), topk, -1)
    return picks.masked_fill_(picks >= lengths, -1)


def _run(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
    from vllm.forward_context import get_forward_context

    meta = get_forward_context().attn_metadata
    if self.indexer is not None and index_q is not None and isinstance(meta, dict):
        assert index_q_scale is None
        swa = meta[self.swa_cache_layer.prefix]
        ix = self.indexer
        m = meta[ix.k_cache.prefix]
        n = m.num_prefill_tokens + m.num_decode_tokens
        nreq = swa.num_prefills + swa.num_decodes
        if n and not m.num_prefill_tokens and m.decode is not None and m.decode.indices is not None:
            self.topk_indices_buffer[:n].copy_(
                paged_select(index_q[:n], index_weights[:n], ix.k_cache.kv_cache, m.decode, ix.topk_tokens)
            )
        elif n:
            self.topk_indices_buffer[:n].copy_(
                select(
                    index_q[:n],
                    index_weights[:n],
                    positions[:n],
                    swa.token_to_req_indices[:n],
                    m.block_table,
                    ix.k_cache.kv_cache,
                    swa.seq_lens[:nreq],
                    ix.topk_tokens,
                )
            )
    self.forward_mqa(q, kv, positions, out)


def install():
    from vllm.models.deepseek_v4.attention import DeepseekV4Attention, DeepseekV4Indexer

    DeepseekV4Indexer._q_rope_quant = _query
    DeepseekV4Attention._sparse_indexer_and_attn = _run
