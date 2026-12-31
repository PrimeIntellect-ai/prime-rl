"""Eager B200 C4 reference for >512 candidate rows, without changing selected width."""

import torch


def _query(self, positions, q, rotary_emb, indexer_weights):
    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import (
        dsv4_indexer_q_rope_quant,
    )

    assert not self.use_fp4_kv
    return dsv4_indexer_q_rope_quant(q, rotary_emb.cos_sin_cache, positions, indexer_weights)


def select(q, weights, positions, req, block_table, pool, seq_lens, topk):
    # vLLM packs key bytes then four copies of the UE8M0 exponent per token.
    # The trainer re-quantizes this BF16 reconstruction with the same power
    # of two; expansion is exact for all normal model values.
    from prime_rl.trainer.models.kernels.fp8_indexer import fp8_indexer_prequantized

    rows = (seq_lens // 4).int()
    cum = torch.nn.functional.pad(rows.cumsum(0, dtype=torch.int32), (1, 0))
    owner = torch.repeat_interleave(torch.arange(rows.numel(), device=q.device), rows)
    count = owner.numel()
    if count == 0:
        return torch.full((q.shape[0], topk), -1, dtype=torch.int32, device=q.device)
    local = torch.arange(count, device=q.device) - cum[owner]
    page = pool.shape[1]
    block = block_table[owner, local // page]
    slot = local % page
    data = pool.flatten(1)
    assert data.dtype == torch.uint8 and pool.shape[-1] == 132
    offsets = slot[:, None] * 128 + torch.arange(128, device=q.device)
    raw = data[block[:, None], offsets].view(torch.float8_e4m3fn)
    exponent = data[block, page * 128 + slot * 4]
    scale = (exponent.int() << 23).view(torch.float32)
    keys = (raw.float() * scale[:, None]).bfloat16()
    start = cum[req]
    end = start + ((positions + 1) // 4).int()
    picks = fp8_indexer_prequantized(q.contiguous(), keys, weights.contiguous(), start, end, topk, amax_floor=1.0e-4)
    return torch.where((picks >= start[:, None]) & (picks < end[:, None]), picks - start[:, None], -1)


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
        if n:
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
