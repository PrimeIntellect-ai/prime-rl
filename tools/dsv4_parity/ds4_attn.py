"""Visit the sliding window first and sort C4 picks before translating page IDs."""

import triton
import triton.language as tl
from numerics import canonical_picks
from vllm.models.deepseek_v4.nvidia import flashmla

_native_decode = flashmla.flash_mla_with_kvcache
_native_prefill = flashmla.flash_mla_sparse_fwd
_native_global = flashmla.compute_global_topk_indices_and_lens
_native_combine = flashmla.combine_topk_swa_indices


def _global(picks, *args, **kwargs):
    # vLLM calls this function only for C4. Sort in logical, not physical, order.
    return _native_global(canonical_picks(picks), *args, **kwargs)


@triton.jit
def _window_first(I, L, M, N, WIDTH: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    ptr = I + row * WIDTH
    col = tl.arange(0, PAD)
    length = tl.load(L + row)
    value = tl.load(ptr + col, mask=col < length, other=-1)
    # The gathered prefill buffer for each request contains its compressed
    # positions in [0, N) and SWA positions in [N, M). vLLM packs all valid
    # picks at the front, then valid SWA slots. Reserve all 128 SWA slots.
    n = tl.sum(((value >= 0) & ((value % M) < N)).to(tl.int32), 0)
    loc = tl.where(col < n, col + 128, col - n)
    tl.store(ptr + loc, value, mask=col < length)
    gap = tl.arange(0, 128)
    tl.store(ptr + gap, -1, mask=gap >= length - n)
    tl.store(L + row, tl.where(n > 0, 128 + n, length))


def _combine(topk_indices, query_start_loc, seq_lens, gather_lens, window_size, compress_ratio, topk, M, N, **kwargs):
    assert window_size == 128 and kwargs.get("max_image_tokens", 0) == 0
    if compress_ratio == 4:
        topk_indices = canonical_picks(topk_indices)
    idx, lens = _native_combine(
        topk_indices,
        query_start_loc,
        seq_lens,
        gather_lens,
        window_size,
        compress_ratio,
        topk,
        M,
        N,
        **kwargs,
    )
    if topk:
        assert idx.is_contiguous()
        _window_first[(idx.shape[0],)](idx, lens, M, N, idx.shape[1], triton.next_power_of_2(idx.shape[1]))
    return idx, lens


# FSDP materializes sinks in BF16 before the FP32 attention computation.
def _prefill(*, attn_sink, **kwargs):
    return _native_prefill(attn_sink=attn_sink.bfloat16().float(), **kwargs)


def _unsplit(*, attn_sink, **kwargs):
    return _native_decode(attn_sink=attn_sink.bfloat16().float(), **kwargs, enable_batch_invariant=True)


def _quack_q_kv_norm(q, kv, q_weight, kv_weight, eps):
    from quack import rmsnorm

    return (rmsnorm(q.contiguous(), q_weight, eps=eps), rmsnorm(kv.contiguous(), kv_weight, eps=eps))


def install():
    from vllm.models.deepseek_v4 import attention

    flashmla.compute_global_topk_indices_and_lens = _global
    flashmla.combine_topk_swa_indices = _combine
    flashmla.flash_mla_with_kvcache = _unsplit
    flashmla.flash_mla_sparse_fwd = _prefill
    attention.fused_q_kv_rmsnorm = _quack_q_kv_norm
