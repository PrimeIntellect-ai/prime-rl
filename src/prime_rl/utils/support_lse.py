"""Fixed-order FP32 normalization for replayed sampling supports."""

import triton
import triton.language as tl


@triton.jit
def support_lse(values, start, end, BLOCK: tl.constexpr, packed_ids=None):
    # The trainer stores contiguous support logits. During inference, read the
    # same values in ascending token-ID order from the compacted support.
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for block_start in range(start, end, BLOCK):
        idx = block_start + tl.arange(0, BLOCK)
        if packed_ids is None:
            col = idx
        else:
            col = tl.load(packed_ids + idx, mask=idx < end, other=0).to(tl.int32)
        x = tl.load(values + col, mask=idx < end, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, x)
        finite = m_new > float("-inf")
        s = tl.where(finite, s * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
        m = m_new
    row_max = tl.max(m, axis=0)
    total = tl.sum(tl.where(m > float("-inf"), s * tl.exp(m - row_max), 0.0), axis=0)
    return row_max + tl.log(total)
