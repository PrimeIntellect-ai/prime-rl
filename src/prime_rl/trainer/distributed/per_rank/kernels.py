"""Triton kernels of the fused-gather dispatch and their launches. A slot map pairs the ``W`` slots of each of ``S``
segments with rows of a ``[num_rows, C]`` tensor: slot (s, w) owns row ``index[s, w]``, or none if it is -1. Both
kernels run one program per segment and column block, walk the segment's slots and skip the slots without a row: the
sum reads the slots' rows (accumulating in fp32), the scatter writes them."""

import triton
import triton.language as tl
from torch import Tensor

# The own-row bounds change with every call's routing: specializing on them (== 1, divisible by 16) would compile and
# load new kernels mid-training.
_OWN_ARGS = ["own_lo", "own_hi", "own_shift"]


@triton.jit(do_not_specialize=_OWN_ARGS)
def _sum_slots_kernel(
    src_ptr,
    index_ptr,
    weights_ptr,
    out_ptr,
    cols,
    slots,
    own_ptr,
    own_lo,
    own_hi,
    own_shift,
    HAS_WEIGHTS: tl.constexpr,
    HAS_OWN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[s] = sum_w weights[s, w] * src[index[s, w]]. With ``HAS_OWN``, the segments in [own_lo, own_hi) write to
    own[s - own_lo + own_shift] instead."""
    segment = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < cols
    total = tl.zeros([BLOCK_C], dtype=tl.float32)
    for w in range(slots):
        row = tl.load(index_ptr + segment * slots + w).to(tl.int64)
        if row >= 0:
            values = tl.load(src_ptr + row * cols + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_WEIGHTS:
                values = values * tl.load(weights_ptr + segment * slots + w).to(tl.float32)
            total += values
    if HAS_OWN and segment >= own_lo and segment < own_hi:
        tl.store(
            own_ptr + (segment - own_lo + own_shift) * cols + c_offs, total.to(own_ptr.dtype.element_ty), mask=c_mask
        )
    else:
        tl.store(out_ptr + segment * cols + c_offs, total.to(out_ptr.dtype.element_ty), mask=c_mask)


@triton.jit(do_not_specialize=_OWN_ARGS)
def _scatter_slots_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    cols,
    slots,
    own_ptr,
    own_lo,
    own_hi,
    own_shift,
    HAS_OWN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[index[s, w]] = src[s]. With ``HAS_OWN``, the rows in [own_lo, own_hi) are written to
    own[row - own_lo + own_shift] instead."""
    segment = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < cols
    values = tl.load(src_ptr + segment * cols + c_offs, mask=c_mask, other=0)
    for w in range(slots):
        row = tl.load(index_ptr + segment * slots + w).to(tl.int64)
        if row >= 0:
            if HAS_OWN and row >= own_lo and row < own_hi:
                tl.store(own_ptr + (row - own_lo + own_shift) * cols + c_offs, values, mask=c_mask)
            else:
                tl.store(out_ptr + row * cols + c_offs, values, mask=c_mask)


def _launch(cols: int) -> tuple[int, int, int]:
    """Column blocks per row, columns per block and warps: a block covers up to 2048 columns, 16 per thread (on H100 a
    whole row per program moves the rows faster than a program per 256 columns)."""
    block = min(2048, triton.next_power_of_2(cols))
    return triton.cdiv(cols, block), block, max(1, block // 512)


def sum_slots(
    src: Tensor,
    index: Tensor,
    weights: Tensor | None = None,
    out: Tensor | None = None,
    own: tuple[Tensor, int, int, int] | None = None,
) -> Tensor:
    """The sum over every segment's slots, weighted by slot with ``weights`` (``[S, W]``) if given, ``[S, C]`` in the
    dtype of ``src`` (into ``out`` if given). With ``own = (dst, lo, hi, shift)``, segments ``lo:hi`` go to rows
    ``shift:shift + hi - lo`` of ``dst`` instead of ``out``."""
    segments, slots = index.shape
    cols = src.shape[1]
    if out is None:
        out = src.new_empty((segments, cols))
    if segments > 0:
        blocks, block_c, warps = _launch(cols)
        own_dst, own_lo, own_hi, own_shift = own if own is not None else (out, 0, 0, 0)
        _sum_slots_kernel[(segments, blocks)](
            src,
            index,
            weights if weights is not None else src,
            out,
            cols,
            slots,
            own_dst,
            own_lo,
            own_hi,
            own_shift,
            HAS_WEIGHTS=weights is not None,
            HAS_OWN=own is not None,
            BLOCK_C=block_c,
            num_warps=warps,
        )
    return out


def scatter_slots(
    src: Tensor,
    index: Tensor,
    num_rows: int,
    out: Tensor | None = None,
    own: tuple[Tensor, int, int, int] | None = None,
) -> Tensor:
    """The ``[num_rows, C]`` rows the segments write (into ``out`` if given). With ``own = (dst, lo, hi, shift)``, rows
    ``lo:hi`` go to rows ``shift:shift + hi - lo`` of ``dst`` instead of ``out``."""
    segments, slots = index.shape
    cols = src.shape[1]
    if out is None:
        out = src.new_empty((num_rows, cols))
    if segments > 0:
        blocks, block_c, warps = _launch(cols)
        own_dst, own_lo, own_hi, own_shift = own if own is not None else (out, 0, 0, 0)
        _scatter_slots_kernel[(segments, blocks)](
            src,
            index,
            out,
            cols,
            slots,
            own_dst,
            own_lo,
            own_hi,
            own_shift,
            HAS_OWN=own is not None,
            BLOCK_C=block_c,
            num_warps=warps,
        )
    return out
