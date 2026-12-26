"""Top-k of every row of a router's selection values (``[tokens, experts]``, fp32) for routers with up to a few thousand
experts: one program per block of rows holds the rows in registers and takes ``k`` rounds of maximum and argmax (the
lowest index among equal values), so the values come out in descending order like ``torch.topk``'s. At 256 experts
it is several times faster than ``torch.topk``'s radix select. No autograd: routers read the values and indices
without gradients."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
else:
    try:
        import triton
        import triton.language as tl

        _TRITON_AVAILABLE = True
    except ImportError:
        triton = None
        tl = None
        _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _router_topk_kernel(
        x_ptr,
        values_ptr,
        indices_ptr,
        rows,
        experts,
        K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        r_offs = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        e_offs = tl.arange(0, BLOCK_E)
        r_mask = r_offs < rows
        x = tl.load(
            x_ptr + r_offs[:, None].to(tl.int64) * experts + e_offs[None, :],
            mask=r_mask[:, None] & (e_offs[None, :] < experts),
            other=float("-inf"),
        )
        for k in tl.static_range(K):
            top = tl.max(x, axis=1)
            index = tl.min(tl.where(x == top[:, None], e_offs[None, :], BLOCK_E), axis=1)
            # A row without a match (NaN maximum) takes its last expert rather than an index past the row, so its
            # indices repeat, unlike torch.topk's; the step's loss is NaN then.
            index = tl.minimum(index, experts - 1)
            tl.store(values_ptr + r_offs.to(tl.int64) * K + k, top, mask=r_mask)
            tl.store(indices_ptr + r_offs.to(tl.int64) * K + k, index.to(tl.int64), mask=r_mask)
            x = tl.where(e_offs[None, :] == index[:, None], float("-inf"), x)


def _topk(x: Tensor, k: int, block_r: int, warps: int) -> tuple[Tensor, Tensor]:
    if not _TRITON_AVAILABLE or not x.is_cuda:
        values, indices = torch.topk(x, k, dim=1)
        return values, indices
    x = x.contiguous()
    rows, experts = x.shape
    values = x.new_empty((rows, k))
    indices = torch.empty((rows, k), dtype=torch.int64, device=x.device)
    if rows == 0:
        return values, indices
    block_e = triton.next_power_of_2(experts)
    _router_topk_kernel[(triton.cdiv(rows, block_r),)](
        x, values, indices, rows, experts, K=k, BLOCK_R=block_r, BLOCK_E=block_e, num_warps=warps
    )
    return values, indices


# One operator for both launches, so a checkpointing target that saves `prime_rl::router_topk` saves either.
@torch.library.custom_op("prime_rl::router_topk", mutates_args=())
def router_topk(x: Tensor, k: int, by_warp: bool = False) -> tuple[Tensor, Tensor]:
    """The ``k`` largest values of every row of ``x`` and their indices (int64), in descending order. With ``by_warp``
    (`model.moe_balance.fast_router_kernels`), one warp per row, so the maxima reduce within a warp (no shared memory):
    the same values and indices, about 30% faster at 512 experts."""
    if not _TRITON_AVAILABLE or not x.is_cuda:
        values, indices = torch.topk(x, k, dim=1)
        return values, indices
    if by_warp:
        return _topk(x, k, 1, 1)
    return _topk(x, k, max(1, 4096 // triton.next_power_of_2(x.shape[1])), 4)


@router_topk.register_fake
def _router_topk_fake(x: Tensor, k: int, by_warp: bool = False) -> tuple[Tensor, Tensor]:
    return x.new_empty((x.shape[0], k)), x.new_empty((x.shape[0], k), dtype=torch.int64)
