# Torch-facing layer for the DeepSeek V4 sparse attention kernels: the `prime_rl::dsv4_sparse_attn`
# and `prime_rl::dsv4_sparse_attn_backward` custom ops, their fake (meta) implementations, and the
# autograd rule that ties them together and forms the attention-sink gradient in torch. The
# TileLang kernels themselves live in `dsv4_sparse_attn_fwd.py` and `dsv4_sparse_attn_bwd.py`; this
# module is the only place that knows both exist. The `cudnn_flashmla` backend calls FlashMLA's
# sparse prefill forward (bundled in the vLLM wheel) and the cuDNN frontend's DSA backward.

# TileLang ships a libcudart stub that proxies to the real CUDA runtime via
# dlsym(RTLD_DEFAULT, ...).  If the stub's own symbols are the first ones found
# (because nothing loaded the real libcudart globally yet), the self-check fails
# and the stub calls abort().  Pre-loading the real library with RTLD_GLOBAL
# ensures dlsym finds it before the stub's own exports.
import ctypes as _ctypes
import math

try:
    _ctypes.CDLL("libcudart.so", mode=_ctypes.RTLD_GLOBAL)
except Exception:
    # This is expected on CPU-only machines
    pass

import tilelang
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from prime_rl.trainer.models.kernels import cudnn_flashmla_error
from prime_rl.trainer.models.kernels.deepseek_v4 import IGNORE_SLOT
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_sparse_attn_bwd import bwd, postprocess, preprocess
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_sparse_attn_fwd import dsv4_sparse_attn_fwd

LOG2E = 1.44269504

# The forward tiles the gather-slot axis at `block_I = 64` and the backward at `block_size = 32`,
# so the slot count must be a multiple of `lcm(64, 32) = 64`.
SLOT_TILE = 64
BWD_SLOT_TILE = 32


def _pad_slots_to_tile(indices: torch.Tensor) -> torch.Tensor:
    """Widen the gather-slot axis to a multiple of the tile, marking the slots that adds absent.

    Callers state the slots they mean and this covers the difference, so the tile stays a fact
    about these kernels rather than something the modeling code has to lay out for them. An
    `IGNORE_SLOT` (-1) slot is masked, so the padding changes no output. Production widths are
    usually aligned already (`sliding_window + index_topk = 128 + 512 = 640`), and then this
    returns its argument.
    """
    remainder = indices.shape[-1] % SLOT_TILE
    if remainder == 0:
        return indices
    return F.pad(indices, (0, SLOT_TILE - remainder), value=IGNORE_SLOT).contiguous()


def num_tiles_covering_valid_slots(indices: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Per query, the number of leading tiles of `tile_size` slots it takes to contain every valid slot.

    `indices` is `(batch, seq_len, num_kv_heads, n_slots)` and the result is
    `(batch, seq_len, num_kv_heads)`, both int32.
    """
    n_slots = indices.shape[-1]
    assert n_slots % tile_size == 0, f"n_slots must be a multiple of tile_size {tile_size}, got {n_slots}"
    slot_idxs = torch.arange(n_slots, device=indices.device, dtype=torch.int32)
    is_valid_slot = indices >= 0
    last_valid_slot_idx = torch.where(is_valid_slot, slot_idxs, -1).amax(dim=-1)
    return last_valid_slot_idx // tile_size + 1


def tilelang_shape_error(heads: int, kv_group: int, dim: int) -> str | None:
    # The backward's `preprocess` tiles the channel axis at `block_ND = 32` and reads whole
    # tiles, so a `dim` below that (or not a multiple of it) over-reads into the next head and
    # silently corrupts `Delta`, hence every gradient. This subsumes `atomic_addx4`'s own
    # requirement that four channels be contiguous.
    if dim % 32 != 0:
        return f"the kernels tile the channel axis at 32 and read whole tiles, but head_dim is {dim}"
    # The kernels tile the head axis up to a power of two, at least 16, and index `Sinks`, `Q`,
    # `dO`, `Lse` and `dQ` over that padded block. A head count the tiler pads runs off the end
    # of all of them; `Q` and `Output` absorb the over-read into the next token's heads, but
    # `Sinks` is one row with nothing after it.
    head_kv = heads // kv_group
    padded_heads = max(tilelang.math.next_power_of_2(head_kv), 16)
    if padded_heads != head_kv:
        return (
            f"the kernels tile {padded_heads} heads per group but this shape has {head_kv}; "
            "a head count the tiler pads would read and write past the end of the head axis"
        )
    # The backward runs `block_H = min(64, padded_H)` rows through a GEMM that needs at least 32.
    # At 16 heads the forward compiles and runs, then the backward dies mid-step inside tilelang
    # with "warp_row_tiles must be greater than 16", so a forward-only test will not catch this.
    if head_kv < 32:
        return (
            f"the sparse attention backward needs at least 32 heads per group, got {head_kv}; "
            "its GEMM over min(64, heads) rows fails to compile below that"
        )
    return None


SHAPE_ERRORS = {"tilelang": tilelang_shape_error, "cudnn_flashmla": cudnn_flashmla_error}


def sparse_attn_shape_error(heads: int, kv_group: int, dim: int, backend: str = "tilelang") -> str | None:
    return SHAPE_ERRORS[backend](heads, kv_group, dim)


def tilelang_forward(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float | None,
    block_I: int,
    num_stages: int,
    threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_len, heads, dim = q.shape
    _, _, kv_group, _ = kv.shape
    assert SLOT_TILE % block_I == 0, (
        f"the slot axis is padded to a multiple of {SLOT_TILE}, so block_I must divide it, got {block_I}"
    )
    indices = _pad_slots_to_tile(indices)

    kernel = dsv4_sparse_attn_fwd(
        heads,
        dim,
        kv_group,
        sm_scale,
        True,
        block_I=block_I,
        num_stages=num_stages,
        threads=threads,
    )
    tiled_indices = indices.view(batch, seq_len, kv_group, -1, block_I)
    tile_counts = num_tiles_covering_valid_slots(indices, block_I)
    out, lse = kernel(q, kv, tiled_indices, sinks.float().contiguous(), tile_counts)
    return out, lse


# FlashMLA's SM90 sparse prefill reads slots two 64-wide tiles at a time, so it needs a multiple of 128, which
# SM100 accepts too and which meets the clamped SM100 cuDNN backward's multiple of 64. The cuDNN backward
# compiles one kernel for every width (`cudnn_dsa_patch`), so nothing pads further.
CUDNN_FLASHMLA_SLOT_TILE = 128


def cudnn_flashmla_slot_width(n_slots: int) -> int:
    """The slot width the cudnn_flashmla kernels run `n_slots` slots at."""
    return -(-n_slots // CUDNN_FLASHMLA_SLOT_TILE) * CUDNN_FLASHMLA_SLOT_TILE


@triton.jit
def _pack_flashmla_indices(
    indices, flat, lengths, seq_len, n_positions, n_slots, width, MULTI_BATCH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    slot = tl.load(indices + row * n_slots + col, mask=col < n_slots, other=-1)
    valid = slot >= 0
    if MULTI_BATCH:
        slot += (row // seq_len) * n_positions
    tl.store(flat + row * width + col, tl.where(valid, slot, -1), mask=col < width)
    # Missing slots can be interleaved with real ones. Use the final valid position, not a count.
    tl.store(lengths + row, tl.max(tl.where(valid, col + 1, 0), axis=0))


def flat_cudnn_flashmla_indices(indices: torch.Tensor, n_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tile-padded global indices into the batch-flattened KV, and each query's valid prefix length.

    `indices` is `(batch, seq_len, 1, n_slots)` with batch-local positions. The results are
    `(batch * seq_len, width)` and `(batch * seq_len,)`, both int32, with absent slots at -1.
    """
    batch, seq_len, _, n_slots = indices.shape
    width = cudnn_flashmla_slot_width(n_slots)
    rows = batch * seq_len
    if (
        indices.is_cuda
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and indices.shape[2] == 1
        and 0 < width <= 4096
        and 0 < rows * width < 2**31
    ):
        flat = indices.new_empty((rows, width))
        lengths = indices.new_empty((rows,))
        _pack_flashmla_indices[(rows,)](
            indices, flat, lengths, seq_len, n_positions, n_slots, width, batch > 1, triton.next_power_of_2(width)
        )
        return flat, lengths

    padded = F.pad(indices, (0, width - n_slots), value=IGNORE_SLOT)
    batch_offset = torch.arange(batch, device=indices.device, dtype=indices.dtype).view(batch, 1, 1, 1) * n_positions
    is_valid_slot = padded >= 0
    flat_indices = torch.where(is_valid_slot, padded + batch_offset, IGNORE_SLOT).view(batch * seq_len, width)
    slot_numbers = torch.arange(1, width + 1, device=indices.device, dtype=torch.int32)
    topk_length = torch.where(is_valid_slot, slot_numbers, 0).amax(dim=-1).view(batch * seq_len)
    return flat_indices.contiguous(), topk_length


def cudnn_flashmla_forward(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float | None,
    _block_I: int,
    _num_stages: int,
    _threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from prime_rl.trainer.models.kernels import flash_mla_sparse_fwd

    batch, seq_len, heads, dim = q.shape
    n_positions = kv.shape[1]
    if sm_scale is None:
        sm_scale = dim**-0.5
    flat_indices, topk_length = flat_cudnn_flashmla_indices(indices, n_positions)
    sink_logits = sinks.float().contiguous()
    out, _max_logits, sinkless_lse = flash_mla_sparse_fwd(
        q.view(batch * seq_len, heads, dim),
        kv.view(batch * n_positions, 1, dim),
        flat_indices.unsqueeze(1),
        sm_scale,
        dim,
        attn_sink=sink_logits,
        topk_length=topk_length,
    )
    # FlashMLA's LSE is natural-log and leaves the sink out, and it is +inf for a query with no
    # valid slot. The public LSE is TileLang's: base-2, sink included, the sink alone when empty.
    lse = torch.where(torch.isfinite(sinkless_lse), torch.logaddexp(sinkless_lse, sink_logits), sink_logits) * LOG2E
    return out.view(batch, seq_len, heads, dim), lse.view(batch, seq_len, heads)


FORWARD_BACKENDS = {"tilelang": tilelang_forward, "cudnn_flashmla": cudnn_flashmla_forward}


@torch.library.custom_op("prime_rl::dsv4_sparse_attn", mutates_args=())
def dsv4_sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float | None = None,
    block_I: int = 64,
    num_stages: int = 2,
    threads: int = 256,
    backend: str = "tilelang",
    max_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert backend in FORWARD_BACKENDS, (
        f"unknown sparse attention backend {backend!r}, expected one of {sorted(FORWARD_BACKENDS)}"
    )
    assert q.is_contiguous(), "q must be contiguous"
    assert kv.is_contiguous(), "kv must be contiguous"
    assert indices.is_contiguous(), "indices must be contiguous"
    batch, seq_len, heads, dim = q.shape
    _, _, kv_group, _ = kv.shape

    assert kv.shape[-1] == dim, "q and kv must share the full channel dim; DS V4 has no score-only tail"
    assert kv.shape[0] == batch
    assert q.dtype == torch.bfloat16, (
        f"the sparse attention kernel runs in bfloat16 only, but the queries are {q.dtype}"
    )
    shape_error = sparse_attn_shape_error(heads, kv_group, dim, backend)
    assert shape_error is None, shape_error
    assert indices.shape[:3] == (batch, seq_len, kv_group)
    assert sinks.shape == (heads,)
    assert backend != "cudnn_flashmla" or max_slots is not None, (
        "the cudnn_flashmla backward builds one kernel for every slot width up to max_slots, so it needs max_slots"
    )
    return FORWARD_BACKENDS[backend](q, kv, indices, sinks, sm_scale, block_I, num_stages, threads)


# A fake must mirror the op's signature exactly, so it takes every argument even though only `q`,
# the one argument that determines the output shapes, is read.
@dsv4_sparse_attn.register_fake
def _dsv4_sparse_attn_fake(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float | None = None,
    block_I: int = 64,
    num_stages: int = 2,
    threads: int = 256,
    backend: str = "tilelang",
    max_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


def tilelang_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None,
    _max_slots: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len, heads, dim = q.shape
    _, _, kv_group, _ = kv.shape
    indices = _pad_slots_to_tile(indices)

    preprocess_kernel = preprocess(heads, dim)
    bwd_kernel = bwd(heads, dim, kv_group, sm_scale, True, block_size=BWD_SLOT_TILE)
    postprocess_kernel = postprocess(dim, kv_group)

    delta = preprocess_kernel(out, grad_out)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    tiled_indices = indices.view(batch, seq_len, kv_group, -1, BWD_SLOT_TILE)
    tile_counts = num_tiles_covering_valid_slots(indices, BWD_SLOT_TILE)
    dq = bwd_kernel(q, kv, grad_out, tiled_indices, lse, delta, tile_counts, dkv)
    dkv = postprocess_kernel(dkv)

    return dq, dkv, delta


def cudnn_flashmla_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None,
    max_slots: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._interface_sm90 import (
        flash_attn_bwd_sm90_workspace_size,
    )
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._interface_sm100 import (
        flash_attn_bwd_sm100_workspace_size,
    )

    from prime_rl.trainer.models.kernels.cudnn_dsa_patch import flash_attn_bwd_sm90, flash_attn_bwd_sm100

    batch, seq_len, heads, dim = q.shape
    n_positions = kv.shape[1]
    flat_indices, topk_length = flat_cudnn_flashmla_indices(indices, n_positions)
    flat_tensors = (
        q.view(batch * seq_len, heads, dim),
        kv.view(batch * n_positions, dim),
        out.view(batch * seq_len, heads, dim),
        grad_out.view(batch * seq_len, heads, dim),
        # A sink-inclusive natural-log LSE with no sink makes cuDNN's `exp(s - lse)` exactly the
        # sink-aware probability, where recovering the sinkless LSE would cancel catastrophically.
        (lse * math.log(2.0)).view(batch * seq_len, heads),
    )
    # The kernels fold `attn_sink` into the LSE themselves, and a -inf sink folds in nothing.
    no_sink = torch.full((heads,), float("-inf"), dtype=torch.float32, device=q.device)
    if torch.cuda.get_device_capability(q.device)[0] == 9:
        workspace_bytes = flash_attn_bwd_sm90_workspace_size(batch * seq_len, batch * n_positions, dim, heads)
        dq, dkv, _ = flash_attn_bwd_sm90(
            *flat_tensors,
            no_sink,
            flat_indices,
            torch.empty_like(flat_tensors[0]),
            torch.empty_like(flat_tensors[1]),
            torch.empty_like(no_sink),
            torch.empty(workspace_bytes, dtype=torch.uint8, device=q.device),
            softmax_scale=sm_scale,
            topk_length=topk_length,
            max_slots=cudnn_flashmla_slot_width(max_slots),
        )
    else:
        workspace_bytes = flash_attn_bwd_sm100_workspace_size(batch * seq_len, batch * n_positions, dim, heads)
        dq, dkv, _ = flash_attn_bwd_sm100(
            *flat_tensors,
            no_sink,
            flat_indices,
            softmax_scale=sm_scale,
            topk_length=topk_length,
            dq=torch.empty_like(flat_tensors[0]),
            dkv=torch.empty_like(flat_tensors[1]),
            workspace=torch.empty(workspace_bytes, dtype=torch.uint8, device=q.device),
            d_sink=torch.empty_like(no_sink),
            max_slots=cudnn_flashmla_slot_width(max_slots),
        )
    delta = preprocess(heads, dim)(out, grad_out)
    return dq.view_as(q), dkv.view_as(kv), delta


BACKWARD_BACKENDS = {"tilelang": tilelang_backward, "cudnn_flashmla": cudnn_flashmla_backward}


@torch.library.custom_op("prime_rl::dsv4_sparse_attn_backward", mutates_args=())
def dsv4_sparse_attn_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None = None,
    backend: str = "tilelang",
    max_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert backend in BACKWARD_BACKENDS, (
        f"unknown sparse attention backend {backend!r}, expected one of {sorted(BACKWARD_BACKENDS)}"
    )
    assert q.is_contiguous(), "q must be contiguous"
    assert kv.is_contiguous(), "kv must be contiguous"
    assert indices.is_contiguous(), "indices must be contiguous"
    assert lse.is_contiguous(), "lse must be contiguous"
    grad_out = grad_out.contiguous()
    batch, seq_len, heads, dim = q.shape
    _, _, kv_group, _ = kv.shape
    assert kv.shape[-1] == dim, "q and kv must share the full channel dim; DS V4 has no score-only tail"
    assert kv.shape[0] == batch
    # This op is public, so it repeats the forward's shape checks rather than trusting autograd.
    shape_error = sparse_attn_shape_error(heads, kv_group, dim, backend)
    assert shape_error is None, shape_error
    assert indices.shape[:3] == (batch, seq_len, kv_group)
    assert lse.shape == (batch, seq_len, heads)
    assert backend != "cudnn_flashmla" or max_slots is not None, (
        "the cudnn_flashmla backward builds one kernel for every slot width up to max_slots, so it needs max_slots"
    )
    return BACKWARD_BACKENDS[backend](q, kv, out, grad_out, indices, lse, sm_scale, max_slots)


@dsv4_sparse_attn_backward.register_fake
def _dsv4_sparse_attn_backward_fake(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None = None,
    backend: str = "tilelang",
    max_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(kv), torch.empty_like(lse)


def _dsv4_sparse_attn_setup_context(ctx, inputs, output) -> None:
    q, kv, indices, sinks, sm_scale, _block_I, _num_stages, _threads, backend, max_slots = inputs
    out, lse = output
    ctx.save_for_backward(q, kv, out, indices, lse, sinks)
    ctx.sm_scale = sm_scale
    ctx.backend = backend
    ctx.max_slots = max_slots
    ctx.mark_non_differentiable(lse)


def _dsv4_sparse_attn_autograd_backward(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor | None):
    q, kv, out, indices, lse, sinks = ctx.saved_tensors
    dq, dkv, delta = dsv4_sparse_attn_backward(
        q.detach(),
        kv.detach(),
        out.detach(),
        grad_out,
        indices,
        lse.detach(),
        ctx.sm_scale,
        backend=ctx.backend,
        max_slots=ctx.max_slots,
    )
    # dp_k/dsink = -p_k * p_sink, so do[d]/dsink = -p_sink * o[d] and the head's sink gradient
    # contracts to -p_sink * Delta. The sink logit is unscaled, hence no sm_scale factor.
    p_sink = torch.exp2(sinks.float().view(1, 1, -1) * LOG2E - lse)
    dsink = -(p_sink * delta).sum(dim=(0, 1)).to(sinks.dtype)
    return dq, dkv, None, dsink, None, None, None, None, None, None


dsv4_sparse_attn.register_autograd(_dsv4_sparse_attn_autograd_backward, setup_context=_dsv4_sparse_attn_setup_context)
