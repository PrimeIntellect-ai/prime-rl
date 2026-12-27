"""BF16 CUDA kernels for edits on [block, slot, head, K/V, dim] paged views."""

import torch
import triton
import triton.language as tl


@triton.jit
def _edit_slots(
    CACHE,
    ADDRESSES,
    TEMP,
    BLOCKS,
    SLOTS,
    HEADS,
    n_heads,
    stride_b,
    stride_s,
    stride_h,
    stride_kv,
    k_scale,
    v_scale,
    k_bias,
    v_bias,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if ADDRESSES is not None:
        cache = tl.load(ADDRESSES + layer).to(tl.pointer_type(tl.bfloat16))
    else:
        cache = CACHE
    token = row // n_heads
    h = row % n_heads
    if HEADS is not None:
        h = tl.load(HEADS + h)
    block = tl.load(BLOCKS + token)
    slot = tl.load(SLOTS + token)
    x = tl.arange(0, WIDTH)
    base = block * stride_b + slot * stride_s + h * stride_h + x
    for i in tl.static_range(CHANNELS):
        ptr = cache + base + i * stride_kv
        linear = ((layer.to(tl.int64) * tl.num_programs(0) + row) * CHANNELS + i) * WIDTH + x
        if MODE == "gather":
            tl.store(TEMP + linear, tl.load(ptr))
        elif MODE == "zero":
            tl.store(ptr, 0.0)
        elif MODE == "affine":
            scale = k_scale if i == 0 else v_scale
            bias = k_bias if i == 0 else v_bias
            # Match the two separate eager BF16 operations, including the
            # intermediate rounding. Do not collapse these into an FMA.
            val = (tl.load(ptr).to(tl.float32) * scale).to(tl.bfloat16)
            if bias != 0.0:
                val = (val.to(tl.float32) + bias).to(tl.bfloat16)
            tl.store(ptr, val)
        elif MODE == "copy":
            tl.store(ptr, tl.load(TEMP + linear))
        else:
            # Blending weights are passed separately so 1 - alpha is
            # computed in the same host precision as the PyTorch path.
            old = (tl.load(ptr).to(tl.float32) * k_scale).to(tl.bfloat16)
            new = (tl.load(TEMP + linear).to(tl.float32) * v_scale).to(tl.bfloat16)
            tl.store(ptr, old.to(tl.float32) + new.to(tl.float32))


def edit_slots(cache, blocks, slots, heads, mode, addresses=None, temp=None, scales=(1.0, 1.0), biases=(0.0, 0.0)):
    n_heads = cache.shape[2] if heads is None else heads.numel()
    grid = (blocks.numel() * n_heads, 1 if addresses is None else addresses.numel())
    _edit_slots[grid](
        cache,
        addresses,
        temp,
        blocks,
        slots,
        heads,
        n_heads,
        *cache.stride()[:4],
        *scales,
        *biases,
        cache.shape[-2],
        cache.shape[-1],
        mode,
        enable_fp_fusion=False,
    )


def copy_slots(cache: torch.Tensor, coords, heads, alpha: float, addresses=None):
    # Source/destination overlap is legal. Snapshot only the selected heads
    # of a bounded group of layers before the scatter.
    src_b, src_s, dst_b, dst_s = coords
    h = cache.shape[2] if heads is None else heads.numel()
    layers = 1 if addresses is None else addresses.numel()
    temp = cache.new_empty((layers, src_b.numel(), h, *cache.shape[-2:]))
    edit_slots(cache, src_b, src_s, heads, "gather", addresses, temp=temp)
    mode = "copy" if alpha == 1.0 else "blend"
    edit_slots(cache, dst_b, dst_s, heads, mode, addresses, temp=temp, scales=(1.0 - alpha, alpha))


@triton.jit
def _fill_pages(
    CACHE, ADDRESSES, PAGES, SLOTS, n_heads, stride_b, stride_s, stride_h, stride_kv,
    PAGE_SIZE: tl.constexpr, CHANNELS: tl.constexpr, WIDTH: tl.constexpr, WHOLE_PAGES: tl.constexpr,
):
    row = tl.program_id(0)
    if ADDRESSES is not None:
        cache = tl.load(ADDRESSES + tl.program_id(1)).to(tl.pointer_type(tl.bfloat16))
    else:
        cache = CACHE
    pos = row // n_heads
    dst = tl.load(PAGES + pos // PAGE_SIZE)
    if WHOLE_PAGES:
        src = tl.load(SLOTS + pos // PAGE_SIZE) * PAGE_SIZE + pos % PAGE_SIZE
    else:
        src = tl.load(SLOTS + pos).to(tl.int64)
    # -1 is a hole. Never access the null sentinel, even for a masked load.
    safe = tl.maximum(src, 0)
    inner = (row % n_heads) * stride_h + tl.arange(0, WIDTH)
    read = (safe // PAGE_SIZE) * stride_b + (safe % PAGE_SIZE) * stride_s + inner
    write = dst * stride_b + (pos % PAGE_SIZE) * stride_s + inner
    for i in tl.static_range(CHANNELS):
        values = tl.load(cache + read + i * stride_kv, mask=src >= 0, other=0.)
        tl.store(cache + write + i * stride_kv, values)


def fill_pages(cache: torch.Tensor, pages, slots, addresses=None, *, whole_pages=False):
    grid = (pages.numel() * cache.shape[1] * cache.shape[2], 1 if addresses is None else addresses.numel())
    _fill_pages[grid](
        cache, addresses, pages, slots, cache.shape[2], *cache.stride()[:4],
        cache.shape[1], cache.shape[-2], cache.shape[-1], whole_pages,
        num_warps=1 if cache.shape[-1] <= 128 else 2,
    )
