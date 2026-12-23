"""Match trainer projection, pooling, cache rounding and inverse rotation in vLLM workers."""

import torch
import triton
import triton.language as tl
from vllm.v1.attention.ops.common import pack_ue8m0_x4


def o_proj(self, o, positions):
    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import dsv4_rope

    assert self.wo_a.weight.dtype == torch.bfloat16
    rotated = dsv4_rope(o[None], self.rotary_emb.cos_sin_cache, positions[None], inverse=True)[0]
    g = self.n_local_groups
    weight = self.wo_a.weight.view(g, self.o_lora_rank, -1).transpose(1, 2)
    x = rotated.reshape(o.shape[0], g, weight.shape[1]).transpose(0, 1)
    return self.wo_b(torch.bmm(x, weight).transpose(0, 1).flatten(1))


def project(self, x):
    # PrimeRL uses two BF16 projections, then FP32 pooling inside cuDNN.
    return torch.cat([x @ w.T for w in self.weight.chunk(2)], dim=-1)


@triton.jit
def _insert(X, Slots, Cache, PAGE: tl.constexpr, STRIDE: tl.constexpr, D: tl.constexpr, MX: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if slot < 0:
        return
    block = slot // PAGE
    off = slot % PAGE
    base = Cache + block.to(tl.int64) * STRIDE
    if D == 512:
        tile = tl.program_id(1)
        col = tl.arange(0, 64)
        x = tl.load(X + row * D + tile * 64 + col)
        if tile == 7:
            tl.store((base + off * 576 + 448).to(tl.pointer_type(tl.bfloat16)) + col, x)
            tl.store(base + PAGE * 576 + off * 8 + 7, 0)
        else:
            xf = x.to(tl.float32)
            scale = tl.maximum(tl.math.div_rn(tl.max(tl.abs(xf), 0), 448.0), 1.0e-4)
            exp = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) >> 23) & 0xFF
            inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
            fp = tl.clamp(xf * inv, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(base + off * 576 + tile * 64 + col, fp.to(tl.uint8, bitcast=True))
            tl.store(base + PAGE * 576 + off * 8 + tile, exp)
    else:
        col = tl.arange(0, 128)
        x = tl.load(X + row * D + col).to(tl.float32)
        scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(x), 0), 1.0e-4) / 448.0)))
        fp = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(base + off * 128 + col, fp.to(tl.uint8, bitcast=True))
        addr = base + PAGE * 128 + off * 4
        if MX:
            tl.store(addr.to(tl.pointer_type(tl.int32)), pack_ue8m0_x4(scale))
        else:
            tl.store(addr.to(tl.pointer_type(tl.float32)), scale)


@triton.jit
def _save_state(Raw, Slots, State, PAGE: tl.constexpr, STRIDE: tl.constexpr, W: tl.constexpr):
    i = tl.program_id(0)
    s = tl.load(Slots + i)
    if s < 0:
        return
    col = tl.arange(0, W)
    base = s.to(tl.int64) // PAGE * STRIDE + s % PAGE * W
    tl.store(State + base + col, tl.load(Raw + i * W + col))


@triton.jit
def _documents(
    State,
    Table,
    Requests,
    Rows,
    Ends,
    KV,
    Gates,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    TAB_STRIDE: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.load(Rows + i)
    t = tl.program_id(1)
    length: tl.constexpr = 2 * R if R == 4 else R
    dst = (i * length + t) * WIDTH + tl.arange(0, WIDTH)
    if row < 0:
        tl.store(KV + dst, 0.0)
        tl.store(Gates + dst, 0.0)
        return
    req = tl.load(Requests + row)
    pos = tl.load(Ends + i) + 1 - length + t
    page = tl.load(Table + req * TAB_STRIDE + tl.maximum(pos, 0) // PAGE)
    # Triton signed remainder can be negative for the first four history rows.
    offset = (pos % PAGE + PAGE) % PAGE
    src = page.to(tl.int64) * STRIDE + offset * (2 * WIDTH) + tl.arange(0, WIDTH)
    # First C4 window has no preceding series.
    valid = (pos >= 0) | (tl.arange(0, WIDTH) >= D)
    tl.store(KV + dst, tl.load(State + src, valid, other=0.0))
    tl.store(Gates + dst, tl.load(State + src + WIDTH, valid, other=-float("inf")))


def _emissions(positions, r, ctx, sm):
    # Logical token positions are shared by all target layers for this forward.
    plans = ctx.__dict__.setdefault("_parity_emissions", {})
    nreq = sm.block_table.shape[0]
    # Index and MLA compressors run concurrently on different auxiliary streams.
    key = (r, positions.numel(), nreq, id(sm.slot_mapping), torch.cuda.current_stream().cuda_stream)
    if key not in plans:
        hits = (sm.slot_mapping >= 0) & ((positions + 1) % r == 0)
        if ctx.cudagraph_runtime_mode.name == "FULL":
            # Only FULL_DECODE_ONLY is supported, with at most three draft tokens.
            assert positions.numel() <= 4 * nreq
            # At most one emission per request for uniform 1- or 4-token decode.
            rows = torch.nonzero_static(hits, size=nreq, fill_value=-1).flatten()
        else:
            rows = hits.nonzero().flatten()
            # Decode-only workers warm up with masked slots. Exercise the whole
            # pooling, norm, RoPE and insertion path before CUDA graph capture.
            if rows.numel() == 0 and positions.numel() <= 4 * nreq:
                rows = rows.new_full((nreq,), -1)
        ends = torch.where(rows >= 0, positions[rows], r - 1)
        offsets = torch.arange(rows.numel() + 1, dtype=torch.int32, device=positions.device)
        series = 2 if r == 4 else 1
        plans[key] = rows, ends, offsets * (series * r), offsets * series
    return plans[key]


def save(self, raw, positions, rot, sm, km, ctx):
    from quack import rmsnorm
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_compressor_pool import (
        dsv4_compressor_pool,
    )
    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import dsv4_rope

    assert not self.use_fp4_cache
    r = self.compress_ratio
    d = self.head_dim
    assert d in (128, 512)
    series = 2 if r == 4 else 1
    state = self.state_cache.kv_cache
    cache = self._static_forward_context[self.k_cache_prefix].kv_cache
    slots = sm.slot_mapping
    if slots.numel() == 0:
        return
    w = series * d
    assert raw.is_contiguous() and state.stride(1) == 2 * w and sm.block_table.stride(1) == 1
    _save_state[(slots.numel(),)](raw, slots, state, sm.block_size, state.stride(0), 2 * w)
    rows, end, cu_tokens, cu_entries = _emissions(positions[: slots.numel()], r, ctx, sm)
    if rows.numel() == 0:
        return
    kv = torch.empty((rows.numel() * series * r, w), dtype=torch.bfloat16, device=raw.device)
    gate = torch.empty_like(kv)
    _documents[(rows.numel(), series * r)](
        state,
        sm.block_table,
        sm.token_to_req_indices,
        rows,
        end,
        kv,
        gate,
        sm.block_size,
        state.stride(0),
        sm.block_table.stride(0),
        r,
        d,
        w,
    )
    pool = dsv4_compressor_pool(
        kv,
        gate,
        self.ape.bfloat16().float(),  # Match FSDP parameter materialization.
        cu_tokens,
        cu_entries,
        r,
        series,
        rows.numel() * series,
    )
    pool = pool[series - 1 :: series].contiguous()
    x = rmsnorm(pool, self.norm.weight, eps=self.rms_norm_eps)
    x = dsv4_rope(x[None, :, None], rot.cos_sin_cache, end + 1 - r)[0, :, 0].contiguous()
    output_slots = torch.where(rows >= 0, km.slot_mapping[rows], -1)
    _insert[(rows.numel(), 8 if d == 512 else 1)](
        x,
        output_slots,
        cache,
        cache.shape[1],
        cache.stride(0),
        d,
        d == 128 and mqa_logits_use_mx_scales(),
        num_warps=1,
    )


def forward(self, kv_score, positions, rotary_emb):
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    meta = ctx.attn_metadata
    if isinstance(meta, dict):
        save(self, kv_score, positions, rotary_emb, meta[self.state_cache.prefix], meta[self.k_cache_prefix], ctx)


def install():
    from vllm.models.deepseek_v4.compressor import (
        DeepseekCompressor,
        DeepseekV4CompressorKVScoreLinear,
    )
    from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention

    DeepseekV4FlashMLAAttention._o_proj = o_proj
    DeepseekV4CompressorKVScoreLinear.forward = project
    DeepseekCompressor.forward = forward
