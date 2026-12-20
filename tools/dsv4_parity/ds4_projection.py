"""Match trainer projection, pooling, cache rounding and inverse rotation in eager workers."""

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


def save(self, raw, positions, rot, sm, km):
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
    pos = positions[: slots.numel()]
    valid = slots >= 0
    s = slots[valid]
    state[s // sm.block_size, s % sm.block_size] = raw[: slots.numel()][valid].to(state.dtype)
    # Each emitted entry is a self-contained cuDNN document, with an
    # extra window of history only for overlapping C4 entries past the first.
    rows = (valid & ((pos + 1) % r == 0) & (km.slot_mapping >= 0)).nonzero().flatten()
    if rows.numel() == 0:
        return
    end = pos[rows]
    hist = end[:, None] + torch.arange(1 - series * r, 1, device=pos.device)
    req = sm.token_to_req_indices[rows]
    page = sm.block_table[req[:, None], hist.clamp_min(0) // sm.block_size]
    doc = state[page, hist % sm.block_size].bfloat16()
    if series == 2:
        doc[:, :r, :d].masked_fill_((end < r)[:, None, None], 0.0)
        doc[:, :r, 2 * d : 3 * d].masked_fill_((end < r)[:, None, None], -torch.inf)
    kv, gate = doc.flatten(0, 1).chunk(2, dim=-1)
    offsets = torch.arange(rows.numel() + 1, dtype=torch.int32, device=pos.device)
    pool = dsv4_compressor_pool(
        kv.contiguous(),
        gate.contiguous(),
        self.ape.bfloat16().float(),  # Match FSDP parameter materialization.
        offsets * (series * r),
        offsets * series,
        r,
        series,
        rows.numel() * series,
    )
    pool = pool[series - 1 :: series].contiguous()
    x = rmsnorm(pool, self.norm.weight, eps=self.rms_norm_eps)
    x = dsv4_rope(x[None, :, None], rot.cos_sin_cache, end + 1 - r)[0, :, 0].contiguous()
    output_slots = km.slot_mapping[rows].contiguous()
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

    meta = get_forward_context().attn_metadata
    if isinstance(meta, dict):
        save(self, kv_score, positions, rotary_emb, meta[self.state_cache.prefix], meta[self.k_cache_prefix])


def install():
    from vllm.models.deepseek_v4.compressor import (
        DeepseekCompressor,
        DeepseekV4CompressorKVScoreLinear,
    )
    from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention

    DeepseekV4FlashMLAAttention._o_proj = o_proj
    DeepseekV4CompressorKVScoreLinear.forward = project
    DeepseekCompressor.forward = forward
