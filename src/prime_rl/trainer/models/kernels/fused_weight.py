"""Direct MXFP8 casts for contiguous SM100 Mega MoE expert weights."""

import torch
import triton
import triton.language as tl

from prime_rl.trainer.models.kernels.fp8_utils import _amax, _fp8_scale_floored


@triton.jit
def _sf_index(i):
    # Map a logical row into the layout consumed by UTCCP.
    return i // 128 * 128 + (i % 32) * 4 + (i % 128) // 32


@triton.jit
def _fused_weight(
    X,
    R,
    C,
    SR,
    SC,
    N: tl.constexpr,
    GATE: tl.constexpr,
):
    # One 32x128 tile per CTA. For gate/up, apply the 8-row weave before
    # either reduction so both use the same groups as the two-pass kernel.
    tile = tl.program_id(0)
    expert = tl.program_id(1)
    ro = tile // (N // 128) * 32
    co = tile % (N // 128) * 128
    r = ro + tl.arange(0, 32)
    c = co + tl.arange(0, 128)
    src = r
    if GATE:
        src = r // 16 * 8 + r % 8 + (r // 8 % 2) * 2048
    base = expert.to(tl.int64) * 4096 * N
    x = tl.load(X + base + src[:, None] * N + c[None, :]).to(tl.float32)
    idx = base + r[:, None] * N + c[None, :]
    a = tl.reshape(x, (32, 4, 32))
    s = _fp8_scale_floored(_amax(a, 2), True, 1.0e-10)
    y = tl.clamp(a * (1.0 / s[:, :, None]), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(R + idx, tl.reshape(y, (32, 128)).to(tl.float8e4nv))
    bits = s.to(tl.int32, bitcast=True) >> 23
    packed = tl.sum(bits << (tl.arange(0, 4)[None, :] * 8), 1)
    tl.store(SR + base // 128 + co // 128 * 4096 + _sf_index(r), packed)
    maximum = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-10)
    v = tl.exp2(tl.ceil(tl.log2(tl.math.div_rn(maximum, 448.0))))
    z = tl.clamp(tl.math.div_rn(x, v[None, :]), -448.0, 448.0)
    tl.store(C + idx, z.to(tl.float8e4nv))
    # Each CTA owns one byte of the four-byte scale pack for its columns.
    exp = v.to(tl.int32, bitcast=True) >> 23
    ptr = SC.to(tl.pointer_type(tl.uint8))
    tl.store(
        ptr + base // 32 + ro // 128 * N * 4 + _sf_index(c) * 4 + (ro % 128) // 32,
        exp,
    )


def supported(w: torch.Tensor, gate: bool) -> bool:
    return (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and w.ndim == 3
        and w.is_contiguous()
        and w.shape[1:] == (4096, 4096 if gate else 2048)
        and 0 < w.shape[0] <= 32
        and torch.cuda.get_device_capability(w.device) == (10, 0)
    )


def prepare(w: torch.Tensor, gate: bool):
    """Produce both operand layouts and their contiguous packed scale buffers for FSDP."""
    e, m, n = w.shape
    row = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    col = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    rs = torch.empty((e, n // 128, m), device=w.device, dtype=torch.int32)
    cs = torch.empty((e, m // 128, n), device=w.device, dtype=torch.int32)
    with torch.cuda.device(w.device):
        _fused_weight[(m // 32 * (n // 128), e)](w, row, col, rs, cs, n, gate, num_warps=2)
    return row, rs, col, cs
