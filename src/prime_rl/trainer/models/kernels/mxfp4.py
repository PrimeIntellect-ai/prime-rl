"""MXFP4 expert weights as the engines' online MXFP4 MoE quantizes them: blocks of 32 along the last (K) dim, each with
the smallest power-of-two scale s such that |x| / s <= 6 (from the FP32 bits of the block's max, scales >= 2^-126),
and the values rounded to nearest, ties to even, on the E2M1 grid, with +0 for every zero.

`mxfp4_round` returns the decoded values, which are exact in bf16, for the kernels that compute with them;
`mxfp4_quantize` returns the codes and E8M0 scales themselves. `fold_blockwise_fp8` holds the decoded values exactly as
the SM90 FP8 kernels' weights, and `quant_rows_e8m0` casts the activations those kernels read."""

import torch
import triton
import triton.language as tl

MXFP4_BLOCK = 32
_BLOCKS_PER_PROGRAM = 64


@triton.jit
def _mxfp4_kernel(x_ptr, y_ptr, codes_ptr, scales_ptr, num_blocks, WRITE_CODES: tl.constexpr, BLOCKS: tl.constexpr):
    rows = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    in_range = rows < num_blocks
    offsets = rows[:, None].to(tl.int64) * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + offsets, mask=in_range[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    # Biased E8M0 exponent of the smallest s = 2^(e - 127) with amax / s <= 6, at least 1: the exponent of amax / 4,
    # plus one when its mantissa is above 1.5 (the carry of adding 0x7FFFFF - 0x400000 to the FP32 bits)
    bits = amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    e = tl.maximum((bits + 0x7FFFFF - 0x400000) >> 23, 3) - 2
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 2^(127 - e), exact
    scale = (e << 23).to(tl.float32, bitcast=True)  # 2^(e - 127)
    v = x * inv[:, None]
    a = tl.abs(v)
    # Round to nearest on {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to the even code: the midpoints 0.25 (-> 0), 0.75 (-> 1.0),
    # 1.25 (-> 1.0), 1.75 (-> 2), 2.5 (-> 2), 3.5 (-> 4) and 5 (-> 4)
    code = tl.where(
        a <= 0.25,
        0,
        tl.where(
            a < 0.75,
            1,
            tl.where(
                a <= 1.25,
                2,
                tl.where(a < 1.75, 3, tl.where(a <= 2.5, 4, tl.where(a < 3.5, 5, tl.where(a <= 5.0, 6, 7)))),
            ),
        ),
    )
    mag = tl.where(
        code < 4,
        code.to(tl.float32) * 0.5,
        tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0))),
    )
    negative = (v < 0) & (code > 0)
    y = tl.where(negative, -mag, mag) * scale[:, None]
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=in_range[:, None])
    if WRITE_CODES:
        tl.store(codes_ptr + offsets, (code + tl.where(negative, 8, 0)).to(tl.uint8), mask=in_range[:, None])
        tl.store(scales_ptr + rows, e.to(tl.uint8), mask=in_range)


def _run(x: torch.Tensor, write_codes: bool):
    if x.shape[-1] % MXFP4_BLOCK:
        raise ValueError(f"MXFP4 blocks need the last dim to be a multiple of {MXFP4_BLOCK}, got {tuple(x.shape)}")
    x = x.contiguous()
    num_blocks = x.numel() // MXFP4_BLOCK
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    codes = torch.empty(x.shape, dtype=torch.uint8, device=x.device) if write_codes else y
    scales = (
        torch.empty((*x.shape[:-1], x.shape[-1] // MXFP4_BLOCK), dtype=torch.uint8, device=x.device)
        if write_codes
        else y
    )
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    _mxfp4_kernel[grid](x, y, codes, scales, num_blocks, WRITE_CODES=write_codes, BLOCKS=_BLOCKS_PER_PROGRAM)
    return y, codes, scales


def mxfp4_round(x: torch.Tensor) -> torch.Tensor:
    """``x`` (finite) quantized to MXFP4 along its last dim and decoded: bf16, exact."""
    return _run(x, write_codes=False)[0]


def mxfp4_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(codes, scales)``: one uint8 E2M1 code per element (sign in bit 3, never set on a zero) and one biased E8M0
    exponent per 32 elements along the last dim."""
    _, codes, scales = _run(x, write_codes=True)
    return codes, scales


def fold_blockwise_fp8(w: torch.Tensor, transpose: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP4 values ``w`` ``[E, N, K]`` (`mxfp4_round`) in the layout of `deep_gemm.quantize_weight_blockwise_fp8`: E4M3
    with one FP32 scale per 128 x 128 block, here the power of two that puts the block's max at 256 or 384. Every
    value is exact when the block's 32-element MXFP4 scales lie within 14 binades of its largest (smaller values
    round). ``transpose`` returns ``w.transpose(1, 2)`` folded."""
    e, n, k = w.shape
    blocks = w.float().view(e, n // 128, 128, k // 128, 128)
    # MXFP4 maxima are 1 or 1.5 times a power of two 2^(p - 1), p from frexp
    _, exponent = torch.frexp(blocks.abs().amax(dim=(2, 4), keepdim=True))
    scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent - 9)
    values = (blocks / scale).to(torch.float8_e4m3fn).view(e, n, k)
    scale = scale.view(e, n // 128, k // 128)
    if transpose:
        return values.transpose(1, 2).contiguous(), scale.transpose(1, 2).contiguous()
    return values, scale


def quant_rows_e8m0(x: torch.Tensor, block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` ``[T, H]`` as E4M3 per 1 x ``block``, each block scaled by the smallest power of two 2^(e - 127) that
    puts its max at most 448 (from the FP32 bits of the max, ``e >= 1``), rounded to nearest even, zeros as +0:
    ``(values, fp32 scales [T, H / block])``."""
    t, h = x.shape
    blocks = x.float().view(t, h // block, block)
    bits = blocks.abs().amax(dim=2).view(torch.int32)
    e = ((bits + 0x7FFFFF - 0x600000) >> 23).clamp(min=9) - 8
    q = (blocks * ((254 - e) << 23).view(torch.float32).unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    q = q.masked_fill(q == 0x80, 0)
    return q.view(torch.float8_e4m3fn).view(t, h), (e << 23).view(torch.float32)
