"""MXFP4 expert weights as vLLM's online MXFP4 MoE quantizes them (`mxfp4_quantize`): blocks of 32 along the last (K)
dim, each with the scale 2^(r - 2), r the exponent of the block's max rounded to one mantissa bit (from its FP32 bits,
scales >= 2^-127), and the values rounded to nearest, ties to even, on the E2M1 grid (saturating at 6), with +0 for
every zero (vLLM keeps the sign of a negative that rounds to 0; the decoded values are the same).

`mxfp4_round` returns the decoded values, which are exact in bf16, for the kernels that compute with them, and
`mxfp4_quantize` the codes and E8M0 scales themselves. `mxfp4_blockwise_fp8` holds the decoded values exactly as the
SM90 FP8 kernels' weights, and `quant_rows_e8m0` casts the activations those kernels read."""

import torch
import triton
import triton.language as tl

MXFP4_BLOCK = 32
_BLOCKS_PER_PROGRAM = 64


@triton.jit
def _quantize_blocks(x):
    """``x`` ``[R, 32]`` FP32, one MXFP4 block per row: ``(decoded values, codes, biased E8M0 exponents)``."""
    amax = tl.max(tl.abs(x), axis=1)
    # s = 2^(e - 127): e the biased exponent of amax / 4, plus one when amax's mantissa is at least 1.75 (the carry of
    # adding 0x200000 to its FP32 bits), at least 0; amax / s < 7. A max that rounds past FP32's range takes e = 254, as
    # vLLM's clamp gives it, and the subnormal inverse 2^-127
    r = ((amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF) + 0x200000) >> 23
    e = tl.where(r >= 255, 254, tl.maximum(r - 2, 0))
    inv = tl.where(e == 254, 5.877471754111438e-39, ((254 - e) << 23).to(tl.float32, bitcast=True))
    v = x * inv[:, None]  # x / s, exact
    a = tl.abs(v)
    # Nearest of {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to the even code, above 6 saturating: one step per midpoint passed
    # (0.25, 1.25, 2.5 and 5 round down, 0.75, 1.75 and 3.5 up)
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    magnitude = tl.where(code < 4, code.to(tl.float32) * 0.5, (code - 2 + (code == 7).to(tl.int32)).to(tl.float32))
    negative = (v < 0) & (code > 0)
    # 2^(e - 127); e = 0 is the subnormal 2^-127
    scale = tl.where(e == 0, 5.877471754111438e-39, (e << 23).to(tl.float32, bitcast=True))
    decoded = tl.where(negative, -magnitude, magnitude) * scale[:, None]
    return decoded, code + tl.where(negative, 8, 0), e


@triton.jit
def _mxfp4_kernel(x_ptr, y_ptr, codes_ptr, scales_ptr, num_blocks, WRITE_CODES: tl.constexpr, BLOCKS: tl.constexpr):
    rows = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    in_range = rows < num_blocks
    offsets = rows[:, None].to(tl.int64) * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + offsets, mask=in_range[:, None], other=0.0).to(tl.float32)
    decoded, codes, e = _quantize_blocks(x)
    tl.store(y_ptr + offsets, decoded.to(y_ptr.dtype.element_ty), mask=in_range[:, None])
    if WRITE_CODES:
        tl.store(codes_ptr + offsets, codes.to(tl.uint8), mask=in_range[:, None])
        tl.store(scales_ptr + rows, e.to(tl.uint8), mask=in_range)


@triton.jit
def _mxfp4_blockwise_fp8_kernel(
    w_ptr, q_ptr, s_ptr, qt_ptr, st_ptr, N, K, NATURAL: tl.constexpr, TRANSPOSED: tl.constexpr
):
    expert, n_tile, k_tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = n_tile * 128 + tl.arange(0, 128)
    cols = k_tile * 128 + tl.arange(0, 128)
    base = expert.to(tl.int64) * N * K
    w = tl.load(w_ptr + base + rows[:, None] * K + cols[None, :]).to(tl.float32)
    decoded, _, _ = _quantize_blocks(tl.reshape(w, (512, 32)))
    decoded = tl.reshape(decoded, (128, 128))
    # The tile max is 1 or 1.5 times 2^(p - 127) (p its biased exponent): the scale 2^(p - 8 - 127) puts it at 256 or
    # 384, and every value whose 32-block scale is within 14 binades of the largest stays exact in E4M3
    p = (tl.max(tl.max(tl.abs(decoded), axis=1), axis=0).to(tl.int32, bitcast=True) >> 23) & 0xFF
    s = tl.maximum(p - 8, 1)
    q = (decoded * ((254 - s) << 23).to(tl.float32, bitcast=True)).to(tl.float8e4nv)
    scale = (s << 23).to(tl.float32, bitcast=True)
    n_tiles, k_tiles = N // 128, K // 128
    if NATURAL:
        tl.store(q_ptr + base + rows[:, None] * K + cols[None, :], q)
        tl.store(s_ptr + (expert * n_tiles + n_tile) * k_tiles + k_tile, scale)
    if TRANSPOSED:
        tl.store(qt_ptr + base + rows[:, None] + cols[None, :] * N, q)
        tl.store(st_ptr + (expert * k_tiles + k_tile) * n_tiles + n_tile, scale)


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


def mxfp4_blockwise_fp8(w: torch.Tensor, natural: bool = True, transposed: bool = False):
    """``w`` ``[E, N, K]`` quantized to MXFP4 along K, in the layout of `deep_gemm.quantize_weight_blockwise_fp8`: E4M3
    ``[E, N, K]`` with one power-of-two FP32 scale per 128 x 128 block (``[E, N / 128, K / 128]``), exact for every
    value whose 32-element scale is within 14 binades of the block's largest. ``(natural, transposed)``, each
    ``(values, scales)`` or None: ``transposed`` is ``w.transpose(1, 2)``'s (``[E, K, N]``, ``[E, K / 128, N / 128]``)."""
    e, n, k = w.shape
    if n % 128 or k % 128:
        raise ValueError(f"128 x 128 blocks need both weight dims to be multiples of 128, got {tuple(w.shape)}")
    w = w.to(torch.bfloat16).contiguous()
    fp8, fp32 = torch.float8_e4m3fn, torch.float32
    q = torch.empty((e, n, k), dtype=fp8, device=w.device)
    s = torch.empty((e, n // 128, k // 128), dtype=fp32, device=w.device)
    qt = torch.empty((e, k, n), dtype=fp8, device=w.device) if transposed else q
    st = torch.empty((e, k // 128, n // 128), dtype=fp32, device=w.device) if transposed else s
    _mxfp4_blockwise_fp8_kernel[(e, n // 128, k // 128)](
        w, q, s, qt, st, n, k, NATURAL=natural, TRANSPOSED=transposed, num_warps=8
    )
    return (q, s) if natural else None, (qt, st) if transposed else None


@triton.jit
def _e8m0_rows_kernel(x_ptr, q_ptr, s_ptr, T, H, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_range = rows < T
    offsets = rows[:, None].to(tl.int64) * H + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=in_range[:, None], other=0.0).to(tl.float32)
    # The smallest 2^(e - 127) >= amax / 448, e >= 1: the exponent of amax / 256, plus one when its mantissa is above
    # 1.75 (the carry of adding 0x7FFFFF - 0x600000 to the FP32 bits)
    bits = tl.max(tl.abs(x), axis=1).to(tl.int32, bitcast=True)
    e = tl.maximum((bits + 0x7FFFFF - 0x600000) >> 23, 9) - 8
    q = (x * ((254 - e) << 23).to(tl.float32, bitcast=True)[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(q_ptr + offsets, tl.where(q == 0x80, 0, q), mask=in_range[:, None])
    tl.store(s_ptr + rows * (H // BLOCK) + tl.program_id(1), (e << 23).to(tl.float32, bitcast=True), mask=in_range)


def quant_rows_e8m0(
    x: torch.Tensor, out: tuple[torch.Tensor, torch.Tensor] | None = None, block: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` ``[T, H]`` as E4M3 per 1 x ``block``, each block scaled by the smallest power of two 2^(e - 127) that
    puts its max at most 448 (from the FP32 bits of the max, ``e >= 1``), rounded to nearest even, zeros as +0:
    ``(values, fp32 scales [T, H / block])``, written into ``out`` when given."""
    t, h = x.shape
    q, s = (
        out
        if out is not None
        else (
            torch.empty((t, h), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((t, h // block), dtype=torch.float32, device=x.device),
        )
    )
    rows = 32
    _e8m0_rows_kernel[(triton.cdiv(t, rows), h // block)](
        x.contiguous(), q.view(torch.uint8), s, t, h, ROWS=rows, BLOCK=block, num_warps=4
    )
    return q, s
