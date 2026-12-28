import pytest
import torch

from prime_rl.trainer.models.kernels.nvfp4_to_mxfp8 import nvfp4_to_mxfp8_columns

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
        reason="nvfp4_to_mxfp8 uses Triton fp8e4nv (e4m3), which needs Ada (SM89) or newer",
    ),
]


def _make_valid_nvfp4_inputs(batch: int = 2, rows: int = 64, cols: int = 128):
    # Packed E2M1 nibbles 0x22 -> +1.0 in both low and high nibbles.
    packed = torch.full((batch, rows, cols // 2), 0x22, dtype=torch.uint8, device="cuda")
    block_scales = torch.ones((batch, rows, cols // 16), dtype=torch.float8_e4m3fn, device="cuda")
    row_scales = torch.full((batch, rows), 0.5, dtype=torch.float32, device="cuda")
    return packed, block_scales, row_scales


def _reference_mxfp8_columns(block_scales: torch.Tensor, row_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference for packed=0x22 (all E2M1 values = +1.0), matching the kernel's finite RCEIL path."""
    x = block_scales.float().repeat_interleave(16, dim=-1) * row_scales[..., None]
    x = x.transpose(1, 2).contiguous()  # (batch, cols, rows)
    b, c, r = x.shape
    groups = x.view(b, c, r // 32, 32)
    amax = groups.abs().amax(-1)
    # Tensor divisor forces IEEE div_rn instead of CUDA scalar reciprocal multiply.
    descale = amax / torch.full_like(amax, 448.0)
    bits = descale.view(torch.int32)
    exponent_field = (bits >> 23) & 0xFF
    ceil_log2 = exponent_field - 127 + ((bits & 0x7FFFFF) != 0).int()
    biased = torch.where(exponent_field == 0, 0, torch.clamp(ceil_log2, max=127) + 127)
    reciprocal = torch.where(biased == 0, torch.ones_like(descale), ((254 - biased) << 23).view(torch.float32))
    scaled = (groups * reciprocal[..., None]).clamp(-448.0, 448.0).view(b, c, r)
    return scaled.to(torch.float8_e4m3fn), biased.to(torch.uint8)


@pytest.mark.parametrize(
    "rows_slice,bad_value",
    [
        (5, float("nan")),
        (slice(0, 32), float("nan")),
        (5, float("inf")),
        (5, float("-inf")),
    ],
    ids=["single_nan", "all_nan", "pos_inf", "neg_inf"],
)
def test_nvfp4_to_mxfp8_propagates_nonfinite_row_scale(rows_slice, bad_value):
    """A non-finite row scale makes every 32-element column group sharing that row produce NaN data and E8M0 NaN
    scales (0xFF), including zero-valued sibling rows and 0.0 * Inf entries, leaving other groups unchanged."""
    packed, block_scales, row_scales = _make_valid_nvfp4_inputs()
    # Exercise 0.0 sibling rows inside the poisoned block and 0.0 * Inf on row 5, col 0.
    row_scales[0, 6] = 0.0
    packed[0, 5, 0] = 0x20
    ref_data, ref_scales = nvfp4_to_mxfp8_columns(packed, block_scales, row_scales)

    bad_row_scales = row_scales.clone()
    bad_row_scales[0, rows_slice] = bad_value  # batch 0, row block 0 (rows 0..31)
    data, scales = nvfp4_to_mxfp8_columns(packed, block_scales, bad_row_scales)

    assert data[0, :, :32].float().isnan().all()
    assert (scales.view(torch.uint8)[0, :, 0] == 0xFF).all()

    assert torch.equal(data.view(torch.uint8)[0, :, 32:], ref_data.view(torch.uint8)[0, :, 32:])
    assert torch.equal(scales.view(torch.uint8)[0, :, 1:], ref_scales.view(torch.uint8)[0, :, 1:])
    assert torch.equal(data.view(torch.uint8)[1:], ref_data.view(torch.uint8)[1:])
    assert torch.equal(scales.view(torch.uint8)[1:], ref_scales.view(torch.uint8)[1:])


def test_nvfp4_to_mxfp8_broadcast_row_scale_isolation():
    """Broadcast row scales with stride(1) == 0 (the dgrad expert_scales pattern) isolate NaN to the poisoned expert."""
    packed, block_scales, _ = _make_valid_nvfp4_inputs(batch=2, rows=64, cols=128)
    expert_scales = torch.tensor([0.5, 0.5], dtype=torch.float32, device="cuda")
    ref_row_scales = expert_scales.unsqueeze(-1).expand(2, 64)
    assert ref_row_scales.stride(1) == 0
    ref_data, ref_scales = nvfp4_to_mxfp8_columns(packed, block_scales, ref_row_scales)

    bad_expert_scales = torch.tensor([float("nan"), 0.5], dtype=torch.float32, device="cuda")
    bad_row_scales = bad_expert_scales.unsqueeze(-1).expand(2, 64)
    data, scales = nvfp4_to_mxfp8_columns(packed, block_scales, bad_row_scales)

    assert data[0].float().isnan().all()
    assert (scales.view(torch.uint8)[0] == 0xFF).all()
    assert torch.equal(data.view(torch.uint8)[1], ref_data.view(torch.uint8)[1])
    assert torch.equal(scales.view(torch.uint8)[1], ref_scales.view(torch.uint8)[1])


def test_nvfp4_to_mxfp8_propagates_nan_block_scale():
    """A single NaN E4M3 block scale poisons only the 16 columns x 32 rows sharing that scale block."""
    packed, block_scales, row_scales = _make_valid_nvfp4_inputs()
    ref_data, ref_scales = nvfp4_to_mxfp8_columns(packed, block_scales, row_scales)

    bad_block_scales = block_scales.clone()
    bad_block_scales[1, 35, 2] = float("nan")  # batch 1, row block 1 (rows 32..63), cols 32..47
    data, scales = nvfp4_to_mxfp8_columns(packed, bad_block_scales, row_scales)

    affected_data = torch.zeros_like(data, dtype=torch.bool)
    affected_data[1, 32:48, 32:64] = True
    affected_scales = torch.zeros_like(scales.view(torch.uint8), dtype=torch.bool)
    affected_scales[1, 32:48, 1] = True

    assert data[affected_data].float().isnan().all()
    assert (scales.view(torch.uint8)[affected_scales] == 0xFF).all()
    assert torch.equal(data.view(torch.uint8)[~affected_data], ref_data.view(torch.uint8)[~affected_data])
    assert torch.equal(scales.view(torch.uint8)[~affected_scales], ref_scales.view(torch.uint8)[~affected_scales])


def test_nvfp4_to_mxfp8_single_column_finite_overflow_isolation():
    """Finite inputs whose dequantized product overflows FP32 poison only that single 32-row column group."""
    packed, block_scales, row_scales = _make_valid_nvfp4_inputs()
    row_scales[0, 5] = torch.finfo(torch.float32).max
    ref_data, ref_scales = nvfp4_to_mxfp8_columns(packed, block_scales, row_scales)

    overflow_packed = packed.clone()
    # Low nibble 0x4 -> +2.0 (overflows with FLT_MAX); high nibble 0x2 -> +1.0 (stays finite).
    overflow_packed[0, 5, 0] = 0x24
    data, scales = nvfp4_to_mxfp8_columns(overflow_packed, block_scales, row_scales)

    affected_data = torch.zeros_like(data, dtype=torch.bool)
    affected_data[0, 0, :32] = True
    affected_scales = torch.zeros_like(scales.view(torch.uint8), dtype=torch.bool)
    affected_scales[0, 0, 0] = True

    assert data[affected_data].float().isnan().all()
    assert (scales.view(torch.uint8)[affected_scales] == 0xFF).all()
    assert torch.equal(data.view(torch.uint8)[~affected_data], ref_data.view(torch.uint8)[~affected_data])
    assert torch.equal(scales.view(torch.uint8)[~affected_scales], ref_scales.view(torch.uint8)[~affected_scales])


@pytest.mark.parametrize(
    "row_scale,expected_scale_byte,expected_data_byte",
    [
        (0.0, 0, 0x00),
        (448.0, 127, 0x7E),
        (449.0, 128, 0x76),
        (-448.0, 127, 0xFE),
        (torch.finfo(torch.float32).max, 247, 0x78),
        (336.0 * 2.0**-126, 0, 0x00),  # subnormal descale maps to scale byte 0
    ],
    ids=["zero", "exact_448", "ceil_449_rtne", "neg_448", "flt_max", "subnormal_descale"],
)
def test_nvfp4_to_mxfp8_exact_finite_bytes(row_scale, expected_scale_byte, expected_data_byte):
    """Independently derived expected E8M0 and E4M3FN bytes, dtypes, and shapes for constant finite groups."""
    packed, block_scales, row_scales = _make_valid_nvfp4_inputs(batch=1, rows=32, cols=64)
    row_scales.fill_(row_scale)
    data, scales = nvfp4_to_mxfp8_columns(packed, block_scales, row_scales)

    assert data.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float8_e8m0fnu
    assert data.shape == (1, 64, 32)
    assert scales.shape == (1, 64, 1)
    assert (scales.view(torch.uint8) == expected_scale_byte).all()
    assert (data.view(torch.uint8) == expected_data_byte).all()


def test_nvfp4_to_mxfp8_matches_rceil_reference_on_random_finite_inputs():
    """Random finite blocks spanning zero, small (<127), and large (>127) E8M0 scales match the torch reference."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    batch, rows, cols = 4, 128, 256
    packed = torch.full((batch, rows, cols // 2), 0x22, dtype=torch.uint8, device="cuda")
    block_scales = (torch.rand((batch, rows, cols // 16), generator=gen, device="cuda") * 8 + 0.0625).to(
        torch.float8_e4m3fn
    )
    # Draw one coarse power-of-2 exponent per 32-row block plus small intra-block jitter so blocks cover
    # biased == 0, biased < 127, and biased > 127 with mostly non-zero E4M3 values. Quantize mantissas to
    # E4M3 (4-bit significand) so block_scale * row_scale has <= 8 significand bits (exact through FP16 on SM89).
    block_exp = torch.randint(-50, 51, (batch, rows // 32, 1), generator=gen, device="cuda")
    row_jitter = torch.randint(-3, 4, (batch, rows // 32, 32), generator=gen, device="cuda")
    magnitude = torch.pow(2.0, (block_exp + row_jitter).reshape(batch, rows).float())
    mantissa = (
        (torch.randn((batch, rows), generator=gen, device="cuda") * 4.0)
        .clamp(-32.0, 32.0)
        .to(torch.float8_e4m3fn)
        .float()
    )
    row_scales = mantissa * magnitude
    row_scales[0, :32] = 0.0  # full zero block -> biased == 0
    row_scales[:, ::11] = 0.0  # scattered zero rows

    data, scales = nvfp4_to_mxfp8_columns(packed, block_scales, row_scales)
    ref_data, ref_scales = _reference_mxfp8_columns(block_scales, row_scales)

    assert (ref_scales == 0).any()
    assert ((ref_scales > 0) & (ref_scales < 127)).any()
    assert (ref_scales > 127).any()
    assert (ref_data.float() != 0.0).float().mean() > 0.5
    assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), ref_scales)
