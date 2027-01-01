import pytest
import torch

from prime_rl.trainer.models.kernels.mxfp4 import mxfp4_blockwise_fp8, mxfp4_quantize, mxfp4_round, quant_rows_e8m0

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP4 kernels need CUDA")]

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float64 MXFP4: the smallest power-of-two scale (at least 2^-126) that puts the block max at most 6, found by
    search; round to nearest on the E2M1 grid, ties to the even code; +0 for every zero."""
    blocks = x.double().cpu().view(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1)
    exponent = torch.ones_like(amax, dtype=torch.int64)
    while (over := amax / torch.pow(2.0, exponent - 127) > 6).any():
        exponent += over.long()
    scaled = blocks / torch.pow(2.0, exponent - 127.0).unsqueeze(-1)
    distance = (scaled.abs().unsqueeze(-1) - E2M1).abs()
    nearest = distance == distance.min(-1, keepdim=True).values
    codes = torch.arange(8)
    even = torch.where(nearest & (codes % 2 == 0), codes, 99).min(-1).values
    magnitude = torch.where(even < 99, even, torch.where(nearest, codes, 99).min(-1).values)
    sign = (scaled < 0) & (magnitude > 0)
    return (magnitude | sign.long() << 3).to(torch.uint8).view(x.shape), exponent.to(torch.uint8)


def decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = E2M1[(codes & 7).long()] * (1 - 2 * (codes >= 8).double())
    return (values.view(*codes.shape[:-1], -1, 32) * torch.pow(2.0, scales.double() - 127).unsqueeze(-1)).view(
        codes.shape
    )


def test_mxfp4_quantize_matches_float64_reference():
    # Every finite bf16 value alone in a block, and with the block max at 6 * 2^k (and just above) next to ties
    values = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    single = torch.zeros((values.numel(), 32), dtype=torch.bfloat16)
    single[:, 0] = values
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.0, -1e-40, 0.0, 1.0], dtype=torch.float64)
    edge = torch.cat([ties, torch.zeros(20, dtype=torch.float64)])
    edges = torch.stack([torch.cat([edge[:31], torch.tensor([m])]) for m in (6.0, 6.0 * (1 + 2**-7), 3.0, 0.0)])
    edges = torch.cat([edges * 2.0**k for k in (-130, -20, 0, 20, 120)]).bfloat16()
    generator = torch.Generator().manual_seed(0)
    random = torch.randn((256, 2048), generator=generator) * torch.logspace(-30, 30, 256).unsqueeze(1)
    for x in (single, edges, random.bfloat16()):
        codes, scales = mxfp4_quantize(x.cuda())
        expected_codes, expected_scales = reference(x)
        assert torch.equal(scales.cpu(), expected_scales)
        assert torch.equal(codes.cpu(), expected_codes)
        assert torch.equal(mxfp4_round(x.cuda()).cpu(), decode(expected_codes, expected_scales).bfloat16())


def test_mxfp4_blockwise_fp8_is_exact():
    generator = torch.Generator(device="cuda").manual_seed(0)
    # 32-element block scales spread over about 14 binades inside each 128 x 128 block
    weight = torch.randn((4, 256, 512), device="cuda", generator=generator)
    spread = torch.randint(-6, 7, (4, 256, 16, 1), device="cuda", generator=generator)
    weight = (weight * torch.exp2(spread).repeat_interleave(32, 2).flatten(2)).bfloat16()
    values = mxfp4_round(weight).float()
    natural, transposed = mxfp4_blockwise_fp8(weight, transposed=True)
    for (fp8, scale), expected in ((natural, values), (transposed, values.transpose(1, 2))):
        e, n, k = fp8.shape
        decoded = fp8.float().view(e, n // 128, 128, k // 128, 128) * scale.view(e, n // 128, 1, k // 128, 1)
        assert torch.equal(decoded.view(e, n, k), expected)


def test_quant_rows_e8m0_matches_float64_reference():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((333, 512), generator=generator) * torch.logspace(-38, 30, 333).unsqueeze(1)
    x[0] = 0.0
    x[1, :128] = -0.0
    x[2, :128] = 448.0 * 2.0 ** torch.arange(-4, 4).repeat(16)  # block maxima at 448 * 2^k
    x = x.bfloat16()
    q, scales = quant_rows_e8m0(x.cuda())
    blocks = x.double().view(333, 4, 128)
    amax = blocks.abs().amax(-1)
    exponent = torch.ones_like(amax, dtype=torch.int64)
    while (over := amax / torch.pow(2.0, exponent - 127) > 448).any():
        exponent += over.long()
    expected = (
        (blocks / torch.pow(2.0, exponent - 127.0).unsqueeze(-1)).float().to(torch.float8_e4m3fn).view(torch.uint8)
    )
    expected = expected.masked_fill(expected == 0x80, 0).view(333, 512)
    assert torch.equal(scales.cpu(), torch.pow(2.0, exponent - 127.0).float())
    assert torch.equal(q.view(torch.uint8).cpu(), expected)
