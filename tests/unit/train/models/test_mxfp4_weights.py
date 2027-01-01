import pytest
import torch

from prime_rl.trainer.models.kernels.mxfp4 import mxfp4_blockwise_fp8, mxfp4_quantize, mxfp4_round, quant_rows_e8m0

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP4 kernels need CUDA")]

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float64 MXFP4: scale 2^(r - 2), r the exponent of the block max rounded to one mantissa bit (up from 1.75),
    biased exponent clamped to [0, 254]; round to nearest on the E2M1 grid, ties to the even code, saturating at 6; +0
    for every zero."""
    blocks = x.double().cpu().view(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1)
    mantissa, exponent = torch.frexp(amax)  # amax = mantissa * 2^exponent, mantissa in [0.5, 1)
    rounded = exponent - 1 + (mantissa >= 0.875).long()
    # A max that rounds past the largest exponent (from 1.75 x 2^127) takes 254, as vLLM's clamp gives it
    biased = torch.where(rounded >= 128, 254, torch.where(amax >= 2.0**-126, rounded - 2 + 127, 0).clamp(0, 254))
    scaled = blocks / torch.pow(2.0, biased - 127.0).unsqueeze(-1)
    distance = (scaled.abs().clamp(max=6).unsqueeze(-1) - E2M1).abs()
    nearest = distance == distance.min(-1, keepdim=True).values
    codes = torch.arange(8)
    even = torch.where(nearest & (codes % 2 == 0), codes, 99).min(-1).values
    magnitude = torch.where(even < 99, even, torch.where(nearest, codes, 99).min(-1).values)
    sign = (scaled < 0) & (magnitude > 0)
    return (magnitude | sign.long() << 3).to(torch.uint8).view(x.shape), biased.to(torch.uint8)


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
    edges = torch.cat([edges * 2.0**k for k in (-135, -130, -127, -125, -20, 0, 20, 120)]).bfloat16()
    generator = torch.Generator().manual_seed(0)
    random = torch.randn((256, 2048), generator=generator) * torch.logspace(-30, 30, 256).unsqueeze(1)
    for x in (single, edges, random.bfloat16()):
        codes, scales = mxfp4_quantize(x.cuda())
        expected_codes, expected_scales = reference(x)
        assert torch.equal(scales.cpu(), expected_scales)
        assert torch.equal(codes.cpu(), expected_codes)
        assert torch.equal(mxfp4_round(x.cuda()).cpu(), decode(expected_codes, expected_scales).bfloat16())


def test_mxfp4_quantize_matches_vllm():
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import mxfp4_quantize as vllm_mxfp4_quantize

    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = (
        torch.randn((4, 256, 2048), device="cuda", generator=generator)
        * torch.logspace(-3, 3, 256, device="cuda")[:, None]
    )
    weight = weight.bfloat16()
    # Blocks whose max rounds past FP32's largest exponent
    weight[0, :4, :32] = torch.tensor([1.5, 1.75, 1.875, 1.9921875], device="cuda")[:, None] * 2.0**127
    codes, scales = mxfp4_quantize(weight)
    for expert in range(weight.shape[0]):
        packed, expected_scales = vllm_mxfp4_quantize(weight[expert].contiguous())
        expected = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
        assert torch.equal(scales[expert], expected_scales.view(scales[expert].shape))
        # vLLM keeps the sign of a negative that rounds to 0 (0x8); the trainer writes +0 (0x0)
        assert torch.equal(codes[expert], expected.masked_fill(expected == 0x8, 0))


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
