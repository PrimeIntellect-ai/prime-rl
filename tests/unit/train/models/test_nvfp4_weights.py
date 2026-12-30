import pytest
import torch

from prime_rl.trainer.models.layers.nvfp4_weights import quantize_weights

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="NVFP4 weight quantization needs Blackwell (SM100)",
    ),
]


@pytest.mark.parametrize(
    ("shape", "dtype", "transpose"),
    [
        ((1, 256, 128), torch.bfloat16, False),
        ((3, 128, 7168), torch.bfloat16, False),
        ((32, 256, 2048), torch.bfloat16, False),
        pytest.param((3, 256, 128), torch.bfloat16, True, id="noncontiguous"),
        pytest.param((3, 256, 128), torch.float32, False, id="fp32"),
    ],
)
def test_quantize_weights_matches_vllm_bitwise(shape, dtype, transpose):
    from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_moe_weight_to_nvfp4

    generator = torch.Generator(device="cuda").manual_seed(0)
    experts, n, k = shape
    weight = torch.randn((experts, k, n) if transpose else shape, device="cuda", dtype=dtype, generator=generator)
    if transpose:
        weight = weight.transpose(1, 2)
    if experts > 1:
        weight[0].zero_()
        weight[1].mul_(1e4)

    expected = _quantize_moe_weight_to_nvfp4(weight.bfloat16())
    actual = quantize_weights(weight)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
