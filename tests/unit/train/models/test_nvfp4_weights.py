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


@pytest.mark.parametrize("shape", [(1, 256, 128), (3, 128, 7168), (32, 256, 2048)])
def test_quantize_weights_matches_vllm_bitwise(shape):
    from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_moe_weight_to_nvfp4

    weight = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    if shape[0] > 1:
        weight[0].zero_()
        weight[1].mul_(1e4)

    expected = _quantize_moe_weight_to_nvfp4(weight)
    actual = quantize_weights(weight)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
