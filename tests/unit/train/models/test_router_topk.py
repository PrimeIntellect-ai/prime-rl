import pytest
import torch

from prime_rl.trainer.models.kernels.router_topk import router_topk


@pytest.mark.parametrize("by_warp", [False, True])
def test_router_topk_cpu_matches_torch_topk(by_warp):
    generator = torch.Generator().manual_seed(0)
    rows, experts, k = 32, 64, 9
    ranks = torch.rand(rows, experts, generator=generator).argsort(dim=1).float()
    x = ranks * torch.rand(rows, 1, generator=generator).add(0.5) - experts / 2
    values, indices = router_topk(x, k, by_warp)
    expected_values, expected_indices = torch.topk(x, k, dim=1)
    assert torch.equal(values, expected_values)
    assert torch.equal(indices, expected_indices)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("experts", [64, 256, 384])
@pytest.mark.parametrize("by_warp", [False, True])
def test_router_topk_matches_torch_topk(experts, by_warp):
    """Per row, distinct values (a random permutation, scaled per row), so the indices are unique; 1000 rows is not a
    multiple of the kernel's row block."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, k = 1000, 9
    ranks = torch.rand(rows, experts, device="cuda", generator=generator).argsort(dim=1).float()
    x = ranks * torch.rand(rows, 1, device="cuda", generator=generator).add(0.5) - experts / 2
    values, indices = router_topk(x, k, by_warp)
    expected_values, expected_indices = torch.topk(x, k, dim=1)
    assert torch.equal(values, expected_values)
    assert torch.equal(indices, expected_indices)
