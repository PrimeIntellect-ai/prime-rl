import pytest
import torch

from prime_rl.trainer.optim.muon import Muon

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
SHAPES = [(16, 8), (8,), (3, 4, 5), (1,)]
LR, BETAS, WEIGHT_DECAY, EPS = 0.02, (0.9, 0.95), 0.1, 1e-8


def _params(device: str) -> list[torch.nn.Parameter]:
    generator = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter(torch.randn(shape, generator=generator).to(device)) for shape in SHAPES]


def _muon(params: list[torch.nn.Parameter]) -> Muon:
    return Muon([dict(params=params, algorithm="adamw")], lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY, epsilon=EPS)


def _torch_adamw(params: list[torch.nn.Parameter]) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY, eps=EPS, fused=True)


def _step(optimizers: list[torch.optim.Optimizer], seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    grads = [torch.randn(shape, generator=generator) for shape in SHAPES]
    for optimizer in optimizers:
        for param, grad in zip(optimizer.param_groups[0]["params"], grads):
            param.grad = grad.to(param.device)
        optimizer.step()


def _assert_bitwise_equal(muon: Muon, torch_adamw: torch.optim.AdamW) -> None:
    for param, reference in zip(muon.param_groups[0]["params"], torch_adamw.param_groups[0]["params"]):
        state, reference_state = muon.state[param], torch_adamw.state[reference]
        assert torch.equal(param, reference)
        assert torch.equal(state["momentum"], reference_state["exp_avg"])
        assert torch.equal(state["variance"], reference_state["exp_avg_sq"])


@pytest.mark.parametrize("device", DEVICES)
def test_adamw_group_matches_torch_fused_adamw_bitwise(device):
    muon, torch_adamw = _muon(_params(device)), _torch_adamw(_params(device))
    for seed in range(4):
        _step([muon, torch_adamw], seed)
        _assert_bitwise_equal(muon, torch_adamw)
    assert muon.param_groups[0]["step"] == 4
    assert all(torch_adamw.state[p]["step"].item() == 4 for p in torch_adamw.param_groups[0]["params"])


@pytest.mark.parametrize("device", DEVICES)
def test_existing_state_dict_loads_and_steps_like_torch_fused_adamw(device):
    muon, torch_adamw = _muon(_params(device)), _torch_adamw(_params(device))
    _step([muon, torch_adamw], seed=0)

    generator = torch.Generator().manual_seed(1)
    momentums = [torch.randn(shape, generator=generator).to(device) for shape in SHAPES]
    variances = [torch.rand(shape, generator=generator).to(device) for shape in SHAPES]
    muon_state = muon.state_dict()
    muon_state["state"] = {
        index: {"momentum": momentum.clone(), "variance": variance.clone()}
        for index, (momentum, variance) in enumerate(zip(momentums, variances))
    }
    muon_state["param_groups"][0]["step"] = 7
    muon.load_state_dict(muon_state)
    torch_state = torch_adamw.state_dict()
    torch_state["state"] = {
        index: {"exp_avg": momentum.clone(), "exp_avg_sq": variance.clone(), "step": torch.tensor(7.0)}
        for index, (momentum, variance) in enumerate(zip(momentums, variances))
    }
    torch_adamw.load_state_dict(torch_state)

    for seed in range(2, 4):
        _step([muon, torch_adamw], seed)
        _assert_bitwise_equal(muon, torch_adamw)
    saved = muon.state_dict()
    assert saved["param_groups"][0]["step"] == 9
    assert all(set(state) == {"momentum", "variance"} for state in saved["state"].values())
