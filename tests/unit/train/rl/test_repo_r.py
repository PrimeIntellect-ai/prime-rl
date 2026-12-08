import pytest
import torch

from prime_rl.configs.components.trainer.loss import CustomLossConfig
from prime_rl.trainer.rl.loss import LossInputs, setup_rl_loss_fn


@pytest.mark.parametrize(
    ("zeta", "expected_advantages"),
    [(0.025, [1.1, -0.9, 0.0, 0.0]), (-0.025, [0.9, -1.1, 0.0, -2.25]), (0.0, [1.0, -1.0, 0.0, -1.0])],
)
def test_repo_r_weighted_loss_and_stop_gradient(zeta, expected_advantages):
    logp = torch.tensor([-4.0, -4.0, -4.0, -50.0, -float("inf")], requires_grad=True)
    weights = torch.tensor([0.5, 2.0, 1.0, 1.0, 0.0])
    rl_loss = setup_rl_loss_fn(
        CustomLossConfig(type="custom", import_path="prime_rl.trainer.rl.repo_r.repo_r_loss", kwargs={"zeta": zeta})
    )
    inputs = LossInputs(
        trainer_logprobs=logp,
        inference_logprobs=logp.detach(),
        ref_logprobs=None,
        advantages=torch.tensor([1.0, -1.0, 0.0, -1.0, float("nan")]),
        loss_mask=torch.tensor([True, True, True, True, False]),
        loss_weights=weights,
    )

    loss = rl_loss.loss(inputs).loss
    loss.backward()

    expected_gradient = torch.tensor([-value for value in expected_advantages] + [0.0]) * weights
    torch.testing.assert_close(loss, expected_gradient.sum())
    torch.testing.assert_close(logp.grad, expected_gradient)


def test_repo_r_uses_the_clipped_surrogate():
    logp = torch.tensor([-1.0], requires_grad=True)
    inputs = LossInputs(logp, torch.tensor([-2.0]), None, torch.ones(1), torch.ones(1, dtype=torch.bool))
    config = CustomLossConfig(type="custom", import_path="prime_rl.trainer.rl.repo_r.repo_r_loss")
    loss = setup_rl_loss_fn(config).loss(inputs).loss
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-1.2 * 1.01))
    torch.testing.assert_close(logp.grad, torch.zeros_like(logp))
