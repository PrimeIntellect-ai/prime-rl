import pytest
import torch

from prime_rl.configs.trainer import IPOLossConfig
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn


@pytest.mark.parametrize("train_last_token", [False, True])
def test_packed_loss_ignores_nonfinite_masked_logprobs(train_last_token):
    trainer_logprobs = torch.tensor([float("nan"), -float("inf"), -1.0], requires_grad=True)
    loss, _ = compute_loss(
        trainer_logprobs=[trainer_logprobs],
        inference_logprobs=[torch.full((3,), -1.0)],
        ref_logprobs=None,
        advantages=[torch.ones(3)],
        loss_mask=[torch.tensor([False, False, train_last_token])],
        rl_weights=[torch.tensor([0.0, 0.0, 1.0])],
        ce_weights=None,
        ref_kl_weights=None,
        rl_loss_fn=setup_rl_loss_fn(IPOLossConfig()),
        rl_scale=1,
        ce_scale=1,
        ref_kl_scale=1,
    )

    expected = -1.0 if train_last_token else 0.0
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    torch.testing.assert_close(trainer_logprobs.grad, torch.tensor([0.0, 0.0, expected]))
