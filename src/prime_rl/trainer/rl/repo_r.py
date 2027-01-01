"""Fixed-coefficient REPO-R with the clipped PPO surrogate."""

import math

import torch

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def repo_r_loss(inputs: LossInputs, zeta: float = 0.01, clip_eps: float = 0.2) -> LossOutputs:
    """Rescale token advantages as in Appendix D.2 of arXiv:2603.11682."""
    if not math.isfinite(zeta) or abs(zeta) > 0.05:
        raise ValueError("zeta must be finite and in [-0.05, 0.05]")
    if not 0.0 <= clip_eps < 1.0:
        raise ValueError("clip_eps must be in [0, 1)")

    mask = inputs.loss_mask
    logp = inputs.trainer_logprobs[mask]
    advantages = inputs.advantages[mask].detach()
    if zeta:
        # Rescaling is a stop-gradient operation. Non-finite log-probs
        # contribute no surprisal to the correction.
        sampled_logp = logp.detach().to(torch.promote_types(logp.dtype, torch.float32))
        sampled_logp = torch.where(torch.isfinite(sampled_logp), sampled_logp.clamp_max(0), 0.0)
        scale = (1 - zeta * advantages.sign() * sampled_logp).clamp_min(0)
        advantages = advantages * scale

    log_ratio = (logp - inputs.inference_logprobs[mask]).clamp(-20, 20)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages)
    if inputs.loss_weights is not None:
        loss = loss * inputs.loss_weights[mask]
    return LossOutputs(loss=loss.sum(), metrics={})
