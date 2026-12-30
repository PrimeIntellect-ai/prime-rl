from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantage

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead


class MaxRLAlgorithm(Algorithm):
    """Maximum-likelihood RL (arXiv:2602.02710): the GRPO pipeline with
    mean-normalized advantages — ``(reward − group mean) / group mean`` instead
    of plain centering. Normalizing by the mean instead of the standard
    deviation makes the policy gradient unbiased for the order-``group_size``
    truncation of the maximum-likelihood objective (low-pass-rate examples get
    ~1/p weight; ``group_size`` interpolates REINFORCE at 1 → exact maximum
    likelihood as it grows).

    Assumes non-negative (canonically binary) rewards; a group with mean reward
    <= 0 carries no signal and gets zero advantages."""

    skip_uniform_reward = True
    pool_by_default = True

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if not traces:
            return

        # The mean can overflow or underflow in float32 even when its normalized rewards are representable.
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float64)
        mean = rewards.mean()
        advantages = (torch.zeros_like(rewards) if mean <= 0 else (rewards - mean) / mean).float()

        if not torch.isfinite(advantages).all():
            for trace in traces:
                trace.dropped = "max_rl_advantage_overflow"
            return

        for trace, advantage in zip(traces, advantages.tolist(), strict=True):
            assign_advantage(trace, advantage)
