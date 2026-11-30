from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantage, assign_rl_weight
from prime_rl.orchestrator.credit import record_shaped_reward
from prime_rl.orchestrator.reward_shaping import shape_rewards

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.clients import InferenceClient


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        shaped_rewards = shape_rewards(traces, rewards, self.length_penalty)
        if self.length_weighted_baseline:
            lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=shaped_rewards.dtype)
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        else:
            baseline = shaped_rewards.mean()
        advantages = shaped_rewards - baseline
        for trace, shaped_reward, advantage in zip(traces, shaped_rewards.tolist(), advantages.tolist(), strict=True):
            record_shaped_reward(trace, shaped_reward)
            assign_advantage(trace, advantage)
        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
