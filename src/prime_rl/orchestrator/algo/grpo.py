from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantage, assign_rl_weight

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.clients import InferenceClient
    from prime_rl.orchestrator.reward_shaping import RewardShaping


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = the source-shaped reward minus the group mean;
    action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    async def score_group(self, episodes: list[EpisodeHead], shaping: RewardShaping) -> None:
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = shaping.rewards(traces)
        if self.length_weighted_baseline:
            lengths = np.array([trace.trainable_tokens for trace in traces], dtype=np.float64)
            baseline = (lengths * rewards).sum() / lengths.sum()
        else:
            baseline = rewards.mean()
        for trace, advantage in zip(traces, (rewards - baseline).tolist(), strict=True):
            assign_advantage(trace, advantage)
        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
