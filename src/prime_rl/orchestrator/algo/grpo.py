from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces, shaping_passed
from prime_rl.orchestrator.algo.budget import penalty_for_trace
from prime_rl.orchestrator.algo.routing import assign_reward_advantage, assign_rl_weight
from prime_rl.orchestrator.credit import BUDGET_COST_KEY, BUDGET_TIME_KEY

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead
    from prime_rl.orchestrator.clients import InferenceClient


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally shaped
    by a linear cost and critical-path time penalty); action tokens feed the
    ``rl`` loss."""

    skip_uniform_reward = True
    pool_by_default = True

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty

    def charges_length(self, traces: list[TraceHead], passed: list[bool]) -> bool:
        """Whether a group pays the length penalty. Not when no rollout passed and none scored above
        0: charging length there would teach the policy to give up early."""
        return any(passed) or any(trace.reward > 0.0 for trace in traces)

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if not traces:
            return

        length_penalty = self.length_penalty
        env = episodes[0].env
        passed = shaping_passed(traces, env.name or env.id) if length_penalty is not None else []
        if length_penalty is None or not self.charges_length(traces, passed):
            # Groups where no rollout passed and no reward is above 0 are not charged a budget penalty.
            shaped_rewards = [float(trace.reward) for trace in traces]
        else:
            shaped_rewards = []
            for trace in traces:
                penalty, budget = penalty_for_trace(
                    trace.execution_graph,
                    length_penalty,
                    stop_condition=trace.stop_condition,
                )
                trace.info[BUDGET_COST_KEY] = float(budget.cost)
                trace.info[BUDGET_TIME_KEY] = float(budget.time)
                shaped_rewards.append(float(trace.reward) - penalty)
        if self.length_weighted_baseline:
            lengths = [trace.trainable_tokens for trace in traces]
            total_len = sum(lengths)
            baseline = (
                sum(length * reward for length, reward in zip(lengths, shaped_rewards, strict=True)) / total_len
                if total_len
                else sum(shaped_rewards) / len(shaped_rewards)
            )
        else:
            baseline = sum(shaped_rewards) / len(shaped_rewards)

        for trace, shaped_reward in zip(traces, shaped_rewards, strict=True):
            assign_reward_advantage(trace, shaped_reward, baseline)

        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
