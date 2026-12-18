from __future__ import annotations

from typing import TYPE_CHECKING, Any

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, is_solved_none, iter_trainable_traces
from prime_rl.orchestrator.algo.budget import DynamicBudgetController, penalty_for_trace
from prime_rl.orchestrator.algo.routing import assign_reward_advantage, assign_rl_weight
from prime_rl.orchestrator.credit import BUDGET_COST_KEY, BUDGET_REVISION_KEY, BUDGET_TIME_KEY

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.clients import InferenceClient


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally shaped
    by a linear cost and critical-path time penalty); action tokens feed the
    ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.budget_controller: DynamicBudgetController | None = (
            DynamicBudgetController(config.length_penalty)
            if config.length_penalty is not None and config.length_penalty.dynamic is not None
            else None
        )
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty
        if config.length_penalty is None or config.length_penalty.dynamic is None:
            self.budget_controller = None
        elif self.budget_controller is None:
            self.budget_controller = DynamicBudgetController(config.length_penalty)
        else:
            self.budget_controller.reconfigure(config.length_penalty)

    def observe_group(self, episodes: list[EpisodeHead]) -> None:
        if self.budget_controller is not None:
            self.budget_controller.observe_group(episodes)

    def on_batch_shipped(self, step: int, episodes: list[EpisodeHead]) -> None:
        if self.budget_controller is not None:
            self.budget_controller.on_batch_shipped(step, episodes)

    def metrics(self) -> dict[str, float]:
        if self.budget_controller is not None:
            return self.budget_controller.metrics()
        return {}

    def state_dict(self) -> dict[str, Any]:
        if self.budget_controller is not None:
            return {"budget_controller": self.budget_controller.state_dict()}
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.budget_controller is not None and "budget_controller" in state:
            self.budget_controller.load_state_dict(state["budget_controller"])

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if not traces:
            return

        length_penalty = self.length_penalty
        if length_penalty is None or is_solved_none(traces):
            # Solved-none groups are never trained on and are not charged a budget penalty.
            shaped_rewards = [float(trace.reward) for trace in traces]
        else:
            controller = self.budget_controller
            eff_cost = controller.effective_lambda_cost if controller is not None else None
            eff_time = controller.effective_lambda_time if controller is not None else None
            revision = controller.revision if controller is not None else None
            shaped_rewards = []
            for trace in traces:
                penalty, budget = penalty_for_trace(
                    trace.execution_graph,
                    length_penalty,
                    stop_condition=trace.stop_condition,
                    lambda_cost=eff_cost,
                    lambda_time=eff_time,
                )
                trace.info[BUDGET_COST_KEY] = float(budget.cost)
                trace.info[BUDGET_TIME_KEY] = float(budget.time)
                if revision is not None:
                    trace.info[BUDGET_REVISION_KEY] = revision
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
