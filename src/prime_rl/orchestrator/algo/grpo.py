from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import (
    BudgetLengthPenaltyConfig,
    CostLengthPenaltyConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces, shaping_passed
from prime_rl.orchestrator.algo.routing import assign_reward_advantage, assign_rl_weight
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead
    from prime_rl.orchestrator.clients import InferenceClient


def length_penalty_tokens(trace: vf.Trace) -> tuple[float, float, float, float]:
    """Output and new input tokens on trainable branches, counted once per call: those of
    the main agent's calls, then those of sub-agent calls."""
    subagents: set[int] = set()
    successors: dict[int, list[int]] = {}
    for node_id, node in enumerate(trace.nodes):
        for link in node.semantic_parents:
            if link.type == "subagent_call":
                subagents.add(node_id)
            # Return, cancel, and message edges cross agent boundaries.
            if link.type in {"subagent_call", "continuation", "compaction_attempt", "compaction"}:
                successors.setdefault(link.node, []).append(node_id)
    pending = list(subagents)
    while pending:
        for child in successors.get(pending.pop(), []):
            if child not in subagents:
                subagents.add(child)
                pending.append(child)

    output = input = subagent_output = subagent_input = 0.0
    seen: set[int] = set()
    for branch in trace.branches:
        if not branch.trainable:
            continue
        # Count increments before weighting: a discounted predecessor still
        # contributes its full history to the next call's prompt.
        for call, increment in min_new_input_tokens(branch.calls):
            if id(call) in seen:
                continue
            seen.add(id(call))
            if call.node in subagents:
                subagent_output += call.usage.completion_tokens
                subagent_input += increment
            else:
                output += call.usage.completion_tokens
                input += increment
    return output, input, subagent_output, subagent_input


def turn_output_tokens(trace: vf.Trace) -> list[int]:
    """Tokens each model call on the trace's trainable branches generated, each call once."""
    seen: set[int] = set()
    tokens = []
    for branch in trace.branches:
        if not branch.trainable:
            continue
        for call in branch.calls:
            if id(call) in seen or call.usage is None:
                continue
            seen.add(id(call))
            tokens.append(call.usage.completion_tokens)
    return tokens


def _has_binary_grade(trace: TraceHead) -> bool:
    if trace.reward not in (0.0, 1.0):
        return False
    if trace.passed is not None and trace.passed != (trace.reward == 1.0):
        return False
    has_grade = False
    for grade in trace.rewards.values():
        if grade is None or not isfinite(grade.score):
            return False
        if grade.weight == 0.0:
            continue
        if has_grade or grade.weight != 1.0 or grade.score != trace.reward:
            return False
        has_grade = True
    return has_grade


def _comparable_failure_group(
    episodes: list[EpisodeHead], traces: list[TraceHead], penalty: BudgetLengthPenaltyConfig
) -> bool:
    if len(traces) != len(episodes) or any(len(episode.traces) != 1 or episode.errors for episode in episodes):
        return False
    for trace in traces:
        if (
            not trace.is_completed
            or trace.errors
            or trace.is_timeout
            or trace.is_truncated
            or trace.trainable_tokens <= 0
            or trace.scoring_skipped is not None
            or trace.stop_condition in penalty.skip_stop_conditions
            or not _has_binary_grade(trace)
        ):
            return False
        if penalty.penalty_weight > 0 and any(
            name in penalty.penalty_metrics and value is not None and (not isfinite(value) or value < 0)
            for name, value in trace.metrics.items()
        ):
            return False
    return sum(trace.reward == 0.0 for trace in traces) >= 2 and any(trace.reward == 1.0 for trace in traces)


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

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
        """Whether a group pays the length penalty."""
        if isinstance(self.length_penalty, BudgetLengthPenaltyConfig):
            return self.length_penalty.charge_failed_groups or any(trace.reward > 0.0 for trace in traces)
        return any(passed) or any(trace.reward > 0.0 for trace in traces)

    def charges_uniform_rewards(self, traces: list[TraceHead]) -> bool:
        """Whether budget shaping can create training signal in a group with uniform raw rewards."""
        return isinstance(self.length_penalty, BudgetLengthPenaltyConfig) and self.charges_length(traces, [])

    async def score_group(self, episodes: list[EpisodeHead], *, group_complete: bool = True) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = self.length_penalty
        env = episodes[0].env
        budget = isinstance(length_penalty, BudgetLengthPenaltyConfig)
        passed = shaping_passed(traces, env.name or env.id) if length_penalty is not None and not budget else []
        budget_eligible = False
        budget_mode = "none"
        original_failure_costs: list[float] = []
        effective_failure_costs: list[float] = []
        if length_penalty is None or not self.charges_length(traces, passed):
            shaped_rewards = rewards
        elif isinstance(length_penalty, CostLengthPenaltyConfig):
            # Each rollout pays for its own cost: no group normalization, no pass-rate scaling.
            # Subagent tokens count like the main agent's.
            lengths = [trace.length_tokens for trace in traces]
            cost = torch.tensor(
                [
                    length_penalty.num_output_tokens_weight * (length.output + length.subagent_output)
                    + length_penalty.num_input_tokens_weight * (length.input + length.subagent_input)
                    for length in lengths
                ],
                dtype=torch.float64,
            )
            penalty = (length_penalty.weight * cost).clamp(0, 1)
            exempt = torch.tensor(
                [trace.stop_condition in length_penalty.skip_stop_conditions for trace in traces], dtype=torch.bool
            )
            penalty = penalty.masked_fill(exempt, 0.0)
            shaped_rewards = rewards - penalty.to(rewards.dtype)
        elif isinstance(length_penalty, BudgetLengthPenaltyConfig):
            # Each trace pays a power of its budget share plus its own charges inside one clip.
            tokens = torch.tensor([trace.num_total_tokens for trace in traces], dtype=torch.float64)
            length = length_penalty.weight * (tokens / length_penalty.budget) ** length_penalty.alpha
            if length_penalty.apply_to == "solved":
                length = length.masked_fill(rewards < 1.0, 0.0)
            breaks = torch.tensor(
                [sum(trace.metrics.get(name) or 0.0 for name in length_penalty.penalty_metrics) for trace in traces],
                dtype=torch.float64,
            )
            threshold = length_penalty.long_turn_tokens or float("inf")
            long_turns = torch.tensor(
                [sum(n >= threshold for n in trace.turn_output_tokens) for trace in traces], dtype=torch.float64
            )
            raw_charges = length_penalty.penalty_weight * breaks + length_penalty.long_turn_weight * long_turns
            charges = (
                raw_charges if length_penalty.max_charge is None else raw_charges.clamp(max=length_penalty.max_charge)
            )
            budget_mode = "individual"
            if length_penalty.failure_length != "individual" or length_penalty.log_group_stats:
                failed = torch.tensor([trace.reward == 0.0 for trace in traces], dtype=torch.bool)
                if length_penalty.log_group_stats:
                    original_failure_costs = length[failed].tolist()
                if (
                    group_complete
                    and length_penalty.apply_to == "all"
                    and not length_penalty.charge_failed_groups
                    and not self.length_weighted_baseline
                    and _comparable_failure_group(episodes, traces, length_penalty)
                    and raw_charges.isfinite().all()
                ):
                    failure_mean = length[failed].mean()
                    # Both modes use the same cohort, where averaging preserves the baseline.
                    individual_total = length[failed] + charges[failed]
                    mean_total = failure_mean + charges[failed]
                    totals = torch.cat((individual_total, mean_total))
                    budget_eligible = bool(((totals >= 0) & (totals <= 1)).all())
                    if budget_eligible and length_penalty.failure_length != "individual":
                        budget_mode = length_penalty.failure_length
                        length = length.masked_fill(failed, failure_mean if budget_mode == "mean" else 0.0)
            exempt = torch.tensor(
                [trace.stop_condition in length_penalty.skip_stop_conditions for trace in traces], dtype=torch.bool
            )
            shaped_rewards = rewards - (length + charges).clamp(0, 1).to(rewards.dtype)
            if length_penalty.ungraded_reward is not None:
                ungraded = torch.tensor([trace.scoring_skipped is not None for trace in traces], dtype=torch.bool)
                shaped_rewards = shaped_rewards.masked_fill(ungraded, length_penalty.ungraded_reward)
            shaped_rewards = torch.where(exempt, rewards, shaped_rewards)
            if length_penalty.log_group_stats:
                no_length = exempt if length_penalty.ungraded_reward is None else exempt | ungraded
                effective_failure_costs = length.masked_fill(no_length, 0.0)[failed].tolist()
        else:
            subagent_weight = (
                length_penalty.subagent_token_weight
                if isinstance(length_penalty, LinearSubagentLengthPenaltyConfig)
                else 1.0
            )
            lengths = [trace.length_tokens for trace in traces]
            output = torch.tensor(
                [length.output + subagent_weight * length.subagent_output for length in lengths], dtype=rewards.dtype
            )
            input = torch.tensor(
                [length.input + subagent_weight * length.subagent_input for length in lengths], dtype=rewards.dtype
            )
            turns = torch.tensor([trace.trainable_turns for trace in traces], dtype=rewards.dtype)
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            pass_rate = sum(passed) / len(passed)
            penalty = pass_rate * penalty_frac
            shaped_rewards = rewards - penalty
        if budget and not torch.isfinite(shaped_rewards).all():
            raise ValueError("Budget scoring produced a non-finite reward before GRPO centering")
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline:
            lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=rewards.dtype)
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        shaped_values = shaped_rewards.tolist()
        baseline_value = baseline.item()
        for trace, shaped_reward in zip(traces, shaped_values, strict=True):
            assign_reward_advantage(trace, shaped_reward, baseline_value)
        if isinstance(length_penalty, BudgetLengthPenaltyConfig) and length_penalty.log_group_stats:
            solved = sum(trace.reward == 1.0 for trace in traces)
            failed_count = sum(trace.reward == 0.0 for trace in traces)
            zero_grade_positive = sum(
                trace.reward == 0.0 and value > baseline_value
                for trace, value in zip(traces, shaped_values, strict=True)
            )
            # The effective cohort reports these same metrics after admission and sample pruning.
            # Keep ineligible failures out of the length contrast, including skipped scores.
            offsets = iter(zip(original_failure_costs, effective_failure_costs, strict=True))
            avg_cost = sum(original_failure_costs) / failed_count if budget_eligible else 0.0
            for trace, value in zip(traces, shaped_values, strict=True):
                trace.metrics["grpo_budget/eligible"] = float(budget_eligible)
                if trace.reward == 0.0 and budget_eligible:
                    original, effective = next(offsets)
                    trace.metrics["grpo_budget/failure_cost_deviation"] = abs(original - avg_cost)
                    trace.metrics["grpo_budget/failure_cost_change"] = abs(original - effective)
                    trace.metrics["grpo_budget/positive_failure"] = float(value > baseline_value)
            get_logger().info(
                f"grpo_budget_group n={len(traces)} solved={solved} failed={failed_count} "
                f"eligible={int(budget_eligible)} configured={length_penalty.failure_length} applied={budget_mode} "
                f"original_failure_length_min={min(original_failure_costs, default=0.0):.9g} "
                f"original_failure_length_max={max(original_failure_costs, default=0.0):.9g} "
                f"failure_length_min={min(effective_failure_costs, default=0.0):.9g} "
                f"failure_length_max={max(effective_failure_costs, default=0.0):.9g} "
                f"zero_grade_positive={zero_grade_positive}"
            )
        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
