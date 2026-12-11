from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import (
    BudgetLengthPenaltyConfig,
    CostLengthPenaltyConfig,
    LinearSubagentLengthPenaltyConfig,
    RuleBreakPenaltyConfig,
    TimeLengthPenaltyConfig,
)
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_reward_advantage, assign_rl_weight
from prime_rl.orchestrator.credit import LENGTH_PENALTY_KEY

if TYPE_CHECKING:
    import torch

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


def rule_break_cost(length_penalty: RuleBreakPenaltyConfig, traces: list[TraceHead]) -> torch.Tensor:
    """Each rollout's charge for its rule breaks: ``penalty_weight * min(max_penalty, breaks)``."""
    import torch

    breaks = torch.tensor(
        [sum(trace.metrics.get(name) or 0.0 for name in length_penalty.penalty_metrics) for trace in traces],
        dtype=torch.float64,
    )
    if length_penalty.max_penalty is not None:
        breaks = breaks.clamp(max=length_penalty.max_penalty)
    return length_penalty.penalty_weight * breaks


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
        length_penalty = self.length_penalty
        if length_penalty is None or not (rewards > 0).any():
            # A group where every rollout failed has no success to keep, so it is not charged for length.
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
            # Each rollout pays a power of its share of the token budget, plus its rule breaks, inside one clip.
            tokens = torch.tensor([trace.num_total_tokens for trace in traces], dtype=torch.float64)
            cost = length_penalty.weight * (tokens / length_penalty.budget) ** length_penalty.alpha
            cost = cost + rule_break_cost(length_penalty, traces)
            charged = torch.tensor(
                [trace.stop_condition not in length_penalty.skip_stop_conditions for trace in traces], dtype=torch.bool
            )
            if length_penalty.apply_to == "solved":
                charged &= rewards >= 1.0
            penalty = cost.clamp(0, 1).masked_fill(~charged, 0.0)
            shaped_rewards = rewards - penalty.to(rewards.dtype)
        elif isinstance(length_penalty, TimeLengthPenaltyConfig):
            # A solve pays (or gains) its span's distance from the median span of the group's finished rollouts.
            finished = [trace for trace in traces if trace.stop_condition in length_penalty.finished_stop_conditions]
            complete = [
                trace
                for trace in finished
                if not any((trace.metrics.get(name) or 0.0) > 0 for name in length_penalty.unfinished_metrics)
            ]
            spans = [trace.span for trace in complete or finished]
            # A trace scored without its span (a head kept from before spans were recorded) leaves the group uncharged.
            known = all(trace.span > 0 for trace in traces)
            median = statistics.median(spans) if spans and known else None
            cost = torch.tensor(
                [length_penalty.weight * (trace.span / median - 1) if median else 0.0 for trace in traces],
                dtype=torch.float64,
            )
            if length_penalty.one_sided:
                cost = cost.clamp(min=0)
            cost = cost + rule_break_cost(length_penalty, traces)
            penalty = cost.clamp(max=1).masked_fill(rewards < 1.0, 0.0)
            shaped_rewards = rewards - penalty.to(rewards.dtype)
            for trace in traces:
                trace.info[LENGTH_PENALTY_KEY] = {"span": trace.span, "median": median}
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
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
        if length_penalty is not None:
            for trace, taken in zip(traces, (rewards - shaped_rewards).tolist(), strict=True):
                trace.info[LENGTH_PENALTY_KEY] = {"penalty": taken, **trace.info.get(LENGTH_PENALTY_KEY, {})}
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline:
            lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=rewards.dtype)
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        for trace, shaped_reward in zip(traces, shaped_rewards.tolist(), strict=True):
            assign_reward_advantage(trace, shaped_reward, baseline.item())
        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
