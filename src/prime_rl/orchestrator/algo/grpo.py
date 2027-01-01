from __future__ import annotations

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


def check_bonus(traces: list[TraceHead], passed: list[bool], regression: str | None = None) -> torch.Tensor:
    """Each failed rollout's share of its group's contested check weight. Over the group's graded rollouts
    (``check_results``), a check passed by a share p of them weighs 1 - p; only contested checks (0 < p < 1) count, so
    a check every rollout passes or none passes changes nothing. A failed rollout earns the weight of the contested
    checks it passed over the weight of all contested checks, and none if it fails a check matching ``regression`` (a
    regex searched in ``<rule>/<id>``) that another graded rollout passes. Rollouts that passed and ungraded rollouts
    earn 0."""
    import re

    import torch

    graded = [trace.check_results for trace in traces if trace.check_results]
    passed_by = {check: sum(results.get(check, False) for results in graded) for check in set().union(*graded)}
    weights = {check: 1.0 - n / len(graded) for check, n in passed_by.items() if 0 < n < len(graded)}
    guards = {check for check, n in passed_by.items() if n and regression and re.search(regression, check)}
    total = sum(weights.values())

    def share(results: dict[str, bool] | None, solved: bool) -> float:
        if not results or solved or total == 0 or any(not results.get(check, False) for check in guards):
            return 0.0
        return sum(weight for check, weight in weights.items() if results.get(check, False)) / total

    return torch.tensor(
        [share(trace.check_results, solved) for trace, solved in zip(traces, passed, strict=True)],
        dtype=torch.float64,
    )


def budget_shaped_rewards(
    traces: list[TraceHead], rewards: torch.Tensor, passed: list[bool], config: BudgetLengthPenaltyConfig
) -> torch.Tensor:
    """Each rollout's reward less a power of its share of the token budget and its charges, inside one clip."""
    import torch

    tokens = torch.tensor([trace.num_total_tokens for trace in traces], dtype=torch.float64)
    length = config.weight * (tokens / config.budget) ** config.alpha
    if config.apply_to == "solved":
        length = length.masked_fill(~torch.tensor(passed, dtype=torch.bool), 0.0)
    breaks = torch.tensor(
        [sum(trace.metrics.get(name) or 0.0 for name in config.penalty_metrics) for trace in traces],
        dtype=torch.float64,
    )
    threshold = config.long_turn_tokens or float("inf")
    long_turns = torch.tensor(
        [sum(n >= threshold for n in trace.turn_output_tokens) for trace in traces], dtype=torch.float64
    )
    charges = config.penalty_weight * breaks + config.long_turn_weight * long_turns
    if config.max_charge is not None:
        charges = charges.clamp(max=config.max_charge)
    shaped = rewards - (length + charges).clamp(0, 1).to(rewards.dtype)
    if config.check_bonus and (config.check_bonus_solved_groups or not (any(passed) or (rewards > 0).any())):
        bonus = check_bonus(traces, passed, config.check_bonus_regression)
        shaped = shaped + (config.check_bonus * bonus).to(rewards.dtype)
    if config.ungraded_reward is not None:
        ungraded = torch.tensor([trace.scoring_skipped is not None for trace in traces], dtype=torch.bool)
        shaped = shaped.masked_fill(ungraded, config.ungraded_reward)
    exempt = torch.tensor([trace.stop_condition in config.skip_stop_conditions for trace in traces], dtype=torch.bool)
    return torch.where(exempt, rewards, shaped)


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    pool_by_default = True

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty

    @property
    def skip_uniform_reward(self) -> bool:
        # The budget penalty shapes each rollout on its own, so a group of equal rewards can still differ by its
        # charges; one whose shaped rewards are equal gets no advantage and prunes.
        return not isinstance(self.length_penalty, BudgetLengthPenaltyConfig)

    def charges_length(self, traces: list[TraceHead], rewards: torch.Tensor, passed: list[bool]) -> bool:
        """Whether a group pays the length penalty. Not when no rollout passed and none scored above
        0, unless the budget penalty's ``charge_failed_groups`` says so: charging length there would
        teach the policy to give up early."""
        if isinstance(self.length_penalty, BudgetLengthPenaltyConfig) and self.length_penalty.charge_failed_groups:
            return True
        return any(passed) or bool((rewards > 0).any())

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = self.length_penalty
        env = episodes[0].env
        passed = shaping_passed(traces, env.name or env.id) if length_penalty is not None else []
        if isinstance(length_penalty, BudgetLengthPenaltyConfig) and length_penalty.failed_stop_conditions:
            failed = [trace.stop_condition in length_penalty.failed_stop_conditions for trace in traces]
            rewards = rewards.masked_fill(torch.tensor(failed, dtype=torch.bool), 0.0)
            passed = [solved and not fail for solved, fail in zip(passed, failed, strict=True)]
        if length_penalty is None or not self.charges_length(traces, rewards, passed):
            shaped_rewards = rewards
            if isinstance(length_penalty, BudgetLengthPenaltyConfig) and length_penalty.check_bonus:
                # A group where nothing passed trains on its check bonus alone.
                bonus = check_bonus(traces, passed, length_penalty.check_bonus_regression)
                shaped_rewards = rewards + (length_penalty.check_bonus * bonus).to(rewards.dtype)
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
            shaped_rewards = budget_shaped_rewards(traces, rewards, passed, length_penalty)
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
