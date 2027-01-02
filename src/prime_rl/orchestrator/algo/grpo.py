from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import CostLengthPenaltyConfig, LinearSubagentLengthPenaltyConfig
from prime_rl.orchestrator.algo.base import Algorithm, has_uniform_reward, iter_trainable_traces, shaping_passed
from prime_rl.orchestrator.algo.behavioral_cost import (
    TURN_COSTS_INFO_KEY,
    capped_turn_costs,
    collect_turn_costs,
    localized_branch_advantages,
)
from prime_rl.orchestrator.algo.routing import (
    assign_advantages,
    assign_reward_advantage,
    assign_rl_weight,
    token_layout,
)
from prime_rl.utils.utils import import_object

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
        self.behavioral_cost = config.behavioral_cost
        if config.behavioral_cost is not None and config.behavioral_cost.apply_to_uniform_groups:
            self.skip_uniform_reward = False
        self.behavioral_detector: Callable[[vf.Trace], dict[int, float]] | None = None
        if config.behavioral_cost is not None and config.behavioral_cost.detector is not None:
            det = config.behavioral_cost.detector
            self.behavioral_detector = partial(import_object(det.import_path), **det.kwargs)

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty

    async def score_episode(self, episode: vf.Episode) -> None:
        if self.behavioral_cost is None:
            return
        for _, trace in iter_trainable_traces([episode]):
            turn_costs, metrics = collect_turn_costs(trace, self.behavioral_cost, self.behavioral_detector)
            if turn_costs:
                trace.info[TURN_COSTS_INFO_KEY] = turn_costs
            trace.metrics.update(metrics)

    def charges_length(self, traces: list[TraceHead], passed: list[bool]) -> bool:
        """Whether a group pays the length penalty. Not when no rollout passed and none scored above
        0: charging length there would teach the policy to give up early."""
        return any(passed) or any(trace.reward > 0.0 for trace in traces)

    def charges_behavioral_cost(self, traces: list[TraceHead], passed: list[bool]) -> bool:
        """Whether a group pays behavioral costs. Never charges all-failing groups; uniform-reward
        groups are charged only when ``behavioral_cost.apply_to_uniform_groups`` is enabled."""
        if self.behavioral_cost is None:
            return False
        if not (any(passed) or any(trace.reward > 0.0 for trace in traces)):
            return False
        if has_uniform_reward(traces) and not self.behavioral_cost.apply_to_uniform_groups:
            return False
        return True

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = self.length_penalty
        behavioral_cost = self.behavioral_cost
        env = episodes[0].env
        needs_passed = length_penalty is not None or behavioral_cost is not None
        passed = shaping_passed(traces, env.name or env.id) if needs_passed else []
        if length_penalty is None or not self.charges_length(traces, passed):
            base_rewards = rewards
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
            base_rewards = rewards - penalty.to(rewards.dtype)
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
            base_rewards = rewards - penalty

        if behavioral_cost is None:
            shaped_rewards = base_rewards
            baseline = shaped_rewards.mean()
            if self.length_weighted_baseline:
                lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=rewards.dtype)
                baseline = (lengths * shaped_rewards).sum() / lengths.sum()
            for trace, shaped_reward in zip(traces, shaped_rewards.tolist(), strict=True):
                assign_reward_advantage(trace, shaped_reward, baseline.item())
        else:
            charge_group = self.charges_behavioral_cost(traces, passed)
            aligned_costs: list[dict[int, list[float]]] = []
            applied_totals: list[float] = []
            for trace, did_pass in zip(traces, passed, strict=True):
                eligible = (
                    charge_group
                    and (behavioral_cost.apply_to == "all" or did_pass)
                    and trace.stop_condition not in behavioral_cost.skip_stop_conditions
                )
                layout = token_layout(trace)
                if eligible and trace.turn_costs:
                    aligned, total = capped_turn_costs(trace.turn_costs, layout, behavioral_cost.max_cost)
                else:
                    aligned, total = ({b: [0.0] * len(c) for b, c in layout.items()}, 0.0)
                aligned_costs.append(aligned)
                applied_totals.append(total)

            if behavioral_cost.mode == "terminal":
                shaped_rewards = base_rewards - torch.tensor(applied_totals, dtype=rewards.dtype)
                baseline = shaped_rewards.mean()
                if self.length_weighted_baseline:
                    lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=rewards.dtype)
                    baseline = (lengths * shaped_rewards).sum() / lengths.sum()
                baseline_val = baseline.item()
                for trace, shaped_reward, total, aligned in zip(
                    traces, shaped_rewards.tolist(), applied_totals, aligned_costs, strict=True
                ):
                    assign_reward_advantage(trace, shaped_reward, baseline_val)
                    adv = shaped_reward - baseline_val
                    trace.metrics["behavioral_cost/applied_total"] = total
                    layout = token_layout(trace)
                    has_clean = any(
                        cost == 0.0 and count > 0
                        for branch, counts in layout.items()
                        for cost, count in zip(aligned[branch], counts, strict=True)
                    )
                    has_viol = any(
                        cost > 0.0 and count > 0
                        for branch, counts in layout.items()
                        for cost, count in zip(aligned[branch], counts, strict=True)
                    )
                    if has_clean:
                        trace.metrics["behavioral_cost/clean_turn_advantage"] = adv
                    if has_viol:
                        trace.metrics["behavioral_cost/violation_turn_advantage"] = adv
            else:
                baseline = base_rewards.mean()
                if self.length_weighted_baseline:
                    lengths = torch.tensor([trace.trainable_tokens for trace in traces], dtype=rewards.dtype)
                    baseline = (lengths * base_rewards).sum() / lengths.sum()
                baseline_val = baseline.item()
                for trace, base_reward, total, aligned in zip(
                    traces, base_rewards.tolist(), applied_totals, aligned_costs, strict=True
                ):
                    base_adv = base_reward - baseline_val
                    trace.metrics["behavioral_cost/applied_total"] = total
                    if total <= 0.0:
                        assign_reward_advantage(trace, base_reward, baseline_val)
                        if trace.trainable_tokens:
                            trace.metrics["behavioral_cost/clean_turn_advantage"] = base_adv
                        continue
                    layout = token_layout(trace)
                    branch_advs, loc_metrics = localized_branch_advantages(
                        base_adv,
                        aligned,
                        layout,
                    )
                    # Do not stamp SHAPED_REWARD_KEY: per-token advantages subtract turn costs
                    # and are no longer a single scalar `shaped_reward - baseline`.
                    for branch, values in branch_advs.items():
                        assign_advantages(trace, branch, values)
                    trace.metrics.update(loc_metrics)

        num_tokens = sum(trace.trainable_tokens for trace in traces)
        if self.loss_aggregation == "prompt" and num_tokens:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            for trace in traces:
                assign_rl_weight(trace, 1.0 / num_tokens)
