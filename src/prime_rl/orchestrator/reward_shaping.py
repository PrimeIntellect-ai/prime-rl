"""Training rewards for a cohort of eligible traces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.reward_shaping import CostLengthPenaltyConfig, LinearSubagentLengthPenaltyConfig

if TYPE_CHECKING:
    import torch
    import verifiers.v1 as vf

    from prime_rl.configs.reward_shaping import LengthPenaltyConfig, RewardShapingConfig
    from prime_rl.env.heads import TraceHead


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


def shape_rewards(
    traces: list[TraceHead], rewards: torch.Tensor, shaping: tuple[RewardShapingConfig, ...]
) -> torch.Tensor:
    """Add each shaping term's delta, computed from the same task rewards and cohort."""
    deltas = [delta for term in shaping if (delta := _length_penalty_delta(traces, rewards, term.penalty)) is not None]
    return rewards + sum(deltas[1:], deltas[0]) if deltas else rewards


def _length_penalty_delta(
    traces: list[TraceHead], rewards: torch.Tensor, length_penalty: LengthPenaltyConfig
) -> torch.Tensor | None:
    import torch

    if not (rewards > 0).any():
        # A group where every rollout failed has no success to keep, so it is not charged for length.
        return None
    lengths = [trace.length_tokens for trace in traces]
    if isinstance(length_penalty, CostLengthPenaltyConfig):
        # Each rollout pays for its own cost: no group normalization, no pass-rate scaling.
        # Subagent tokens count like the main agent's.
        cost = rewards.new_tensor(
            [
                length_penalty.num_output_tokens_weight * (length.output + length.subagent_output)
                + length_penalty.num_input_tokens_weight * (length.input + length.subagent_input)
                for length in lengths
            ],
            dtype=torch.float64,
        )
        penalty = (length_penalty.weight * cost).clamp(0, 1)
        exempt = rewards.new_tensor(
            [trace.stop_condition in length_penalty.skip_stop_conditions for trace in traces], dtype=torch.bool
        )
        penalty = penalty.masked_fill(exempt, 0.0)
        return -penalty.to(rewards.dtype)
    subagent_weight = (
        length_penalty.subagent_token_weight if isinstance(length_penalty, LinearSubagentLengthPenaltyConfig) else 1.0
    )
    output = rewards.new_tensor([length.output + subagent_weight * length.subagent_output for length in lengths])
    input = rewards.new_tensor([length.input + subagent_weight * length.subagent_input for length in lengths])
    turns = rewards.new_tensor([trace.trainable_turns for trace in traces])
    penalty_frac = (
        length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
        + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
        + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
    )
    return -(rewards.mean().clamp_min(0) * penalty_frac)
