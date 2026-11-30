"""Reward shaping: the rewards a source trains on, its task rewards plus its shaping terms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.reward_shaping import (
    CostLengthPenaltyConfig,
    LengthPenaltyShapingConfig,
    LinearLengthPenaltyConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.orchestrator.credit import record_shaped_reward

if TYPE_CHECKING:
    import verifiers.v1 as vf

    from prime_rl.configs.reward_shaping import RewardShapingConfig
    from prime_rl.env.heads import TraceHead


class RewardShaping:
    """A source's reward shaping terms, as its config sets them now."""

    def __init__(self, terms: Sequence[RewardShapingConfig] = ()):
        self.terms = tuple(terms)

    def rewards(self, traces: list[TraceHead]) -> np.ndarray:
        """The training rewards of a cohort: each trace's task reward plus every term's delta.
        Every term reads the cohort's task rewards, so the order of terms does not matter. Records
        each training reward on its trace for the ``shaped_reward`` metrics."""
        task_rewards = np.array([trace.reward for trace in traces], dtype=np.float64)
        rewards = task_rewards.copy()
        for term in self.terms:
            delta = SHAPING_TERMS[type(term)](term, traces, task_rewards)
            if delta is not None:
                rewards += delta
        for trace, reward in zip(traces, rewards.tolist(), strict=True):
            record_shaped_reward(trace, reward)
        return rewards


ShapingTerm = Callable[[Any, list["TraceHead"], np.ndarray], "np.ndarray | None"]
"""A term's delta to a cohort's rewards, from the term's config, the cohort's traces and their
task rewards. None adds nothing."""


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


def length_penalty(
    term: LengthPenaltyShapingConfig, traces: list[TraceHead], task_rewards: np.ndarray
) -> np.ndarray | None:
    if not (task_rewards > 0).any():
        # A cohort where every rollout failed has no success to keep, so it is not charged for length.
        return None
    if isinstance(term.penalty, CostLengthPenaltyConfig):
        return -_cost_penalty(term.penalty, traces)
    return -_linear_penalty(term.penalty, traces, task_rewards)


def _cost_penalty(penalty: CostLengthPenaltyConfig, traces: list[TraceHead]) -> np.ndarray:
    """Each rollout pays for its own cost: no cohort normalization, no pass-rate scaling.
    Subagent tokens count like the main agent's."""
    lengths = [trace.length_tokens for trace in traces]
    cost = np.array(
        [
            penalty.num_output_tokens_weight * (length.output + length.subagent_output)
            + penalty.num_input_tokens_weight * (length.input + length.subagent_input)
            for length in lengths
        ]
    )
    charged = np.array([trace.stop_condition not in penalty.skip_stop_conditions for trace in traces])
    return np.where(charged, np.clip(penalty.weight * cost, 0, 1), 0.0)


def _linear_penalty(
    penalty: LinearLengthPenaltyConfig, traces: list[TraceHead], task_rewards: np.ndarray
) -> np.ndarray:
    subagent_weight = penalty.subagent_token_weight if isinstance(penalty, LinearSubagentLengthPenaltyConfig) else 1.0
    lengths = [trace.length_tokens for trace in traces]
    output = np.array([length.output + subagent_weight * length.subagent_output for length in lengths])
    input = np.array([length.input + subagent_weight * length.subagent_input for length in lengths])
    turns = np.array([trace.trainable_turns for trace in traces], dtype=np.float64)
    fraction = (
        penalty.num_output_tokens_weight * output / max(output.max(), 1.0)
        + penalty.num_input_tokens_weight * input / max(input.max(), 1.0)
        + penalty.num_turns_weight * turns / max(turns.max(), 1.0)
    )
    return max(task_rewards.mean(), 0.0) * fraction


SHAPING_TERMS: dict[type, ShapingTerm] = {LengthPenaltyShapingConfig: length_penalty}
"""Each ``RewardShapingConfig`` member's term."""
