from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.algorithm import (
    CosineLengthPenaltyScheduleConfig,
    GRPOAlgoConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes

if TYPE_CHECKING:
    from prime_rl.orchestrator.clients import InferenceClient


def _length_penalty_tokens(trace: vf.Trace, subagent_token_weight: float) -> tuple[float, float]:
    """Weighted output and new input tokens, counted once on trainable branches."""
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

    output_tokens = input_tokens = 0.0
    seen: set[int] = set()
    for branch in trace.branches:
        if not branch.trainable:
            continue
        # Compute increments before weighting: a discounted predecessor still
        # contributes its full history to the next call's prompt.
        for call, increment in min_new_input_tokens(branch.calls):
            if id(call) in seen:
                continue
            seen.add(id(call))
            weight = subagent_token_weight if call.node in subagents else 1.0
            output_tokens += weight * call.usage.completion_tokens
            input_tokens += weight * increment
    return output_tokens, input_tokens


def schedule_scale(schedule: CosineLengthPenaltyScheduleConfig | None, episodes: list[vf.Episode]) -> float:
    """The length penalty's multiplier for a group: 1 without a schedule, else the schedule at the step that
    dispatched the group's rollouts (the earliest, should they differ). A group with no dispatch step on record
    gets the full penalty."""
    if schedule is None:
        return 1.0
    steps = [work.step for episode in episodes if (work := getattr(episode.run, "work", None)) is not None]
    return schedule.scale(min(steps)) if steps else schedule.max_scale


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.fallback_reward = config.fallback_reward
        self.zero_on_timeout = config.zero_on_timeout
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation
        self._binary_group_ema: float = 0.0
        self._binary_group_count: int = 0

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty
        self.fallback_reward = config.fallback_reward

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if self.zero_on_timeout:
            for trace in traces:
                if trace.is_timeout:
                    trace.rewards.clear()
                    trace.record_reward("reward", 0.0, weight=1.0)
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        fallback = self.fallback_reward
        use_fallback = False
        if fallback is not None and traces:
            use_fallback = not any(trace.reward >= fallback.threshold for trace in traces)
            is_binary_group = 0.0 if use_fallback else 1.0
            if self._binary_group_count == 0:
                self._binary_group_ema = is_binary_group
            else:
                decay = fallback.anneal_ema_decay
                self._binary_group_ema = decay * self._binary_group_ema + (1.0 - decay) * is_binary_group
            self._binary_group_count += 1
            effective_weight = fallback.weight * ((1.0 - self._binary_group_ema) ** fallback.anneal_power)

            raw_scores = [
                0.0
                if (self.zero_on_timeout and trace.is_timeout) or trace.metrics.get(fallback.metric) is None
                else float(trace.metrics[fallback.metric])
                for trace in traces
            ]
            snr_pass = (
                max(raw_scores) >= fallback.min_max_score
                and (max(raw_scores) - min(raw_scores)) >= fallback.min_spread
            )
            for trace, raw in zip(traces, raw_scores, strict=True):
                trace.record_metric("binary_reward", trace.reward)
                trace.record_metric("fallback_reward_active", 1.0 if use_fallback else 0.0)
                trace.record_metric("fallback_reward_weight", effective_weight)
                trace.record_metric("fallback_binary_group_ema", self._binary_group_ema)
                if use_fallback:
                    if snr_pass:
                        rescaled = max(0.0, (raw - fallback.floor) / (1.0 - fallback.floor))
                        score = rescaled ** fallback.exponent
                    else:
                        score = 0.0
                    trace.rewards.clear()
                    trace.record_reward("reward", score, weight=effective_weight)
            if use_fallback:
                rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = (
            None
            if (use_fallback and fallback is not None and fallback.disable_length_penalty)
            else self.length_penalty
        )
        if length_penalty is None or not (rewards > 0).any():
            shaped_rewards = rewards
        else:
            subagent_weight = (
                length_penalty.subagent_token_weight
                if isinstance(length_penalty, LinearSubagentLengthPenaltyConfig)
                else 1.0
            )
            token_counts = [_length_penalty_tokens(trace, subagent_weight) for trace in traces]
            output = torch.tensor([output for output, _ in token_counts], dtype=rewards.dtype)
            input = torch.tensor([input for _, input in token_counts], dtype=rewards.dtype)
            turns = torch.tensor(
                [
                    len(
                        {
                            id(node)
                            for branch in trace.branches
                            if branch.trainable
                            for node in branch.nodes
                            if node.sampled
                        }
                    )
                    for trace in traces
                ],
                dtype=rewards.dtype,
            )
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            scale = schedule_scale(length_penalty.schedule, episodes)
            penalty = scale * rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
            for trace, pen in zip(traces, penalty.tolist(), strict=True):
                trace.info["length_penalty_scale"] = scale
                trace.record_metric("length_penalty_scale", scale)
                trace.record_metric("length_penalty", pen)
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline:
            lengths = torch.tensor(
                [sum(int(np.count_nonzero(node.mask)) for node in trainable_nodes(trace)) for trace in traces],
                dtype=rewards.dtype,
            )
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        advantages = shaped_rewards - baseline
        for trace, advantage in zip(traces, advantages.tolist(), strict=True):
            assign_advantages(trace, advantage)
        nodes = [node for trace in traces for node in trainable_nodes(trace)]
        if self.loss_aggregation == "prompt" and nodes:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            weight = 1.0 / sum(int(np.count_nonzero(node.mask)) for node in nodes)
            for node in nodes:
                rl = np.where(np.asarray(node.mask, dtype=bool), weight, 0.0).astype(np.float32)
                node.loss_weights = {**(node.loss_weights or {}), "rl": rl}
