from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import CostLengthPenaltyConfig, LinearSubagentLengthPenaltyConfig
from prime_rl.orchestrator.algo.base import Algorithm, is_solved_all, is_solved_none, iter_trainable_traces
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


def load_check_baseline(path: str) -> dict[str, list[str] | dict[str, list[str]]]:
    """Task name -> its start-state grading: a list of the checks passing on the unmodified start, or
    ``{"fail": [...]}`` with the ones failing there (``CheckBonusConfig.baseline``). Re-read when the file changes, so
    a baseline can grow while the run trains (replace it atomically)."""
    return _read_check_baseline(path, Path(path).stat().st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _read_check_baseline(path: str, mtime_ns: int) -> dict[str, list[str] | dict[str, list[str]]]:
    return json.loads(Path(path).read_text())


def check_bonus(
    traces: list[TraceHead], rewards: torch.Tensor, regression: str | None = None, baseline: str | None = None
) -> torch.Tensor:
    """Each failed rollout's share of its group's contested target-check weight. Over the group's graded rollouts
    (``check_results``), a check passed by a share p of them weighs 1 - p; only contested checks (0 < p < 1) count, so
    a check every rollout passes or none passes changes nothing. A failed rollout earns the weight of the contested
    targets it passed over the weight of all contested targets, and none if it fails a regression check another graded
    rollout passes. With ``baseline``, regression checks are the ones passing on the unmodified start and targets the
    rest, and a task missing from it earns no bonus; without it, every check is a target and regression checks are the
    ones matching ``regression`` (a regex searched in the check key). Solved (reward >= 1) and ungraded rollouts earn
    0."""
    import torch

    def passes(trace: TraceHead, check: str) -> bool:
        return trace.check_results.get(check, trace.check_failed_only)

    graded = [trace for trace in traces if trace.check_results is not None]
    checks = set().union(*(trace.check_results for trace in graded))
    name = traces[0].task.name
    start = load_check_baseline(baseline).get(name) if baseline and name else None
    if baseline and start is None:
        return torch.zeros(len(traces), dtype=torch.float64)
    if isinstance(start, dict):
        checks |= set(start["fail"])
        regressing = lambda check: check not in start["fail"]  # noqa: E731
    elif start is not None:
        regressing = set(start).__contains__
    else:
        regressing = lambda check: bool(regression and re.search(regression, check))  # noqa: E731
    passed = {check: sum(passes(trace, check) for trace in graded) for check in checks}
    guards = {check for check, n in passed.items() if n and regressing(check)}
    weights = {
        check: 1.0 - n / len(graded)
        for check, n in passed.items()
        if 0 < n < len(graded) and not (start is not None and regressing(check))
    }
    total = sum(weights.values())

    def share(trace: TraceHead, reward: float) -> float:
        if trace.check_results is None or reward >= 1.0 or total == 0:
            return 0.0
        if any(not passes(trace, check) for check in guards):
            return 0.0
        return sum(weight for check, weight in weights.items() if passes(trace, check)) / total

    return torch.tensor(
        [share(trace, reward) for trace, reward in zip(traces, rewards.tolist(), strict=True)], dtype=torch.float64
    )


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.check_bonus = config.check_bonus
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty
        self.check_bonus = config.check_bonus

    @property
    def trains_unsolved(self) -> bool:
        return self.check_bonus is not None

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = self.length_penalty
        if self.check_bonus is not None and is_solved_none(traces):
            # A group where nothing solved trains on its check bonus alone; the sink skips it when the bonuses tie.
            bonus = check_bonus(traces, rewards, self.check_bonus.regression, self.check_bonus.baseline)
            shaped_rewards = rewards + (self.check_bonus.scale * bonus).to(rewards.dtype)
        elif length_penalty is None or is_solved_none(traces) or is_solved_all(traces):
            # Solved-none and solved-all groups are never trained on, so length penalty does not apply.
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
