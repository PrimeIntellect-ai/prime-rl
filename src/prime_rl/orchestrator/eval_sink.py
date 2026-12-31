"""Evaluation sink — assembles per-environment eval epochs from completed episodes.

Each arriving episode, dispatch failure, or cancellation is folded into an
``EvalAccumulator`` immediately so the sink retains only compact numeric
statistics rather than every ``EpisodeHead`` for the whole epoch.

When ``early_stop=True``, the sink also tracks per-group completion in
deterministic planned task order so paired sequential gatekeeping evaluates
only on complete multiples of ``CHECK_EVERY_TASKS`` (guarding against async
completion-time bias).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from prime_rl.eval.gatekeeper import (
    CHECK_EVERY_TASKS,
    MIN_TASKS,
    GatekeeperResult,
    PairedGatekeeper,
    TaskBaseline,
    extract_episode_score_and_duration,
)
from prime_rl.orchestrator.envs import EvalEnvs
from prime_rl.orchestrator.metrics import EvalAccumulator
from prime_rl.orchestrator.types import DispatchFailure, EvalBatch, GroupCancellation
from prime_rl.orchestrator.utils import episode_env_name, episode_group_id, eval_work
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead


@dataclass
class _EpochState:
    env_name: str
    step: int
    group_size: int
    planned_groups: list[tuple[str, str]]
    gatekeeper: PairedGatekeeper | None = None
    group_index: dict[str, int] = field(init=False)
    group_attempts: list[int] = field(init=False)
    group_rewards: list[list[float]] = field(init=False)
    group_durations: list[list[float]] = field(init=False)
    prefix_completed: int = 0
    last_checked_prefix: int = 0
    early_stop_disabled: bool = False
    stop_result: GatekeeperResult | None = None
    win_result: GatekeeperResult | None = None
    promoted: bool = False

    def __post_init__(self) -> None:
        n = len(self.planned_groups)
        self.group_index = {group_id: idx for idx, (group_id, _) in enumerate(self.planned_groups)}
        self.group_attempts = [0] * n
        self.group_rewards = [[] for _ in range(n)]
        self.group_durations = [[] for _ in range(n)]

    def advance_prefix(self) -> None:
        n = len(self.planned_groups)
        while self.prefix_completed < n and self.group_attempts[self.prefix_completed] >= self.group_size:
            self.prefix_completed += 1

    def scored_prefix(self, count: int) -> list[tuple[str, float]]:
        pairs: list[tuple[str, float]] = []
        for idx in range(min(count, len(self.planned_groups))):
            rewards = self.group_rewards[idx]
            if not rewards:
                continue
            _, task_hash = self.planned_groups[idx]
            pairs.append((task_hash, sum(rewards) / len(rewards)))
        return pairs

    def completed_groups_count(self) -> int:
        return sum(1 for attempts in self.group_attempts if attempts >= self.group_size)

    def task_baselines(self) -> dict[str, TaskBaseline]:
        rewards_by_hash: dict[str, list[float]] = defaultdict(list)
        durations_by_hash: dict[str, list[float]] = defaultdict(list)
        for idx, (_, task_hash) in enumerate(self.planned_groups):
            rewards = self.group_rewards[idx]
            if not rewards:
                continue
            rewards_by_hash[task_hash].extend(rewards)
            durations_by_hash[task_hash].extend(self.group_durations[idx])
        return {
            task_hash: TaskBaseline(
                mean_reward=sum(values) / len(values),
                durations=tuple(durations_by_hash[task_hash]),
            )
            for task_hash, values in rewards_by_hash.items()
        }


class EvalSink:
    """Aggregate completed evaluation episodes into per-environment epochs."""

    def __init__(
        self,
        *,
        eval_envs: EvalEnvs,
        early_stop: bool = False,
    ) -> None:
        self.eval_envs = eval_envs
        self.early_stop = early_stop
        self.pending: dict[tuple[str, int], EvalAccumulator] = {}
        self._epochs: dict[tuple[str, int], _EpochState] = {}
        self._pending_early_stops: list[tuple[str, int, GatekeeperResult]] = []

    def register_epoch(
        self,
        env_name: str,
        step: int,
        *,
        planned_groups: Sequence[tuple[str, str]],
        gatekeeper: PairedGatekeeper | None = None,
    ) -> None:
        """Register deterministic planned task order and optional gatekeeper for an epoch."""
        self._epochs[(env_name, step)] = _EpochState(
            env_name=env_name,
            step=step,
            group_size=self.group_size_for(env_name),
            planned_groups=list(planned_groups),
            gatekeeper=gatekeeper,
        )

    def disable_early_stop_for_step(self, step: int) -> None:
        """Disable sequential early-stop checks for all active epochs of ``step``."""
        for (_, epoch_step), state in self._epochs.items():
            if epoch_step == step:
                state.early_stop_disabled = True

    def drain_early_stops(self) -> list[tuple[str, int, GatekeeperResult]]:
        """Return and clear pending ``(env_name, step, result)`` early-stop decisions."""
        out, self._pending_early_stops = self._pending_early_stops, []
        return out

    def _accumulator(self, key: tuple[str, int]) -> EvalAccumulator:
        acc = self.pending.get(key)
        if acc is None:
            env_name, _ = key
            acc = EvalAccumulator(env_name, group_size=self.group_size_for(env_name))
            self.pending[key] = acc
        return acc

    def _maybe_check_gatekeeper(self, state: _EpochState) -> None:
        if not self.early_stop:
            return
        if state.gatekeeper is None or state.early_stop_disabled or state.stop_result is not None:
            return

        while (next_k := state.last_checked_prefix + CHECK_EVERY_TASKS) <= state.prefix_completed:
            state.last_checked_prefix = next_k
            if next_k < MIN_TASKS:
                continue
            scored = state.scored_prefix(next_k)
            result = state.gatekeeper.evaluate(scored)
            if result.decision in ("challenger_lost", "tie"):
                state.stop_result = result
                self._pending_early_stops.append((state.env_name, state.step, result))
                get_logger().info(
                    f"Early-stop gatekeeper (posterior_eol) triggered for {state.env_name} "
                    f"(Step {state.step}): decision={result.decision} at {result.n_paired}/{result.population_size} "
                    f"paired tasks | delta={result.delta_hat:+.4f} se={result.se_wor:.4f} | {result.reason}"
                )
                return
            if result.decision == "challenger_won":
                state.early_stop_disabled = True
                state.win_result = result
                state.promoted = True
                get_logger().success(
                    f"Early-stop gatekeeper (posterior_eol) for {state.env_name} (Step {state.step}): "
                    f"challenger_won at {result.n_paired}/{result.population_size} paired tasks "
                    f"| delta={result.delta_hat:+.4f} se={result.se_wor:.4f} ({result.reason}) "
                    "- disabling early-stop to complete 100% of tasks"
                )
                return

    def add(self, episode: EpisodeHead) -> EvalBatch | None:
        key = (episode_env_name(episode), eval_work(episode).step)
        self._accumulator(key).add_episode(episode)

        state = self._epochs.get(key)
        if state is not None and episode.group is not None:
            group_id = episode_group_id(episode)
            idx = state.group_index.get(group_id)
            if idx is not None:
                state.group_attempts[idx] += 1
                extracted = extract_episode_score_and_duration(episode)
                if extracted is not None:
                    reward, duration = extracted
                    state.group_rewards[idx].append(reward)
                    state.group_durations[idx].append(duration)
                state.advance_prefix()
                self._maybe_check_gatekeeper(state)

        return self._complete(key)

    def fail(self, failure: DispatchFailure) -> EvalBatch | None:
        """Count a dispatch failure toward its eval epoch so the batch still finalizes."""
        if failure.kind != "eval":
            raise ValueError(f"EvalSink cannot process a {failure.kind} dispatch failure")
        key = (failure.env_name, failure.step)
        self._accumulator(key).add_failure(failure)

        state = self._epochs.get(key)
        if state is not None:
            idx = state.group_index.get(failure.group_id)
            if idx is not None:
                state.group_attempts[idx] += 1
                state.advance_prefix()
                self._maybe_check_gatekeeper(state)

        return self._complete(key)

    def cancel(self, cancellation: GroupCancellation) -> EvalBatch | None:
        """Count a dispatcher-cancelled group toward its eval epoch."""
        if cancellation.kind != "eval":
            raise ValueError(f"EvalSink cannot process a {cancellation.kind} group cancellation")
        key = (cancellation.env_name, cancellation.step)
        self._accumulator(key).add_cancellation(cancellation.count)

        state = self._epochs.get(key)
        if state is not None and cancellation.reason == "superseded":
            state.early_stop_disabled = True

        return self._complete(key)

    def _complete(self, key: tuple[str, int]) -> EvalBatch | None:
        env_name, _ = key
        acc = self.pending.get(key)
        if acc is not None and acc.total_attempts >= self.batch_size_for(env_name):
            return self.process_batch(key)
        return None

    def group_size_for(self, env_name: str) -> int:
        return self.eval_envs.get(env_name).config.group_size

    def batch_size_for(self, env_name: str) -> int:
        """Every rollout of an env's epoch: its examples times its group size."""
        env = self.eval_envs.get(env_name)
        return len(env.examples) * env.config.group_size

    def batch_progress(self) -> list[tuple[str, int, int, int]]:
        """``(env, step, arrived, expected)`` per epoch in progress."""
        return [
            (env_name, step, acc.total_attempts, self.batch_size_for(env_name))
            for (env_name, step), acc in self.pending.items()
        ]

    def process_batch(self, key: tuple[str, int]) -> EvalBatch:
        env_name, step = key
        acc = self.pending.pop(key, None) or EvalAccumulator(env_name, group_size=self.group_size_for(env_name))
        state = self._epochs.pop(key, None)
        if state is None:
            return EvalBatch(env_name=env_name, step=step, accumulator=acc)

        tasks_total = len(state.planned_groups)
        task_scores = state.task_baselines()
        if state.stop_result is not None:
            res = state.stop_result
            return EvalBatch(
                env_name=env_name,
                step=step,
                accumulator=acc,
                early_stopped=True,
                stop_reason=f"{res.decision}: {res.reason}",
                paired_delta=res.delta_hat,
                paired_se=res.se_wor,
                tasks_evaluated=res.n_paired,
                tasks_total=tasks_total,
                promoted=False,
                task_scores=task_scores,
            )

        paired_delta: float | None = None
        paired_se: float | None = None
        tasks_evaluated = state.completed_groups_count()
        promoted = False
        if state.gatekeeper is not None and acc.cancelled == 0:
            final_res = state.gatekeeper.evaluate(state.scored_prefix(tasks_total))
            if final_res.n_paired > 0:
                paired_delta = final_res.delta_hat
                paired_se = final_res.se_wor
                tasks_evaluated = final_res.n_paired
                promoted = final_res.delta_hat > 0.0

        return EvalBatch(
            env_name=env_name,
            step=step,
            accumulator=acc,
            early_stopped=False,
            stop_reason=None,
            paired_delta=paired_delta,
            paired_se=paired_se,
            tasks_evaluated=tasks_evaluated,
            tasks_total=tasks_total,
            promoted=promoted,
            task_scores=task_scores,
        )
