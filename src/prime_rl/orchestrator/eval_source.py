"""EvalSource: trigger-driven, finite-per-epoch pull of eval examples.

The policy watcher calls ``trigger(step)`` after each applied policy,
including startup. The dispatcher pulls via ``next_task()`` until
``bool(source) == False``. Constructed only when eval is configured."""

from __future__ import annotations

import uuid
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.utils.eval import plan_rollouts

from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.eval.ordering import TaskOrder, load_task_mean_rewards, order_tasks
from prime_rl.orchestrator.types import TaskRequest
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.eval.resume import SavedEpisode
    from prime_rl.orchestrator.envs import EvalEnvs


class EvalSource(Reconfigurable):
    """Finite-per-epoch source of eval examples."""

    def __init__(
        self,
        eval_envs: EvalEnvs,
        *,
        intervals: dict[str, int] | None = None,
        skip_first_step: bool = False,
        is_resumed: bool = False,
        task_order: TaskOrder = "default",
        task_order_seed: int = 0,
        task_order_from: Path | None = None,
        task_order_scores: Mapping[str, float] | None = None,
        wave_size: int | None = None,
    ) -> None:
        """``intervals`` is the step interval per env of a training run's online evals;
        a standalone eval has none and fires every env on its one trigger."""
        if wave_size is not None and wave_size < 1:
            raise ValueError(f"wave_size must be >= 1 or None, got {wave_size}")

        self.skip_first_step = skip_first_step
        self.task_order = task_order
        self.task_order_seed = task_order_seed
        self.task_order_from = task_order_from
        self.wave_size = wave_size

        scores: Mapping[str, float] | None = task_order_scores
        if task_order == "rqmc" and scores is None:
            if task_order_from is None:
                get_logger().warning("task_order='rqmc' configured without task_order_from; falling back to 'shuffled'")
            elif not task_order_from.exists():
                get_logger().warning(
                    f"task_order_from path '{task_order_from}' does not exist; falling back to 'shuffled'"
                )
            else:
                loaded = load_task_mean_rewards(task_order_from)
                if not loaded:
                    get_logger().warning(
                        f"No trace rewards found under '{task_order_from}'; falling back to 'shuffled'"
                    )
                else:
                    scores = loaded

        self.tasks_by_env: dict[str, list[vf.Task]] = {}
        self.group_sizes: dict[str, int] = {}
        self.intervals: dict[str, int] = {}
        for env in eval_envs:
            self.tasks_by_env[env.name] = order_tasks(
                env.examples,
                order=task_order,
                seed=task_order_seed,
                scores=scores,
            )
            self.group_sizes[env.name] = env.config.group_size
            self.intervals[env.name] = intervals[env.name] if intervals is not None else 1

        self.queue: deque[TaskRequest] = deque()
        # Per-(env_name, step) queue of unreleased waves. Each wave is a tuple of
        # ``(requests, restored_episodes, total_wave_rollouts)`` where ``total_wave_rollouts``
        # is the full planned rollout count for that wave (restored + owed).
        self.future_waves: dict[tuple[str, int], deque[tuple[list[TaskRequest], list[SavedEpisode], int]]] = {}
        # Restored episodes belonging to waves released after Wave 0, drained by ``EvalRunner``.
        self._released_restored: list[tuple[int, SavedEpisode]] = []
        # Rollout count expected in the currently active wave for each (env_name, step)
        # when wave gating is enabled (sum of restored + owed rollouts in the wave).
        self.active_wave_rollouts: dict[tuple[str, int], int] = {}

        # A fresh run evaluates the base policy. Resumed runs apply interval
        # rules to the loaded checkpoint and later policies.
        self.first_trigger = not is_resumed

    def reconfigure(self, update: ConfigUpdate) -> None:
        """New intervals apply from the next policy update; an epoch already queued runs out."""
        self.intervals = dict(update.config.eval.intervals)

    def trigger(
        self, step: int, *, force: bool = False, completed: Iterable[SavedEpisode] = ()
    ) -> tuple[list[str], list[SavedEpisode]]:
        """Fire eligible envs and return their names and matched saved episodes. On resume
        ``first_trigger`` is False, so the startup/base eval doesn't re-run.
        ``force`` fires every env regardless of interval (e.g. the evals process's
        final-checkpoint eval)."""
        is_first, self.first_trigger = self.first_trigger, False
        if is_first and self.skip_first_step:
            return [], []
        fired = [
            name
            for name, interval in self.intervals.items()
            if (is_first or force or step % interval == 0) and self.tasks_by_env[name]
        ]
        saved: dict[str, list[SavedEpisode]] = defaultdict(list)
        for episode in completed:
            saved[episode.env.name or episode.env.id].append(episode)
        restored: list[SavedEpisode] = []

        if self.wave_size is None:
            # Round-robin across fired envs (A₁, B₁, A₂, B₂, …) so the
            # dispatcher rotates at example granularity. ``try_schedule``'s
            # continue-group branch still keeps each example's group_size
            # rollouts back-to-back, so per-example prefix-cache locality holds
            iters = [
                iter(plan_rollouts(self.tasks_by_env[name], self.group_sizes[name], saved[name])) for name in fired
            ]
            for round_tasks in zip_longest(*iters):
                for env_name, planned in zip(fired, round_tasks, strict=True):
                    if planned is None:
                        continue
                    task, kept, rollouts = planned
                    # Each selected occurrence owns one group, including its restored episodes.
                    group = vf.GroupInfo(id=str(uuid.uuid4()))
                    for episode in kept:
                        episode.group = group
                    restored.extend(kept)
                    if rollouts > 0:
                        self.queue.append(
                            TaskRequest(env_name=env_name, task=task, step=step, rollouts=rollouts, group_id=group.id)
                        )
            return fired, restored

        # Wave-gated dispatch: partition each fired env's planned tasks into fixed-size
        # waves of ``self.wave_size`` tasks, enqueue Wave 0 (round-robin across envs) and
        # return only Wave 0's restored episodes. Subsequent waves (and their restored
        # episodes) stay in ``self.future_waves`` until released so future restored
        # episodes cannot prematurely satisfy earlier wave boundaries or persist after
        # an early stop.
        wave0_by_env: list[tuple[str, list[TaskRequest]]] = []
        for env_name in fired:
            group_size = self.group_sizes[env_name]
            plan = plan_rollouts(self.tasks_by_env[env_name], group_size, saved[env_name])
            waves: deque[tuple[list[TaskRequest], list[SavedEpisode], int]] = deque()
            for start in range(0, len(plan), self.wave_size):
                chunk = plan[start : start + self.wave_size]
                wave_requests: list[TaskRequest] = []
                wave_restored: list[SavedEpisode] = []
                wave_rollouts = 0
                for task, kept, rollouts in chunk:
                    group = vf.GroupInfo(id=str(uuid.uuid4()))
                    for episode in kept:
                        episode.group = group
                    wave_restored.extend(kept)
                    wave_rollouts += len(kept) + rollouts
                    if rollouts > 0:
                        wave_requests.append(
                            TaskRequest(env_name=env_name, task=task, step=step, rollouts=rollouts, group_id=group.id)
                        )
                waves.append((wave_requests, wave_restored, wave_rollouts))

            key = (env_name, step)
            if waves:
                wave0_requests, wave0_restored, wave0_rollouts = waves.popleft()
                wave0_by_env.append((env_name, wave0_requests))
                restored.extend(wave0_restored)
                self.active_wave_rollouts[key] = wave0_rollouts
                if waves:
                    self.future_waves[key] = waves
                else:
                    self.future_waves.pop(key, None)

        if wave0_by_env:
            iters = [iter(requests) for _, requests in wave0_by_env]
            for round_tasks in zip_longest(*iters):
                for request in round_tasks:
                    if request is not None:
                        self.queue.append(request)

        return fired, restored

    def wave_expected_for(self, env_name: str, step: int) -> int | None:
        """Expected rollout count for the active wave of ``(env_name, step)``, or ``None`` if not wave-gated."""
        return self.active_wave_rollouts.get((env_name, step))

    def has_future_waves(self, env_name: str, step: int) -> bool:
        """Whether ``(env_name, step)`` still has unreleased waves waiting."""
        return bool(self.future_waves.get((env_name, step)))

    def release_next_wave(self, env_name: str, step: int) -> int:
        """Enqueue the next pending wave for ``(env_name, step)``.

        Returns the total rollout count of the released wave (including any already-restored
        episodes accounted for in that wave), or ``0`` if no further waves remain.
        """
        key = (env_name, step)
        waves = self.future_waves.get(key)
        if not waves:
            self.future_waves.pop(key, None)
            self.active_wave_rollouts.pop(key, None)
            return 0
        wave_requests, wave_restored, wave_rollouts = waves.popleft()
        if not waves:
            self.future_waves.pop(key, None)
        self.active_wave_rollouts[key] = wave_rollouts
        if wave_restored:
            self._released_restored.extend((step, episode) for episode in wave_restored)
        for request in wave_requests:
            self.queue.append(request)
        return wave_rollouts

    def take_restored(self, *, step: int | None = None) -> list[SavedEpisode]:
        """Drain and return restored episodes from waves released since the last call."""
        if not self._released_restored:
            return []
        if step is None:
            episodes = [episode for _, episode in self._released_restored]
            self._released_restored = []
            return episodes
        episodes = [episode for ep_step, episode in self._released_restored if ep_step == step]
        self._released_restored = [
            (ep_step, episode) for ep_step, episode in self._released_restored if ep_step != step
        ]
        return episodes

    def drop_future_waves(self, env_name: str, step: int) -> tuple[list[TaskRequest], int]:
        """Discard all unreleased waves for ``(env_name, step)``.

        Returns ``(dropped_requests, total_wave_rollouts)`` where ``total_wave_rollouts``
        includes every planned rollout in the dropped waves (both owed and restored).
        """
        key = (env_name, step)
        self.active_wave_rollouts.pop(key, None)
        waves = self.future_waves.pop(key, None)
        if not waves:
            return [], 0
        dropped: list[TaskRequest] = []
        total_rollouts = 0
        for wave_requests, _, wave_rollouts in waves:
            dropped.extend(wave_requests)
            total_rollouts += wave_rollouts
        return dropped, total_rollouts

    def next_task(self) -> TaskRequest | None:
        """Pop the next eval task, or ``None`` when the queue is empty."""
        if not self.queue:
            return None
        return self.queue.popleft()

    def cancel_step(self, step: int) -> list[TaskRequest]:
        """Remove and return queued and pending-wave examples for a superseded eval step."""
        cancelled = [request for request in self.queue if request.step == step]
        self.queue = deque(request for request in self.queue if request.step != step)
        keys = [key for key in self.future_waves if key[1] == step]
        for key in keys:
            waves = self.future_waves.pop(key)
            for wave_requests, _, _ in waves:
                cancelled.extend(wave_requests)
        for key in [k for k in self.active_wave_rollouts if k[1] == step]:
            self.active_wave_rollouts.pop(key, None)
        self._released_restored = [(ep_step, ep) for ep_step, ep in self._released_restored if ep_step != step]
        return cancelled

    def total_queued_rollouts(self, *, step: int | None = None, env_names: Iterable[str] | None = None) -> int:
        """Total rollouts still owed across the active queue and all unreleased future waves."""
        env_set = set(env_names) if env_names is not None else None
        total = 0
        for request in self.queue:
            if (step is None or request.step == step) and (env_set is None or request.env_name in env_set):
                total += request.rollouts or 0
        for (env_name, wave_step), waves in self.future_waves.items():
            if (step is None or wave_step == step) and (env_set is None or env_name in env_set):
                for wave_requests, _, _ in waves:
                    for request in wave_requests:
                        total += request.rollouts or 0
        return total

    def total_restored_count(self, *, step: int | None = None, env_names: Iterable[str] | None = None) -> int:
        """Count of restored episodes still buffered in unreleased future waves."""
        env_set = set(env_names) if env_names is not None else None
        total = 0
        for (env_name, wave_step), waves in self.future_waves.items():
            if (step is None or wave_step == step) and (env_set is None or env_name in env_set):
                for _, wave_restored, _ in waves:
                    total += len(wave_restored)
        return total

    def queued_sources(self) -> set[str]:
        """Sources with rollouts still owed by unopened tasks (in the active queue or future waves)."""
        sources = {request.env_name for request in self.queue if request.rollouts}
        for (env_name, _), waves in self.future_waves.items():
            if any(request.rollouts for wave_requests, _, _ in waves for request in wave_requests):
                sources.add(env_name)
        return sources

    def __bool__(self) -> bool:
        return bool(self.queue)

    def __len__(self) -> int:
        return len(self.queue)
