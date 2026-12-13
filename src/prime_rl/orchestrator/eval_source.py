"""EvalSource: trigger-driven, finite-per-epoch pull of eval examples.

The policy watcher calls ``trigger(step)`` after each applied policy,
including startup. The dispatcher pulls via ``next_task()`` until
``bool(source) == False``. Constructed only when eval is configured."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from heapq import merge
from itertools import repeat
from operator import itemgetter
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.utils.eval import plan_rollouts

from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.orchestrator.eval_tasks import EvalTasks
from prime_rl.orchestrator.types import TaskRequest

if TYPE_CHECKING:
    from prime_rl.eval.resume import SavedEpisode
    from prime_rl.orchestrator.envs import EvalEnvs


@dataclass
class _Epoch:
    step: int
    requests: Iterator[TaskRequest]
    remaining: int
    rollouts: Counter[str]


def _resume_plan(name: str, tasks: Sequence[vf.Task], size: int, saved: list[SavedEpisode]):
    if isinstance(tasks, EvalTasks) and tasks.restored:
        matches, tasks.restored = tasks.restored, []
        for index, group in matches:
            kept = group if isinstance(group, list) else [group]
            yield index, name, kept, size - len(kept)
        return
    if not saved:
        return
    for index, (_, kept, missing) in enumerate(plan_rollouts(tasks, size, saved)):
        if kept:
            yield index, name, kept, missing


def _missing(skipped: bytearray) -> Iterator[int]:
    """Skip a long completed prefix without visiting each row on the event loop."""
    index = skipped.find(0)
    while index >= 0:
        yield index
        index = skipped.find(0, index + 1)


class EvalSource(Reconfigurable):
    """Finite-per-epoch source of eval examples."""

    def __init__(
        self,
        eval_envs: EvalEnvs,
        *,
        intervals: dict[str, int] | None = None,
        skip_first_step: bool = False,
        is_resumed: bool = False,
    ) -> None:
        """``intervals`` is the step interval per env of a training run's online evals;
        a standalone eval has none and fires every env on its one trigger."""
        self.skip_first_step = skip_first_step

        self.tasks_by_env: dict[str, Sequence[vf.Task]] = {}
        self.group_sizes: dict[str, int] = {}
        self.intervals: dict[str, int] = {}
        for env in eval_envs:
            self.tasks_by_env[env.name] = env.examples
            self.group_sizes[env.name] = env.config.group_size
            self.intervals[env.name] = intervals[env.name] if intervals is not None else 1

        self._epochs: deque[_Epoch] = deque()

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
        remaining = sum(len(self.tasks_by_env[name]) for name in fired)
        rollouts = Counter({name: len(self.tasks_by_env[name]) * self.group_sizes[name] for name in fired})
        # Only resume needs content hashes. Keep matches by occurrence so repeated
        # selections stay distinct and the queue never holds the saved episodes.
        skipped: dict[str, bytearray] = {}
        partial: dict[str, dict[int, tuple[str, int]]] = defaultdict(dict)
        plans = [_resume_plan(name, self.tasks_by_env[name], self.group_sizes[name], saved[name]) for name in fired]
        for index, name, kept, missing in merge(*plans, key=itemgetter(0)):
            group = vf.GroupInfo(id=str(uuid.uuid4()))
            for episode in kept:
                episode.group = group
            restored.extend(kept)
            rollouts[name] -= len(kept)
            if missing:
                partial[name][index] = (group.id, missing)
            else:
                if name not in skipped:
                    skipped[name] = bytearray(len(self.tasks_by_env[name]))
                skipped[name][index] = 1
                remaining -= 1
        if remaining:
            requests = self._requests(step, fired, skipped, partial)
            self._epochs.append(_Epoch(step, requests, remaining, rollouts))
        return fired, restored

    def _requests(
        self,
        step: int,
        fired: list[str],
        skipped: dict[str, bytearray],
        partial: dict[str, dict[int, tuple[str, int]]],
    ) -> Iterator[TaskRequest]:
        """Rotate at example granularity, skipping a restored occurrence in its original slot."""
        slots = (
            zip(
                _missing(skipped[name]) if name in skipped else range(len(self.tasks_by_env[name])),
                repeat(name),
                strict=False,
            )
            for name in fired
        )
        # Stable merge keeps source order for each index, including ragged sources.
        for index, name in merge(*slots, key=itemgetter(0)):
            tasks = self.tasks_by_env[name]
            group_id, owed = None, self.group_sizes[name]
            if name in partial:
                group_id, owed = partial[name].pop(index, (group_id, owed))
            yield TaskRequest(
                env_name=name,
                task=tasks[index],
                step=step,
                rollouts=owed,
                group_id=group_id or str(uuid.uuid4()),
            )

    def next_task(self) -> TaskRequest | None:
        """Pop the next eval task, or ``None`` when the queue is empty."""
        if not self._epochs:
            return None
        epoch = self._epochs[0]
        request = next(epoch.requests)
        assert request.rollouts is not None
        epoch.remaining -= 1
        epoch.rollouts[request.env_name] -= request.rollouts
        if not epoch.remaining:
            self._epochs.popleft()
        return request

    def cancel_step(self, step: int) -> Counter[str]:
        """Cancel unopened groups without walking the unconsumed part of the taskset."""
        cancelled: Counter[str] = Counter()
        for epoch in self._epochs:
            if epoch.step == step:
                cancelled.update(epoch.rollouts)
        self._epochs = deque(epoch for epoch in self._epochs if epoch.step != step)
        return cancelled

    def __bool__(self) -> bool:
        return bool(self._epochs)

    def __len__(self) -> int:
        return sum(epoch.remaining for epoch in self._epochs)
