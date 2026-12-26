"""Difficulty-pool task sampling."""

from __future__ import annotations

import random
from bisect import bisect_left, insort
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.orchestrator.algo.base import iter_trainable_traces, pass_rate, pass_rate_skip_reason
from prime_rl.orchestrator.curriculum.samplers.base import TaskSampler
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.configs.components.orchestrator.curriculum import DifficultyPoolSamplerConfig
    from prime_rl.env.heads import EpisodeHead

# A bucket is a task's effective sampling category: ("unseen", None),
# ("eligible", None) / ("pool", name) for drawable tasks, and
# ("filtered", None) for pass-rate-filtered tasks (weight 0). Tuple keys
# cannot collide with a user-named pool.
_Bucket = tuple[str, str | None]


class DifficultyPoolSampler(TaskSampler):
    """Filter finite tasks by pass rate and optionally weight them by mean reward."""

    def __init__(
        self,
        config: DifficultyPoolSamplerConfig,
        tasks: Sequence[vf.Task] | Iterator[vf.Task],
    ) -> None:
        if not isinstance(tasks, Sequence):
            raise ValueError("DifficultyPoolSampler requires a finite taskset")
        self.tasks = tuple(tasks)
        if not self.tasks:
            raise ValueError("DifficultyPoolSampler requires at least one task")
        # Task.key hashes the task data, so compute each key once.
        self.keys = [task.key for task in self.tasks]
        duplicates = {key for key, count in Counter(self.keys).items() if count > 1}
        if duplicates:
            raise ValueError(f"Task keys must be unique within a taskset: {sorted(duplicates)}")
        self.tasks_by_key = dict(zip(self.keys, self.tasks))
        self.rng = random.Random(config.seed)
        self.pools = config.pools
        self.unseen_weight = config.unseen_weight
        self._ordered_pools = sorted((self.pools or {}).items(), key=lambda item: item[1].threshold)
        self.task_rewards: dict[str, float] = {}
        self.task_pass_rates: dict[str, float] = {}
        # Per-bucket member task indices, kept sorted by task index and
        # maintained incrementally so a draw never rescans the taskset.
        # Sorted order is canonical: a restored sampler holds the same
        # lists as the live one, so resumed draws match exactly.
        self._task_index = {key: index for index, key in enumerate(self.keys)}
        self._members: dict[_Bucket, list[int]] = {}
        self._pass_rate_window = (0.0, 1.0)
        self._rebuild_members()

    @property
    def pass_rate_window(self) -> tuple[float, float]:
        return self._pass_rate_window

    @pass_rate_window.setter
    def pass_rate_window(self, window: tuple[float, float]) -> None:
        # Curriculum.reconfigure sets this externally; bucket membership
        # depends on it, so rebuild (O(N) on reconfigure, not per draw).
        if window != self._pass_rate_window:
            self._pass_rate_window = window
            self._rebuild_members()

    def task_pool(self, task_key: str) -> str | None:
        """Return the task's current pool, or None until it has a score."""
        if self.pools is None:
            rate = self.task_pass_rates.get(task_key)
            if rate is None:
                return None
            return "filtered" if self._filtered(rate) else "eligible"
        score = self.task_rewards.get(task_key)
        if score is None:
            return None
        for name, pool in self._ordered_pools:
            if score <= pool.threshold:
                return name
        return self._ordered_pools[-1][0]

    def _filtered(self, rate: float) -> bool:
        lower, upper = self.pass_rate_window
        return pass_rate_skip_reason(rate, lower, upper, skip_solved_all=self.pools is None) is not None

    def _bucket(self, key: str) -> _Bucket:
        rate = self.task_pass_rates.get(key)
        if rate is not None and self._filtered(rate):
            return ("filtered", None)
        if self.pools is None:
            return ("unseen", None) if rate is None else ("eligible", None)
        pool = self.task_pool(key)
        return ("unseen", None) if pool is None else ("pool", pool)

    def _bucket_weight(self, bucket: _Bucket) -> float:
        kind, name = bucket
        if kind == "filtered":
            return 0.0
        if kind == "unseen":
            return self.unseen_weight
        if kind == "eligible":
            return 1.0
        assert name is not None and self.pools is not None
        return self.pools[name].weight

    def _rebuild_members(self) -> None:
        buckets: list[_Bucket] = [("unseen", None), ("filtered", None)]
        if self.pools is None:
            buckets.append(("eligible", None))
        else:
            buckets.extend(("pool", name) for name, _ in self._ordered_pools)
        self._members = {bucket: [] for bucket in buckets}
        for index, key in enumerate(self.keys):
            self._members[self._bucket(key)].append(index)

    def _move(self, key: str, old_bucket: _Bucket, new_bucket: _Bucket) -> None:
        if old_bucket == new_bucket:
            return
        index = self._task_index[key]
        members = self._members[old_bucket]
        del members[bisect_left(members, index)]
        insort(self._members[new_bucket], index)

    def __next__(self) -> vf.Task:
        # Pick a bucket with probability proportional to weight * members,
        # then a uniform member: each task keeps probability weight / total.
        buckets = [(bucket, self._bucket_weight(bucket)) for bucket in self._members]
        total = sum(weight * len(self._members[bucket]) for bucket, weight in buckets)
        if not total:
            raise RuntimeError("DifficultyPoolSampler has no tasks with positive weight after pass-rate filtering")
        pick = self.rng.random() * total
        for bucket, weight in buckets:
            members = self._members[bucket]
            pick -= weight * len(members)
            if pick < 0:
                return self.tasks[members[self.rng.randrange(len(members))]]
        # Only reachable through floating-point rounding at pick == total.
        bucket = next(bucket for bucket, weight in reversed(buckets) if weight and self._members[bucket])
        members = self._members[bucket]
        return self.tasks[members[self.rng.randrange(len(members))]]

    def find_task(self, key: str) -> vf.Task | None:
        return self.tasks_by_key.get(key)

    def observe(self, group: list[EpisodeHead]) -> None:
        key = group[0].task.key
        if key is None:
            raise ValueError("A finalized group is missing Task.key")
        old_bucket = self._bucket(key) if key in self.tasks_by_key else None
        survivors = [trace for _, trace in iter_trainable_traces(group)]
        if survivors:
            env = group[0].env
            self.task_pass_rates[key] = pass_rate(survivors, env.name or env.id)
        if self.pools is not None:
            # Explicit reward pools also observe scored traces without sampled tokens.
            rewards = [
                trace.reward
                for episode in group
                for trace in episode.traces
                if episode.ok and not trace.has_error and trace.agent.trainable and trace.num_turns > 0
            ]
            if rewards:
                self.task_rewards[key] = sum(rewards) / len(rewards)
        if old_bucket is not None:
            self._move(key, old_bucket, self._bucket(key))

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "task_rewards": dict(self.task_rewards),
            "task_pass_rates": dict(self.task_pass_rates),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore observations for tasks still in the taskset."""
        self.rng.setstate(state_dict["rng"])
        # TODO(0.16.0): read `state_dict["task_pass_rates"]`. The default reads checkpoints saved before it.
        self.task_pass_rates = {
            key: rate for key, rate in state_dict.get("task_pass_rates", {}).items() if key in self.tasks_by_key
        }
        if self.pools is None:
            self._rebuild_members()
            return
        task_rewards = state_dict["task_rewards"]
        self.task_rewards = {key: reward for key, reward in task_rewards.items() if key in self.tasks_by_key}
        if removed := len(task_rewards) - len(self.task_rewards):
            get_logger().info(f"Dropped the rewards of {removed} task(s) no longer in the taskset")
        self._rebuild_members()

    def metrics(self) -> dict[str, float]:
        if self.pools is None:
            observed = self.task_pass_rates
            names = ("eligible", "filtered")
        else:
            observed = self.task_rewards
            names = tuple(self.pools)
        occupancy = Counter(self.task_pool(key) for key in observed)
        return {
            "pool/unseen": float(len(self.tasks_by_key) - len(observed)),
            **{f"pool/{name}": float(occupancy[name]) for name in names},
        }
