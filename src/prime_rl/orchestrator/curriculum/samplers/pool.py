"""Difficulty-pool task sampling."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.orchestrator.algo.base import iter_trainable_traces, pass_rate
from prime_rl.orchestrator.curriculum.samplers.base import TaskSampler
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.configs.components.orchestrator.curriculum import DifficultyPoolSamplerConfig
    from prime_rl.env.heads import EpisodeHead


class DifficultyPoolSampler(TaskSampler):
    """Weight finite tasks by a pool derived from their latest group mean.

    Each pool's threshold is its inclusive maximum reward; the final pool is
    the catch-all. Unseen tasks have weight ``unseen_weight`` (neutral by default),
    so observations affect sampling immediately without requiring a full taskset pass.
    """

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
        ordered = sorted(self.pools.items(), key=lambda item: item[1].threshold)
        self._ordered_pools = tuple(ordered)
        self.task_rewards: dict[str, float] = {}
        self.task_pass_rates: dict[str, float] = {}
        self.pass_rate_window = (0.0, 1.0)

    def task_pool(self, task_key: str) -> str | None:
        """Return the task's current pool, or ``None`` until it has a score."""
        score = self.task_rewards.get(task_key)
        if score is None:
            return None
        for name, pool in self._ordered_pools:
            if score <= pool.threshold:
                return name
        return self._ordered_pools[-1][0]

    def __next__(self) -> vf.Task:
        lower, upper = self.pass_rate_window
        weights = []
        for key in self.keys:
            rate = self.task_pass_rates.get(key)
            if rate is not None and not lower <= rate <= upper:
                weights.append(0.0)
                continue
            pool = self.task_pool(key)
            weights.append(self.unseen_weight if pool is None else self.pools[pool].weight)
        if not any(weights):
            raise RuntimeError("DifficultyPoolSampler has no tasks in a pool with positive weight")
        return self.rng.choices(self.tasks, weights=weights, k=1)[0]

    def find_task(self, key: str) -> vf.Task | None:
        return self.tasks_by_key.get(key)

    def observe(self, group: list[EpisodeHead]) -> None:
        rewards = [
            trace.reward
            for episode in group
            for trace in episode.traces
            if episode.ok and not trace.has_error and trace.agent.trainable and trace.num_turns > 0
        ]
        if not rewards:
            return
        task = group[0].task
        if task.key is None:
            raise ValueError("A finalized group is missing Task.key")
        self.task_rewards[task.key] = sum(rewards) / len(rewards)
        # Reward pools also observe traces without sampled tokens. The window uses only training survivors.
        survivors = [trace for _, trace in iter_trainable_traces(group)]
        if survivors:
            self.task_pass_rates[task.key] = pass_rate(survivors)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "task_rewards": dict(self.task_rewards),
            "task_pass_rates": dict(self.task_pass_rates),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore rewards of tasks still in the taskset; new tasks start unseen."""
        self.rng.setstate(state_dict["rng"])
        task_rewards = state_dict["task_rewards"]
        self.task_rewards = {key: reward for key, reward in task_rewards.items() if key in self.tasks_by_key}
        self.task_pass_rates = {
            key: rate for key, rate in state_dict.get("task_pass_rates", {}).items() if key in self.tasks_by_key
        }
        if removed := len(task_rewards) - len(self.task_rewards):
            get_logger().info(f"Dropped the rewards of {removed} task(s) no longer in the taskset")

    def metrics(self) -> dict[str, float]:
        occupancy = dict.fromkeys(self.pools, 0)
        for task_key in self.task_rewards:
            pool = self.task_pool(task_key)
            if pool is not None:
                occupancy[pool] += 1
        return {
            "pool/unseen": float(len(self.tasks_by_key) - len(self.task_rewards)),
            **{f"pool/{name}": float(count) for name, count in occupancy.items()},
        }
