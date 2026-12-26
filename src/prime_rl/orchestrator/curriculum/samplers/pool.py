"""Difficulty-pool task sampling."""

from __future__ import annotations

import random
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
        self.pass_rate_window = (0.0, 1.0)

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

    def _weight(self, key: str) -> float:
        rate = self.task_pass_rates.get(key)
        if rate is not None and self._filtered(rate):
            return 0.0
        if self.pools is None:
            return self.unseen_weight if rate is None else 1.0
        pool = self.task_pool(key)
        return self.unseen_weight if pool is None else self.pools[pool].weight

    def __next__(self) -> vf.Task:
        weights = [self._weight(key) for key in self.keys]
        if not any(weights):
            raise RuntimeError(self._exhaustion_message())
        return self.rng.choices(self.tasks, weights=weights, k=1)[0]

    def _exhaustion_message(self) -> str:
        filtered = 0
        occupancy: Counter[str | None] = Counter()
        for key in self.keys:
            # As in _weight, pass-rate filtering takes precedence over custom pool weights.
            rate = self.task_pass_rates.get(key)
            if rate is not None and self._filtered(rate):
                filtered += 1
            else:
                occupancy[self.task_pool(key)] += 1
        unseen = occupancy.pop(None, 0)
        return (
            "DifficultyPoolSampler has no tasks with positive weight after pass-rate filtering "
            f"(filtered={filtered}, zero_weight_pools={dict(occupancy)}, unseen={unseen}). "
            "Check the pass-rate window, pool weights and unseen_weight."
        )

    def find_task(self, key: str) -> vf.Task | None:
        return self.tasks_by_key.get(key)

    def observe(self, group: list[EpisodeHead]) -> None:
        key = group[0].task.key
        if key is None:
            raise ValueError("A finalized group is missing Task.key")
        survivors = [trace for _, trace in iter_trainable_traces(group)]
        if survivors:
            env = group[0].env
            self.task_pass_rates[key] = pass_rate(survivors, env.name or env.id)
        if self.pools is None:
            return
        # Explicit reward pools also observe scored traces without sampled tokens.
        rewards = [
            trace.reward
            for episode in group
            for trace in episode.traces
            if episode.ok and not trace.has_error and trace.agent.trainable and trace.num_turns > 0
        ]
        if rewards:
            self.task_rewards[key] = sum(rewards) / len(rewards)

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
            return
        task_rewards = state_dict["task_rewards"]
        self.task_rewards = {key: reward for key, reward in task_rewards.items() if key in self.tasks_by_key}
        if removed := len(task_rewards) - len(self.task_rewards):
            get_logger().info(f"Dropped the rewards of {removed} task(s) no longer in the taskset")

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
