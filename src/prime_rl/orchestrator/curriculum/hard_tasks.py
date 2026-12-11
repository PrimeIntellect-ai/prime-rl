"""Hard-task group sizing: a larger group for tasks with a low recent pass rate."""

from __future__ import annotations

from collections import Counter, deque
from typing import TYPE_CHECKING, Any

from prime_rl.orchestrator.algo.base import is_solved_all, is_solved_none, iter_trainable_traces

if TYPE_CHECKING:
    from prime_rl.configs.components.orchestrator.curriculum import HardTaskGroupSizeConfig
    from prime_rl.env.heads import EpisodeHead


class HardTaskGroupSize:
    """Keep the (reward sum, rollouts) of each task's last ``window`` finalized groups and
    draw a task at ``multiplier`` times the group size while its pooled pass rate over them
    is at most ``max_pass_rate`` (with at least ``min_sightings`` groups seen)."""

    def __init__(self, config: HardTaskGroupSizeConfig) -> None:
        self.config = config
        self.history: dict[str, deque[tuple[float, int]]] = {}
        self.outcomes: Counter[str] = Counter()

    def is_hard(self, task_key: str) -> bool:
        history = self.history.get(task_key)
        if history is None or len(history) < self.config.min_sightings:
            return False
        reward = sum(reward for reward, _ in history)
        rollouts = sum(rollouts for _, rollouts in history)
        return reward <= self.config.max_pass_rate * rollouts

    def group_size(self, task_key: str, base: int) -> int:
        return base * self.config.multiplier if self.is_hard(task_key) else base

    def observe(self, group: list[EpisodeHead], large: bool) -> None:
        """Record a finalized group's outcome; ``large`` tells whether it was drawn at the larger size."""
        traces = [trace for _, trace in iter_trainable_traces(group)]
        if not traces:
            return
        history = self.history.setdefault(group[0].task.key, deque(maxlen=self.config.window))
        history.append((sum(trace.reward for trace in traces), len(traces)))
        if is_solved_none(traces):
            outcome = "solved_none"
        elif is_solved_all(traces):
            outcome = "solved_all"
        else:
            outcome = "mixed"
        size = "large" if large else "normal"
        self.outcomes[size] += 1
        self.outcomes[f"{size}/{outcome}"] += 1

    def state_dict(self) -> dict[str, Any]:
        return {"history": {key: list(history) for key, history in self.history.items()}}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.history = {
            key: deque((tuple(entry) for entry in history), maxlen=self.config.window)
            for key, history in state_dict["history"].items()
        }

    def metrics(self) -> dict[str, float]:
        """Per finalized group since the last call: the fraction drawn large, and each size's
        solved-none / mixed / solved-all rates. Plus the number of tasks currently hard."""
        outcomes, self.outcomes = self.outcomes, Counter()
        metrics = {"num_hard": float(sum(self.is_hard(key) for key in self.history))}
        total = outcomes["large"] + outcomes["normal"]
        if total:
            metrics["large_group_frac"] = outcomes["large"] / total
        for size in ("large", "normal"):
            if outcomes[size]:
                for outcome in ("solved_none", "mixed", "solved_all"):
                    metrics[f"{size}/{outcome}"] = outcomes[f"{size}/{outcome}"] / outcomes[size]
        return metrics
