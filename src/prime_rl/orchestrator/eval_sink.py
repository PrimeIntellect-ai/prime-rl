"""Evaluation-side incremental epoch aggregation.

Each arriving episode, dispatch failure, or cancellation is folded into an
``EvalAccumulator`` immediately so the sink retains only compact numeric
statistics rather than every ``EpisodeHead`` for the whole epoch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.orchestrator.envs import EvalEnvs
from prime_rl.orchestrator.metrics import EvalAccumulator
from prime_rl.orchestrator.types import DispatchFailure, EvalBatch, GroupCancellation
from prime_rl.orchestrator.utils import episode_env_name, eval_work

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead


class EvalSink:
    """Aggregate completed evaluation episodes into per-environment epochs."""

    def __init__(
        self,
        *,
        eval_envs: EvalEnvs,
        straggler_cap_enabled: bool = False,
        tail_quantile: float = 0.75,
    ) -> None:
        self.eval_envs = eval_envs
        self.straggler_cap_enabled = straggler_cap_enabled
        self.tail_quantile = tail_quantile
        self.pending: dict[tuple[str, int], EvalAccumulator] = {}

    def _accumulator(self, key: tuple[str, int]) -> EvalAccumulator:
        acc = self.pending.get(key)
        if acc is None:
            env_name, _ = key
            acc = EvalAccumulator(
                env_name,
                group_size=self.group_size_for(env_name),
                straggler_cap_enabled=self.straggler_cap_enabled,
                tail_quantile=self.tail_quantile,
            )
            self.pending[key] = acc
        return acc

    def add(self, episode: EpisodeHead) -> EvalBatch | None:
        key = (episode_env_name(episode), eval_work(episode).step)
        self._accumulator(key).add_episode(episode)
        return self._complete(key)

    def fail(self, failure: DispatchFailure) -> EvalBatch | None:
        """Count a request failure toward its eval epoch without manufacturing a
        verifier episode."""
        if failure.kind != "eval":
            raise ValueError(f"EvalSink cannot process a {failure.kind} dispatch failure")
        key = (failure.env_name, failure.step)
        self._accumulator(key).add_failure(failure)
        return self._complete(key)

    def cancel(self, cancellation: GroupCancellation) -> EvalBatch | None:
        """Count a dispatcher cancellation toward its eval epoch, distinguishing
        straggler ``capped_early`` cancellations from superseded-epoch cancellations."""
        if cancellation.kind != "eval":
            raise ValueError(f"EvalSink cannot process a {cancellation.kind} group cancellation")
        key = (cancellation.env_name, cancellation.step)
        acc = self._accumulator(key)
        if cancellation.reason == "capped_early":
            acc.add_capped_early(cancellation)
        else:
            acc.add_cancellation(cancellation.count)
        return self._complete(key)

    def _complete(self, key: tuple[str, int]) -> EvalBatch | None:
        if self.pending[key].total_attempts >= self.batch_size_for(key[0]):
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
        acc = self.pending.pop(key, None) or EvalAccumulator(
            env_name,
            group_size=self.group_size_for(env_name),
            straggler_cap_enabled=self.straggler_cap_enabled,
            tail_quantile=self.tail_quantile,
        )
        return EvalBatch(env_name=env_name, step=step, accumulator=acc)
