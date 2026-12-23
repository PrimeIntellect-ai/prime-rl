"""Evaluation-side incremental epoch aggregation.

Each arriving episode, dispatch failure, or cancellation is folded into an
``EvalAccumulator`` immediately so the sink retains only compact numeric
statistics rather than every ``EpisodeHead`` for the whole epoch."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from prime_rl.orchestrator.envs import EvalEnvs
from prime_rl.orchestrator.metrics import EvalAccumulator
from prime_rl.orchestrator.types import DispatchFailure, EvalBatch, GroupCancellation
from prime_rl.orchestrator.utils import episode_env_name, eval_work

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

OnWaveComplete = Callable[[str, int, int, EvalAccumulator], int | None]
"""Callback invoked when a gated wave finishes: ``(env_name, step, wave_index, accumulator)``.

Returning a positive ``int`` advances the wave boundary by that many rollouts (the next
released wave's expected rollouts). Returning ``0`` or ``None`` stops wave gating for the
epoch (either because no further waves remain or a downstream rule chose to stop)."""


class EvalSink:
    """Aggregate completed evaluation episodes into per-environment epochs."""

    def __init__(
        self,
        *,
        eval_envs: EvalEnvs,
        on_wave_complete: OnWaveComplete | None = None,
    ) -> None:
        self.eval_envs = eval_envs
        self.on_wave_complete = on_wave_complete
        self.pending: dict[tuple[str, int], EvalAccumulator] = {}
        # Active wave gate state per (env_name, step):
        # ``wave_expected[key]`` is the cumulative attempt boundary for the active wave;
        # ``wave_index[key]`` is the 0-based index of the wave currently in flight.
        self.wave_expected: dict[tuple[str, int], int] = {}
        self.wave_index: dict[tuple[str, int], int] = {}

    def start_wave(self, env_name: str, step: int, expected: int) -> None:
        """Initialize wave-gated tracking for ``(env_name, step)`` with Wave 0's expected rollouts."""
        if expected <= 0:
            return
        key = (env_name, step)
        self.wave_expected[key] = expected
        self.wave_index[key] = 0

    def clear_wave(self, env_name: str, step: int) -> None:
        """Clear active wave tracking for ``(env_name, step)``."""
        key = (env_name, step)
        self.wave_expected.pop(key, None)
        self.wave_index.pop(key, None)

    def _accumulator(self, key: tuple[str, int]) -> EvalAccumulator:
        acc = self.pending.get(key)
        if acc is None:
            env_name, _ = key
            acc = EvalAccumulator(env_name, group_size=self.group_size_for(env_name))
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
        """Count a dispatcher-cancelled group toward its superseded eval epoch."""
        if cancellation.kind != "eval":
            raise ValueError(f"EvalSink cannot process a {cancellation.kind} group cancellation")
        key = (cancellation.env_name, cancellation.step)
        if cancellation.reason == "superseded":
            self.clear_wave(cancellation.env_name, cancellation.step)
        self._accumulator(key).add_cancellation(cancellation.count)
        return self._complete(key)

    def _check_waves(self, key: tuple[str, int]) -> None:
        """Fire ``on_wave_complete`` whenever ``total_attempts`` reaches the active wave boundary."""
        while (expected := self.wave_expected.get(key)) is not None:
            acc = self.pending[key]
            if acc.total_attempts < expected:
                return
            wave_idx = self.wave_index.get(key, 0)
            if self.on_wave_complete is None:
                self.wave_expected.pop(key, None)
                self.wave_index.pop(key, None)
                return
            next_expected = self.on_wave_complete(key[0], key[1], wave_idx, acc)
            if next_expected and next_expected > 0:
                self.wave_expected[key] = expected + next_expected
                self.wave_index[key] = wave_idx + 1
            else:
                self.wave_expected.pop(key, None)
                self.wave_index.pop(key, None)
                return

    def _complete(self, key: tuple[str, int]) -> EvalBatch | None:
        acc = self.pending[key]
        if acc.total_attempts < self.batch_size_for(key[0]):
            self._check_waves(key)
        if acc.total_attempts >= self.batch_size_for(key[0]):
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
        self.wave_expected.pop(key, None)
        self.wave_index.pop(key, None)
        acc = self.pending.pop(key, None) or EvalAccumulator(env_name, group_size=self.group_size_for(env_name))
        return EvalBatch(env_name=env_name, step=step, accumulator=acc)
