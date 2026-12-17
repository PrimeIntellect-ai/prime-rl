"""Step-aged rollout prefix replay pool for the orchestrator.

Stages finalized groups that emitted :class:`ForkPoint` entries, samples forks on
demand per environment inside ``TrainSource.next_task`` with probability
``config.ratio`` (weighted without replacement by empirical within-group reward
variance, falling back to uniform non-positive zero-variance groups), and evicts
candidates older than ``config.max_age_steps``.

Sandbox snapshots are registered immediately in ``SnapshotLedger`` via
``on_snapshots_seen`` and kept alive via :meth:`live_snapshot_ids`;
``SnapshotLedger.sweep`` is the single owner of remote snapshot deletion.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator import PrefixReplayConfig
from prime_rl.env.fork import FORK_DEPTH_KEY, ForkPoint, extract_fork_points

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

MAX_FORK_DEPTH = 1


@dataclass
class _Candidate:
    env_name: str
    task: vf.Task
    group_size: int
    step: int
    mean_reward: float
    reward_variance: float
    # One emitted ForkPoint per rollout that emitted at least one matching fork point.
    fork_points: list[ForkPoint]
    all_fork_points: list[ForkPoint]


@dataclass(frozen=True)
class SelectedFork:
    """A fork point chosen for dispatch as one full group."""

    env_name: str
    task: vf.Task
    group_size: int
    fork_point: ForkPoint


def _episode_reward(episode: EpisodeHead) -> float:
    rewards = [float(t.reward) for t in episode.traces if t.reward is not None]
    return sum(rewards) / len(rewards) if rewards else 0.0


def _episode_fork_depth(episode: EpisodeHead) -> int:
    return max((int(t.info.get(FORK_DEPTH_KEY, 0)) for t in episode.traces), default=0)


def _group_reward_stats(group: list[EpisodeHead]) -> tuple[float, float]:
    """Return ``(mean, variance)`` of per-episode rewards in ``group``.

    For binary ``{0, 1}`` rewards, ``variance`` equals ``r * (1 - r)`` exactly; for
    continuous or arbitrary-scale rewards, it measures empirical within-group spread
    without assuming rewards lie in ``[0, 1]``.
    """
    rewards = [_episode_reward(ep) for ep in group]
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return mean, variance


class PrefixReplayPool:
    """Manages per-env step-aged prefix replay candidates and restore-file cleanup."""

    def __init__(
        self,
        config: PrefixReplayConfig,
        seed: int = 42,
        *,
        on_snapshots_seen: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self.config = config
        self._rng = random.Random(seed)
        self._on_snapshots_seen = on_snapshots_seen
        self._current_step = 0
        # env_name -> {(step, task_key): _Candidate}
        self._candidates: dict[str, dict[tuple[int, str], _Candidate]] = {}
        self._in_use: dict[str, SelectedFork] = {}
        self._retired_restore_paths: list[str] = []

        self._last_candidates = 0
        self._dispatched_this_step = 0
        self._last_dispatched = 0
        self._backfilled_this_step = 0
        self._last_backfilled = 0
        self._snapshots_emitted_this_step = 0
        self._last_snapshots_emitted = 0

    @property
    def enabled(self) -> bool:
        return self.config.ratio > 0.0

    def reconfigure(self, config: PrefixReplayConfig) -> None:
        self.config = config

    def set_step(self, step: int) -> None:
        """Align the pool's current step (e.g. after orchestrator resume)."""
        self._current_step = step

    def record_group(
        self,
        env_name: str,
        task: vf.Task,
        group_size: int,
        group: list[EpisodeHead],
        *,
        step: int | None = None,
        is_fork: bool = False,
    ) -> None:
        """Inspect a finalized group and stage it for later steps if eligible."""
        if not group:
            return

        all_fps: list[ForkPoint] = []
        matching_per_rollout: list[ForkPoint] = []
        tag = self.config.fork_tag

        for ep in group:
            ep_fps = [fp for t in ep.traces for fp in extract_fork_points(t.info)]
            all_fps.extend(ep_fps)
            matched = [fp for fp in ep_fps if tag is None or fp.tag == tag]
            if matched:
                matching_per_rollout.append(matched[-1])

        if not all_fps:
            return

        self._register_emitted_snapshots(all_fps)

        depth = max((_episode_fork_depth(ep) for ep in group), default=0)
        mean_reward, reward_variance = _group_reward_stats(group)

        # Disabled, already forked, no tag match, or uniform positive (solved) group -> retire immediately.
        uniform_solved = reward_variance == 0.0 and mean_reward > 0.0
        if not self.enabled or is_fork or depth >= MAX_FORK_DEPTH or not matching_per_rollout or uniform_solved:
            self._retire_restore_paths(all_fps)
            return

        recorded_step = self._current_step if step is None else step
        candidate = _Candidate(
            env_name=env_name,
            task=task,
            group_size=group_size,
            step=recorded_step,
            mean_reward=mean_reward,
            reward_variance=reward_variance,
            fork_points=matching_per_rollout,
            all_fork_points=all_fps,
        )
        env_pool = self._candidates.setdefault(env_name, {})
        dedup_key = (recorded_step, str(task.key))
        prev = env_pool.get(dedup_key)
        if prev is None:
            env_pool[dedup_key] = candidate
        elif candidate.reward_variance >= prev.reward_variance:
            self._retire_restore_paths(prev.all_fork_points)
            env_pool[dedup_key] = candidate
        else:
            self._retire_restore_paths(all_fps)

    def sample_for_env(self, env_name: str, group_id: str, *, step: int) -> SelectedFork | None:
        """Probabilistically pop one eligible fork for ``env_name`` and mark it in use."""
        if step > self._current_step:
            self._current_step = step
        if not self.enabled:
            return None
        env_pool = self._candidates.get(env_name)
        if not env_pool:
            return None

        max_age = self.config.max_age_steps
        eligible = [(key, candidate) for key, candidate in env_pool.items() if 0 < (step - candidate.step) <= max_age]
        if not eligible:
            return None

        if self._rng.random() >= self.config.ratio:
            return None

        mixed = [(key, c) for key, c in eligible if c.reward_variance > 0.0]
        if mixed:
            chosen_key, chosen = self._rng.choices(
                mixed,
                weights=[c.reward_variance for _, c in mixed],
                k=1,
            )[0]
        else:
            zeros = [(key, c) for key, c in eligible if c.reward_variance == 0.0 and c.mean_reward <= 0.0]
            if not zeros:
                return None
            chosen_key, chosen = self._rng.choice(zeros)
            self._backfilled_this_step += 1

        env_pool.pop(chosen_key)
        if not env_pool:
            self._candidates.pop(env_name, None)

        picked = self._rng.choice(chosen.fork_points)
        self._retire_restore_paths(fp for fp in chosen.all_fork_points if fp is not picked)

        fork = SelectedFork(
            env_name=chosen.env_name,
            task=chosen.task,
            group_size=chosen.group_size,
            fork_point=picked,
        )
        self._in_use[group_id] = fork
        self._dispatched_this_step += 1
        return fork

    def advance_step(self, next_step: int) -> list[str]:
        """Advance to ``next_step``, evict aged candidates, and return retired local ``.restore`` paths."""
        self._current_step = next_step
        max_age = self.config.max_age_steps
        eligible_next = 0

        for env_name in list(self._candidates):
            env_pool = self._candidates[env_name]
            for key in list(env_pool):
                candidate = env_pool[key]
                age = next_step - candidate.step
                if not self.enabled or age > max_age:
                    env_pool.pop(key)
                    self._retire_restore_paths(candidate.all_fork_points)
                elif age > 0:
                    eligible_next += 1
            if not env_pool:
                self._candidates.pop(env_name, None)

        self._last_candidates = eligible_next
        self._last_dispatched = self._dispatched_this_step
        self._dispatched_this_step = 0
        self._last_backfilled = self._backfilled_this_step
        self._backfilled_this_step = 0
        self._last_snapshots_emitted = self._snapshots_emitted_this_step
        self._snapshots_emitted_this_step = 0

        return self.drain_restore_paths()

    def _register_emitted_snapshots(self, fork_points: Iterable[ForkPoint]) -> None:
        unique_snaps: dict[str, dict[str, Any]] = {}
        for fp in fork_points:
            for snap in fp.all_snapshots():
                unique_snaps.setdefault(snap["id"], snap)
        if not unique_snaps:
            return
        self._snapshots_emitted_this_step += len(unique_snaps)
        if self._on_snapshots_seen is not None:
            self._on_snapshots_seen(list(unique_snaps.values()))

    def _retire_restore_paths(self, fork_points: Iterable[ForkPoint]) -> None:
        for fp in fork_points:
            if fp.restore_path is not None:
                self._retired_restore_paths.append(fp.restore_path)

    def _iter_live_fork_points(self) -> Iterator[ForkPoint]:
        for env_pool in self._candidates.values():
            for c in env_pool.values():
                yield from c.all_fork_points
        for fork in self._in_use.values():
            yield fork.fork_point

    def live_snapshot_ids(self) -> set[str]:
        """Snapshot IDs currently needed by buffered or in-flight prefix-replay forks."""
        return {snap["id"] for fp in self._iter_live_fork_points() for snap in fp.all_snapshots()}

    def discard_group_fork_points(self, env_name: str, group: list[EpisodeHead]) -> None:
        """Register snapshots and retire restore files emitted by a group without staging it."""
        del env_name
        fps = [fp for ep in group for t in ep.traces for fp in extract_fork_points(t.info)]
        if fps:
            self._register_emitted_snapshots(fps)
            self._retire_restore_paths(fps)

    def adopt_in_use(
        self,
        group_id: str,
        env_name: str,
        task: vf.Task,
        group_size: int,
        fork_point: dict[str, Any],
    ) -> None:
        """Re-register an adopted resumed forked group so its snapshots stay protected until close."""
        fp = ForkPoint.model_validate(fork_point)
        self._in_use[group_id] = SelectedFork(
            env_name=env_name,
            task=task,
            group_size=group_size,
            fork_point=fp,
        )

    def release_groups(self, group_ids: Iterable[str]) -> None:
        """Release closed groups' fork checkpoints so they can be swept/unlinked."""
        for gid in group_ids:
            fork = self._in_use.pop(gid, None)
            if fork is not None:
                self._retire_restore_paths([fork.fork_point])

    def drain_restore_paths(self) -> list[str]:
        """Return retired local ``.restore`` paths no longer referenced by any live fork."""
        if not self._retired_restore_paths:
            return []
        live_paths = {fp.restore_path for fp in self._iter_live_fork_points() if fp.restore_path is not None}
        retired = sorted({path for path in self._retired_restore_paths if path not in live_paths})
        self._retired_restore_paths.clear()
        return retired

    def drain_all(self) -> list[str]:
        """Release all buffered and in-use forks (for orchestrator teardown)."""
        self._retire_restore_paths(self._iter_live_fork_points())
        self._candidates.clear()
        self._in_use.clear()
        return self.drain_restore_paths()

    def metrics(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        return {
            "prefix_replay/candidates": float(self._last_candidates),
            "prefix_replay/dispatched": float(self._last_dispatched),
            "prefix_replay/backfilled": float(self._last_backfilled),
            "prefix_replay/snapshots_emitted": float(self._last_snapshots_emitted),
            "prefix_replay/in_use": float(len(self._in_use)),
        }
