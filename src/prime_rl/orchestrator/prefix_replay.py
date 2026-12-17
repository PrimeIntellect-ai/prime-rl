"""Per-env, multi-tag rollout prefix replay pool for the orchestrator.

Stages finalized groups that emitted :class:`ForkPoint` entries per ``(env_name, tag)``,
and immediately samples forks on demand inside ``TrainSource.next_task`` using each env's
configured per-tag probabilities (weighted without replacement by empirical within-group
reward variance, falling back to uniform non-positive zero-variance groups).

Candidates are available as soon as a group finishes (no artificial wait for the next
step), and unused leftovers older than one completed step are evicted on
:meth:`advance_step` so sandbox snapshots stay bounded.

Sandbox snapshots are registered immediately in ``SnapshotLedger`` via
``on_snapshots_seen`` and kept alive via :meth:`live_snapshot_ids`;
``SnapshotLedger.sweep`` is the single owner of remote snapshot deletion.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator.sources import (
    PrefixReplayConfig,
    prefix_replay_tag_ratios,
)
from prime_rl.env.fork import FORK_DEPTH_KEY, ForkPoint, extract_fork_points

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

MAX_FORK_DEPTH = 1
_MAX_IDLE_STEPS = 1
_NO_TAG = object()


@dataclass
class _Candidate:
    env_name: str
    tag_key: str | None
    task: vf.Task
    group_size: int
    step: int
    mean_reward: float
    reward_variance: float
    # One emitted ForkPoint per rollout that emitted at least one matching fork point.
    fork_points: list[ForkPoint]


@dataclass(frozen=True)
class SelectedFork:
    """A fork point chosen for dispatch as one full group."""

    env_name: str
    task: vf.Task
    group_size: int
    fork_point: ForkPoint
    tag_key: str | None = None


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
    """Manages per-env, per-tag latest prefix replay candidates and restore-file cleanup."""

    def __init__(
        self,
        configs: dict[str, PrefixReplayConfig],
        seed: int = 42,
        *,
        on_snapshots_seen: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self._configs: dict[str, PrefixReplayConfig] = dict(configs)
        self._rng = random.Random(seed)
        self._on_snapshots_seen = on_snapshots_seen
        self._current_step = 0
        # (env_name, tag_key) -> {task_key: _Candidate}, where tag_key=None matches any tag.
        self._candidates: dict[tuple[str, str | None], dict[str, _Candidate]] = {}
        self._in_use: dict[str, SelectedFork] = {}
        self._retired_restore_paths: list[str] = []

        self._last_candidates = 0
        self._dispatched_this_step = 0
        self._last_dispatched = 0
        self._dispatched_by_tag_this_step: Counter[str] = Counter()
        self._last_dispatched_by_tag: Counter[str] = Counter()
        self._backfilled_this_step = 0
        self._last_backfilled = 0
        self._snapshots_emitted_this_step = 0
        self._last_snapshots_emitted = 0

    @property
    def enabled(self) -> bool:
        return any(bool(prefix_replay_tag_ratios(cfg)) for cfg in self._configs.values())

    def _tag_ratios(self, env_name: str) -> dict[str | None, float]:
        cfg = self._configs.get(env_name)
        return prefix_replay_tag_ratios(cfg) if cfg is not None else {}

    def reconfigure(self, configs: dict[str, PrefixReplayConfig]) -> None:
        self._configs = dict(configs)
        # Drop any candidate buckets whose env/tag is no longer active.
        for bucket_key in list(self._candidates):
            env_name, tag_key = bucket_key
            if tag_key not in self._tag_ratios(env_name):
                dropped = self._candidates.pop(bucket_key)
                for candidate in dropped.values():
                    self._retire_restore_paths(candidate.fork_points)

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
        """Inspect a finalized group and immediately stage eligible fork points per active tag."""
        if not group:
            return

        ep_fps_list: list[list[ForkPoint]] = [
            [fp for t in ep.traces for fp in extract_fork_points(t.info)] for ep in group
        ]
        all_fps = [fp for ep_fps in ep_fps_list for fp in ep_fps]
        if not all_fps:
            return

        self._register_emitted_snapshots(all_fps)

        tag_ratios = self._tag_ratios(env_name)
        depth = max((_episode_fork_depth(ep) for ep in group), default=0)
        mean_reward, reward_variance = _group_reward_stats(group)

        # Disabled for this env, already forked, or uniform positive (solved) -> retire immediately.
        uniform_solved = reward_variance == 0.0 and mean_reward > 0.0
        if not tag_ratios or is_fork or depth >= MAX_FORK_DEPTH or uniform_solved:
            self._retire_restore_paths(all_fps)
            return

        recorded_step = self._current_step if step is None else step
        task_key = str(task.key)
        kept_ids: set[int] = set()

        for tag_key in tag_ratios:
            matching_per_rollout: list[ForkPoint] = []
            for ep_fps in ep_fps_list:
                matched = [fp for fp in ep_fps if tag_key is None or fp.tag == tag_key]
                if matched:
                    matching_per_rollout.append(matched[-1])
            if not matching_per_rollout:
                continue

            candidate = _Candidate(
                env_name=env_name,
                tag_key=tag_key,
                task=task,
                group_size=group_size,
                step=recorded_step,
                mean_reward=mean_reward,
                reward_variance=reward_variance,
                fork_points=matching_per_rollout,
            )
            bucket = self._candidates.setdefault((env_name, tag_key), {})
            prev = bucket.get(task_key)
            if prev is None or (candidate.step, candidate.reward_variance) >= (prev.step, prev.reward_variance):
                if prev is not None:
                    self._retire_restore_paths(prev.fork_points)
                bucket[task_key] = candidate
                kept_ids.update(id(fp) for fp in matching_per_rollout)

        self._retire_restore_paths(fp for fp in all_fps if id(fp) not in kept_ids)

    def sample_for_env(self, env_name: str, group_id: str) -> SelectedFork | None:
        """Probabilistically pop one latest fork for ``env_name`` according to its tag ratios."""
        tag_ratios = self._tag_ratios(env_name)
        if not tag_ratios:
            return None

        u = self._rng.random()
        chosen_tag: Any = _NO_TAG
        cumulative = 0.0
        for tag_key, ratio in tag_ratios.items():
            cumulative += ratio
            if u < cumulative:
                chosen_tag = tag_key
                break
        if chosen_tag is _NO_TAG:
            return None

        bucket = self._candidates.get((env_name, chosen_tag))
        if not bucket:
            return None

        items = list(bucket.items())
        mixed = [(key, c) for key, c in items if c.reward_variance > 0.0]
        if mixed:
            chosen_key, chosen = self._rng.choices(
                mixed,
                weights=[c.reward_variance for _, c in mixed],
                k=1,
            )[0]
        else:
            zeros = [(key, c) for key, c in items if c.reward_variance == 0.0 and c.mean_reward <= 0.0]
            if not zeros:
                return None
            chosen_key, chosen = self._rng.choice(zeros)
            self._backfilled_this_step += 1

        bucket.pop(chosen_key)
        if not bucket:
            self._candidates.pop((env_name, chosen_tag), None)

        picked = self._rng.choice(chosen.fork_points)
        self._retire_restore_paths(fp for fp in chosen.fork_points if fp is not picked)

        fork = SelectedFork(
            env_name=chosen.env_name,
            task=chosen.task,
            group_size=chosen.group_size,
            fork_point=picked,
            tag_key=chosen_tag,
        )
        self._in_use[group_id] = fork
        self._dispatched_this_step += 1
        if chosen_tag is not None:
            self._dispatched_by_tag_this_step[chosen_tag] += 1
        return fork

    def advance_step(self, next_step: int) -> list[str]:
        """Advance to ``next_step``, evict idle candidates older than one step, and return retired restore paths."""
        self._current_step = next_step
        remaining_candidates = 0

        for bucket_key in list(self._candidates):
            env_name, tag_key = bucket_key
            active = tag_key in self._tag_ratios(env_name)
            bucket = self._candidates[bucket_key]
            for task_key in list(bucket):
                candidate = bucket[task_key]
                if not active or (next_step - candidate.step) > _MAX_IDLE_STEPS:
                    bucket.pop(task_key)
                    self._retire_restore_paths(candidate.fork_points)
                else:
                    remaining_candidates += 1
            if not bucket:
                self._candidates.pop(bucket_key, None)

        self._last_candidates = remaining_candidates
        self._last_dispatched = self._dispatched_this_step
        self._dispatched_this_step = 0
        self._last_dispatched_by_tag = self._dispatched_by_tag_this_step
        self._dispatched_by_tag_this_step = Counter()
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
        for bucket in self._candidates.values():
            for c in bucket.values():
                yield from c.fork_points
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
        out: dict[str, float] = {
            "prefix_replay/candidates": float(self._last_candidates),
            "prefix_replay/dispatched": float(self._last_dispatched),
            "prefix_replay/backfilled": float(self._last_backfilled),
            "prefix_replay/snapshots_emitted": float(self._last_snapshots_emitted),
            "prefix_replay/in_use": float(len(self._in_use)),
        }
        for tag, count in self._last_dispatched_by_tag.items():
            out[f"prefix_replay/dispatched/{tag}"] = float(count)
        return out
