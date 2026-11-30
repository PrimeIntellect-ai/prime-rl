"""1-step rollout prefix replay pool for the orchestrator.

Stages finalized groups from step ``t`` that emitted :class:`ForkPoint` entries,
selects up to ``round(ratio * num_groups)`` forks for step ``t + 1``, and tracks
checkpoint lifecycle so unselected, expired, and finished checkpoints are pruned.
"""

from __future__ import annotations

import json
import math
import random
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.orchestrator import PrefixReplayConfig
from prime_rl.env.fork import FORK_DEPTH_KEY, ForkPoint, extract_fork_points

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

MAX_FORK_DEPTH = 1


@dataclass
class _Candidate:
    env_name: str
    task: vf.Task
    group_size: int
    mean_reward: float
    # One emitted ForkPoint per rollout that emitted at least one matching fork point.
    fork_points: list[ForkPoint]
    all_fork_points: list[ForkPoint]

    @property
    def variance_weight(self) -> float:
        r = max(0.0, min(1.0, self.mean_reward))
        return r * (1.0 - r)


@dataclass(frozen=True)
class SelectedFork:
    """A fork point chosen for dispatch as one full group in step ``t + 1``."""

    env_name: str
    task: vf.Task
    group_size: int
    fork_point: ForkPoint
    from_backfill: bool = False


@dataclass
class CleanupItem:
    """Snapshots and local ``.restore`` files ready to be discarded for one env."""

    env_name: str
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    restore_paths: list[str] = field(default_factory=list)


def _episode_reward(episode: EpisodeHead) -> float:
    rewards = [float(t.reward) for t in episode.traces if t.reward is not None]
    return sum(rewards) / len(rewards) if rewards else 0.0


def _episode_fork_depth(episode: EpisodeHead) -> int:
    return max((int(t.info.get(FORK_DEPTH_KEY, 0)) for t in episode.traces), default=0)


def _weighted_sample(items: list[_Candidate], weights: list[float], k: int, rng: random.Random) -> list[_Candidate]:
    """Efraimidis-Spirakis weighted sampling without replacement."""
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    scored = [
        (math.log(max(rng.random(), 1e-12)) / w if w > 0.0 else float("-inf"), item)
        for item, w in zip(items, weights, strict=True)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


def _snapshot_key(snapshot: dict[str, Any]) -> str:
    return json.dumps(snapshot, sort_keys=True, default=str)


def _collect_cleanup(
    raw: list[tuple[str, list[ForkPoint]]],
    *,
    live_snapshots: set[tuple[str, str]] | None = None,
    live_restore_paths: set[tuple[str, str]] | None = None,
) -> list[CleanupItem]:
    """Group and deduplicate snapshots and restore paths by env name, excluding still-live resources."""
    by_env: dict[str, tuple[dict[str, dict[str, Any]], set[str]]] = {}
    for env_name, fps in raw:
        for fp in fps:
            if fp.snapshot is None and fp.restore_path is None:
                continue
            snaps, paths = by_env.setdefault(env_name, ({}, set()))
            if fp.snapshot is not None:
                snap_key = _snapshot_key(fp.snapshot)
                if live_snapshots is None or (env_name, snap_key) not in live_snapshots:
                    snaps[snap_key] = fp.snapshot
            if fp.restore_path is not None:
                if live_restore_paths is None or (env_name, fp.restore_path) not in live_restore_paths:
                    paths.add(fp.restore_path)
    return [
        CleanupItem(env_name=env, snapshots=list(snaps.values()), restore_paths=sorted(paths))
        for env, (snaps, paths) in by_env.items()
        if snaps or paths
    ]


class PrefixReplayPool:
    """Manages the 1-step ``t -> t + 1`` prefix replay lifecycle."""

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
        self._staged: dict[tuple[str, str], _Candidate] = {}
        self._queued: deque[SelectedFork] = deque()
        self._in_use: dict[str, SelectedFork] = {}
        self._pending_cleanup: list[tuple[str, list[ForkPoint]]] = []

        self._last_candidates = 0
        self._last_selected = 0
        self._last_backfilled = 0
        self._dispatched_this_step = 0
        self._last_dispatched = 0
        self._snapshots_emitted_this_step = 0
        self._last_snapshots_emitted = 0
        self._last_pruned = 0

    @property
    def enabled(self) -> bool:
        return self.config.ratio > 0.0

    def reconfigure(self, config: PrefixReplayConfig) -> None:
        self.config = config

    def record_group(
        self,
        env_name: str,
        task: vf.Task,
        group_size: int,
        group: list[EpisodeHead],
        *,
        is_fork: bool = False,
    ) -> None:
        """Inspect a finalized group and stage it for the next step if eligible."""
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
        mean_reward = sum(_episode_reward(ep) for ep in group) / len(group)

        # Disabled, already forked, no tag match, or all-1 group -> discard checkpoints immediately.
        if not self.enabled or is_fork or depth >= MAX_FORK_DEPTH or not matching_per_rollout or mean_reward >= 1.0:
            self._pending_cleanup.append((env_name, all_fps))
            return

        candidate = _Candidate(
            env_name=env_name,
            task=task,
            group_size=group_size,
            mean_reward=mean_reward,
            fork_points=matching_per_rollout,
            all_fork_points=all_fps,
        )
        dedup_key = (env_name, str(task.key))
        prev = self._staged.get(dedup_key)
        if prev is None:
            self._staged[dedup_key] = candidate
        elif candidate.variance_weight >= prev.variance_weight:
            self._pending_cleanup.append((prev.env_name, prev.all_fork_points))
            self._staged[dedup_key] = candidate
        else:
            self._pending_cleanup.append((env_name, all_fps))

    def advance_step(self, step: int, num_groups: int) -> list[CleanupItem]:
        """Select forks for ``step`` from staged candidates and return everything ready to discard."""
        del step
        # Expire any un-dispatched forks from the previous step (strict 1-step window).
        while self._queued:
            expired = self._queued.popleft()
            self._pending_cleanup.append((expired.env_name, [expired.fork_point]))

        staged = list(self._staged.values())
        self._staged.clear()

        self._last_candidates = len(staged)
        self._last_selected = 0
        self._last_backfilled = 0
        self._last_dispatched = self._dispatched_this_step
        self._dispatched_this_step = 0
        self._last_snapshots_emitted = self._snapshots_emitted_this_step
        self._snapshots_emitted_this_step = 0

        if not self.enabled or not staged or num_groups <= 0:
            for c in staged:
                self._pending_cleanup.append((c.env_name, c.all_fork_points))
            return self.drain_cleanup()

        target_k = min(round(self.config.ratio * num_groups), len(staged))
        if target_k <= 0:
            for c in staged:
                self._pending_cleanup.append((c.env_name, c.all_fork_points))
            return self.drain_cleanup()

        mixed = [c for c in staged if 0.0 < c.mean_reward < 1.0]
        zeros = [c for c in staged if c.mean_reward <= 0.0]

        chosen_mixed = _weighted_sample(mixed, [c.variance_weight for c in mixed], target_k, self._rng)
        remaining = target_k - len(chosen_mixed)
        chosen_zeros = self._rng.sample(zeros, min(remaining, len(zeros))) if remaining > 0 else []
        chosen = [(c, False) for c in chosen_mixed] + [(c, True) for c in chosen_zeros]
        chosen_ids = {id(c) for c, _ in chosen}

        for c in staged:
            if id(c) not in chosen_ids:
                self._pending_cleanup.append((c.env_name, c.all_fork_points))

        for c, from_backfill in chosen:
            picked = self._rng.choice(c.fork_points)
            unpicked = [fp for fp in c.all_fork_points if fp is not picked]
            if unpicked:
                self._pending_cleanup.append((c.env_name, unpicked))
            self._queued.append(
                SelectedFork(
                    env_name=c.env_name,
                    task=c.task,
                    group_size=c.group_size,
                    fork_point=picked,
                    from_backfill=from_backfill,
                )
            )

        self._last_selected = len(chosen)
        self._last_backfilled = len(chosen_zeros)
        return self.drain_cleanup()

    def _register_emitted_snapshots(self, fork_points: list[ForkPoint]) -> None:
        unique_snaps: dict[str, dict[str, Any]] = {}
        for fp in fork_points:
            if fp.snapshot is not None:
                unique_snaps[_snapshot_key(fp.snapshot)] = fp.snapshot
        if not unique_snaps:
            return
        self._snapshots_emitted_this_step += len(unique_snaps)
        if self._on_snapshots_seen is not None:
            ledger_snaps = [s for s in unique_snaps.values() if isinstance(s, dict) and "id" in s]
            if ledger_snaps:
                self._on_snapshots_seen(ledger_snaps)

    def live_snapshot_ids(self) -> set[str]:
        """Snapshot IDs currently needed by staged, queued, or in-flight prefix-replay forks."""
        ids: set[str] = set()

        def _add(fp: ForkPoint) -> None:
            if isinstance(fp.snapshot, dict) and "id" in fp.snapshot:
                ids.add(fp.snapshot["id"])

        for c in self._staged.values():
            for fp in c.all_fork_points:
                _add(fp)
        for f in self._queued:
            _add(f.fork_point)
        for f in self._in_use.values():
            _add(f.fork_point)
        return ids

    def discard_group_fork_points(self, env_name: str, group: list[EpisodeHead]) -> None:
        """Queue any fork-point artifacts emitted by a group for cleanup without staging it."""
        fps = [fp for ep in group for t in ep.traces for fp in extract_fork_points(t.info)]
        if fps:
            self._register_emitted_snapshots(fps)
            self._pending_cleanup.append((env_name, fps))

    def pop_next(self) -> SelectedFork | None:
        if not self._queued:
            return None
        self._dispatched_this_step += 1
        return self._queued.popleft()

    def mark_dispatched(self, group_id: str, fork: SelectedFork) -> None:
        self._in_use[group_id] = fork

    def release_groups(self, group_ids: Iterable[str]) -> list[CleanupItem]:
        """Mark closed groups' fork checkpoints as ready for cleanup and return newly released items."""
        released: list[tuple[str, list[ForkPoint]]] = []
        for gid in group_ids:
            fork = self._in_use.pop(gid, None)
            if fork is not None:
                entry = (fork.env_name, [fork.fork_point])
                released.append(entry)
                self._pending_cleanup.append(entry)
        return _collect_cleanup(released)

    def _live_resources(self) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        live_snaps: set[tuple[str, str]] = set()
        live_paths: set[tuple[str, str]] = set()

        def _add(env_name: str, fp: ForkPoint) -> None:
            if fp.snapshot is not None:
                live_snaps.add((env_name, _snapshot_key(fp.snapshot)))
            if fp.restore_path is not None:
                live_paths.add((env_name, fp.restore_path))

        for c in self._staged.values():
            for fp in c.all_fork_points:
                _add(c.env_name, fp)
        for f in self._queued:
            _add(f.env_name, f.fork_point)
        for f in self._in_use.values():
            _add(f.env_name, f.fork_point)
        return live_snaps, live_paths

    def drain_cleanup(self) -> list[CleanupItem]:
        live_snaps, live_paths = self._live_resources()
        items = _collect_cleanup(
            self._pending_cleanup,
            live_snapshots=live_snaps,
            live_restore_paths=live_paths,
        )
        self._pending_cleanup.clear()
        self._last_pruned = sum(len(i.snapshots) + len(i.restore_paths) for i in items)
        return items

    def drain_all(self) -> list[CleanupItem]:
        """Release all staged, queued, and in-use checkpoints (for orchestrator teardown)."""
        for c in self._staged.values():
            self._pending_cleanup.append((c.env_name, c.all_fork_points))
        self._staged.clear()
        while self._queued:
            f = self._queued.popleft()
            self._pending_cleanup.append((f.env_name, [f.fork_point]))
        for f in self._in_use.values():
            self._pending_cleanup.append((f.env_name, [f.fork_point]))
        self._in_use.clear()
        return self.drain_cleanup()

    def metrics(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        return {
            "prefix_replay/candidates": float(self._last_candidates),
            "prefix_replay/selected": float(self._last_selected),
            "prefix_replay/backfilled": float(self._last_backfilled),
            "prefix_replay/dispatched": float(self._last_dispatched),
            "prefix_replay/snapshots_emitted": float(self._last_snapshots_emitted),
            "prefix_replay/pruned_checkpoints": float(self._last_pruned),
            "prefix_replay/in_use": float(len(self._in_use)),
        }
