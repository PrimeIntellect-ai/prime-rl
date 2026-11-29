"""Rollout prefix replay pool and 1-step checkpoint lifecycle.

On each RL step ``t``, fresh groups (``fork_depth == 0``) that emit one or more
:class:`~prime_rl.env.fork.ForkPoint` entries are staged as candidates. At the
end of step ``t``, :meth:`PrefixReplayPool.advance_step` selects up to
``round(ratio * num_groups)`` candidates for step ``t + 1``:

- Skips all-1 groups (already solved).
- Deduplicates to at most one candidate per ``(env_name, example_key)``.
- Prioritizes mixed-reward groups (``0 < r < 1``) weighted by ``r * (1 - r)``.
- Backfills from all-0 groups only when mixed groups do not fill the quota.
- Within each selected group, samples uniformly across rollouts that emitted an
  eligible fork point (including succeeded rollouts).
- Enforces ``MAX_FORK_DEPTH = 1`` (no recursive forking).
- Returns :class:`CleanupItem` records for every unselected or expired snapshot
  and ``.restore`` file so the orchestrator can discard them immediately.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.orchestrator import PrefixReplayConfig
from prime_rl.env.fork import FORK_DEPTH_KEY, ForkPoint, extract_fork_points

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

MAX_FORK_DEPTH = 1


@dataclass
class ForkCandidate:
    """One completed fresh group eligible to be forked in the next step."""

    env_name: str
    task: vf.Task
    example_key: str
    group_size: int
    mean_reward: float
    is_all_one: bool
    is_all_zero: bool
    rollout_fork_points: list[list[ForkPoint]]
    all_fork_points: list[ForkPoint]


@dataclass
class SelectedFork:
    """A fork point selected for replay as a group in step ``t + 1``."""

    env_name: str
    task: vf.Task
    group_size: int
    fork_point: ForkPoint
    source_step: int
    fork_depth: int = 1
    from_backfill: bool = False


@dataclass
class CleanupItem:
    """Sandbox snapshots and ``.restore`` files ready to be discarded for one env."""

    env_name: str
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    restore_paths: list[str] = field(default_factory=list)


def _example_key(task: vf.Task) -> str:
    if task.key is not None:
        return str(task.key)
    if task.hash is not None:
        return str(task.hash)
    idx = getattr(task.data, "idx", None)
    return str(idx) if idx is not None else str(id(task))


def _episode_reward(episode: EpisodeHead) -> float:
    if not episode.traces:
        return 0.0
    return sum(trace.reward for trace in episode.traces) / len(episode.traces)


def _episode_fork_depth(episode: EpisodeHead) -> int:
    depths = [int(trace.info.get(FORK_DEPTH_KEY, 0)) for trace in episode.traces]
    return max(depths, default=0)


def _snapshot_key(snapshot: dict[str, Any]) -> str:
    snap_id = snapshot.get("id")
    if snap_id is not None:
        return f"id:{snap_id}"
    return json.dumps(snapshot, sort_keys=True, default=str)


def _weighted_sample_without_replacement(
    items: list[ForkCandidate],
    weights: list[float],
    k: int,
    rng: random.Random,
) -> list[ForkCandidate]:
    """Sample ``min(k, len(items))`` items without replacement proportional to ``weights``."""
    pool = list(items)
    pool_weights = list(weights)
    chosen: list[ForkCandidate] = []
    for _ in range(min(k, len(pool))):
        total = sum(pool_weights)
        if total <= 0.0:
            idx = rng.randrange(len(pool))
        else:
            r = rng.random() * total
            acc = 0.0
            idx = len(pool) - 1
            for i, w in enumerate(pool_weights):
                acc += w
                if r <= acc:
                    idx = i
                    break
        chosen.append(pool.pop(idx))
        pool_weights.pop(idx)
    return chosen


def _merge_cleanup(raw: list[tuple[str, list[ForkPoint]]]) -> list[CleanupItem]:
    """Group and deduplicate snapshots and restore paths by env name."""
    by_env_snaps: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_env_paths: dict[str, set[str]] = defaultdict(set)
    for env_name, fork_points in raw:
        for fp in fork_points:
            if fp.snapshot is not None:
                by_env_snaps[env_name][_snapshot_key(fp.snapshot)] = fp.snapshot
            if fp.restore_path is not None:
                by_env_paths[env_name].add(fp.restore_path)
    items: list[CleanupItem] = []
    for env_name in sorted(set(by_env_snaps) | set(by_env_paths)):
        snaps = list(by_env_snaps[env_name].values())
        paths = sorted(by_env_paths[env_name])
        if snaps or paths:
            items.append(CleanupItem(env_name=env_name, snapshots=snaps, restore_paths=paths))
    return items


class PrefixReplayPool:
    """Manages 1-step rollout prefix replay selection and checkpoint GC."""

    def __init__(self, config: PrefixReplayConfig, seed: int = 42) -> None:
        self.config = config
        self.rng = random.Random(seed)
        self._staged: list[ForkCandidate] = []
        self._queued: deque[SelectedFork] = deque()
        self._in_use: dict[str, SelectedFork] = {}
        self._pending_cleanup: list[tuple[str, list[ForkPoint]]] = []

        # Per-step counters for metrics().
        self._last_candidates: int = 0
        self._last_selected: int = 0
        self._last_mixed_selected: int = 0
        self._last_all_zero_backfill: int = 0
        self._dispatched_this_step: int = 0
        self._pruned_snapshots_this_step: int = 0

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
        fork_depth: int | None = None,
    ) -> None:
        """Inspect a completed group and stage it if eligible for next-step replay."""
        if not group:
            return

        all_fps: list[ForkPoint] = []
        eligible_by_rollout: list[list[ForkPoint]] = []
        tag_filter = self.config.fork_tag

        for ep in group:
            ep_eligible: list[ForkPoint] = []
            for trace in ep.traces:
                fps = extract_fork_points(trace.info)
                all_fps.extend(fps)
                for fp in fps:
                    if tag_filter is None or fp.tag == tag_filter:
                        ep_eligible.append(fp)
            if ep_eligible:
                eligible_by_rollout.append(ep_eligible)

        if not all_fps:
            return

        depth = fork_depth if fork_depth is not None else max(_episode_fork_depth(ep) for ep in group)
        if not self.enabled or depth >= MAX_FORK_DEPTH:
            self._pending_cleanup.append((env_name, all_fps))
            return

        rewards = [_episode_reward(ep) for ep in group]
        mean_reward = sum(rewards) / len(rewards)
        is_all_one = all(r >= 1.0 for r in rewards)
        is_all_zero = all(r <= 0.0 for r in rewards)

        if is_all_one or not eligible_by_rollout:
            self._pending_cleanup.append((env_name, all_fps))
            return

        self._staged.append(
            ForkCandidate(
                env_name=env_name,
                task=task,
                example_key=_example_key(task),
                group_size=group_size,
                mean_reward=mean_reward,
                is_all_one=is_all_one,
                is_all_zero=is_all_zero,
                rollout_fork_points=eligible_by_rollout,
                all_fork_points=all_fps,
            )
        )

    def advance_step(self, step: int, num_groups: int) -> list[CleanupItem]:
        """Finalize step ``step - 1`` candidates and select forked groups for ``step``.

        Returns every unselected or expired snapshot / ``.restore`` path to discard.
        """
        # Expire any queued forks that were not dispatched during the previous step.
        while self._queued:
            expired = self._queued.popleft()
            self._pending_cleanup.append((expired.env_name, [expired.fork_point]))

        # Deduplicate staged candidates by (env_name, example_key), keeping the highest
        # variance r * (1 - r) (tie-breaking on the newer candidate).
        best_by_key: dict[tuple[str, str], ForkCandidate] = {}
        for cand in self._staged:
            key = (cand.env_name, cand.example_key)
            prev = best_by_key.get(key)
            if prev is None:
                best_by_key[key] = cand
            else:
                cand_var = cand.mean_reward * (1.0 - cand.mean_reward)
                prev_var = prev.mean_reward * (1.0 - prev.mean_reward)
                if cand_var >= prev_var:
                    self._pending_cleanup.append((prev.env_name, prev.all_fork_points))
                    best_by_key[key] = cand
                else:
                    self._pending_cleanup.append((cand.env_name, cand.all_fork_points))
        self._staged.clear()

        deduped = list(best_by_key.values())
        self._last_candidates = len(deduped)

        k = min(round(self.config.ratio * num_groups), len(deduped)) if (self.enabled and num_groups > 0) else 0

        mixed = [c for c in deduped if not c.is_all_zero and not c.is_all_one]
        all_zero = [c for c in deduped if c.is_all_zero]

        mixed_weights = [max(c.mean_reward * (1.0 - c.mean_reward), 1e-6) for c in mixed]
        chosen_mixed = _weighted_sample_without_replacement(mixed, mixed_weights, k, self.rng)

        remaining = k - len(chosen_mixed)
        chosen_zero = self.rng.sample(all_zero, min(remaining, len(all_zero))) if remaining > 0 and all_zero else []

        selected_ids = {id(c) for c in chosen_mixed} | {id(c) for c in chosen_zero}
        self._last_selected = len(selected_ids)
        self._last_mixed_selected = len(chosen_mixed)
        self._last_all_zero_backfill = len(chosen_zero)

        for cand in deduped:
            if id(cand) not in selected_ids:
                self._pending_cleanup.append((cand.env_name, cand.all_fork_points))

        for cand, is_backfill in [
            *((c, False) for c in chosen_mixed),
            *((c, True) for c in chosen_zero),
        ]:
            rollout_fps = self.rng.choice(cand.rollout_fork_points)
            chosen_fp = self.rng.choice(rollout_fps)

            # Discard all OTHER fork points from this group, preserving the chosen one's snapshot/path.
            chosen_snap_key = _snapshot_key(chosen_fp.snapshot) if chosen_fp.snapshot is not None else None
            chosen_path = chosen_fp.restore_path
            discard_fps = [
                fp
                for fp in cand.all_fork_points
                if fp is not chosen_fp
                and (fp.snapshot is None or _snapshot_key(fp.snapshot) != chosen_snap_key)
                and (fp.restore_path is None or fp.restore_path != chosen_path)
            ]
            if discard_fps:
                self._pending_cleanup.append((cand.env_name, discard_fps))

            self._queued.append(
                SelectedFork(
                    env_name=cand.env_name,
                    task=cand.task,
                    group_size=cand.group_size,
                    fork_point=chosen_fp,
                    source_step=max(step - 1, 0),
                    fork_depth=1,
                    from_backfill=is_backfill,
                )
            )

        return self.drain_cleanup()

    def pop_next(self) -> SelectedFork | None:
        """Pop the next queued fork for dispatch, or ``None`` if the queue is empty."""
        if not self._queued:
            return None
        self._dispatched_this_step += 1
        return self._queued.popleft()

    def mark_dispatched(self, group_id: str, fork: SelectedFork) -> None:
        """Hold ``fork``'s checkpoint live until ``group_id`` closes."""
        self._in_use[group_id] = fork

    def release_groups(self, group_ids: Iterable[str]) -> list[CleanupItem]:
        """Release checkpoints held by closed forked groups."""
        for gid in group_ids:
            fork = self._in_use.pop(gid, None)
            if fork is not None:
                self._pending_cleanup.append((fork.env_name, [fork.fork_point]))
        return self.drain_cleanup()

    def drain_cleanup(self) -> list[CleanupItem]:
        """Return and clear all pending cleanup items."""
        if not self._pending_cleanup:
            return []
        items = _merge_cleanup(self._pending_cleanup)
        self._pending_cleanup.clear()
        self._pruned_snapshots_this_step += sum(len(item.snapshots) for item in items)
        return items

    def drain_all(self) -> list[CleanupItem]:
        """Release every staged, queued, and in-use checkpoint (for shutdown)."""
        for cand in self._staged:
            self._pending_cleanup.append((cand.env_name, cand.all_fork_points))
        self._staged.clear()
        while self._queued:
            fork = self._queued.popleft()
            self._pending_cleanup.append((fork.env_name, [fork.fork_point]))
        for fork in self._in_use.values():
            self._pending_cleanup.append((fork.env_name, [fork.fork_point]))
        self._in_use.clear()
        return self.drain_cleanup()

    def metrics(self) -> dict[str, float]:
        """Return step metrics for prefix replay (empty when disabled)."""
        if not self.enabled:
            return {}
        dispatched = self._dispatched_this_step
        pruned = self._pruned_snapshots_this_step
        self._dispatched_this_step = 0
        self._pruned_snapshots_this_step = 0
        return {
            "prefix_replay/candidates": float(self._last_candidates),
            "prefix_replay/selected": float(self._last_selected),
            "prefix_replay/dispatched": float(dispatched),
            "prefix_replay/mixed_selected": float(self._last_mixed_selected),
            "prefix_replay/all_zero_backfill": float(self._last_all_zero_backfill),
            "prefix_replay/pruned_snapshots": float(pruned),
        }
