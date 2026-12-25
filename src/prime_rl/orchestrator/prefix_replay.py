"""Per-env, multi-tag rollout prefix replay pool for the orchestrator.

Stages finalized groups that emitted :class:`ForkPoint` entries per ``(env_name, tag)``,
and immediately samples forks on demand inside ``TrainSource.next_task`` using each env's
configured per-tag probabilities and selection strategies (group, rollout, and position).

Deep forking (forking from previously forked rollouts) is unlimited by default and stops
naturally: ``EnvWorker`` strips inherited fork points on restore so prefixes strictly
advance, solved groups (uniform positive) are always skipped, and forked branches that
collapse to zero reward variance are not deepened further.

Candidates are available as soon as a group finishes (no artificial wait for the next
step), and unused leftovers older than one completed step are evicted on
:meth:`advance_step` so sandbox snapshots stay bounded.

Sandbox snapshots are registered immediately in ``SnapshotLedger`` via
``on_snapshots_seen`` and kept alive via :meth:`live_snapshot_ids`;
``SnapshotLedger.sweep`` is the single owner of remote snapshot deletion.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator.sources import (
    GroupSelectionStrategy,
    PositionSelectionStrategy,
    PrefixReplayConfig,
    PrefixReplayTagConfig,
    RolloutSelectionStrategy,
    prefix_replay_tag_configs,
)
from prime_rl.env.fork import FORK_DEPTH_KEY, ForkPoint, extract_fork_points

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

_MAX_IDLE_STEPS = 1
_NO_TAG = object()


@dataclass(frozen=True)
class _RolloutCandidate:
    reward: float
    fork_point: ForkPoint


@dataclass
class _Candidate:
    env_name: str
    tag_key: str | None
    task: vf.Task
    group_size: int
    step: int
    depth: int
    mean_reward: float
    reward_variance: float
    # One position-selected ForkPoint per rollout that emitted at least one matching point.
    rollouts: list[_RolloutCandidate]

    def fork_points(self) -> list[ForkPoint]:
        return [rc.fork_point for rc in self.rollouts]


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


def _group_reward_stats(rewards: list[float]) -> tuple[float, float]:
    """Return ``(mean, variance)`` of per-episode rewards in a group.

    For binary ``{0, 1}`` rewards, ``variance`` equals ``r * (1 - r)`` exactly; for
    continuous or arbitrary-scale rewards, it measures empirical within-group spread
    without assuming rewards lie in ``[0, 1]``.
    """
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return mean, variance


def _select_position(
    fork_points: list[ForkPoint],
    strategy: PositionSelectionStrategy,
    rng: random.Random,
) -> ForkPoint:
    n = len(fork_points)
    if n == 1 or strategy == "first":
        return fork_points[0]
    if strategy == "last":
        return fork_points[-1]
    if strategy == "early":
        return rng.choices(fork_points, weights=[n - i for i in range(n)], k=1)[0]
    if strategy == "late":
        return rng.choices(fork_points, weights=[i + 1 for i in range(n)], k=1)[0]
    return rng.choice(fork_points)


def _group_weight(candidate: _Candidate, strategy: GroupSelectionStrategy) -> float:
    if strategy == "uniform":
        return 1.0
    if strategy == "variance":
        return candidate.reward_variance
    if strategy == "inv_pass_rate":
        floor = 1.0 / max(candidate.group_size, 1)
        return 1.0 / max(candidate.mean_reward, floor)
    return math.sqrt(candidate.reward_variance)


def _select_rollout(
    candidate: _Candidate,
    strategy: RolloutSelectionStrategy,
    rng: random.Random,
) -> _RolloutCandidate:
    rollouts = candidate.rollouts
    if len(rollouts) == 1 or strategy == "uniform":
        return rng.choice(rollouts)
    if strategy == "best":
        best = max(rc.reward for rc in rollouts)
        return rng.choice([rc for rc in rollouts if rc.reward == best])
    if strategy == "worst":
        worst = min(rc.reward for rc in rollouts)
        return rng.choice([rc for rc in rollouts if rc.reward == worst])
    mean = candidate.mean_reward
    if strategy == "adv_sq":
        weights = [(rc.reward - mean) ** 2 for rc in rollouts]
    else:
        weights = [abs(rc.reward - mean) for rc in rollouts]
    if sum(weights) <= 0.0:
        return rng.choice(rollouts)
    return rng.choices(rollouts, weights=weights, k=1)[0]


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
        self._max_depth_this_step = 0
        self._last_max_depth = 0
        self._backfilled_this_step = 0
        self._last_backfilled = 0
        self._snapshots_emitted_this_step = 0
        self._last_snapshots_emitted = 0

    @property
    def enabled(self) -> bool:
        return any(bool(prefix_replay_tag_configs(cfg)) for cfg in self._configs.values())

    def _tag_configs(self, env_name: str) -> dict[str | None, PrefixReplayTagConfig]:
        cfg = self._configs.get(env_name)
        return prefix_replay_tag_configs(cfg) if cfg is not None else {}

    def reconfigure(self, configs: dict[str, PrefixReplayConfig]) -> None:
        self._configs = dict(configs)
        # Drop any candidate buckets whose env/tag is no longer active.
        for bucket_key in list(self._candidates):
            env_name, tag_key = bucket_key
            if tag_key not in self._tag_configs(env_name):
                dropped = self._candidates.pop(bucket_key)
                for candidate in dropped.values():
                    self._retire_restore_paths(candidate.fork_points())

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

        ep_rewards = [_episode_reward(ep) for ep in group]
        ep_fps_list: list[list[ForkPoint]] = [
            [fp for t in ep.traces for fp in extract_fork_points(t.info)] for ep in group
        ]
        all_fps = [fp for ep_fps in ep_fps_list for fp in ep_fps]
        if not all_fps:
            return

        self._register_emitted_snapshots(all_fps)

        tag_configs = self._tag_configs(env_name)
        depth = max((_episode_fork_depth(ep) for ep in group), default=0)
        if is_fork and depth == 0:
            depth = 1
        mean_reward, reward_variance = _group_reward_stats(ep_rewards)

        # Natural stopping: disabled env, uniform positive (solved), or a forked branch that
        # collapsed to zero variance (dead end or solved) -> retire immediately.
        uniform_solved = reward_variance == 0.0 and mean_reward > 0.0
        dead_fork_branch = depth > 0 and reward_variance == 0.0
        if not tag_configs or uniform_solved or dead_fork_branch:
            self._retire_restore_paths(all_fps)
            return

        recorded_step = self._current_step if step is None else step
        task_key = str(task.key)
        kept_ids: set[int] = set()

        for tag_key, tag_cfg in tag_configs.items():
            matching_rollouts: list[_RolloutCandidate] = []
            for ep_reward, ep_fps in zip(ep_rewards, ep_fps_list):
                matched = [
                    fp for fp in ep_fps if (fp.restore_path or fp.restore) and (tag_key is None or fp.tag == tag_key)
                ]
                if matched:
                    picked_fp = _select_position(matched, tag_cfg.position, self._rng)
                    matching_rollouts.append(_RolloutCandidate(reward=ep_reward, fork_point=picked_fp))
            if not matching_rollouts:
                continue

            candidate = _Candidate(
                env_name=env_name,
                tag_key=tag_key,
                task=task,
                group_size=group_size,
                step=recorded_step,
                depth=depth,
                mean_reward=mean_reward,
                reward_variance=reward_variance,
                rollouts=matching_rollouts,
            )
            bucket = self._candidates.setdefault((env_name, tag_key), {})
            prev = bucket.get(task_key)
            if prev is None or candidate.step >= prev.step:
                if prev is not None:
                    self._retire_restore_paths(prev.fork_points())
                bucket[task_key] = candidate
                kept_ids.update(id(rc.fork_point) for rc in matching_rollouts)

        self._retire_restore_paths(fp for fp in all_fps if id(fp) not in kept_ids)

    def sample_for_env(self, env_name: str, group_id: str) -> SelectedFork | None:
        """Probabilistically pop one latest fork for ``env_name`` according to its tag configs."""
        tag_configs = self._tag_configs(env_name)
        if not tag_configs:
            return None

        u = self._rng.random()
        chosen_tag: Any = _NO_TAG
        chosen_cfg: PrefixReplayTagConfig | None = None
        cumulative = 0.0
        for tag_key, tag_cfg in tag_configs.items():
            cumulative += tag_cfg.ratio
            if u < cumulative:
                chosen_tag = tag_key
                chosen_cfg = tag_cfg
                break
        if chosen_tag is _NO_TAG or chosen_cfg is None:
            return None

        bucket = self._candidates.get((env_name, chosen_tag))
        if not bucket:
            return None

        items = list(bucket.items())
        mixed = [(key, c) for key, c in items if c.reward_variance > 0.0]
        if mixed:
            chosen_key, chosen = self._rng.choices(
                mixed,
                weights=[_group_weight(c, chosen_cfg.group) for _, c in mixed],
                k=1,
            )[0]
        else:
            zeros = [(key, c) for key, c in items if c.reward_variance == 0.0 and c.mean_reward <= 0.0 and c.depth == 0]
            if not zeros:
                return None
            chosen_key, chosen = self._rng.choice(zeros)
            self._backfilled_this_step += 1

        bucket.pop(chosen_key)
        if not bucket:
            self._candidates.pop((env_name, chosen_tag), None)

        picked_rc = _select_rollout(chosen, chosen_cfg.rollout, self._rng)
        self._retire_restore_paths(rc.fork_point for rc in chosen.rollouts if rc is not picked_rc)
        next_depth = chosen.depth + 1
        updates: dict[str, Any] = {"depth": next_depth}
        if chosen_cfg.user_message is not None:
            updates["user_message"] = (
                self._rng.choice(chosen_cfg.user_message)
                if isinstance(chosen_cfg.user_message, list)
                else chosen_cfg.user_message
            )
        picked_fp = picked_rc.fork_point.model_copy(update=updates)

        fork = SelectedFork(
            env_name=chosen.env_name,
            task=chosen.task,
            group_size=chosen.group_size,
            fork_point=picked_fp,
            tag_key=chosen_tag,
        )
        self._in_use[group_id] = fork
        self._dispatched_this_step += 1
        self._max_depth_this_step = max(self._max_depth_this_step, next_depth)
        if chosen_tag is not None:
            self._dispatched_by_tag_this_step[chosen_tag] += 1
        return fork

    def advance_step(self, next_step: int) -> list[str]:
        """Advance to ``next_step``, evict idle candidates older than one step, and return retired restore paths."""
        self._current_step = next_step
        remaining_candidates = 0

        for bucket_key in list(self._candidates):
            env_name, tag_key = bucket_key
            active = tag_key in self._tag_configs(env_name)
            bucket = self._candidates[bucket_key]
            for task_key in list(bucket):
                candidate = bucket[task_key]
                if not active or (next_step - candidate.step) > _MAX_IDLE_STEPS:
                    bucket.pop(task_key)
                    self._retire_restore_paths(candidate.fork_points())
                else:
                    remaining_candidates += 1
            if not bucket:
                self._candidates.pop(bucket_key, None)

        self._last_candidates = remaining_candidates
        self._last_dispatched = self._dispatched_this_step
        self._dispatched_this_step = 0
        self._last_dispatched_by_tag = self._dispatched_by_tag_this_step
        self._dispatched_by_tag_this_step = Counter()
        self._last_max_depth = self._max_depth_this_step
        self._max_depth_this_step = 0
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
                yield from c.fork_points()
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

    def is_in_use(self, group_id: str) -> bool:
        """Whether ``group_id`` is currently tracked as an active or adopted forked group."""
        return group_id in self._in_use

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
        if self._last_max_depth > 0:
            out["prefix_replay/max_depth"] = float(self._last_max_depth)
        for tag, count in self._last_dispatched_by_tag.items():
            out[f"prefix_replay/dispatched/{tag}"] = float(count)
        return out
