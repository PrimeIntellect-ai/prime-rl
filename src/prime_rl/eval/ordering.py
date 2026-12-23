"""Deterministic eval task ordering: hash-seeded shuffle and 1D Owen-scrambled RQMC."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, TypeVar

import msgspec
import verifiers.v1 as vf

from prime_rl.monitors.file.traces import get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_numbers, open_chunk
from prime_rl.utils.pathing import get_file_monitor_dir

TaskOrder = Literal["default", "shuffled", "rqmc"]
TaskT = TypeVar("TaskT")


def _task_hash(task: object) -> str:
    task_hash = getattr(task, "hash", None)
    if task_hash is not None:
        return str(task_hash)
    return str(getattr(task, "key", ""))


def _blake2b_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _hash_shuffle_key(task_hash: str, seed: int) -> bytes:
    return _blake2b_digest(f"{seed}:{task_hash}")


def _bit_reverse(value: int, width: int) -> int:
    reversed_value = 0
    for _ in range(width):
        reversed_value = (reversed_value << 1) | (value & 1)
        value >>= 1
    return reversed_value


def _owen_scramble(index: int, width: int, seed: int) -> int:
    """Apply nested 1D Owen binary scrambling to a ``width``-bit radical-inverse index."""
    bits = _bit_reverse(index, width)
    scrambled = 0
    for level in range(width):
        prefix = scrambled
        bit = (bits >> (width - 1 - level)) & 1
        flip = _blake2b_digest(f"owen:{seed}:{level}:{prefix}")[0] & 1
        scrambled = (scrambled << 1) | (bit ^ flip)
    return scrambled


def hash_shuffle_order(tasks: Sequence[TaskT], *, seed: int = 0) -> list[TaskT]:
    """Deterministically shuffle tasks by ``blake2b(f"{seed}:{task.hash}")``."""
    return [
        task
        for _, task in sorted(
            enumerate(tasks),
            key=lambda item: (_hash_shuffle_key(_task_hash(item[1]), seed), item[0]),
        )
    ]


def owen_1d_rqmc_order(
    tasks: Sequence[TaskT],
    scores: Mapping[str, float],
    *,
    seed: int = 0,
) -> list[TaskT]:
    """Order tasks with 1D Owen-scrambled dyadic stratification over baseline scores.

    Scored tasks are ranked by baseline mean reward (ties broken deterministically by
    hash-shuffle), then traversed via a 1D Owen-scrambled van der Corput sequence so every
    prefix covers the score range evenly. Tasks missing from ``scores`` are appended at the
    end in deterministic hash-shuffle order.
    """
    scored: list[tuple[int, TaskT, float]] = []
    unseen: list[TaskT] = []
    for idx, task in enumerate(tasks):
        task_hash = _task_hash(task)
        score = scores.get(task_hash)
        if score is not None and math.isfinite(score):
            scored.append((idx, task, score))
        else:
            unseen.append(task)

    scored.sort(key=lambda item: (item[2], _hash_shuffle_key(_task_hash(item[1]), seed), item[0]))
    ranked = [task for _, task, _ in scored]

    n = len(ranked)
    if n <= 1:
        ordered = ranked
    else:
        width = (n - 1).bit_length()
        size = 1 << width
        ordered = []
        for step in range(size):
            pos = _owen_scramble(step, width, seed)
            if pos < n:
                ordered.append(ranked[pos])

    if unseen:
        ordered.extend(hash_shuffle_order(unseen, seed=seed))
    return ordered


def _is_eval_episode(episode: vf.WireEpisode) -> bool:
    """Return False for explicitly marked training episodes; accept eval or untagged episodes."""
    run = episode.run
    if isinstance(run, vf.TrainRunInfo) and isinstance(run.work, vf.TrainWorkInfo):
        return False
    return True


def _episode_reward(episode: vf.WireEpisode) -> float | None:
    if not episode.traces:
        return None
    effective = [
        float(trace.reward)
        for trace in episode.traces
        if not trace.errors and trace.dropped is None and trace.agent.trainable
    ]
    rewards = effective if effective else [float(trace.reward) for trace in episode.traces]
    return sum(rewards) / len(rewards)


def load_task_mean_rewards(run_dir: Path) -> dict[str, float]:
    """Read per-task-hash mean rewards from a prior eval run's trace stream.

    Scans both archived attempts (``monitors/file.attempt_*``) and the current file monitor
    directory, keeping the first occurrence of each episode ID (matching ``resume.py``).
    Returns an empty dict when no stream is found.
    """
    current = get_file_monitor_dir(run_dir)
    stream_rel = get_trace_stream(run_dir).relative_to(current)
    monitors_dir = current.parent
    directories: list[Path] = []
    if monitors_dir.is_dir():
        directories.extend(
            sorted(monitors_dir.glob("file.attempt_*"), key=lambda path: int(path.name.rsplit("_", 1)[1]))
        )
    if current.is_dir():
        directories.append(current)

    if not directories:
        return {}

    seen_ids: set[str] = set()
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    for directory in directories:
        stream = directory / stream_rel
        if not stream.is_dir():
            continue
        for number in sorted(chunk_numbers(stream)):
            with open_chunk(stream, number) as chunk:
                for line in chunk:
                    try:
                        record = msgspec.json.decode(line)
                    except msgspec.DecodeError:
                        break
                    if not isinstance(record, dict) or "traces" not in record:
                        continue
                    episode = vf.WireEpisode.model_validate(record)
                    if not episode.ok or not _is_eval_episode(episode) or episode.id in seen_ids:
                        continue
                    seen_ids.add(episode.id)
                    reward = _episode_reward(episode)
                    if reward is None or not math.isfinite(reward):
                        continue
                    task = episode.task
                    key = task.hash if task.hash is not None else vf.Task(task.data).hash
                    pair = totals[key]
                    pair[0] += reward
                    pair[1] += 1.0

    return {task_hash: total / count for task_hash, (total, count) in totals.items() if count > 0}


def order_tasks(
    tasks: Sequence[TaskT],
    *,
    order: TaskOrder = "default",
    seed: int = 0,
    scores: Mapping[str, float] | None = None,
) -> list[TaskT]:
    """Order ``tasks`` according to ``order`` (``default``, ``shuffled``, or ``rqmc``)."""
    if order == "default":
        return list(tasks)
    if order == "shuffled":
        return hash_shuffle_order(tasks, seed=seed)
    if order == "rqmc":
        if not scores:
            return hash_shuffle_order(tasks, seed=seed)
        return owen_1d_rqmc_order(tasks, scores, seed=seed)
    raise ValueError(f"Unsupported task_order: {order!r}")
