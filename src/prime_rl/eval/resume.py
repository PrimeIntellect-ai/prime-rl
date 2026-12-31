"""Resume an interrupted eval from its trace stream.

The stream records what landed, so it is what a resume continues from. Successful
episodes rejoin the epoch through the monitors as if they had just arrived,
so the rebuilt stream, the epoch's metrics and the platform upload cover the
whole epoch - and only the rollouts still owed run. Failed episodes and the in-flight
ones the interruption cut off are owed again.

As in the Verifiers rollout planner, episodes match tasks by content hash.
Each attempt's saved resolved config must match, except for ``resume``, before its
episodes are reused. Intentional changes require ``--resume.skip-checks``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import msgspec
import verifiers.v1 as vf

from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.monitors.file.traces import get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_numbers, open_chunk
from prime_rl.orchestrator.types import GroupCancellation
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_file_monitor_dir

CONFIG_NAME = "eval.json"
"""The resolved config an attempt stamps into its file monitor directory once it is
running, beside the episodes it produces, recording the config those episodes were
measured with."""

READ_AHEAD_BYTES = 8 << 20
"""Read a bounded window of restored records in file order before handing them to the planner's groups."""


class _Location(NamedTuple):
    stream: Path
    chunk: int
    offset: int
    size: int


class _ArchivedTask(NamedTuple):
    hash: str


@dataclass(slots=True)
class ArchivedEpisode:
    """A planner entry pointing at a validated record. The planner needs only
    the source, episode ID and content hash. It assigns the group on this entry."""

    id: str
    env: vf.EnvInfo
    task: _ArchivedTask
    location: _Location
    """Stream, chunk, uncompressed offset and length after rotating the attempt."""
    group_id: str | None = None
    occurrence: int | None = None
    elapsed_s: float | None = None

    @property
    def group(self) -> vf.GroupInfo | None:
        return vf.GroupInfo(id=self.group_id) if self.group_id is not None else None

    @group.setter
    def group(self, value: vf.GroupInfo) -> None:
        self.group_id = value.id


@dataclass(slots=True)
class ArchivedCap:
    """A terminal attempt for the rollout planner, without a fabricated verifier episode."""

    id: str
    env: vf.EnvInfo
    task: _ArchivedTask
    cancellation: GroupCancellation
    occurrence: int | None = None
    group: vf.GroupInfo | None = None


SavedEpisode = vf.WireEpisode | ArchivedEpisode | ArchivedCap
WATCHDOG_NAME = "watchdog.jsonl"


class WatchdogRecord(msgspec.Struct, omit_defaults=True):
    env_name: str
    id: str
    occurrence: int | None = None
    elapsed_s: float | None = None
    cap: GroupCancellation | None = None


def save_watchdog(run_dir: Path, records: list[WatchdogRecord]) -> None:
    """Write before the episode stream. A duration alone never counts as a landed episode."""
    with (get_file_monitor_dir(run_dir) / WATCHDOG_NAME).open("ab") as file:
        for record in records:
            file.write(msgspec.json.encode(record) + b"\n")


def read_watchdog(directory: Path) -> Iterator[WatchdogRecord]:
    path = directory / WATCHDOG_NAME
    if path.is_file():
        with path.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    break  # Interrupted append.
                yield msgspec.json.decode(line, type=WatchdogRecord)


def restored_episodes(
    episodes: list[SavedEpisode],
) -> Iterator[tuple[vf.Episode | GroupCancellation, int | None]]:
    """Yield saved episodes and their uncompressed JSON sizes in plan order. Reading a window in offset order
    keeps shuffled completions from decompressing the same frame once per row."""
    episodes.reverse()
    while episodes:
        entry = episodes.pop()
        if isinstance(entry, ArchivedCap):
            if entry.group is None:
                raise ValueError("Restored cap has no planned group")
            yield replace(entry.cancellation, group_id=entry.group.id), 0
            continue
        if not isinstance(entry, ArchivedEpisode):
            yield entry, None
            continue
        pending = [entry]
        remaining = READ_AHEAD_BYTES - entry.location.size
        while (
            episodes
            and isinstance(next_entry := episodes[-1], ArchivedEpisode)
            and next_entry.location.size <= remaining
        ):
            pending.append(next_entry)
            remaining -= next_entry.location.size
            episodes.pop()

        ordered = sorted(range(len(pending)), key=lambda i: pending[i].location)
        lines = [b""] * len(pending)
        for (stream, number), indices in groupby(ordered, key=lambda i: pending[i].location[:2]):
            with open_chunk(stream, number) as chunk:
                for i in indices:
                    location = pending[i].location
                    gap = location.offset - chunk.tell()
                    if 0 < gap <= 64 << 10:
                        chunk.read(gap)
                    elif gap:
                        chunk.seek(location.offset)
                    lines[i] = chunk.read(location.size)
                    if len(lines[i]) != location.size:
                        raise OSError(f"Short read at {location}")
        for i, entry in enumerate(pending):
            episode = vf.WireEpisode.model_validate(msgspec.json.decode(lines[i]))
            lines[i] = b""
            if "id" not in episode.model_fields_set:
                episode.id = entry.id
            elif episode.id != entry.id:
                raise ValueError(f"Saved episode changed at {entry.location}")
            if (episode.env.id, episode.env.name) != (entry.env.id, entry.env.name):
                raise ValueError(f"Saved source changed at {entry.location}")
            episode.group = entry.group
            yield episode, entry.location.size
            del episode


def stamp_config(run_dir: Path, config: dict) -> None:
    directory = get_file_monitor_dir(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CONFIG_NAME).write_bytes(msgspec.json.format(msgspec.json.encode(config), indent=2))


def read_records(stream: Path, archived: Path) -> Iterator[ArchivedEpisode]:
    """Validate each record before rotation, without retaining its messages,
    task payload or token arrays. A torn last line ends the stream."""
    sources: dict[tuple[str, str | None], vf.EnvInfo] = {}
    for number in sorted(chunk_numbers(stream)):
        with open_chunk(stream, number) as chunk:
            offset = 0
            for line in chunk:
                start, offset = offset, offset + len(line)
                try:
                    record = msgspec.json.decode(line)
                except msgspec.DecodeError:
                    return
                episode = vf.WireEpisode.model_validate(record)
                if episode.ok and "traces" in record:
                    task = episode.task
                    # The verifier planner normally computes this fallback from
                    # older records. Resolve it before releasing the task data.
                    key = task.hash if task.hash is not None else vf.Task(task.data).hash
                    yield ArchivedEpisode(
                        id=episode.id,
                        env=sources.setdefault((episode.env.id, episode.env.name), episode.env),
                        task=_ArchivedTask(key),
                        location=_Location(archived, number, start, len(line)),
                    )
                    del task
                del record, episode, line


def archives(run_dir: Path) -> list[Path]:
    """The file monitor directories of the run's earlier attempts, oldest first: a resume
    renames the one it finds to ``monitors/file.attempt_N`` and starts a fresh one."""
    monitors = get_file_monitor_dir(run_dir).parent
    return sorted(monitors.glob("file.attempt_*"), key=lambda path: int(path.name.rsplit("_", 1)[1]))


def take_landed(run_dir: Path, config: EvalConfig) -> list[ArchivedEpisode | ArchivedCap]:
    """Successful episodes and capped attempts, keeping each source's first copy.
    The current file monitor directory joins the archives so the resumed attempt writes a
    fresh stream, plan and metrics; nothing is deleted."""
    current = get_file_monitor_dir(run_dir)
    stream = get_trace_stream(run_dir).relative_to(current)
    directories = archives(run_dir)
    rotated = current.with_name(f"file.attempt_{len(directories) + 1}")
    if current.is_dir() or not directories:
        directories.append(current)
    # Enabling resume necessarily differs from the original launch.
    expected = config.model_dump(mode="json", exclude={"resume"})
    skip_checks = config.resume is not None and config.resume.skip_checks
    if skip_checks:
        get_logger().warning(
            "Skipping resume compatibility checks; saved episodes may use different experiment settings."
        )
    seen: dict[str, set[str]] = defaultdict(set)
    landed: list[ArchivedEpisode | ArchivedCap] = []
    for directory in directories:
        if not skip_checks:
            saved_path = directory / CONFIG_NAME
            if not saved_path.is_file():
                raise ValueError(
                    f"--resume: no saved config at {saved_path}. "
                    "Set --resume.skip-checks to reuse episodes without a saved config."
                )
            # Snapshots are resolved configs: re-validating would fill missing fields with new defaults.
            previous = msgspec.json.decode(saved_path.read_bytes())
            previous.pop("resume", None)
            # TODO(0.16.0): remove once snapshots predating the optional watchdog age out.
            previous.setdefault("straggler_cap", {"enabled": False, "hard_cap_s": None})
            changed = sorted(
                key
                for key in expected.keys() | previous.keys()
                if key not in expected or key not in previous or expected[key] != previous[key]
            )
            if changed:
                raise ValueError(
                    f"--resume: config differs from {saved_path} in [{', '.join(changed)}]. "
                    "Use the saved config, start a fresh run, or set --resume.skip-checks if the changes are intentional."
                )
        # Match the metadata to the stream without loading full episodes. A saved duration
        # with no successful trace is still owed. A cap is terminal on its own.
        by_id: dict[tuple[str, str], ArchivedEpisode] = {}
        if (directory / stream).is_dir():
            archived = rotated if directory == current else directory
            for episode in read_records(directory / stream, archived / stream):
                name = episode.env.name or episode.env.id
                if episode.id not in seen[name]:
                    by_id.setdefault((name, episode.id), episode)
        if config.straggler_cap.enabled:
            for record in read_watchdog(directory):
                if record.id in seen[record.env_name]:
                    continue
                if (cap := record.cap) is None:
                    entry = by_id.pop((record.env_name, record.id), None)
                    if entry is None:
                        continue
                    entry.elapsed_s = record.elapsed_s
                    entry.occurrence = record.occurrence
                    landed.append(entry)
                else:
                    if cap.reason != "capped_early" or cap.task_hash is None or cap.env_name != record.env_name:
                        raise ValueError(f"Invalid saved cap in {directory}")
                    landed.append(
                        ArchivedCap(
                            record.id,
                            vf.EnvInfo(name=record.env_name),
                            _ArchivedTask(cap.task_hash),
                            cap,
                            record.occurrence,
                        )
                    )
                seen[record.env_name].add(record.id)
        for (name, episode_id), episode in by_id.items():
            seen[name].add(episode_id)
            landed.append(episode)
    if current.is_dir():
        current.rename(rotated)
    return landed
