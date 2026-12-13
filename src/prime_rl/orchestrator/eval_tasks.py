"""A replayable eval selection, stored in the wire format accepted by the worker."""

from __future__ import annotations

import os
import random
import sys
from array import array
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from tempfile import TemporaryFile
from typing import BinaryIO, overload

import msgspec
import verifiers.v1 as vf

MIN_COMPACTION_BYTES = 64 << 20
MAX_RESIDENT_TASKS = 4096
MAX_RESIDENT_BYTES = 16 << 20
"""Budget for encoded rows, shared across all eval sources being loaded."""


def shuffled_positions(count: int, select: vf.SelectConfig) -> array:
    """Use the same permutation as Taskset.shuffle, retaining original task indices."""
    order = array("I" if count <= 1 << 32 else "Q", range(count))
    random.Random(select.seed).shuffle(order)
    if not select.skip and select.limit is None:
        return order
    stop = select.skip + select.limit if select.limit is not None else None
    return order[select.skip : stop]


def _rows(
    taskset: vf.Taskset, select: vf.SelectConfig, name: str, *, restoring: bool
) -> tuple[Iterable[vf.Task], vf.SelectConfig | None]:
    """Apply selection once, deferring a shuffle of streamed rows until after they are packed."""
    view = taskset.select(select)
    if not view.bounded:
        raise ValueError(f"Eval env {name} has an infinite taskset — set select.limit to bound it")
    if (
        not select.shuffle
        or type(taskset).__iter__ is not vf.Taskset.__iter__
        or type(taskset).select is not vf.Taskset.select
    ):
        return view, None

    # Apply include/exclude before permuting the positions. The original view
    # above also validates the bounds for shuffling an infinite taskset.
    view = taskset.select(select.model_copy(update={"shuffle": False, "skip": 0, "limit": None}))
    if view.transform is not None or (not restoring and not select.skip and select.limit is None):
        return view, select

    # The default view clones each row to set its idx and system prompt.
    # For an eager list, shuffle positions first and clone only the slice.
    raw = view.load()
    override = {} if view.system_prompt is None else {"system_prompt": view.system_prompt}
    if type(raw) in (list, tuple):
        return (raw[i].with_data(idx=i, **override) for i in shuffled_positions(len(raw), select)), None

    # The loader can be single-use. Keep the original indices on streamed rows.
    return (task.with_data(idx=i, **override) for i, task in enumerate(raw)), select


class EvalTasks(Sequence[vf.Task]):
    """Keep encoded rows, spilling to an anonymous file on large selections.
    Order maps the selected positions to physical rows. Reads are independent
    across overlapping epochs, including shuffled ones."""

    def __init__(self, taskset: vf.Taskset, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        # A one-shot resume may leave gaps at completed positions.
        self._rows: dict[int, bytes] = {}
        self.restored: list[tuple[int, list[vf.WireEpisode]]] = []
        self.file: BinaryIO | None = None
        self.spooled_bytes = 0
        """Size of the initial spill before a shuffled slice can release it."""
        self.offsets = array("Q", [0])
        self.order: range | array = range(0)
        self.task_cls = taskset.task_type()
        self.data_cls = self.task_cls.data_type()
        self.config = taskset.config.task
        self._prompt: str | None = None
        self._saved_bytes = 0
        self._shared = bytearray()  # One flag per physical row only when sharing a prompt.

    def _check_prompt(self, prompt: object) -> None:
        """Share a dominant prompt if the first two rows agree. Keep the first row intact."""
        if not isinstance(prompt, str) or len(prompt) < 4096 or sys.getsizeof(prompt) > self.max_bytes // 8:
            return
        first = self._rows[0]
        saved = len(msgspec.msgpack.encode(prompt)) - 1  # A MessagePack nil takes one byte.
        if saved * 2 < len(first):
            return
        fields = msgspec.msgpack.decode(first)
        if isinstance(fields, dict) and fields.get("system_prompt") == prompt:
            self._prompt = prompt
            self._saved_bytes = saved
            self.max_bytes -= sys.getsizeof(prompt)
            self._shared.append(False)

    def skip(self) -> None:
        self.offsets.append(self.offsets[-1])
        if self._shared:
            self._shared.append(False)

    def append(self, task: vf.Task) -> None:
        # A few MiB of messages or lists of dictionaries can cost hundreds
        # of MiB as Python objects. Keep the serialized row instead.
        fields = task.data.model_dump(mode="json")
        if len(self.offsets) == 2 and 0 in self._rows and isinstance(fields, dict):
            self._check_prompt(fields.get("system_prompt"))
        if self._prompt is not None:
            shared = isinstance(fields, dict) and fields.get("system_prompt") == self._prompt
            self._shared.append(shared)
            if shared:
                fields = {**fields, "system_prompt": None}
        data = msgspec.msgpack.encode(fields)
        end = self.offsets[-1] + len(data)
        if self.file is None and (len(self._rows) >= MAX_RESIDENT_TASKS or end > self.max_bytes):
            # Batch small writes without reserving a full buffer per source.
            self.file = TemporaryFile(buffering=min(self.max_bytes, 256 << 10))
            self.file.writelines(self._rows.values())
            self._rows.clear()
        if self.file is None:
            self._rows[len(self.offsets) - 1] = data
        else:
            self.file.write(data)
        self.offsets.append(end)

    def finish(self, select: vf.SelectConfig | None) -> None:
        if self.file is not None:
            self.file.flush()
            self.spooled_bytes = self.offsets[-1]
        self.order = range(len(self.offsets) - 1)
        if select is None:
            return
        self.order = shuffled_positions(len(self.order), select)
        if not select.skip and select.limit is None:
            return
        # The sample may be tiny even when the stream was large.
        if len(self) <= MAX_RESIDENT_TASKS and sum(self._stored_size(row) for row in self.order) <= self.max_bytes:
            selected = [self._read(i) for i in range(len(self))]
            if self.file is not None:
                self.file.close()
                self.file = None
            self._rows = dict(enumerate(selected))
            if self._shared:
                self._shared = bytearray(self._shared[row] for row in self.order)
            self.order = range(len(self._rows))
            self.offsets = array("Q", accumulate(map(len, selected), initial=0))
        elif (
            self.file is not None
            and self.spooled_bytes >= MIN_COMPACTION_BYTES
            and 4 * len(self) <= len(self.offsets) - 1
            and 3 * sum(self._stored_size(row) for row in self.order) <= self.spooled_bytes
        ):
            # Accept some variation in row length, but copy at most a third of the file.
            self._compact_file()

    def _compact_file(self) -> None:
        """Pack a small subset at the front of its existing file.
        Copy in physical order so writes never overwrite unread rows."""
        assert self.file is not None and isinstance(self.order, array)
        selected = bytearray(len(self.offsets) - 1)
        for row in self.order:
            selected[row] = 1
        fd = self.file.fileno()
        self.file.seek(0)
        offsets = array("Q", [0])
        row = selected.find(1)
        while row >= 0:
            start, end = self.offsets[row], self.offsets[row + 1]
            if start == offsets[-1]:
                self.file.seek(end)
            else:
                # An individual row may be much bigger than the memory budget.
                for pos in range(start, end, 1 << 20):
                    size = min(1 << 20, end - pos)
                    data = os.pread(fd, size, pos)
                    if len(data) != size:
                        raise OSError("Short read from eval task file")
                    self.file.write(data)
            if self._shared:
                self._shared[len(offsets) - 1] = self._shared[row]
            self.offsets[row] = len(offsets) - 1
            offsets.append(offsets[-1] + end - start)
            row = selected.find(1, row + 1)
        self.file.truncate(offsets[-1])
        self.file.flush()
        for i, old in enumerate(self.order):
            self.order[i] = self.offsets[old]
        self.offsets = offsets
        del self._shared[len(self.order) :]

    @property
    def scratch_bytes(self) -> int:
        return self.offsets[-1] if self.file is not None else 0

    def __len__(self) -> int:
        return len(self.order)

    @overload
    def __getitem__(self, index: int) -> vf.Task: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[vf.Task, ...]: ...

    def __getitem__(self, index: int | slice) -> vf.Task | tuple[vf.Task, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(len(self))[index])
        fields = msgspec.msgpack.decode(self._read(index))
        if self._shared and self._shared[self.order[index]]:
            fields["system_prompt"] = self._prompt
        data = self.data_cls.model_validate(fields)
        return self.task_cls(data, self.config)

    def _stored_size(self, row: int) -> int:
        return self.offsets[row + 1] - self.offsets[row]

    def _read(self, index: int) -> bytes:
        row = self.order[index]
        size = self._stored_size(row)
        if not size:
            raise RuntimeError("A fully restored task cannot be dispatched again")
        if self.file is None:
            return self._rows[row]
        data = os.pread(self.file.fileno(), size, self.offsets[row])
        if len(data) != size:
            raise OSError("Short read from eval task file")
        return data

    def wire_size(self, index: int) -> int:
        row = self.order[index]
        size = self._stored_size(row)
        if self._shared and self._shared[row]:
            size += self._saved_bytes
        return size

    def wire_data(self, index: int) -> msgspec.Raw:
        data = self._read(index)
        if self._shared and self._shared[self.order[index]]:
            fields = msgspec.msgpack.decode(data)
            fields["system_prompt"] = self._prompt
            data = msgspec.msgpack.encode(fields)
        return msgspec.Raw(data)

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
        self._rows.clear()
        self.restored.clear()
        self.offsets = array("Q", [0])
        self.order = range(0)
        self._prompt = None
        self._shared.clear()


def _saved_groups(landed: Sequence[vf.WireEpisode]) -> dict[str, list[vf.WireEpisode]]:
    """Keep each ID once per source and pop the earliest accepted episode first."""
    saved: dict[str, list[vf.WireEpisode]] = defaultdict(list)
    seen = set()
    for episode in landed:
        if episode.id in seen:
            continue
        seen.add(episode.id)
        key = episode.task.hash
        if key is None:
            key = vf.Task(episode.task.data).hash
        saved[key].append(episode)
    for group in saved.values():
        group.reverse()
    return saved


def load_eval_tasks(
    taskset: vf.Taskset,
    select: vf.SelectConfig,
    name: str,
    *,
    source_count: int = 1,
    landed: Sequence[vf.WireEpisode] = (),
    group_size: int = 1,
) -> EvalTasks:
    """A selection with landed episodes is for a single standalone epoch."""
    entries, shuffle = _rows(taskset, select, name, restoring=bool(landed))
    tasks = EvalTasks(taskset, MAX_RESIDENT_BYTES // source_count)
    saved = _saved_groups(landed)

    def restore(position: int, task: vf.Task) -> bool:
        if not saved:
            return False
        key = task.hash
        group = saved.get(key)
        if not group:
            return False
        kept = [group.pop() for _ in range(min(group_size, len(group)))]
        if not group:
            del saved[key]
        tasks.restored.append((position, kept))
        return len(kept) == group_size

    try:
        for index, task in enumerate(entries):
            if shuffle is None and restore(index, task):
                # Keep the occurrence, but its data will never go to a worker.
                tasks.skip()
            else:
                tasks.append(task)
        tasks.finish(shuffle)
        if shuffle is not None and saved:
            # Only the final permutation determines which duplicate gets each saved group.
            for index, task in enumerate(tasks):
                restore(index, task)
                if not saved:
                    break
    except BaseException:
        tasks.close()
        raise
    return tasks


@dataclass(frozen=True)
class TaskRef:
    """The sampler and in-flight groups only need a position in the replayable selection."""

    store: EvalTasks
    index: int

    @property
    def encoded_bytes(self) -> int:
        return self.store.wire_size(self.index)

    @cached_property
    def identity(self) -> tuple[str, str, str]:
        # Workers return keys, including custom keys. Verify against our own typed task once per group.
        task = self.store[self.index]
        return type(task).__name__, task.key, task.hash
