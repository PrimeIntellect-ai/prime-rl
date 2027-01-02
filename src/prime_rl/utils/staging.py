"""Keep short queues in RAM and stage excess binary data on local disk."""

from __future__ import annotations

import asyncio
import os
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from tempfile import TemporaryFile

from prime_rl.utils.logger import get_logger


def _nbytes(data: bytes | memoryview) -> int:
    return data.nbytes if isinstance(data, memoryview) else len(data)


class _Chunk:
    """The last outstanding slice owns the anonymous scratch file."""

    def __init__(self) -> None:
        self.file = TemporaryFile()
        weakref.finalize(self, self.file.close)


@dataclass(slots=True)
class _Slice:
    chunk: _Chunk
    offset: int
    size: int

    def read(self) -> bytes:
        data = os.pread(self.chunk.file.fileno(), self.size, self.offset)
        if len(data) != self.size:
            raise OSError("Incomplete staged data")
        return data


@dataclass(slots=True, weakref_slot=True)
class StagedBytes:
    """One contiguous binary item, which a consumer may read again or discard unread."""

    data: bytes | memoryview
    _location: _Slice | None = field(default=None, init=False)

    def read(self) -> bytes | memoryview:
        return self._location.read() if self._location is not None else self.data


class StagingBuffer:
    """Stage each batch once, before handing its items to a monitor or SDK.
    Readers do not need the writer lock, including during retries."""

    def __init__(self, name: str, max_bytes: int) -> None:
        self.name = name
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._writes = threading.Lock()
        self._resident = 0
        self.spilled_bytes = 0
        self._chunk: weakref.ReferenceType[_Chunk] | None = None

    @property
    def resident_bytes(self) -> int:
        return self._resident

    def _release(self, size: int) -> None:
        # Consumers can release the last reference on a different thread.
        with self._lock:
            self._resident -= size

    async def stage(self, items: Sequence[StagedBytes]) -> None:
        size = sum(_nbytes(item.data) for item in items)
        with self._lock:
            fits = self._resident + size <= self.max_bytes
            if fits:
                self._resident += size
        if fits:
            for item in items:
                weakref.finalize(item, self._release, _nbytes(item.data))
            return
        try:
            await asyncio.to_thread(self._spill, items)
        except OSError as exc:
            get_logger().warning(f"Cannot stage {self.name} on disk, keeping the batch in memory: {exc}")

    def _spill(self, items: Sequence[StagedBytes]) -> None:
        with self._writes:
            chunk = self._chunk() if self._chunk else None
            if chunk is None or chunk.file.tell() >= self.max_bytes:
                chunk = _Chunk()
                self._chunk = weakref.ref(chunk)
            parts = []
            for item in items:
                parts.append(_Slice(chunk, chunk.file.tell(), _nbytes(item.data)))
                chunk.file.write(item.data)
            chunk.file.flush()
            self.spilled_bytes += sum(part.size for part in parts)
        # Publish only after the whole batch has landed. On a write error the
        # caller still has every original byte.
        for item, part in zip(items, parts, strict=True):
            item._location = part
            item.data = b""
