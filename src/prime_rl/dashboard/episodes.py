"""A run's episode listing and the annotation indexes that identify its cohorts.

Keep only the fields needed for queries. Fetch complete rows by byte offset for
one page, and annotation scalars only for the trace the reader actually opened.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
import time
import weakref
import zlib
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from itertools import groupby, islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

import msgspec
import numpy as np
import pyzstd

from prime_rl.dashboard.cache import (
    PREFIX_BYTES,
    ROW_PROBE,
    InvalidCache,
    cache_path,
    cache_transaction,
    decode_blob,
    finish_line,
    index_cache,
    prefix_hash,
)

if TYPE_CHECKING:
    from prime_rl.dashboard.series import Summaries


SORT_KEYS = {"duration", "reward", "output_tokens", "turns", "group"}


class IndexChanged(OSError):
    """An offset from the captured index cannot be used on this file."""


class Source(NamedTuple):
    path: Path
    device: int
    inode: int
    size: int
    mtime: int
    ctime: int
    stream: Path | None = None

    @classmethod
    def capture(cls, path: Path, stream: Path | None = None) -> Source:
        st = path.stat()
        return cls(path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, stream)

    def verify(self, f: BinaryIO) -> None:
        st = os.fstat(f.fileno())
        if (
            (st.st_dev, st.st_ino) != (self.device, self.inode)
            or st.st_size < self.size
            or (st.st_size == self.size and (st.st_mtime_ns, st.st_ctime_ns) != (self.mtime, self.ctime))
        ):
            raise IndexChanged("index replaced during read")


def etag(sources: tuple[Source, ...]) -> str:
    return hashlib.blake2s(repr(sources).encode(), digest_size=12).hexdigest()


def recent_page(index: Path, limit: int) -> list[dict]:
    """Read only the newest complete rows while cohort information loads."""
    with index.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        window = 256 << 10
        if size < window:
            return []
        f.seek(size - window)
        # Exclude both a possible partial row at the beginning of the
        # window and the writer's unfinished row at the end.
        rows = f.read(window).split(b"\n")[1:-1]
    try:
        return [msgspec.json.decode(raw, type=dict) for raw in reversed(rows[-limit:])]
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
        return []  # let the regular reader handle a damaged index


class _Row(msgspec.Struct, gc=False):
    id: str | None = None
    kind: str | None = None
    env: str | None = None
    ok: Any = None
    arrival: Any = None
    duration: Any = None
    reward: Any = None
    output_tokens: Any = None
    turns: Any = None
    group: Any = None
    trace_ids: tuple[str, ...] | None = None


class _Reference(msgspec.Struct, gc=False):
    id: str | None = None
    chunk: Any = 0
    offset: Any = None


class _AnnotationSeek(msgspec.Struct, gc=False):
    trace_id: str
    chunk: int = 0
    offset: int = 0


class _LinkedRow(msgspec.Struct, gc=False):
    id: str | None = None
    line: int = 0
    chunk: int = 0
    offset: int | None = None
    trace_ids: tuple[str, ...] | None = None


class _Ship(msgspec.Struct, gc=False):
    step: Any = None


class _Info(msgspec.Struct, gc=False):
    effective: Any = False
    ship: _Ship | None = None


class _Update(msgspec.Struct, gc=False):
    trace_id: str | None = None
    info: _Info | None = None


_decode_reference = msgspec.json.Decoder(_Reference).decode
_decode_seek = msgspec.json.Decoder(_AnnotationSeek).decode
_decode_link = msgspec.json.Decoder(_LinkedRow).decode
_decode_row = msgspec.json.Decoder(_Row).decode
_decode_update = msgspec.json.Decoder(_Update).decode


def read_index_line(f: BinaryIO, remaining: int) -> bytes:
    """Read one complete record within the captured file size."""
    if remaining <= 0:
        return b""
    raw = f.readline(ROW_PROBE if remaining > ROW_PROBE else remaining)
    return raw if raw and raw[-1] == 10 else finish_line(f, raw, remaining)


@dataclass(slots=True)
class _Cursor:
    source: Source
    position: int = 0
    checkpoint: bytes = b""
    prefix: bytes = b""

    def continues(self, source: Source) -> bool:
        if self.source == source:
            return True
        if source[:3] != self.source[:3] or source.size <= self.source.size:
            return False
        if not self.position:
            return True
        with source.path.open("rb") as f:
            if self.prefix and prefix_hash(f, self.position) != self.prefix:
                return False
            f.seek(self.position - len(self.checkpoint))
            return f.read(len(self.checkpoint)) == self.checkpoint

    def current(self, source: Source, conflicts) -> bool:
        """A short append preserves a preview only if every new row is unrelated."""
        if source == self.source:
            return True
        if source.size - self.position > 256 << 10 or not self.continues(source):
            return False
        cursor = replace(self)
        return not any(conflicts(row) for _, row in cursor.read(source, _decode_row)) and cursor.position == source.size

    @contextmanager
    def reading(self, source: Source):
        with source.path.open("rb", buffering=256 << 10) as f:
            source.verify(f)
            initial = self.position
            f.seek(initial)
            self.source = source
            yield f
            if not self.prefix or initial < PREFIX_BYTES:
                self.prefix = prefix_hash(f, self.position)

    def read(self, source: Source, decode) -> Iterator[tuple[int, Any]]:
        with self.reading(source) as f:
            position, last = self.position, None
            remaining = source.size - position
            while remaining > 0:
                raw = f.readline(ROW_PROBE if remaining > ROW_PROBE else remaining)
                if not raw or raw[-1] != 10:
                    raw = finish_line(f, raw, remaining)
                    if not raw:
                        break
                try:
                    item = decode(raw)
                except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
                    break
                yield position, item
                size = len(raw)
                position += size
                remaining -= size
                last = raw if size <= ROW_PROBE else raw[-64:]
                del raw
            self.position = position
            if last:
                self.checkpoint = last[-64:]


class _Bookmark(NamedTuple):
    cursor: _Cursor
    line: int
    at: tuple[int, int]
    id: str | None

    def current(self, trace: str, source: Source | None = None) -> bool:
        """Allow a small append, unless a newer owner or an incomplete read makes it ambiguous."""
        source = source or Source.capture(self.cursor.source.path)
        return self.cursor.current(source, lambda row: trace in (row.trace_ids or ()))


class _CitationPreview:
    """One batch waiting for the episode columns of an active cold build."""

    def __init__(self):
        self.ready = threading.Event()
        self.keys: set[str] = set()
        self.cursor: _Cursor | None = None
        self.hits: dict = {}

    def current(self, index: Path) -> bool:
        if not self.ready.is_set() or self.cursor is None or self.cursor.source.path != index:
            return False
        try:
            source = Source.capture(index, self.cursor.source.stream)
            return self.cursor.current(source, lambda row: row.id in self.keys)
        except OSError:
            return False


class _Trace(msgspec.Struct, array_like=True, gc=False):
    owners: list[int] = []
    step: int | None = None
    updates: list[int] = []  # pairs of producer number and index offset


_decode_trace = msgspec.msgpack.Decoder(_Trace).decode


class Filter(NamedTuple):
    step: int | None = None
    kind: str | None = None
    env: str | None = None
    ok: bool | None = None
    episode: str | None = None
    trace: str | None = None
    start: float | None = None
    end: float | None = None


# Keep column reads independent. A filter on env never needs the strings
# that make up a row's id or group. Offsets point back at the original JSON.
_BATCH = 8192
_ORDINAL_BATCH = 64 << 10
_PREFIX_ROWS = 512
_QUERY_BYTES = 16 << 20
_ORDER_BYTES = 64 << 20
_SHARDS = 256
_PENDING = 65536
_NO_STEP = -(2**63)
_FIELDS = {
    "position": "<u8",
    "id": "<u4",
    "kind": "<u4",
    "env": "<u4",
    "ok": "?",
    "arrival": "<f8",
    "duration": "<f8",
    "reward": "<f8",
    "output_tokens": "<f8",
    "turns": "<f8",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(id INTEGER PRIMARY KEY, version TEXT, state BLOB);
CREATE TABLE IF NOT EXISTS columns(field TEXT, page INTEGER, data BLOB, PRIMARY KEY(field, page));
CREATE TABLE IF NOT EXISTS links(shard INTEGER, tid TEXT, data BLOB, PRIMARY KEY(shard, tid)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS cohorts(page INTEGER, kind INTEGER, step INTEGER);
CREATE INDEX IF NOT EXISTS by_step ON cohorts(step, page, kind);
CREATE INDEX IF NOT EXISTS by_page ON cohorts(page);
"""


class _State(msgspec.Struct):
    count: int = 0
    kinds: dict[str, int] = {}
    envs: dict[str, int] = {}
    cursors: list[_Cursor] = []
    group_width: int = 1


def _checksum(key: str) -> int:
    return zlib.crc32(key.encode())


def _cohort_step(step) -> int | None:
    # Leave unrepresentable steps out of the int64 column without dropping
    # other fields from the same annotation.
    return int(step) if isinstance(step, int) and _NO_STEP < step < 1 << 63 else None


def _fetch(db: sqlite3.Connection, shard: int, tid: str) -> _Trace | None:
    row = db.execute("SELECT data FROM links WHERE shard=? AND tid=?", (shard, tid)).fetchone()
    return decode_blob(db, row[0], _decode_trace) if row else None


def _group_key(name: str | None) -> bytes:
    # UTF-8 preserves code point order. A valid string never starts with
    # FF. Distinguish literal zero bytes from zero padding in fixed keys.
    return b"\xff" if name is None else name.encode().replace(b"\0", b"\0\1")


_LINK_BATCH = 64
_INSERT_LINK = "INSERT OR REPLACE INTO links VALUES(?,?,?)"
_INSERT_BATCH = _INSERT_LINK + ",(?,?,?)" * (_LINK_BATCH - 1)


class _Changes:
    """Partition a large join by trace id. Check equality on the complete
    string within each partition, including retries and late annotations.
    """

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.pending: dict[int, list] = defaultdict(list)
        self.spilled: set[int] = set()
        self.size = 0

    def add(self, change: tuple) -> None:
        self.pending[_checksum(change[0]) % _SHARDS].append(change)
        self.size += 1
        if self.size >= _PENDING:
            if not self.spilled:
                self.db.execute("CREATE TEMP TABLE delta(shard INTEGER, data BLOB)")
                self.db.execute("CREATE INDEX temp.by_shard ON delta(shard)")
            self.db.executemany(
                "INSERT INTO delta VALUES (?, ?)",
                ((key, msgspec.msgpack.encode(batch)) for key, batch in self.pending.items()),
            )
            self.spilled.update(self.pending)
            self.pending.clear()
            self.size = 0

    def _batches(self, shard: int):
        if shard in self.spilled:
            for (raw,) in self.db.execute("SELECT data FROM delta WHERE shard=? ORDER BY rowid", (shard,)):
                yield msgspec.msgpack.decode(raw)
        if shard in self.pending:
            yield self.pending.pop(shard)

    def apply(self) -> Iterator[tuple[int, int]]:
        new = self.db.execute("SELECT 1 FROM links LIMIT 1").fetchone() is None
        batch = []
        for shard in sorted(self.spilled | self.pending.keys()):
            links = {}
            for changes in self._batches(shard):
                for change in changes:
                    tid = change[0]
                    trace = links.get(tid)
                    if trace is None:
                        trace = links[tid] = _Trace() if new else _fetch(self.db, shard, tid) or _Trace()
                    if len(change) == 2:
                        owner = change[1]
                        if not trace.owners or trace.owners[-1] != owner:
                            trace.owners.append(owner)
                    else:
                        _, source, at, step = change
                        trace.updates.extend((source, at))
                        if step is not None and (trace.step is None or step < trace.step):
                            trace.step = step
            # Write sorted links in fixed-size batches spanning shards. Only
            # the last batch can be short, even on a small or sparse run.
            for tid in sorted(links):
                trace = links[tid]
                if trace.step is not None:
                    for owner in trace.owners:
                        yield owner, trace.step
                batch.extend((shard, tid, msgspec.msgpack.encode(trace)))
                if len(batch) == _LINK_BATCH * 3:
                    self.db.execute(_INSERT_BATCH, batch)
                    batch.clear()
        if batch:
            self.db.execute(_INSERT_LINK + ",(?,?,?)" * (len(batch) // 3 - 1), batch)


class _Prefix(NamedTuple):
    count: int
    total: int
    ids: np.ndarray
    values: np.ndarray


class _PageOrder:
    """One oversized sort. Read only the page in view and close on eviction."""

    def __init__(self, key: tuple, ids: np.ndarray) -> None:
        self.key = key
        self.count = len(ids)
        self.dtype = ids.dtype
        self.file = tempfile.TemporaryFile(buffering=0)
        weakref.finalize(self, self.file.close)
        # Bound temporary copies even for a reversed, non-contiguous array.
        chunk = 128 << 10
        for start in range(0, len(ids), chunk):
            block = ids[start : start + chunk].tobytes()
            if self.file.write(block) != len(block):
                raise OSError("incomplete sort order")

    def read(self, offset: int, limit: int) -> np.ndarray:
        size = min(limit, max(0, self.count - offset)) * self.dtype.itemsize
        if size:
            self.file.seek(offset * self.dtype.itemsize)
        data = self.file.read(size)
        if len(data) != size:
            raise OSError("incomplete sort order")
        return np.frombuffer(data, dtype=self.dtype)


class EpisodeIndex:
    """One transactional, disposable cache per stream, shared across tabs."""

    def __init__(self, database: Path) -> None:
        self.database = database
        self.lock = threading.RLock()
        self.sources: tuple[Source, ...] = ()
        self.state = _State()
        self.bare: Summaries | None = None
        self.queries: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.page_order: _PageOrder | None = None
        self.histograms: OrderedDict[tuple, dict] = OrderedDict()
        self.last_histogram: tuple[tuple, int, float, float, dict] | None = None
        self._ranges: list = []
        self._prefixes: OrderedDict[tuple, _Prefix] = OrderedDict()
        self.db: sqlite3.Connection
        self._queue = threading.Lock()
        self._reader = threading.Lock()
        self._requested: set[str] = set()
        self._bookmarks: dict[str, _Bookmark | None] = {}
        self._opened: dict[int, tuple[str, _Bookmark]] = {}
        self._preview_updates: tuple[tuple[Source, ...], dict | None] | None = None
        self._preview_lock = threading.Lock()
        self._citations: _CitationPreview | None = None
        self._opening = threading.Event()

    @contextmanager
    def share_citations(self):
        """Release waiting readers on a warm disk cache or failed build too."""
        if self.sources:
            yield
            return
        preview = self._citations = _CitationPreview()
        self._opening.set()
        try:
            yield
        finally:
            self._citations = None
            preview.ready.set()

    def preview_citations(self, index: Path, keys: set[str]) -> dict | None:
        # The report and its run header can arrive in either order. Give
        # only substantial indexes a brief chance to share the first read.
        with suppress(OSError):
            if not self._opening.is_set() and index.stat().st_size >= 4 << 20:
                self._opening.wait(timeout=0.02)
        with self._queue:
            preview = self._citations
            if preview is None or any(len(key) > 1024 for key in keys):
                return None
            if preview.keys and not keys <= preview.keys:
                return None
            if not preview.keys:
                preview.keys = keys
        if preview.ready.wait(timeout=10) and preview.current(index):
            return preview.hits
        return None

    def cited_at(self, index: Path, line: int) -> tuple[int, int] | None:
        if preview := self._citations:
            for matches in preview.hits.values():
                if len(matches) == 1 and matches[0][0] == line and preview.current(index):
                    return matches[0][1]
        return None

    def preview_updates(self, sources: tuple[Source, ...], traces: list[str]) -> dict | None:
        """At most one cold scan for explicit token requests. Only retain seek locations."""
        if self.sources or not traces or len(traces) > 16 or sum(s.size for s in sources) > 256 << 20:
            return None
        if not self._preview_lock.acquire(timeout=2.5):
            return None
        try:
            if self._preview_updates is None:
                self._preview_updates = sources, None
                with self._queue:
                    wanted = self._requested.union(traces)
                self._preview_updates = sources, self._scan_updates(sources, wanted)
            original, rows = self._preview_updates
            if original == sources and rows is not None and all(t in rows for t in traces):
                return rows
        except (OSError, ValueError, RecursionError):
            pass  # A damaged or changing producer belongs to the regular reader.
        finally:
            self._preview_lock.release()
        return None

    def _scan_updates(self, sources: tuple[Source, ...], wanted: set[str]) -> dict | None:
        results = {t: [] for t in wanted}
        total = sum(s.size for s in sources)
        read = count = 0
        started = time.monotonic()
        check = 256 << 10
        for source in sources:
            if self.sources or time.monotonic() - started > 2.5:
                return None
            with source.path.open("rb", buffering=256 << 10) as f:
                stat = os.fstat(f.fileno())
                if (stat.st_dev, stat.st_ino, stat.st_size) != (source.device, source.inode, source.size):
                    return None
                remaining = source.size
                while remaining:
                    raw = f.read(min(remaining, 64 << 10))
                    if raw and raw[-1] != 10:
                        raw += f.readline(1 << 20)
                    if not raw or raw[-1] != 10 or len(raw) > remaining:
                        return None
                    remaining -= len(raw)
                    read += len(raw)
                    if read >= check:
                        # Give up early when the observed rate would take over three seconds.
                        elapsed = time.monotonic() - started
                        if self.sources or elapsed > 2.5 or (elapsed > 0.2 and read * 3 < elapsed * total):
                            return None
                        check = read + (1 << 20)
                    # Only the final line can have crossed the original
                    # read boundary. Keep the same one MiB record limit.
                    lines = raw.split(b"\n")
                    lines.pop()
                    if len(lines[-1]) >= 1 << 20:
                        return None
                    # Validate each record, including unmatched rows and
                    # non-canonical escapes, just like the cohort reader.
                    for line in lines:
                        trace = _decode_update(line).trace_id
                        if trace in results:
                            row = _decode_reference(line)
                            count += 1
                            if count > 128 or type(row.chunk) is not int or type(row.offset) is not int:
                                return None
                            if min(row.chunk, row.offset) < 0:
                                return None
                            results[trace].append((source.stream, {"chunk": row.chunk, "offset": row.offset}))
        return results

    def remember_bookmark(self, trace: str, row: _Bookmark) -> None:
        # Only the small set of looked-up bookmarks whose bodies matched.
        with self._queue:
            self._opened[row.line] = trace, row

    def bookmarked_at(self, line: int) -> tuple[int, int] | None:
        with self._queue:
            opened = self._opened.get(line)
        if opened:
            trace, row = opened
            if row.current(trace):
                return row.at
        return None

    def bookmark(self, source: Source, trace: str) -> _Bookmark | None:
        """Coalesce cold-tab lookups without blocking on the full cohort build.
        Share both hits and misses, retaining only bounded seek metadata.
        """
        with self._queue:
            if len(trace) > 1024 or (len(self._requested) >= 16 and trace not in self._requested):
                return None
            self._requested.add(trace)
        if not self._reader.acquire(timeout=2):
            return None
        try:
            if trace not in self._bookmarks:
                with self._queue:
                    pending = self._requested.difference(self._bookmarks)
                self._bookmarks.update(dict.fromkeys(pending))
                self._scan_bookmarks(source, pending)
            return self._bookmarks[trace]
        finally:
            self._reader.release()

    def _scan_bookmarks(self, source: Source, pending: set[str]) -> None:
        """Search newest first. Try a small tail read before growing the window."""
        needles = {t: msgspec.json.encode(t) for t in pending}
        deadline = time.monotonic() + 1
        remaining = 512 << 20
        window = 256 << 10
        data = bytearray()
        cursor = None
        with source.path.open("rb") as f:
            end = source.size
            while needles and end and remaining and not self.sources and time.monotonic() < deadline:
                size = min(window, end, remaining)
                remaining -= size
                start = end - size
                if len(data) < size:
                    data = bytearray(size)
                f.seek(start)
                if f.readinto(memoryview(data)[:size]) != size or self.sources or time.monotonic() >= deadline:
                    return
                # Exclude the unpublished tail. Revisit a split row in the next window.
                first = data.find(b"\n", 0, size) + 1 if start else 0
                stop = data.rfind(b"\n", first, size)
                if start and (not first or stop < first):
                    if window >= 8 << 20:
                        return
                    window = 8 << 20
                    continue
                end = start + first
                window = 8 << 20
                if cursor is None:
                    if stop < first:
                        return
                    pos = start + stop + 1
                    tail = bytes(data[max(0, stop + 1 - 64) : stop + 1])
                    cursor = _Cursor(source, pos, tail, prefix_hash(f, pos))
                # JSON escapes may encode an ID differently on a newer owner.
                if data.find(b"\\", first, size) < 0 and all(data.find(x, first, size) < 0 for x in needles.values()):
                    continue
                while stop > first and needles and time.monotonic() < deadline:
                    begin = data.rfind(b"\n", 0, stop) + 1
                    row = _decode_link(memoryview(data)[begin:stop])
                    stop = begin - 1
                    for trace in row.trace_ids or ():
                        if trace not in needles:
                            continue
                        at = row.chunk, row.offset or 0
                        if row.line < 1 or min(at) < 0 or len(row.id or "") > 1024:
                            return
                        self._bookmarks[trace] = _Bookmark(cursor, row.line, at, row.id)
                        del needles[trace]

    @contextmanager
    def open(self, sources: tuple[Source, ...], bare: Summaries | None = None):
        with cache_transaction(self, _SCHEMA, timeout=30) as db:
            self.db = db
            self.bare = bare
            version = etag(sources)
            stored = db.execute("SELECT version FROM meta").fetchone()
            if not stored or stored[0] != version:
                db.rollback()
                db.execute("BEGIN IMMEDIATE")
                stored = db.execute("SELECT version FROM meta").fetchone()
            if self.sources != sources or not stored or stored[0] != version:
                # An append leaves earlier ordinals and their sort keys
                # unchanged. A new annotation can only change the step.
                current = self.sources and stored and stored[0] == etag(self.sources)
                if self.page_order and (not current or self.page_order.key[0].step is not None):
                    self.page_order = None
                if current:
                    for key in list(self.queries):
                        if key[0].step is not None:
                            del self.queries[key]
                    for key in list(self.histograms):
                        if key[0].step is not None or self.sources[0] != sources[0]:
                            del self.histograms[key]
                else:
                    self.queries.clear()
                    self._ranges.clear()
                    self._prefixes.clear()
                    self.last_histogram = None
                    self.histograms.clear()
                self.sources = ()
                row = db.execute("SELECT state FROM meta").fetchone()
                self.state = (
                    decode_blob(db, row[0], type=_State, dec_hook=lambda cls, value: cls(value)) if row else _State()
                )
                if not stored or stored[0] != version:
                    self._refresh(sources)
                    raw = msgspec.msgpack.encode(self.state, enc_hook=str)
                    db.execute("INSERT OR REPLACE INTO meta VALUES (1, ?, ?)", (version, raw))
                self.sources = sources
            try:
                yield self
                db.commit()
            finally:
                self.bare = None

    def _refresh(self, sources: tuple[Source, ...]) -> None:
        sources_by_path = {s.path: s for s in sources}
        state = self.state
        if state.cursors and (
            state.cursors[0].source.path != sources[0].path
            or any(
                c.source.path not in sources_by_path or not c.continues(sources_by_path[c.source.path])
                for c in state.cursors
            )
        ):
            for table in ("columns", "links", "cohorts"):
                self.db.execute(f"DELETE FROM {table}")
            self.queries.clear()
            self._ranges.clear()
            self._prefixes.clear()
            self.last_histogram = None
            self.page_order = None
            self.histograms.clear()
            self.state = state = _State()

        changed = _Changes(self.db)
        cursors = {c.source.path: (i, c) for i, c in enumerate(state.cursors)}
        initial = state.count
        for source in sources:
            if source.path in cursors:
                i, cursor = cursors[source.path]
                if cursor.source == source:
                    continue
            else:
                i = len(state.cursors)
                cursor = _Cursor(source)
                state.cursors.append(cursor)
            if not source.size:
                continue
            if not i:
                if self.bare is not None:
                    rows = ((pos, msgspec.convert(row, type=_Row)) for pos, row in self.bare.records(initial))
                    state.cursors[i] = replace(self.bare.state.cursor, source=source)
                else:
                    rows = cursor.read(source, _decode_row)
                self._append(rows, changed)
                # The table owner alone reads SQLite. Resolve the waiting IDs
                # now, before ingesting the potentially much larger annotations.
                if (preview := self._citations) and self.bare is None:
                    if preview.keys:
                        with suppress(OSError, OverflowError, ValueError, RecursionError):
                            preview.hits = self.locate_episodes(preview.keys)
                            preview.cursor = replace(cursor)
                    preview.ready.set()
            else:
                for pos, update in cursor.read(source, _decode_update):
                    info = update.info
                    step = info.ship.step if info and info.effective and info.ship else None
                    if update.trace_id:
                        changed.add((update.trace_id, i, pos, _cohort_step(step)))

        self._steps(initial, changed)

    def _steps(self, initial: int, changes: _Changes) -> None:
        """Only recompute facets for pages touched by a row or a late ship."""
        pages = {}
        edits = {}

        def read(page: int) -> np.ndarray:
            start = page * _BATCH
            values = np.full(min(_BATCH, self.state.count - start), _NO_STEP, dtype="<i8")
            if start < initial:
                prev = self._values("step", page, initial)
                values[: len(prev)] = prev
                edits[page] = {}
            pages[page] = values
            return values

        if self.state.count > initial:
            for page in range(initial // _BATCH, (self.state.count - 1) // _BATCH + 1):
                read(page)
        for owner, step in changes.apply():
            page, i = divmod(owner, _BATCH)
            values = pages.get(page)
            if values is None:
                values = read(page)
            if values[i] == _NO_STEP or step < values[i]:
                # Small backfills need only the original and final memberships.
                # Rebuild whole pages on the first scan or when many rows change.
                if (dirty := edits.get(page)) is not None:
                    dirty.setdefault(i, int(values[i]))
                    if len(dirty) > 64:
                        del edits[page]
                values[i] = step
                # A late ship can move an owner only to an earlier step.
                # Preserve the unchanged prefix of the compact step list.
                if self._ranges:
                    while self._ranges and self._ranges[-1][0] >= step:
                        self._ranges.pop()
                    if self._ranges:
                        start, count, kinds = self._ranges[-1]
                        if start + count > step:
                            self._ranges[-1] = [start, step - start, kinds]
        for page, values in pages.items():
            changed = edits.get(page)
            if changed is not None and not changed:
                # An append can extend the column without shipping any steps.
                if page * _BATCH + len(values) > initial:
                    self._write("step", page, values)
                continue
            self._write("step", page, values)
            kinds = self._values("kind", page)
            if changed is not None:
                old = {(int(kinds[i]), step) for i, step in changed.items()}
                new = {(int(kinds[i]), int(values[i])) for i in changed}
                for kind, step in old - new:
                    if step != _NO_STEP and not np.any((kinds == kind) & (values == step)):
                        self.db.execute("DELETE FROM cohorts WHERE page=? AND kind=? AND step=?", (page, kind, step))
                self.db.executemany(
                    "INSERT INTO cohorts SELECT :page,:kind,:step WHERE NOT EXISTS "
                    "(SELECT 1 FROM cohorts WHERE step=:step AND page=:page AND kind=:kind)",
                    (dict(page=page, kind=kind, step=step) for kind, step in new - old if step != _NO_STEP),
                )
                continue
            self.db.execute("DELETE FROM cohorts WHERE page=?", (page,))
            self.db.executemany(
                "INSERT INTO cohorts VALUES(?,?,?)",
                (
                    (page, int(code), int(step))
                    for code in np.unique(kinds)
                    for step in np.unique(values[kinds == code])
                    if step != _NO_STEP
                ),
            )

    def latest_step(self) -> int | None:
        return self.db.execute("SELECT MAX(step) FROM cohorts WHERE kind<>0").fetchone()[0]

    def steps(self) -> set[tuple[str, int]]:
        names = {code: name for name, code in self.state.kinds.items()}
        return {
            (names[kind], step)
            for kind, step in self.db.execute("SELECT DISTINCT kind, step FROM cohorts WHERE kind <> 0")
        }

    def step_ranges(self) -> list:
        """Adjacent steps with the same kinds, in the covering index's order."""
        names = {code: name for name, code in self.state.kinds.items()}
        if not self._ranges and len(names) == 1:
            # A dense single-kind run often needs only one row. Avoid creating
            # a Python tuple for every step while still checking for holes.
            low, high, n = self.db.execute(
                "SELECT MIN(step), MAX(step), COUNT(*) FROM (SELECT DISTINCT step FROM cohorts WHERE kind<>0)"
            ).fetchone()
            if n and -(1 << 53) < low <= high < 1 << 53 and high - low + 1 == n:
                self._ranges = [[low, n, list(self.state.kinds)]]
                return self._ranges.copy()
        ranges = self._ranges.copy()
        last = _NO_STEP
        if ranges:
            # A previous request may still be encoding the final range.
            ranges[-1] = ranges[-1].copy()
            last = ranges[-1][0] + ranges[-1][1] - 1
        rows = self.db.execute("SELECT step, kind FROM cohorts WHERE step>? AND kind<>0 ORDER BY step", (last,))
        for step, group in groupby(rows, key=lambda row: row[0]):
            kinds = sorted({names[kind] for _, kind in group})
            # Keep integers outside the browser's exact range as individual JSON numbers.
            if ranges and abs(step) < 1 << 53 and ranges[-1][0] + ranges[-1][1] == step and ranges[-1][2] == kinds:
                ranges[-1][1] += 1
            else:
                ranges.append([step, 1, kinds])
        if len(ranges) <= 8192:
            self._ranges = ranges.copy()
        return ranges

    def _append(self, rows, changes: _Changes) -> None:
        state = self.state
        rows = iter(rows)
        while batch := list(islice(rows, _BATCH - state.count % _BATCH)):
            page, offset = divmod(state.count, _BATCH)
            positions, records = zip(*batch)
            for owner, row in enumerate(records, state.count):
                for trace in row.trace_ids or ():
                    changes.add((trace, owner))
            columns = {
                "position": positions,
                "id": [_checksum(row.id or "") for row in records],
                "ok": [bool(row.ok) for row in records],
            }
            for name, codes in (("kind", state.kinds), ("env", state.envs)):
                columns[name] = [
                    codes.setdefault(key, len(codes) + 1) if (key := getattr(row, name)) else 0 for row in records
                ]
            for name, dtype in _FIELDS.items():
                values = np.asarray(columns.get(name) or [getattr(row, name) for row in records], dtype=dtype)
                if offset:
                    values = np.concatenate((self._values(name, page), values), dtype=dtype)
                self._write(name, page, values)
            groups = [_group_key(row.group) for row in records]
            state.group_width = max(state.group_width, max(map(len, groups)))
            if offset:
                groups[:0] = self._values("group", page)
            self._write("group", page, msgspec.msgpack.encode(groups))
            state.count += len(records)
            del batch, records, positions, columns, groups

    def _write(self, name: str, page: int, data: bytes | np.ndarray) -> None:
        self.db.execute("INSERT OR REPLACE INTO columns VALUES(?, ?, ?)", (name, page, pyzstd.compress(data, 1)))

    def _values(self, name: str, page: int, count: int | None = None) -> np.ndarray | list[bytes]:
        row = self.db.execute("SELECT data FROM columns WHERE field=? AND page=?", (name, page)).fetchone()
        if row is None:
            raise InvalidCache(self.db)
        return self._decode_page(name, page, row[0], self.state.count if count is None else count)

    def _decode_page(self, name: str, page: int, data: bytes, count: int) -> np.ndarray | list[bytes]:
        # A pinned view may end partway through a stored page. Validate the
        # complete page, including the unseen suffix, before returning it.
        raw = decode_blob(self.db, data, pyzstd.decompress)
        rows = min(_BATCH, count - page * _BATCH)
        if name == "group":
            keys = decode_blob(self.db, raw, type=list[bytes])
            if len(keys) != rows:
                raise InvalidCache(self.db)
            return keys
        dtype = _FIELDS.get(name, "<i8")
        if len(raw) != rows * np.dtype(dtype).itemsize:
            raise InvalidCache(self.db)
        return np.frombuffer(raw, dtype=dtype)

    def _segments(self, name: str, n: int, ids: np.ndarray | None, first: int = 0):
        """Yield column chunks and destination slices for a page-aligned window or sorted unique IDs."""
        if ids is not None and len(ids) != n:
            lo = 0
            while lo < len(ids):
                start = int(ids[lo]) // _BATCH * _BATCH
                # Match the ordinal type to avoid widening a whole uint32
                # array for each search, including at the last page boundary.
                hi = len(ids) if start + _BATCH >= n else ids.searchsorted(ids.dtype.type(start + _BATCH))
                if hi <= lo:
                    raise InvalidCache(self.db)
                chunk = self._values(name, start // _BATCH)
                local = np.subtract(ids[lo:hi], start, dtype=np.intp)
                yield slice(lo, hi), [chunk[i] for i in local] if name == "group" else chunk[local]
                lo = hi
            return
        pages = (n + _BATCH - 1) // _BATCH
        expected = first // _BATCH
        for page, data in self.db.execute(
            "SELECT page, data FROM columns WHERE field=? AND page>=? AND page<? ORDER BY page", (name, expected, pages)
        ):
            if page != expected:
                raise InvalidCache(self.db)
            start = page * _BATCH
            chunk = self._decode_page(name, page, data, self.state.count)
            yield slice(start - first, start - first + _BATCH), chunk[: n - start]
            expected += 1
        if expected != pages:
            raise InvalidCache(self.db)

    def _dtype(self, name: str):
        # Fixed-width keys compare eight bytes at a time. Variable-length
        # storage avoids padding every group for a single long outlier.
        if name == "group":
            width = (self.state.group_width + 7) // 8 * 8
            return f"S{width}" if width <= 64 else object
        return _FIELDS[name]

    def _column(self, name: str, n: int, ids: np.ndarray | None = None) -> np.ndarray:
        values = np.empty(n if ids is None else len(ids), dtype=self._dtype(name))
        for dest, chunk in self._segments(name, n, ids):
            values[dest] = chunk
        return values

    def _trace(self, tid: str) -> _Trace | None:
        return _fetch(self.db, _checksum(tid) % _SHARDS, tid)

    def linked_line(self, trace: str) -> int | None:
        """Newest completed owner, in the same order as a descending arrival query."""
        link = self._trace(trace)
        if link and link.owners:
            row = self._records([link.owners[-1]])[0]
            if trace in (row.get("trace_ids") or ()):
                return row.get("line")
        return None

    def annotations(self, trace_id: str) -> list[tuple[Path, dict]]:
        link = self._trace(trace_id)
        if not link:
            return []
        return self._annotation_rows(trace_id, [c.source for c in self.state.cursors], link.updates)

    def annotation_reader(self, trace_ids, spool):
        """Detach one transaction's index offsets in the given trace order.
        Keep large batches on disk and read only one trace's rows at a time.
        """
        sources = [c.source for c in self.state.cursors]
        touched = set()
        for tid in trace_ids:
            link = self._trace(tid) if tid else None
            offsets = link.updates if link else []
            touched.update(offsets[::2])
            raw = msgspec.msgpack.encode(offsets) if offsets else b""
            spool.write(len(raw).to_bytes(8))
            spool.write(raw)
        spool.seek(0)
        cursors = [replace(self.state.cursors[i]) for i in touched]

        def read(tid):
            size = int.from_bytes(spool.read(8))
            if not size:
                return []
            offsets = msgspec.msgpack.decode(spool.read(size))
            return EpisodeIndex._annotation_rows(tid, sources, offsets, seeks=True)

        def current():
            try:
                return all(c.continues(Source.capture(c.source.path, c.source.stream)) for c in cursors)
            except OSError:
                return False

        return read, current

    @staticmethod
    def _annotation_rows(trace_id: str, sources, updates, *, seeks=False) -> list[tuple[Path, dict]]:
        positions = [(sources[i], pos) for i, pos in zip(updates[::2], updates[1::2])]
        positions.sort(key=lambda item: (item[0].stream, item[1]))
        result = []
        for source, group in groupby(positions, key=lambda item: item[0]):
            with source.path.open("rb") as f:
                source.verify(f)
                for _, pos in group:
                    f.seek(pos)
                    raw = read_index_line(f, source.size - pos)
                    if not raw:
                        continue
                    if not seeks:
                        try:
                            row = msgspec.json.decode(raw)
                        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
                            pass  # Damaged optional info need not hide a valid seek.
                        else:
                            if isinstance(row, dict) and row.get("trace_id") == trace_id:
                                result.append((source.stream, row))
                            continue
                    try:
                        ref = _decode_seek(raw)
                    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
                        continue
                    if ref.trace_id == trace_id:
                        result.append((source.stream, {"trace_id": trace_id, "chunk": ref.chunk, "offset": ref.offset}))
        return result

    def _read_rows(self, selected, *, decode=msgspec.json.decode, include_steps=False):
        """Read sorted ordinals in file order, loading their offsets once per page."""
        # During cold citation lookup only the episode cursor is available.
        # self.sources is published once annotations are ready too.
        source = self.sources[0] if self.sources else self.state.cursors[0].source
        page = -1
        with source.path.open("rb") if self.bare is None else nullcontext() as f:
            if f:
                source.verify(f)
            for dest, ordinal in selected:
                p, local = divmod(int(ordinal), _BATCH)
                if page != p:
                    page = p
                    if f:
                        offsets = self._values("position", p)
                    if include_steps:
                        steps = self._values("step", p)
                if f:
                    pos = int(offsets[local])
                    f.seek(pos)
                    record = decode(read_index_line(f, source.size - pos))
                else:
                    record = self.bare.at(int(ordinal))[1]
                if include_steps:
                    step = int(steps[local])
                    record["step"] = step if step != _NO_STEP else None
                yield dest, record

    def _records(self, selected, include_steps: bool = False) -> list[dict]:
        result = [{}] * len(selected)
        if result:
            ordered = sorted(enumerate(selected), key=lambda pair: pair[1])
            for dest, record in self._read_rows(ordered, include_steps=include_steps):
                result[dest] = record
        return result

    def location(self, ordinal: int) -> tuple[int, int]:
        record = self._records([ordinal])[0]
        return record.get("chunk", 0), record.get("offset") or 0

    def locate_episodes(self, keys: set[str]) -> dict[str, list[tuple[int, tuple[int, int] | None]]]:
        """At most two hits per ID, enough to disambiguate a batch of citations.

        Walk the compressed ID column once. A low-bit membership table keeps
        the second pass tiny even when looking up dozens of IDs. Only an
        exact string match in the source index counts as a hit.
        """
        hits = {key: [] for key in keys}
        if not keys:
            return hits
        checks = {_checksum(key) for key in keys}
        low = np.zeros(1 << 16, dtype=bool)
        low[[crc & 0xFFFF for crc in checks]] = True
        ordinals = []
        for dest, values in self._segments("id", self.state.count, None):
            for i in np.flatnonzero(low[values.astype(np.uint16)]):
                if int(values[i]) in checks:
                    ordinals.append(dest.start + int(i))
            if len(ordinals) >= 512:
                self._record_hits(hits, ordinals)
                if all(len(found) == 2 for found in hits.values()):
                    return hits
                ordinals.clear()
        self._record_hits(hits, ordinals)
        return hits

    def _references(self, ordinals):
        """Keep only identity and location for the current candidate."""
        if not len(ordinals):
            return
        for i, row in self._read_rows(((i, i) for i in ordinals), decode=_decode_reference):
            if self.bare is None:
                yield i, row.id, (row.chunk, row.offset or 0)
            else:
                yield i, row.get("id"), None

    def _record_hits(self, hits, ordinals):
        for ordinal, key, at in self._references(ordinals):
            matches = hits.get(key)
            if matches is not None and len(matches) < 2:
                matches.append((ordinal + 1, at))

    def _matching(self, query: Filter, n: int, first: int = 0) -> np.ndarray:
        """Match through n, optionally starting at a page boundary for appended rows."""
        if query.step is not None and _cohort_step(query.step) is None:
            return np.empty(0, dtype=np.intp)
        filters = []
        for name, codes in (("kind", self.state.kinds), ("env", self.state.envs)):
            if key := getattr(query, name):
                if key not in codes:
                    return np.empty(0, dtype=np.intp)
                filters.append((name, codes[key]))
        ids = None
        if query.trace is not None:
            link = self._trace(query.trace)
            owners = np.asarray(link.owners if link else [], dtype=np.intp)
            ids = owners[owners < n]
            if query == Filter(trace=query.trace) or not ids.size:
                return ids
        # Bound the mask and subsequent column reads to the step's page
        # range. Sparse matches can skip the gaps between pages as well.
        compact = n < (1 << 32)
        if query.step is not None and ids is None:
            rows = self.db.execute(
                "SELECT DISTINCT page FROM cohorts WHERE step=? AND page<? ORDER BY page",
                (query.step, (n + _BATCH - 1) // _BATCH),
            )
            pages = [p for (p,) in rows]
            if not pages:
                return np.empty(0, dtype=np.intp)
            if pages[0] < 0:
                raise InvalidCache(self.db)
            first = pages[0] * _BATCH
            n = min(n, (pages[-1] + 1) * _BATCH)
            mask = np.zeros(n - first, dtype=bool)
            for page in pages:
                start = page * _BATCH - first
                mask[start : start + _BATCH] = self._values("step", page)[: len(mask) - start] == query.step
            if pages[-1] - pages[0] + 1 > len(pages) and np.count_nonzero(mask) <= len(mask) // 64:
                ids = np.flatnonzero(mask)
                ids += first
                mask = np.ones(len(ids), dtype=bool)
        else:
            mask = np.ones(n - first if ids is None else len(ids), dtype=bool)
            if query.step is not None:
                filters.append(("step", query.step))
        if query.ok is not None:
            filters.append(("ok", query.ok))
        if query.episode is not None:
            filters.append(("id", _checksum(query.episode)))
        for i, (name, value) in enumerate(filters):
            for dest, chunk in self._segments(name, n, ids, first):
                if i == 0 and query.step is None:
                    np.equal(chunk, value, out=mask[dest])
                else:
                    mask[dest] &= chunk == value
        if query.start is not None or query.end is not None:
            # A missing timestamp sorts as zero. Negating a complementary
            # comparison includes NaN precisely when zero meets the bound.
            for dest, chunk in self._segments("arrival", n, ids, first):
                if query.start is not None:
                    mask[dest] &= ~(chunk < query.start) if query.start <= 0 else chunk >= query.start
                if query.end is not None:
                    mask[dest] &= ~(chunk >= query.end) if query.end > 0 else chunk < query.end
        if ids is None and compact and query.episode is None and len(mask) > _ORDINAL_BATCH:
            # Build the final uint32 order directly. Each match contributes one
            # ordinal, without a second full-length array of int64 positions.
            result = np.empty(np.count_nonzero(mask), dtype=np.uint32)
            pos = 0
            for start in range(0, len(mask), _ORDINAL_BATCH):
                chunk = np.flatnonzero(mask[start : start + _ORDINAL_BATCH])
                chunk += start + first
                result[pos : pos + len(chunk)] = chunk
                pos += len(chunk)
                del chunk
            return result
        selected = np.flatnonzero(mask) if ids is None else ids[mask]
        if first and ids is None:
            selected += first
        if query.episode is None:
            return selected
        # A checksum is only a prefilter. Confirm each candidate and compact
        # in place so repeated identifiers cannot double the memory cost.
        size = 0
        for i, key, _ in self._references(selected):
            if key == query.episode:
                selected[size] = i
                size += 1
        return selected[:size]

    @staticmethod
    def _order(values: np.ndarray, desc: bool) -> np.ndarray:
        if values.dtype.kind == "S":
            words = values.view(">u8").reshape(len(values), values.dtype.itemsize // 8)
            order = np.lexsort((words[::-1] if desc else words).T[::-1])
            del words
        else:
            # Release the original column before the stable sort allocates
            # scratch space. A negative stride forces an internal copy.
            if desc:
                values = values[::-1].copy()
            order = np.argsort(values, stable=True)
        del values
        if desc:
            # Reverse both input and output to keep ties in file order.
            np.subtract(len(order) - 1, order, out=order)
            order = order[::-1]
        return order

    def _new_matches(self, query: Filter, n: int, start: int) -> np.ndarray | None:
        if query == Filter():
            return np.arange(start, n) if start else None
        ids = self._matching(query, n, start // _BATCH * _BATCH)
        return ids[ids >= start] if start else ids

    def _prefix(self, query: Filter, n: int, sort: str, desc: bool) -> _Prefix | None:
        """Old matches cannot move forward on append. Merge the old first
        page with matching new arrivals, keeping only the first K at each step.
        """
        key = query, sort, desc
        if prior := self._prefixes.get(key):
            self._prefixes.move_to_end(key)
            if prior.count == n:
                return prior
        # Reuse a pinned page after append, without evicting a newer prefix.
        if n != self.state.count:
            return None
        if prior and 0 < n - prior.count <= _BATCH:
            start, total, prefix, values = prior
        else:
            start = total = 0
            prefix = np.empty(0, dtype=np.intp)
            values = np.empty(0, dtype=self._dtype(sort) if sort in SORT_KEYS else float)

        ids = self._new_matches(query, n, start)
        total += n if ids is None else len(ids)
        if sort not in SORT_KEYS and ids is not None:
            # Unfiltered arrival already uses a range. Only filtered pages reach here.
            if sort == "arrival" and desc:
                prefix = np.concatenate((ids[::-1][:_PREFIX_ROWS], prefix))
            else:
                prefix = np.concatenate((prefix, ids[:_PREFIX_ROWS]))
            prefix = prefix[:_PREFIX_ROWS].copy()
        else:
            for dest, chunk in self._segments(sort, n, ids):
                if sort == "group":
                    chunk = np.asarray(chunk, dtype=self._dtype(sort))
                new = np.arange(dest.start, dest.start + len(chunk)) if ids is None else ids[dest]
                if len(prefix) == _PREFIX_ROWS:
                    # Ties lose to earlier arrivals. Missing numbers sort last
                    # ascending, first descending, as in a full stable sort.
                    worst = values[-1]
                    if sort == "group":
                        mask = chunk > worst if desc else chunk < worst
                    elif desc:
                        if np.isnan(worst):
                            continue
                        mask = (chunk > worst) | np.isnan(chunk)
                    else:
                        mask = ~np.isnan(chunk) if np.isnan(worst) else chunk < worst
                    if not mask.any():
                        continue
                    chunk, new = chunk[mask], new[mask]
                keys = np.concatenate((values, chunk))
                order = self._order(keys, desc)[:_PREFIX_ROWS]
                values, prefix = keys[order], np.concatenate((prefix, new))[order]
        result = self._prefixes[key] = _Prefix(n, total, prefix, values)
        if len(self._prefixes) > 8:
            self._prefixes.popitem(last=False)
        return result

    def select(self, query: Filter, n: int, sort: str = "arrival", desc: bool = False) -> range | np.ndarray:
        if query == Filter() and sort not in SORT_KEYS:
            return range(n - 1, -1, -1) if sort == "arrival" and desc else range(n)
        key = (query, n, sort, desc)
        if key in self.queries:
            self.queries.move_to_end(key)
            return self.queries[key]

        ids = self._matching(query, n) if query != Filter() else None
        if sort in SORT_KEYS and (ids is None or len(ids) > 1):
            order = self._order(self._column(sort, n, ids), desc)
            ids = order if ids is None else ids[order]
        elif sort == "arrival" and desc:
            ids = ids[::-1]
        if n < (1 << 32):
            ids = ids.astype(np.uint32, copy=False)
        if ids.nbytes > _QUERY_BYTES:
            return ids
        self.queries[key] = ids
        while len(self.queries) > 6 or sum(x.nbytes for x in self.queries.values()) > _QUERY_BYTES:
            self.queries.popitem(last=False)
        return ids

    def arrivals(self, query: Filter, start: int = 0) -> np.ndarray:
        if start:
            ids = self._new_matches(query, self.state.count, start)
        else:
            ids = self.select(query, self.state.count) if query != Filter() else None
        values = self._column("arrival", self.state.count, ids)
        finite = np.isfinite(values)
        return values if finite.all() else values[finite]

    def page(
        self, query: Filter, upto: int | None, sort: str, desc: bool, offset: int, limit: int
    ) -> tuple[list[dict], int]:
        n = self.state.count if upto is None else min(upto, self.state.count)
        key = (query, n, sort, desc)
        if self.page_order and self.page_order.key == key:
            try:
                selected = self.page_order.read(offset, limit)
            except (OSError, ValueError):
                self.page_order = None
            else:
                return self._records(selected, include_steps=True), self.page_order.count
        # Step membership can change on a late ship. Limit the prefix cache
        # to append-stable filters and fixed-width keys, even on very wide groups.
        if (
            n >= 4 * _BATCH
            and offset + limit <= _PREFIX_ROWS
            and key not in self.queries
            and (sort in SORT_KEYS or query != Filter())
            and (sort != "group" or self.state.group_width <= 64)
            and query.step is None
            and query.trace is None
            and query.episode is None
            and (prefix := self._prefix(query, n, sort, desc)) is not None
        ):
            return self._records(prefix.ids[offset : offset + limit], include_steps=True), prefix.total
        matching = self.select(query, n, sort, desc)
        if isinstance(matching, np.ndarray) and _QUERY_BYTES < matching.nbytes <= _ORDER_BYTES:
            # Keep one large order per run. If the temp directory is full,
            # this page still succeeds and later pages can sort again.
            self.page_order = None
            with suppress(OSError):
                self.page_order = _PageOrder(key, matching)
        selected = matching[offset : offset + limit]
        return self._records(selected, include_steps=True), len(matching)


@index_cache(maxsize=4)
def episode_index(run_dir: Path, cache: Path) -> EpisodeIndex:
    return EpisodeIndex(cache_path(run_dir, cache))
