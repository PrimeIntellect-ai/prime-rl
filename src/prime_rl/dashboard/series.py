"""Incremental eval summaries for indexed chunks and bare episode streams.

Skip transcripts and per-token arrays. Accumulate one block at a time, then
keep each chart column in its wire format. A resumed reader can copy complete
blocks without decoding all the Python numbers again.
"""

from __future__ import annotations

import io
import math
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import msgspec
import pyzstd

from prime_rl.dashboard.cache import (
    InvalidCache,
    cache_path,
    cache_transaction,
    decode_blob,
    index_cache,
)
from prime_rl.dashboard.episodes import Source, _Cursor, read_index_line
from prime_rl.dashboard.transcript import summary_header
from prime_rl.monitors.file.traces.chunks import open_chunk
from prime_rl.monitors.file.traces.index import summarize_episode

_FIELDS = (
    "env",
    "group",
    "line",
    "ok",
    "num_errors",
    "truncated",
    "timeout",
    "stop_condition",
    "duration",
    "reward",
    "advantage",
    "cost",
    "turns",
    "branches",
    "input_tokens",
    "output_tokens",
)
_ROWS = 2048
_RECORD_ROWS = 128
_CELLS = 131072
_SCHEMA = """
CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY, state BLOB);
CREATE TABLE IF NOT EXISTS blocks(start INTEGER PRIMARY KEY, n INTEGER, kinds BLOB, columns BLOB);
CREATE TABLE IF NOT EXISTS records(start INTEGER PRIMARY KEY, data BLOB);
CREATE TABLE IF NOT EXISTS plots(start INTEGER, page INTEGER, data BLOB, PRIMARY KEY(start,page)) WITHOUT ROWID;
"""


class _Location(msgspec.Struct, gc=False):
    line: int
    chunk: int = 0
    offset: int = 0


class _Trace(TypedDict, total=False):
    id: Any
    info: Any
    num_branches: Any
    rewards: Any
    reward: Any
    metrics: Any
    timing: Any
    is_truncated: Any
    is_timeout: Any
    stop_condition: Any


class _Episode(TypedDict, total=False):
    id: Any
    env: Any
    group: Any
    run: Any
    ok: Any
    errors: list[msgspec.Raw] | None
    is_timeout: Any
    usage: Any
    num_input_tokens: Any
    num_output_tokens: Any
    num_turns: Any
    traces: list[_Trace] | None


_record_page = msgspec.msgpack.Decoder(list[tuple[int, msgspec.Raw]]).decode
_rows = msgspec.msgpack.Decoder(list[tuple[int, dict]]).decode
_kinds = msgspec.msgpack.Decoder(list[str]).decode
_columns = msgspec.msgpack.Decoder(dict[str, bytes]).decode
_location = msgspec.json.Decoder(_Location).decode
_episode = msgspec.json.Decoder(_Episode).decode


def _summary(line: int, raw: bytes | bytearray) -> dict:
    rec = _episode(raw)
    traces = rec.get("traces") or ()
    if len(traces) == 1 and (metrics := traces[0].pop("metrics", None)):
        # The mean of a single measurement needs no per-key accumulator.
        row = summarize_episode(line, rec)
        row["metrics"] = {k: v + 0.0 for k, v in metrics.items() if isinstance(v, (int, float))}
        return row
    return summarize_episode(line, rec)


# A missing key has no observations. A tuple records a constant's count
# and value. None means a varying distribution that needs a chart.
_Shapes = dict[str, tuple[int, float] | None]
_PLOT_PAGE = 8


def _observe(shapes: _Shapes, name: str, indices: list[int], values: list) -> None:
    current = shapes.get(name, (0, 0))
    if current is None:
        return
    n, value = current
    for i in indices:
        v = values[i]
        if v is None or not math.isfinite(v):
            continue
        if n and v != value:
            shapes[name] = None
            return
        n += 1
        value = v
    if n:
        shapes[name] = (n, value)


class _Progress(msgspec.Struct):
    cursor: _Cursor
    generation: str
    ready: bool = False
    count: int = 0


class _Columns(_Progress):
    pages: dict[str, int] = {}


class _State(_Progress):
    counts: dict[str, int] = {}
    keys: dict[str, set[str]] = {}
    pages: dict[str, int] = {}
    shapes: dict[str, tuple[_Shapes, _Shapes]] = {}


def _pack(data: object) -> bytes:
    return pyzstd.compress(msgspec.msgpack.encode(data), 1)


def _unpack(db, raw: bytes, decode=_columns):
    data = decode_blob(db, raw, pyzstd.decompress)
    return decode_blob(db, data, decode)


class _Block:
    def __init__(self, state: _State) -> None:
        self.state = state
        self.start = state.count
        self.offsets: list[int] = []
        self.rows: list[dict] = []
        self.kinds: list[str] = []
        self.nested = {name: set() for name in ("rewards", "metrics", "timing")}

    def append(self, offset: int, row: dict) -> None:
        kind = row.get("kind") or ""
        self.rows.append(row)
        self.kinds.append(kind)
        self.offsets.append(offset)
        self.state.counts[kind] = self.state.counts.get(kind, 0) + 1
        self.state.count += 1
        for name, keys in self.nested.items():
            keys.update(row.get(name) or {})

    def full(self) -> bool:
        n = len(self.kinds)
        return n >= _ROWS or (len(_FIELDS) + sum(map(len, self.nested.values()))) * n >= _CELLS

    def write(self, db: sqlite3.Connection) -> None:
        n = len(self.rows)
        if not n:
            return
        # Transpose once per block. A wide metric's name and JSON key are
        # shared across all the episodes that reported it.
        columns = {}
        for key in _FIELDS:
            values = [row.get(key) for row in self.rows]
            if any(v is not None for v in values):
                columns[key] = msgspec.json.encode(values)
        # Track the chip/chart split for each outcome independently. Filtering
        # out errors can turn a varying measurement into a constant.
        groups = {}
        for i, row in enumerate(self.rows):
            if env := row.get("env"):
                groups.setdefault((env, row.get("ok") is False), []).append(i)
        scopes = [(self.state.shapes.setdefault(env, ({}, {}))[err], indices) for (env, err), indices in groups.items()]
        pages = {}
        names_here = set(columns)
        for group, names in self.nested.items():
            fields = [row.get(group) or {} for row in self.rows]
            for name in sorted(names):
                key = f"{group}/{name}"
                names_here.add(key)
                values = [f.get(name) for f in fields] if name else [None] * n
                encoded = msgspec.json.encode(values)
                if group == "timing":
                    columns[key] = encoded
                    continue
                page = self.state.pages.setdefault(key, len(self.state.pages) // _PLOT_PAGE)
                pages.setdefault(page, {})[key] = encoded
                for shapes, indices in scopes:
                    _observe(shapes, key, indices, values)
        db.executemany("INSERT INTO plots VALUES(?,?,?)", ((self.start, p, _pack(data)) for p, data in pages.items()))
        kinds = set(self.kinds)
        if len(kinds) == 1:
            self.state.keys.setdefault(self.kinds[0], set()).update(names_here)
        else:
            # Split once per kind. Repeatedly formatting every metric name
            # on each row dominates a mixed train/eval block with wide logs.
            rows_by_kind = {}
            for kind, row in zip(self.kinds, self.rows):
                rows_by_kind.setdefault(kind, []).append(row)
            for kind, rows in rows_by_kind.items():
                keys = self.state.keys.setdefault(kind, set())
                for key in columns.keys() & _FIELDS:
                    if key not in keys and any(row.get(key) is not None for row in rows):
                        keys.add(key)
                for group in self.nested:
                    names = set().union(*(row.get(group) or () for row in rows))
                    keys.update(f"{group}/{name}" for name in names)
        db.execute("INSERT INTO blocks VALUES(?,?,?,?)", (self.start, n, _pack(self.kinds), _pack(columns)))
        if self.state.cursor.source.stream is None:
            # A sorted page may touch one record per chart block. Store smaller
            # independently compressed groups so random access stays cheap.
            stride = min(_RECORD_ROWS, max(1, 4096 // max(1, len(names_here))))
            records = list(zip(self.offsets, self.rows))
            db.executemany(
                "INSERT INTO records VALUES(?,?)",
                ((self.start + i, _pack(records[i : i + stride])) for i in range(0, n, stride)),
            )


_SUMMARY_LIMIT = 1 << 20


def _record(stream, offset: int) -> tuple[bytes | bytearray | None, int]:
    raw = stream.readline(_SUMMARY_LIMIT)
    if len(raw) == _SUMMARY_LIMIT and not raw.endswith(b"\n"):
        return summary_header(stream, raw), stream.tell()
    return raw, offset + len(raw)


class Summaries:
    def __init__(self, db: sqlite3.Connection, state: _State):
        self.db = db
        self.state = state
        self._page: list = []
        self._base = 0

    def extend(self, source: Source, budget: float | None) -> None:
        state = self.state
        cursor = state.cursor
        state.ready = True
        deadline = time.monotonic() + budget if budget is not None else None
        chunk = body = None
        next_offset = 0
        block = _Block(state)
        with cursor.reading(source) as f:
            try:
                while cursor.position < source.size:
                    if source.stream is None:
                        record, end = _record(f, cursor.position)
                        if end > source.size:
                            break
                        if record and record.isspace():
                            cursor.position = end
                            continue
                        line = state.count + 1
                    else:
                        raw = read_index_line(f, source.size - cursor.position)
                        if not raw:
                            break
                        end = cursor.position + len(raw)
                        try:
                            loc = _location(raw)
                            del raw
                        except (msgspec.DecodeError, UnicodeDecodeError):
                            break
                        if loc.chunk != chunk:
                            if body is not None:
                                body.close()
                            body = io.BufferedReader(open_chunk(source.stream, loc.chunk), buffer_size=256 << 10)
                            next_offset = 0
                            chunk = loc.chunk
                        if loc.offset != next_offset:
                            body.seek(loc.offset)
                        record, next_offset = _record(body, loc.offset)
                        line = loc.line
                    if record is not None:
                        try:
                            row = _summary(line, record)
                        except (msgspec.DecodeError, UnicodeDecodeError):
                            if not record.endswith(b"\n"):
                                # The live file may have been read during a write.
                                if source.stream is not None:
                                    state.ready = False
                                break
                            record = None
                    if record is None:
                        row = {"line": line, "id": None, "error": "unparseable"}
                    block.append(cursor.position, row)
                    cursor.position = end
                    if block.full():
                        block.write(self.db)
                        block = _Block(state)
                    if deadline is not None and time.monotonic() >= deadline and end < source.size:
                        state.ready = False
                        break
            finally:
                if body is not None:
                    body.close()
            start = max(0, cursor.position - 64)
            f.seek(start)
            cursor.checkpoint = f.read(cursor.position - start)
        block.write(self.db)
        self.db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (msgspec.msgpack.encode(state, enc_hook=str),))

    def records(self, start: int):
        """Persisted summaries supply the missing index of a bare stream."""
        if start >= self.state.count:
            return
        for offset, raw in self.db.execute(
            "SELECT start,data FROM records WHERE start >= (SELECT MAX(start) FROM records WHERE start<=?) ORDER BY start",
            (start,),
        ):
            if offset > start:
                raise InvalidCache(self.db)
            rows = _unpack(self.db, raw, _rows)
            yield from rows[start - offset :]
            start = offset + len(rows)
        if start != self.state.count:
            raise InvalidCache(self.db)

    def at(self, i: int) -> tuple[int, dict]:
        if not self._base <= i < self._base + len(self._page):
            row = self.db.execute(
                "SELECT start,data FROM records WHERE start<=? ORDER BY start DESC LIMIT 1", (i,)
            ).fetchone()
            if not row:
                raise InvalidCache(self.db)
            self._base, raw = row
            self._page = _unpack(self.db, raw, _record_page)
            if i >= self._base + len(self._page):
                raise InvalidCache(self.db)
        offset, encoded = self._page[i - self._base]
        return offset, decode_blob(self.db, encoded, type=dict)

    def response(
        self, kind: str | None, after: int, etag: str, progressive: bool, generation: str | None, overview: bool = False
    ) -> bytes:
        state = self.state
        total = state.counts.get(kind, 0) if kind else state.count
        keys = state.keys.get(kind, set()) if kind else set().union(*state.keys.values())
        after = max(0, after)
        if progressive and (generation != state.generation or after > total):
            after = 0
        lazy = overview and not kind and (len(state.pages) > 32 or total * len(state.pages) > 2_000_000)
        if overview:
            # Only the full episode series needs trace-specific fields.
            keys = keys - {"num_errors", "advantage", "stop_condition"}
        if lazy:
            keys = keys - state.pages.keys()
        stop = min(total, after + max(1, 512000 // max(1, len(keys)))) if progressive else total
        headers = {"etag": etag, "count": stop, "after": after}
        if progressive:
            headers.update(generation=state.generation, complete=state.ready and stop == total)
        if lazy:
            headers["distributions"] = state.shapes if stop == total else {}
        return self.encode(keys, kind if total != state.count else None, after, stop, headers)

    def encode(self, keys: set[str], kind: str | None, after: int, stop: int, headers: dict) -> bytes:
        columns = {key: bytearray(b"[") for key in sorted(keys)}
        if after < stop:
            self._read(columns, kind, after, stop)
        for out in columns.values():
            if len(out) > 1:
                out[-1] = ord("]")  # overwrite the last separator
            else:
                out.extend(b"]")
        return msgspec.json.encode(dict(headers, series={k: msgspec.Raw(v) for k, v in columns.items()}))

    def _read(self, columns: dict[str, bytearray], kind: str | None, after: int, stop: int) -> None:
        pages = sorted({self.state.pages[k] for k in columns if k in self.state.pages})
        sql = "SELECT data FROM plots WHERE start=?"
        if len(pages) > 128:
            pages = []  # the full compatibility response needs all pages
        elif pages:
            sql += " AND page IN (" + ",".join("?" for _ in pages) + ")"
        else:
            sql = None
        begin = 0 if kind else after
        seen = 0
        remaining = stop - after
        core = "columns" if columns.keys() - self.state.pages.keys() else "NULL"
        blocks = self.db.execute(
            f"SELECT start,n,kinds,{core} FROM blocks WHERE start >= (SELECT MAX(start) FROM blocks WHERE start<=?) ORDER BY start",
            (begin,),
        )
        for start, n, kinds, raw in blocks:
            if kind:
                rows = [i for i, k in enumerate(_unpack(self.db, kinds, _kinds)) if k == kind]
                places = rows[max(0, after - seen) : stop - seen]
                seen += len(rows)
            else:
                places = range(max(0, after - start), min(n, stop - start))
                seen = start + n
            if not places:
                continue
            remaining -= len(places)
            data = _unpack(self.db, raw) if core == "columns" else {}
            if sql:
                for (extra,) in self.db.execute(sql, (start, *pages)):
                    data.update(_unpack(self.db, extra))
            nulls = b"null," * len(places)
            for key, out in columns.items():
                encoded = data.get(key)
                if not encoded:
                    out.extend(nulls)
                    continue
                if len(places) != n:
                    values = decode_blob(self.db, encoded, msgspec.json.decode, type=list)
                    if len(values) != n:
                        raise InvalidCache(self.db)
                    encoded = msgspec.json.encode([values[i] for i in places])
                out.extend(memoryview(encoded)[1:-1])
                out.extend(b",")
            if seen >= stop:
                break
        if remaining:
            raise InvalidCache(self.db)


def _state(db: sqlite3.Connection, fields: type[_Progress] = _State) -> _State | None:
    row = db.execute("SELECT state FROM progress").fetchone()
    if not row:
        return None
    # Skip distributions, which can contain a value for every environment
    # and metric. Only a complete state may be used to extend the index.
    state = decode_blob(db, row[0], type=fields, dec_hook=lambda cls, value: cls(value))
    return state if isinstance(state, _State) else _State(**msgspec.structs.asdict(state))


_MIN_PREVIEW = 32 << 20
_COMPACT_PREVIEW = 2 << 20


class _BareLink(NamedTuple):
    trace: str
    line: int
    offset: int


def _bare_offsets(
    f, source: Source, trace: str | None = None, *, check_density: bool = False
) -> tuple[dict[int, int], _BareLink | None] | None:
    """Count nonblank lines before showing the tail of an unindexed stream.
    Try Linux RWF_NOWAIT only where available. Missing cache pages, unsupported
    filesystems, unterminated or wide records use the regular summary reader.
    """
    if not hasattr(os, "RWF_NOWAIT") or not hasattr(os, "preadv"):
        return None
    deadline = time.monotonic() + 0.7
    needle = msgspec.json.encode(trace) if trace and len(trace) <= 1024 else None
    if needle and len(needle) > 1024:
        needle = None
    # Escape sequences can spell the same ID differently on a newer row.
    any_escape = needle and (b"\\" in needle or b"/" in needle)
    rows = []
    hit = None
    attempts = count = 0
    window = (2 if check_density else 8) << 20
    data = bytearray(256 << 10)
    end = source.size
    try:
        while end:
            n = min(len(data), end)
            offset = end - n
            if os.preadv(f.fileno(), [memoryview(data)[:n]], offset, os.RWF_NOWAIT) != n or data[n - 1] != 10:
                return None
            # Even a small file can contain tens of thousands of episodes.
            # Use the tail density to avoid a second request for a short run.
            # This estimate never supplies a line number.
            if check_density and end == source.size and data.count(b"\n", 0, n) * end < 4096 * n:
                return None
            # Work backwards. After the newest hit we only need the line count.
            stop = n - 1
            while stop >= 0:
                first = data.rfind(b"\n", 0, stop) + 1
                if not first and offset:
                    break  # Re-read the boundary row in the preceding window.
                if stop - first >= _SUMMARY_LIMIT or time.monotonic() > deadline:
                    return None
                if first < stop and (data[first] > 32 or not data[first:stop].isspace()):
                    if count < 128:
                        rows.append(offset + first)
                    if needle:
                        escape = data.find(b"\\", first, stop)
                        if escape >= 0 and not any_escape:
                            escape = data.find(b"\\u", escape, stop)
                        if escape >= 0 or data.find(needle, first, stop) >= 0:
                            attempts += 1
                            if attempts > 32:
                                needle = None
                            elif any(t.get("id") == trace for t in _episode(data[first:stop]).get("traces") or ()):
                                hit = count, offset + first
                                needle = None
                    count += 1
                stop = first - 1
            end = offset + stop + 1
            if len(data) < window and end:
                data = bytearray(min(end, window))
            elif stop == n - 1:
                return None
    except (OSError, msgspec.DecodeError):
        return None
    link = _BareLink(trace, count - hit[0], hit[1]) if hit and trace else None
    return {count - i: at for i, at in enumerate(rows) if source.size - at <= 2 << 20}, link


def _same_file(f, source: Source) -> bool:
    stat = os.fstat(f.fileno())
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) == source[1:6]


class SummaryIndex:
    def __init__(self, database: Path):
        self.database = database
        self.lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._preview: tuple[Source, dict[int, int], _BareLink | None] | None = None

    def recent(self, source: Source, limit: int, trace: str | None = None) -> list[dict]:
        if not min(_MIN_PREVIEW, _COMPACT_PREVIEW) <= source.size <= (512 << 20):
            return []
        if self._preview is not None and not self._preview[1]:
            return []
        try:
            with source.path.open("rb") as f:
                if not _same_file(f, source):
                    return []
                with self._preview_lock:
                    if self._preview is None:
                        if not self.lock.locked() and self.database.is_file():
                            return []  # Reuse a previous session's summary index.
                        check_density = source.size < _MIN_PREVIEW
                        offsets, link = _bare_offsets(f, source, trace, check_density=check_density) or ({}, None)
                        self._preview = source, offsets, link
                    original, offsets, _ = self._preview
                if original != source or not offsets:
                    return []
                start = min(offsets.values())
                data = bytearray(source.size - start)
                if os.preadv(f.fileno(), [data], start, os.RWF_NOWAIT) != len(data):
                    return []
                rows = []
                for line, pos in list(offsets.items())[:limit]:
                    begin = pos - start
                    stop = data.find(b"\n", begin)
                    if stop < 0:
                        return []
                    rows.append(_summary(line, data[begin : stop + 1]))
            return rows if Source.capture(source.path) == source else []
        except (OSError, ValueError):
            return []

    def linked_line(self, source: Source, trace: str) -> int | None:
        if self._preview:
            original, _, link = self._preview
            if link and link.trace == trace and original == source:
                return link.line
        return None

    def recent_location(self, line: int) -> tuple[Source, int] | None:
        if self._preview is None:
            return None
        source, offsets, link = self._preview
        offset = link.offset if link and link.line == line else offsets.get(line)
        return (source, offset) if offset is not None else None

    def open_recent(self, line: int):
        location = self.recent_location(line)
        if location is None:
            return None
        source, offset = location
        try:
            f = source.path.open("rb")
        except OSError:
            return None
        try:
            if _same_file(f, source):
                f.seek(offset)
                return f
        except OSError:
            pass
        f.close()
        return None

    def columns(self, generation: str, fields: set[str], after: int, end: int) -> bytes | None:
        # A chart request must never advance the reader or wait for another
        # transaction to parse more of the stream.
        with cache_transaction(self, _SCHEMA) as db:
            state = _state(db, _Columns)
            if not state or generation != state.generation or end > state.count or not fields <= state.pages.keys():
                return None
            stop = min(end, after + 512000 // len(fields))
            return Summaries(db, state).encode(fields, None, after, stop, {"after": after, "count": stop})

    @contextmanager
    def open(self, source: Source, budget: float | None = None, *, records_only: bool = False):
        with self.lock, cache_transaction(self, _SCHEMA, timeout=60) as db:
            for writing in (False, True):
                if writing:
                    db.execute("BEGIN IMMEDIATE")
                state = _state(db, _Progress if records_only and not writing else _State)
                if state and state.cursor.source == source and state.ready:
                    break
                if not writing:
                    db.rollback()
                    continue
                if not state or not state.cursor.continues(source):
                    db.execute("DELETE FROM plots")
                    db.execute("DELETE FROM records")
                    db.execute("DELETE FROM blocks")
                    state = _State(_Cursor(source), uuid.uuid4().hex)
                table = Summaries(db, state)
                table.extend(source, budget)
            yield Summaries(db, state)
            db.commit()


@index_cache(maxsize=8)
def summary_index(path: Path, cache: Path) -> SummaryIndex:
    return SummaryIndex(cache_path(path, cache))
