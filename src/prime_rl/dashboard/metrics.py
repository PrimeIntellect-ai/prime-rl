"""An append-only, column-oriented cache for dashboard metrics.

A run can log thousands of counters in every row. Keep the catalog in memory,
and group adjacent columns on disk so a viewport reads only a few pages. One
poll indexes at most one block. A partially written line waits for its newline.
The cache is disposable and never stored under a run.
"""

from __future__ import annotations

import os
import re
import sqlite3
import struct
import threading
import time
import uuid
from array import array
from collections import defaultdict
from functools import lru_cache
from itertools import chain, repeat
from pathlib import Path
from typing import BinaryIO

import msgspec
import numpy as np
import pyzstd

from prime_rl.dashboard.cache import (
    PREFIX_BYTES,
    ROW_PROBE,
    InvalidCache,
    cache_path,
    cache_transaction,
    check_utf8,
    decode_blob,
    finish_line,
    index_cache,
    prefix_hash,
)
from prime_rl.dashboard.transcript import string_cut

FIRST_BLOCK = 2 << 20
RECENT_BYTES = 8 << 20
BLOCK_BYTES = 48 << 20
PAGE_COLUMNS = 16
POINTS = 512_000
_PRIORITY_BYTES = 192 << 20
_SCAN_DEADLINE = 0.4
RESPONSE_BYTES = 4 << 20
MAX_SERIES = 64
# Allow a header per series plus one final row before closing a page.
_PAGE_POINTS = (RESPONSE_BYTES - MAX_SERIES * 8) // 16 - MAX_SERIES
TIME, WINDOW = 1, 2
_SKIP = frozenset(("step", "time", "_timestamp", "producer", "rollout/window"))
_TRAINER = re.compile(
    r"^(perf|optim|loss|entropy|system|mismatch_kl|kl_ent_ratio|is_masked|masked_|unmasked_|max_vio|routing_|ref_kl|val)"
)
_ORCHESTRATOR = re.compile(r"^(train|batch|staleness|curriculum|eval)/")


def delta_encode(data: bytes | memoryview) -> memoryview:
    """Make repeated steps and similar values compressible before HTTP encoding.

    Subtract the previous pair's four uint32 words modulo 2**32. This
    also works across frame headers and preserves every floating-point bit.
    """
    words = np.frombuffer(data, dtype="<u4")
    encoded = np.empty_like(words)
    encoded[:4] = words[:4]
    np.subtract(words[4:], words[:-4], out=encoded[4:])
    return memoryview(encoded).cast("B")


# Wide inference pages have many short columns. Compress those together.
# Long histories get independent frames so a query for one curve never
# decompresses all its neighbours. The zero marker cannot begin a Zstd frame.
_COLUMN_POINTS = 8192
_page_decoder = msgspec.msgpack.Decoder(dict[int, memoryview])
_small_page_decoder = msgspec.msgpack.Decoder(dict[int, bytes])


def _encode_page(columns: dict[int, memoryview], rows: int, compressor: pyzstd.ZstdCompressor | None = None) -> bytes:
    if rows < _COLUMN_POINTS or max(map(len, columns.values())) < _COLUMN_POINTS * 16:
        data = msgspec.msgpack.encode(columns)
        if compressor is not None:
            return compressor.compress(data, pyzstd.ZstdCompressor.FLUSH_FRAME)
        return pyzstd.compress(data, 1)
    frames = {slot: pyzstd.compress(delta_encode(values), 1) for slot, values in columns.items()}
    return b"\x00" + msgspec.msgpack.encode(frames)


def _join_deltas(data: memoryview, spans: list[tuple[int, int]]) -> memoryview:
    """Rebase independently encoded columns onto the preceding wire words.

    Each cached column starts with a literal (x,y) pair followed by
    differences at a stride of four words. Only headers, short raw columns
    and the first four words of each encoded column need subtraction.
    Work backwards so every sum still sees the untouched first pair.
    """
    if not spans:
        return delta_encode(data)
    words = np.frombuffer(data, dtype="<u4")
    end = len(words)
    for first, stop in reversed(spans):
        if stop > len(words):
            continue  # The response ended at the previous cursor.
        if stop < end:
            # The last raw pair is the sum of the four delta lanes, modulo
            # 2**32. There is always a header and at least one pair after it.
            prior = [words[first + i : stop : 4].sum(dtype=np.uint32) for i in range(4)]
            words[stop + 4 : end] -= words[stop : end - 4]
            words[stop : stop + 4] -= np.asarray(prior, dtype="<u4")
        end = first + 4
    words[4:end] -= words[: end - 4]
    return data


def _decode_page(data: bytes, selected: set[int], *, delta: bool = False, budget: int | None = None, db=None):
    if data.startswith(b"\x00"):
        frames = decode_blob(db, memoryview(data)[1:], _page_decoder.decode)
        # A cursor cannot be split. Check the compressed frame headers
        # before opening columns that would all have to be read again.
        # Unknown sizes are still checked after decompression.
        if budget is not None:
            for slot, frame in frames.items():
                if slot in selected:
                    budget -= 8 + (decode_blob(db, frame, pyzstd.get_frame_info).decompressed_size or 0)
                    if budget < 0:
                        yield slot, None
                        return
        for slot, frame in frames.items():
            if slot in selected:
                raw = decode_blob(db, frame, pyzstd.decompress)
                if not raw or len(raw) % 16:
                    raise InvalidCache(db)
                if delta:
                    yield slot, raw
                    continue
                # Sum the four lanes modulo 2**32. Never operate on the
                # floats, including signed zero and subnormal values.
                words = np.frombuffer(raw, dtype="<u4").reshape(-1, 4)
                yield slot, memoryview(words.cumsum(axis=0, dtype="<u4")).cast("B")
    else:
        # Avoid allocating one view per small cell during long sequences
        # of live updates. Keep large histories as zero-copy slices.
        raw = decode_blob(db, data, pyzstd.decompress)
        decoder = _small_page_decoder if len(raw) <= 8192 else _page_decoder
        for slot, values in decode_blob(db, raw, decoder.decode).items():
            if slot in selected:
                if not values or len(values) % 16:
                    raise InvalidCache(db)
                yield slot, values


def _producer(row: dict, run_type: str) -> str:
    """Same precedence as the dashboard's legacy rowProducer."""
    if isinstance(producer := row.get("producer"), str):
        return producer
    if run_type == "sft":
        return "trainer"
    for key in row:
        if _TRAINER.match(key):
            return "trainer"
        if _ORCHESTRATOR.match(key):
            return "orchestrator"
    return "orchestrator" if any(k.startswith("progress/") for k in row) else "trainer"


def _coordinate(value):
    # JSON integers can exceed MessagePack's 64-bit integer range. Browser
    # axes and the binary point stream both use doubles. Do the same
    # conversion before subtracting timestamps or persisting the step.
    try:
        return float(value)
    except OverflowError:
        return None


def _number(value) -> bool:
    # bool is a Python int but is not a JS number.
    return type(value) in (float, int)


class _Head(msgspec.Struct):
    generation: str
    device: int
    inode: int
    run_type: str
    started: float | None
    low: int = 0
    high: int = 0
    ordered_at: int = 0
    need_history: bool = False
    eof: bool = False
    size: int = 0
    mtime: int = 0
    checkpoint: bytes = b""
    prefix: bytes = b""
    time_zero: float | None = None
    max_step: int | float | None = None
    complete: bool = False
    block_bytes: int = 8 << 20
    priority: int = 0
    scan_bytes: int = 0
    slow_scan: bool = False
    early: dict[int, int] = {}
    ctime: int = 0

    @property
    def offset(self) -> int:
        return self.high - self.low + sum(self.early.values())

    def matches(self, f: BinaryIO, stat: os.stat_result, run_type: str, started: float | None) -> bool:
        if (stat.st_dev, stat.st_ino, run_type, started) != (self.device, self.inode, self.run_type, self.started):
            return False
        if stat.st_size < self.size:
            return False
        if stat.st_size == self.size:
            # A copy into the same inode can preserve size and mtime.
            return stat.st_mtime_ns == self.mtime and stat.st_ctime_ns == self.ctime
        if self.prefix and prefix_hash(f, self.high) != self.prefix:
            return False
        f.seek(self.high - len(self.checkpoint))
        return f.read(len(self.checkpoint)) == self.checkpoint


class _Slots:
    """Numbers assigned to each (key, producer) by the current database."""

    def __init__(self, db: sqlite3.Connection, head: _Head):
        self.generation = head.generation
        self.offset = head.offset
        self.slots = {}
        self.flags = bytearray()
        self.producers: set[str] = set()
        self.schema: _InferenceSchema | None = None
        self.changed = False
        names = {}
        for key, producer, axis in db.execute("SELECT key, producer, axis FROM series ORDER BY slot"):
            self.slots[key, names.setdefault(producer, producer)] = len(self.flags)
            self.flags.append(axis)


class _Columns(dict[str, int]):
    """Assign dense column numbers in encounter order across all producers."""

    def __init__(self, block: _Block, producer: str, axis: int) -> None:
        self.series = block.series
        self.axes = block.axes
        self.producer = producer
        self.axis = axis

    def __missing__(self, key: str) -> int:
        pair = key, self.producer
        self[key] = index = self.series.setdefault(pair, len(self.series))
        self.axes[pair] = self.axes.get(pair, 0) | self.axis
        return index


@lru_cache(maxsize=8)
def _step_decoder(keys: tuple[str, ...], extra: tuple[str, ...]):
    """Decode one short numeric schema in column order, even if the JSON keys move."""
    fields = [
        (f"f{i}", float if i <= len(keys) else object, msgspec.field(name=key))
        for i, key in enumerate(("step", *keys, *extra))
    ]
    try:
        record = msgspec.defstruct("StepRow", fields, forbid_unknown_fields=True, gc=False)
        return msgspec.json.Decoder(record).decode
    except ValueError:
        # Some metric names (quotes, backslashes, controls) need normal dict decoding.
        return None


class _InferenceSchema:
    """A bounded set of known time-series fields, shared across adjacent blocks."""

    def __init__(self, columns: _Columns, previous: _InferenceSchema | None):
        # Inference workers often vary a small fraction of a wide schema.
        # Preserve field order: the JSON decoder looks ahead from the last key.
        names = dict.fromkeys(previous.names if previous else ())
        names.update(dict.fromkeys(columns))
        if len(names) > min(8192, len(columns) * 5 // 4):
            names = dict.fromkeys(columns)
        if sum(map(len, names)) > ROW_PROBE:
            raise ValueError("inference schema too large")
        self.names = names
        header = ("step", "time", "_timestamp", "producer", "rollout/window")
        fields = [(f"h{i}", object, msgspec.field(name=key, default=None)) for i, key in enumerate(header)]
        # A missing measurement differs from a measured zero. Non-numbers,
        # including explicit JSON null, fall back to the ordinary dictionary.
        missing = float("nan")
        fields.extend((f"m{i}", float, msgspec.field(name=key, default=missing)) for i, key in enumerate(names))
        record = msgspec.defstruct("InferenceRow", fields, forbid_unknown_fields=True, gc=False)
        self.decode = msgspec.json.Decoder(record).decode
        self.pack = struct.Struct(f"={len(names)}d").pack


class _Block:
    def __init__(self, head: _Head) -> None:
        self.head = head
        self.series: dict[tuple[str, str], int] = {}
        self.axes: dict[tuple[str, str], int] = {}
        self.lookup: dict[tuple[str, int], _Columns] = {}
        self.first: list[int] = []
        self.fixed = None
        self.schema: _InferenceSchema | None = None
        self.samples = self.misses = self.mapped = 0
        self.x = array("d")
        self.widths = array("I")
        self.columns = array("I")
        self.values = array("d")

    def add(self, row: dict, offset: int) -> None:
        step = row.get("step")
        window = row.get("rollout/window")
        if step is None and not _number(window):
            t = row.get("time")
            if t is None:
                t = row.get("_timestamp")
            if not _number(t) or (t := _coordinate(t)) is None:
                return
            if self.head.time_zero is None:
                self.head.time_zero = self.head.started if self.head.started is not None else t
            x = max(0, t - self.head.time_zero)
            producer, axis = "infer", TIME
        elif _number(step) and (step := _coordinate(step)) is not None:
            if self.head.max_step is None or step > self.head.max_step:
                self.head.max_step = step
            producer = _producer(row, self.head.run_type)
            x, axis = (_coordinate(window), WINDOW) if _number(window) else (step, 0)
            if x is None:
                return
        else:
            return
        if self.fixed is not None:
            # Restore column numbers only when a valid row actually
            # follows a fixed-schema batch in the same page.
            self.fixed = None
            self.widths *= len(self.x)
            self.columns *= len(self.x)
        columns = self.lookup.get((producer, axis))
        if columns is None:
            columns = self.lookup[producer, axis] = _Columns(self, producer, axis)
        before = len(self.series)
        self.x.append(x)
        if len(row) < 40:
            start = len(self.values)
            for key, value in row.items():
                if key not in _SKIP and (type(value) is float or type(value) is int):
                    try:
                        self.values.append(value)
                    except OverflowError:
                        continue
                    self.columns.append(columns[key])
            self.widths.append(len(self.values) - start)
            # SFT often writes the same small set of numeric fields for
            # thousands of steps. Learn only from the first row of a page.
            if (
                len(self.x) == 1
                and self.head.run_type == "sft"
                and step is not None
                and self.values
                and (row.get("producer") is None or isinstance(row.get("producer"), str))
            ):
                extra = tuple(k for k in ("producer", "time", "_timestamp") if k in row)
                if len(self.values) + 1 + len(extra) == len(row) and sum(map(len, row)) <= 8192:
                    self.fixed = _step_decoder(tuple(k for k, _ in self.series), extra)
                    self.check_producer = "producer" in row
                    self.producer = row.get("producer")
        else:
            # The common case is a wide row consisting entirely of measurements.
            for key in _SKIP:
                row.pop(key, None)
            if not set(map(type, row.values())) <= {float, int}:
                row = {k: v for k, v in row.items() if _number(v)}
            try:
                self.values.fromlist(list(row.values()))
            except OverflowError:
                # fromlist leaves the array intact on a conversion error.
                row = {k: v for k, v in row.items() if _coordinate(v) is not None}
                self.values.fromlist(list(row.values()))
            self.widths.append(len(row))
            if not before and 128 <= len(row) <= 8192:
                # A wide first row defines the local dense column numbers in
                # exactly the same order as repeated _Columns.__missing__.
                keys = range(len(row))
                columns.update(zip(row, keys, strict=True))
                pairs = zip(row, repeat(producer), strict=False)
                self.series.update(zip(pairs, keys, strict=True))
                self.axes.update(dict.fromkeys(self.series, axis))
                self.columns.fromlist(list(keys))
            else:
                self.columns.fromlist(list(map(columns.__getitem__, row)))
        # Byte offset plus within-row order is unique even across disjoint passes.
        if before < len(self.series):
            self.first.extend(range(offset, offset + len(self.series) - before))

    def add_inference(self, raw: bytes | memoryview, registry: _Slots) -> bool:
        # The first rows always go through add(), establishing the exact
        # time origin, column order, and per-producer IDs for this block.
        columns = self.lookup.get(("infer", TIME))
        if self.misses >= 4 or columns is None or not 1024 <= len(columns) <= 8192:
            return False
        if self.schema is None:
            self.samples += 1
            if self.samples < (2 if registry.schema else 8):
                return False
            schema = registry.schema
            if schema is None or not columns.keys() <= schema.names.keys():
                try:
                    schema = registry.schema = _InferenceSchema(columns, schema)
                except (ValueError, TypeError):
                    self.misses = 4
                    return False
            self.schema = schema
        start = time.thread_time()
        try:
            values = msgspec.structs.astuple(self.schema.decode(raw))
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            self.misses += 1
            return False
        finally:
            # A highly permuted document can require a quadratic field
            # search. Drop this shortcut as soon as a decode is costly.
            if time.thread_time() - start > 0.006:
                self.misses = 4
        step, t, timestamp, _, window = values[:5]
        if t is None:
            t = timestamp
        if step is not None or _number(window) or not _number(t) or (t := _coordinate(t)) is None:
            self.misses += 1
            return False
        if len(columns) != self.mapped:
            self.mapped = len(columns)
            names = self.schema.names
            self.indices = np.fromiter(map(columns.get, names, repeat(-1)), dtype=np.int32, count=len(names))
        # A bounded schema determines the exact size and order of the
        # binary64 row. Pack it in C and reuse those bytes in NumPy.
        data = np.frombuffer(self.schema.pack(*values[5:]), dtype=np.float64)
        present = ~np.isnan(data)
        ids = self.indices[present]
        if (ids < 0).any():
            # A known field appears here for the first time in this block.
            # Let add() register it in source order.
            return False
        assert self.head.time_zero is not None
        self.x.append(max(0, t - self.head.time_zero))
        self.widths.append(len(ids))
        self.values.frombytes(memoryview(data[present]).cast("B"))
        self.columns.frombytes(memoryview(ids).cast("B"))
        return True

    def fixed_rows(self, f: BinaryIO, at: int, stop: int, limit: int) -> tuple[int, bytes] | None:
        """Append a bounded group of complete SFT rows with the same fields."""
        width = len(self.series)
        # This shortcut only learns rows narrower than MAX_SERIES. The page
        # ends at the first record that reaches the point budget.
        room = (_PAGE_POINTS - len(self.values) + width - 1) // width
        if room <= 0 or at >= stop:
            return None
        data = f.read(min(64 << 10, stop - at))
        # Finish a row crossing the target block boundary just like the
        # ordinary reader, without ever crossing the snapshot boundary.
        if at + len(data) == stop and stop < limit and b"\n" not in data:
            data += f.readline(min(limit - stop, (64 << 10) - len(data)))
        lines = data.split(b"\n", room)
        tail = lines.pop()
        end = width + 1
        try:
            rows = list(map(msgspec.structs.astuple, map(self.fixed, lines)))
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            rows = []
        if not rows or (self.check_producer and any(r[end] != self.producer for r in rows)):
            # Reread individually on a schema change, a malformed line or a
            # larger record. No partial batch has been published.
            f.seek(at)
            return None
        if len(rows[0]) == end:
            values = list(chain.from_iterable(rows))
            steps = values[::end]
            del values[::end]
        else:
            steps = [r[0] for r in rows]
            values = [v for row in rows for v in row[1:end]]
        self.x.fromlist(steps)
        self.values.fromlist(values)
        self.head.max_step = max(self.head.max_step, max(steps))
        pos = at + len(data) - len(tail)
        if tail:
            f.seek(pos)
        return pos, lines[-1][-63:] + b"\n"

    def _pairs(self):
        # A stable sort transposes the sparse rows without changing the winner
        # when a producer logs the same x twice.
        indices = np.asarray(self.columns)
        n, width = len(self.x), len(self.series)
        if self.fixed is not None or (
            len(indices) == n * width and np.all(indices.reshape(n, width) == np.arange(width, dtype=indices.dtype))
        ):
            # Fixed-schema rows are already a matrix.
            xy = np.empty((width, n, 2), dtype="<f8")
            xy[:, :, 0] = self.x
            xy[:, :, 1] = np.asarray(self.values).reshape(n, width).T
            raw = memoryview(xy).cast("B")
            stride = n * 16
            for pos in range(0, len(raw), stride):
                yield raw[pos : pos + stride]
            return
        order = (indices.astype(np.uint16) if width <= 65536 else indices).argsort(kind="stable")
        xy = np.empty((len(order), 2), dtype="<f8")
        # Gather in small slices to bound the two temporary index arrays.
        # With at most 65536 rows every zero-based row ID fits in 16 bits.
        rows = np.repeat(np.arange(n, dtype=np.uint16 if n <= 65536 else np.uint32), self.widths)
        source_x, source_y = np.asarray(self.x), np.asarray(self.values)
        for begin in range(0, len(order), 65536):
            span = slice(begin, begin + 65536)
            xy[span, 0] = source_x[rows[order[span]]]
            xy[span, 1] = source_y[order[span]]
        raw = memoryview(xy).cast("B")
        start = 0
        del order, rows
        for end in (np.bincount(indices).cumsum() * 16).tolist():
            yield raw[start:end]
            start = end

    def save(
        self, db: sqlite3.Connection, registry: _Slots, start: int, end: int, older: bool, *, cursor: int | None = None
    ) -> None:
        if not self.series:
            return
        if cursor is None:
            cursor = (self.head.high - start if older else end - self.head.low) + sum(
                n for pos, n in self.head.early.items() if pos < start
            )
        registry.producers.update(producer for producer, _ in self.lookup)
        slots, flags = registry.slots, registry.flags
        pages, changes, earlier = defaultdict(dict), [], []
        for i, (pair, points) in enumerate(zip(self.series, self._pairs(), strict=True)):
            axis = self.axes[pair]
            slot = slots.get(pair)
            if slot is None:
                key, producer = pair
                slots[pair] = slot = len(flags)
                flags.append(axis)
                changes.append((slot, key, producer, axis, cursor, self.first[i]))
            else:
                if older:
                    # Columns repeated in the same order usually have consecutive
                    # slots and source positions. One range update can cover them.
                    base = self.first[i] - slot
                    if earlier and earlier[-1][2] == slot and earlier[-1][0] == base:
                        earlier[-1][2] += 1
                    else:
                        earlier.append([base, slot, slot + 1])
                if axis & ~flags[slot]:
                    flags[slot] |= axis
                    registry.changed = True
                    db.execute(
                        "UPDATE series SET axis=?, updated=MAX(updated,?) WHERE slot=?",
                        (flags[slot], cursor, slot),
                    )
            pages[slot // PAGE_COLUMNS][slot] = points
        registry.changed |= bool(changes)
        db.executemany("INSERT INTO series VALUES (?, ?, ?, ?, ?, ?)", changes)
        db.executemany("UPDATE series SET first=MIN(first,slot+?) WHERE slot>=? AND slot<?", earlier)
        # A wide block can have hundreds of short pages. Reuse the
        # workspace within this block, flushing each page as its own frame.
        compressor = pyzstd.ZstdCompressor(1) if len(pages) > 1 else None
        db.executemany(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
            (
                (page, cursor, end, older, _encode_page(columns, len(self.x), compressor))
                for page, columns in pages.items()
            ),
        )


_SCAN_BYTES = 256 << 10
_TIMED = (b'{"step":null,', b'{"step": null,')


def _candidates(f: BinaryIO, pos: int, limit: int, deadline: float):
    """Skip common inference rows in place. Assemble only a non-skipped
    record that straddles two buffers. Views are valid until the next read.
    Yield None to drop the shortcut on a slow file or an oversized record.
    """
    buf = bytearray(_SCAN_BYTES)
    view = memoryview(buf)
    carry = bytearray()
    skipping = False
    while pos < limit:
        if time.monotonic() >= deadline or len(carry) > RESPONSE_BYTES:
            yield pos, None
            return
        size = f.readinto(view[: limit - pos])
        if not size:
            raise OSError("metrics changed during indexing")
        start = 0
        while start < size:
            end = buf.find(b"\n", start, size) + 1
            if not skipping and not carry:
                skipping = buf.startswith(_TIMED, start, size)
            if not end:
                if not skipping:
                    carry.extend(view[start:size])
                break
            if not skipping:
                raw = view[start:end]
                if carry:
                    carry.extend(raw)
                    raw, carry = carry, bytearray()
                yield pos + end - len(raw), raw
            skipping = False
            start = end
        pos += size
    if skipping or carry:
        raise OSError("metrics changed during indexing")


# At most 209 integral digits and a two-digit positive exponent
# put a value below 1e308. Defer borderline values to the normal decoder.
_MAGNITUDE = bytes.maketrans(b"0123456789E", b"0000000000e")
_raw_row = msgspec.json.Decoder(dict[str, msgspec.Raw]).decode


def _overflow_possible(digits: bytes) -> bool:
    return b"0" * 210 in digits or b"e000" in digits or b"e+000" in digits


def _compact_metric(f: BinaryIO, prefix: bytes | memoryview, limit: int, allow_tail: bool) -> bytes | None:
    # Try closing the top-level object inside a long string or after an
    # array element. Only those two non-numeric shapes can be shortened.
    block = 48 << 10
    first = b"".join((prefix, f.readline(min(block, limit - len(prefix)))))
    if len(first) == limit:
        return first if allow_tail or first.endswith(b"\n") else b""
    if first.endswith(b"\n"):
        return first
    mark = None
    # Leave the source checkpoint intact.
    cut = string_cut(first, len(first) - 64)
    try:
        fields = _raw_row(first[:cut] + b'~"}')
    except msgspec.DecodeError:
        for mark in (b",", b"],"):
            cut = first.rfind(mark, ROW_PROBE, -64) + len(mark)
            if cut <= ROW_PROBE:
                continue
            try:
                _raw_row(first[:cut] + b"0]}")
            except msgspec.DecodeError:
                continue
            break
        else:
            return None
    else:
        # A producer name identifies the series. A synthetic suffix at
        # its end means this might be the string we're about to shorten.
        if cut <= ROW_PROBE or ("producer" in fields and memoryview(fields["producer"])[-2:] == b'~"'):
            return None
    head, carry = first[:cut], first[cut:]
    previous = None
    left = limit - len(first)
    while left > 0:
        chunk = f.readline(min(block, left))
        if not chunk:
            raise OSError("metrics changed during indexing")
        left -= len(chunk)
        data = carry + chunk
        if chunk.endswith(b"\n") or not left:
            return head + data if allow_tail or chunk.endswith(b"\n") else b""
        if mark:
            cut = data.rfind(mark, 0, -64) + len(mark)
            # With no string tokens this piece cannot close the array
            # and introduce another object key. Check the original depth.
            if cut < len(mark) or data.find(b'"', 0, cut) >= 0:
                return None
            check = b"".join((b'{"x":[', memoryview(data)[:cut], b"0]}"))
        else:
            cut = string_cut(data, len(data) - 64)
            if not cut:
                return None
            check = b"".join((b'"', memoryview(data)[:cut], b'"'))
        # Repeated measurements can fill many identical blocks. Only
        # reuse validation for byte-identical, independently closed values.
        if check != previous:
            if mark and _overflow_possible(check.translate(_MAGNITUDE)):
                msgspec.json.decode(check)
            else:
                msgspec.json.decode(check, type=msgspec.Raw)
            if not mark and not check.isascii():
                check.decode("utf-8")
        previous = check
        carry = data[cut:]
    return b""


def finish_metric(f: BinaryIO, prefix: bytes | memoryview, limit: int, *, allow_tail: bool = False) -> bytes:
    """Keep metric scalars and the tail checkpoint without materializing
    a large diagnostic. A shortened record is still larger than ROW_PROBE.
    The actual source end is f.tell(). Uncertain shapes use the full row.
    """
    if limit > 8 << 20 and len(prefix) == ROW_PROBE and len(prefix) < limit:
        pos = f.tell()
        try:
            brief = _compact_metric(f, prefix, limit, allow_tail)
            if brief is not None:
                return brief
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            pass
        f.seek(pos)
    return finish_line(f, prefix, limit, allow_tail=allow_tail)


def _wide_row(raw) -> dict:
    """Large diagnostics can be many times larger than all the scalar metrics."""
    # The raw decoder checks JSON syntax but does not validate UTF-8 or
    # convert nested numbers. Handle both in bounded pieces, falling back
    # to full validation for potentially out-of-range numbers.
    row = _raw_row(raw)
    for key, value in row.items():
        view = memoryview(value)
        if len(view) < 256 << 10 or view[0] not in b'"[{' or (key == "producer" and view[0] == ord('"')):
            row[key] = msgspec.json.decode(value)
            continue
        # A marker preserves key order and distinguishes null step from
        # an invalid step. Neither should make the diagnostic a metric.
        row[key] = False
        check_utf8(view)
        if view[0] == ord('"'):
            continue
        tail = b""
        for start in range(0, len(view), 256 << 10):
            chunk = bytes(view[start : start + (256 << 10)])
            digits = tail + chunk.translate(_MAGNITUDE)
            if _overflow_possible(digits):
                msgspec.json.decode(value)
                break
            tail = digits[-209:]
    return row


def _training_history(db: sqlite3.Connection, registry: _Slots, head: _Head, f: BinaryIO) -> bool:
    """Read sparse training rows before the much wider inference history.

    The two passes own disjoint producers. Read the prefix from newest to
    oldest, just like normal backfill. Drop the optimization if the region
    is dense, or if rereading it would be expensive on this filesystem.
    """
    limit = head.priority
    head.priority = 0
    # Probe only 16 MiB before choosing a read size. Starting with a
    # large slab would abandon the shortcut on a shared filesystem.
    minimum = _PRIORITY_BYTES // 12
    start = _boundary(f, limit - (head.scan_bytes or minimum))
    f.seek(start)
    started = time.monotonic()
    deadline = started + _SCAN_DEADLINE

    def timed_out() -> bool:
        # A single pause during a large read should not leave training
        # history behind the entire inference log. Retry a smaller suffix
        # on the next poll. No rows or cursors have been published yet.
        budget = min(head.scan_bytes, limit)
        if budget <= minimum or time.monotonic() < deadline:
            return False
        head.priority = limit
        head.scan_bytes = max(minimum, budget // 4)
        head.slow_scan = True
        head.need_history = False
        return True

    early = {}
    block = _Block(msgspec.structs.replace(head))
    for offset, raw in _candidates(f, start, limit, deadline):
        if raw is None or time.monotonic() >= deadline:
            return timed_out()
        try:
            row = _wide_row(raw) if len(raw) > ROW_PROBE else msgspec.json.decode(raw)
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            continue
        if not isinstance(row, dict) or not _number(row.get("step")) or _producer(row, head.run_type) == "infer":
            continue
        early[offset] = len(raw)
        block.add(row, offset)
        if len(head.early) + len(early) > _PAGE_POINTS // MAX_SERIES or len(block.values) > _PAGE_POINTS:
            return False
    elapsed = time.monotonic() - started
    span = limit - start
    if elapsed >= _SCAN_DEADLINE:
        return timed_out()
    if sum(early.values()) > span // 8:
        return False
    head.priority = start
    # Size the next pass for about 180 ms on this filesystem. Keep a
    # margin under the deadline for slower regions and competing readers.
    ceiling = _PRIORITY_BYTES * 4
    if head.slow_scan:
        # A retry usually reads from cache. Avoid using its throughput
        # to jump straight back to the size that just timed out.
        ceiling = min(ceiling, head.scan_bytes * 3 // 2)
    head.scan_bytes = max(minimum, min(ceiling, int(span * 0.18 / max(0.001, elapsed))))
    head.need_history = False
    head.max_step = block.head.max_step
    head.early.update(early)
    if not start and head.early:
        # The first step producer may differ from the one in the tail.
        # Reorder now so a training chart need not wait for the inference
        # backfill. An empty final scan leaves all readers at the same
        # offset, including one that missed a background writer's scan.
        head.ordered_at = head.offset + (not early)
    block.save(db, registry, start, limit, True, cursor=head.offset)
    return True


def _batch_reader(f: BinaryIO, start: int, limit: int):
    """Borrow whole JSON lines until the next read. Keep at most one MiB
    between calls, including the unfinished prefix of the next row.
    """
    # Calls advance monotonically. The file cursor always points at hi.
    block = bytearray(min(ROW_PROBE, limit - start))
    view = memoryview(block)
    lo = hi = start

    def read(at: int) -> bytes | memoryview:
        nonlocal lo, hi
        if at >= hi:
            if at != hi:
                f.seek(at)
            lo = hi = at
        cut = block.find(b"\n", at - lo, hi - lo)
        if cut < 0:
            # Slide a split row to the front. The next read starts at hi
            # even if the caller skipped a row already indexed for training.
            keep = hi - at
            if keep and lo != at:
                view[:keep] = view[at - lo : hi - lo]
            lo = at
            if hi < limit and keep < len(view):
                hi += f.readinto(view[keep : limit - at])
            cut = block.find(b"\n", keep, hi - lo)
            if cut < 0:
                raw = finish_metric(f, view[: hi - lo], limit - at)
                lo = hi = f.tell()
                return raw
        return view[at - lo : cut + 1]

    return read


def _index_block(db: sqlite3.Connection, registry: _Slots, head: _Head, f: BinaryIO, size: int) -> None:
    # Grow either end of [low, high). Alternate on busy logs so that appends
    # are promptly visible without starving historical reads.
    older = head.low > 0 and (head.need_history or (head.eof and head.size == size))
    if older and head.priority and _training_history(db, registry, head, f):
        return
    block_bytes = min(head.block_bytes, BLOCK_BYTES)
    if older:
        start = _boundary(f, head.low - block_bytes)
        limit = stop = head.low
    else:
        start = head.high
        limit = size
        stop = min(size, start + (block_bytes if start else FIRST_BLOCK))
    f.seek(start)
    page = end = start
    checkpoint = head.checkpoint
    block = _Block(head)
    rows = points = timed = 0
    initial = not head.size and head.run_type == "rl" and head.low >= _PRIORITY_BYTES
    # The preview starts at a line boundary just before the intended
    # window. Include the small overhang so even a short final row is
    # available without another catalog request. Never extend a large read.
    if start and not head.size and 0 < size - stop <= ROW_PROBE:
        stop = limit = size
    # The target grows on wide records. For many small SFT rows the C
    # readline loop costs less than managing one view per record.
    batch = _batch_reader(f, start, limit) if head.block_bytes > 16 << 20 and stop - start >= ROW_PROBE else None
    while end < stop:
        if older and (length := head.early.get(end, 0)):
            end += length
            if not batch:
                f.seek(end)
            continue
        if batch:
            raw = batch(end)
        else:
            left = limit - end
            raw = f.readline(ROW_PROBE if left > ROW_PROBE else left)
            if not raw.endswith(b"\n"):
                raw = finish_metric(f, raw, left)
        if not raw:
            break
        checkpoint = bytes(raw[-64:]) if batch else raw[-64:]
        # Only a finished long line can be compacted. It also ends at
        # the file cursor, even when the batch reader normally reads ahead.
        position = end
        end = f.tell() if len(raw) > ROW_PROBE else end + len(raw)
        if initial or not 65536 <= len(raw) <= ROW_PROBE or not block.add_inference(raw, registry):
            try:
                row = _wide_row(raw) if len(raw) > ROW_PROBE else msgspec.json.decode(raw)
            except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
                continue
            if not isinstance(row, dict):
                continue
            if initial and row.get("step") is None:
                timed += end - position
            block.add(row, position)
            del row
        del raw
        if block.fixed is not None:
            if batch:
                f.seek(end)
                batch = None
            while more := block.fixed_rows(f, end, stop, limit):
                end, checkpoint = more
        # Each row can contribute at most MAX_SERIES points to a request.
        # Wide logs usually hit the working memory budget first.
        if len(block.values) >= _PAGE_POINTS and (
            len(block.x) * MAX_SERIES >= _PAGE_POINTS or len(block.values) >= POINTS * 5 // 4
        ):
            block.save(db, registry, page, end, older)
            points += len(block.values)
            rows += len(block.x)
            page = end
            block = _Block(head)
    block.save(db, registry, page, end, older)
    points += len(block.values)
    rows += len(block.x)
    if older:
        if end != head.low:
            raise OSError("metrics changed during indexing")
        head.low = start
        # Every page cursor above counted priority rows before that page.
        # Only now can this block's rows be removed from the skip list.
        head.early = {pos: n for pos, n in head.early.items() if pos < start}
        if head.low == sum(head.early.values()):
            head.low = 0
            head.early.clear()
        if not head.low:
            head.ordered_at = head.offset
    else:
        if not head.prefix or head.high < PREFIX_BYTES:
            head.prefix = prefix_hash(f, end)
        head.high = end
        head.checkpoint = checkpoint
        head.eof = end == size or end < stop
        head.size = size
    # Short-key logs have more points per byte, and many more rows to parse.
    if points and end - start >= 65536:
        target = POINTS if points > rows * MAX_SERIES else _PAGE_POINTS * 9 // 10
        if registry.schema is not None:
            # Leave room for the typed field table during wide backfills.
            target = min(target, POINTS * 7 // 8)
        head.block_bytes = max(1 << 20, (end - start) * target // max(points, rows * 3))
    if initial and timed > (end - start) * 0.9:
        head.priority = head.low
    head.need_history = not older
    head.complete = not head.low and head.eof and head.size == size


# Column grouping follows discovery order. 'first' separately tracks source
# order, so the first producer of a key is independent of backfill direction.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY, head BLOB);
CREATE TABLE IF NOT EXISTS series(slot INTEGER PRIMARY KEY, key TEXT, producer TEXT, axis INTEGER, updated INTEGER, first INTEGER);
CREATE TABLE IF NOT EXISTS pages(page INTEGER, cursor INTEGER, end INTEGER, older INTEGER, data BLOB, PRIMARY KEY (page, cursor));
"""


def _head(db: sqlite3.Connection) -> _Head | None:
    row = db.execute("SELECT head FROM progress WHERE id=1").fetchone()
    return decode_blob(db, row[0], type=_Head) if row else None


def _boundary(f: BinaryIO, position: int) -> int:
    """Find the preceding line boundary, including when a row spans multiple blocks."""
    while position > 0:
        start = max(0, position - 65536)
        f.seek(start)
        end = f.read(position - start).rfind(b"\n")
        if end >= 0:
            return start + end + 1
        position = start
    return 0


def catalog_tag(generation: str, offset: int, size: int) -> str:
    # Include the uncommitted tail. Appending half a row changes size but
    # won't yet advance the series cursor. Weak tags cover all encodings.
    return f'W/"m4-{generation}-{offset}-{size}"'


def _catalog_columns(db: sqlite3.Connection) -> list | None:
    """Read a dense catalog by slot, with an exact first-seen permutation."""
    keys, producers, axes, first, start, last = db.execute(
        "SELECT CAST(json_group_array(key) AS BLOB), CAST(json_group_array(producer) AS BLOB), "
        "CAST(json_group_array(axis) AS BLOB), CAST(group_concat(first) AS BLOB), min(slot), max(slot) "
        "FROM (SELECT * FROM series ORDER BY slot)"
    ).fetchone()
    if first is None:
        return None
    positions = np.fromstring(first, dtype=np.int64, sep=",")
    if start != 0 or last != len(positions) - 1:
        return None
    # Slot order often differs from first-seen order after backfilling.
    # Consecutive slots differ by one, even in very wide numeric catalogs.
    deltas = []
    if np.any(positions[1:] < positions[:-1]):
        order = positions.argsort(kind="stable")
        order[1:] -= order[:-1]
        deltas = order.tolist()
    return [msgspec.Raw(keys), msgspec.Raw(producers), msgspec.Raw(axes), deltas]


def _catalog_data(
    db: sqlite3.Connection,
    head: _Head,
    size: int,
    after: int,
    *,
    producers: list[str] | None = None,
    include: bool = True,
    encoded: bool = False,
    compact: bool = False,
) -> dict:
    series = order = []
    columns = None
    if include and after < head.offset:
        query = "SELECT slot, key, producer, axis FROM series WHERE updated > ? ORDER BY first"
        if encoded and after < 0:
            # A new tab may need every key while a different request is
            # indexing. Avoid reacquiring the GIL once per SQLite row.
            try:
                if compact:
                    columns = _catalog_columns(db)
                if columns is None:
                    body = db.execute(
                        f"SELECT CAST(json_group_array(json_array(slot, key, producer, axis)) AS BLOB) FROM ({query})",
                        (after,),
                    ).fetchone()[0]
                    series = msgspec.Raw(body)
            except sqlite3.OperationalError as exc:
                if "no such function" not in str(exc):
                    raise
                # Some SQLite builds omit the JSON extension.
                series = db.execute(query, (after,)).fetchall()
        else:
            series = db.execute(query, (after,)).fetchall()
    if include and 0 <= after < head.ordered_at:
        order = [slot for (slot,) in db.execute("SELECT slot FROM series ORDER BY first")]
    return {
        "generation": head.generation,
        "offset": head.offset,
        "size": size,
        "complete": head.complete,
        "max_step": head.max_step,
        "time_zero": head.time_zero,
        "training_remaining": head.priority,
        "producers": producers,
        "series": series,
        "order": order,
        **({"columns": columns} if columns is not None else {}),
    }


class MetricIndex:
    def __init__(self, path: Path, cache: Path) -> None:
        self.path = path
        self.database = cache_path(path, cache)
        self.lock = threading.Lock()
        self._registry: _Slots | None = None
        self._last_block: tuple[str, int, int, bool, list[str]] | None = None

    def catalog(
        self,
        run_type: str,
        started: float | None,
        generation: str | None,
        after: int,
        *,
        prefetch: bool = False,
        if_none_match: str | None = None,
        encoded: bool = False,
        compact: bool = False,
    ) -> dict:
        if started is not None:
            started = _coordinate(started)
        # A new reader can use an already committed prefix. Keep cursors,
        # source checks and series in the same SQLite snapshot. Never use
        # the writer's mutable registry or skip a live append.
        if generation is None and not prefetch and self.lock.locked() and self.database.is_file():
            with self.path.open("rb") as f, cache_transaction(self, _SCHEMA) as db:
                head = _head(db)
                stat = os.fstat(f.fileno())
                if head and not head.complete and head.matches(f, stat, run_type, started):
                    return _catalog_data(db, head, stat.st_size, -1, encoded=encoded, compact=compact)
        with self.lock, self.path.open("rb", buffering=128 << 10) as f, cache_transaction(self, _SCHEMA) as db:
            registry = None
            appending = False
            # Most live polls only need a read transaction. If a write is
            # necessary, re-read the shared cursor after acquiring the lock.
            for writing in (False, True):
                if writing:
                    db.execute("BEGIN IMMEDIATE")
                stat = os.fstat(f.fileno())
                head = _head(db)
                reset = not head or not head.matches(f, stat, run_type, started)
                if prefetch and (
                    reset or not head or head.generation != generation or head.complete or head.offset != after
                ):
                    return {}
                if (
                    not reset
                    and head
                    and (
                        (head.complete and head.size == stat.st_size)
                        or (not head.complete and (generation != head.generation or after != head.offset))
                    )
                ):
                    break
                if not writing:
                    db.rollback()
                    continue
                if reset:
                    for table in ("progress", "series", "pages"):
                        db.execute(f"DELETE FROM {table}")
                    head = _Head(uuid.uuid4().hex, stat.st_dev, stat.st_ino, run_type, started)
                    # Without a known time origin, the first time-keyed row
                    # defines it and must be read before any later samples.
                    if started is not None and stat.st_size > BLOCK_BYTES:
                        # SFT usually has short step records. Its normal
                        # preview budget already contains thousands of steps.
                        recent = min(FIRST_BLOCK, RECENT_BYTES) if run_type == "sft" else RECENT_BYTES
                        head.low = head.high = _boundary(f, stat.st_size - recent)
                assert head is not None
                # A second process may have advanced the database since our
                # last poll. Reuse the dictionary only at its exact cursor,
                # and put it back only after a successful commit.
                appending = not reset and head.complete
                registry, self._registry = self._registry, None
                if not registry or registry.generation != head.generation or registry.offset != head.offset:
                    registry = _Slots(db, head)
                registry.producers.clear()
                registry.changed = False
                _index_block(db, registry, head, f, stat.st_size)
                head.mtime = stat.st_mtime_ns
                head.ctime = stat.st_ctime_ns
                db.execute("INSERT OR REPLACE INTO progress VALUES (1, ?)", (msgspec.msgpack.encode(head),))
            assert head is not None
            # Only a complete initial catalog has a validator. A matching
            # read-only snapshot needs no SQLite series scan or JSON build.
            if (
                if_none_match
                and generation is None
                and after == 0
                and head.complete
                and registry is None
                and if_none_match == catalog_tag(head.generation, head.offset, head.size)
            ):
                return {}
            if generation != head.generation or after > head.offset:
                after = -1
            # Only a client current at the start of our write can skip
            # unchanged keys and producers. Lagging clients need all deltas.
            changed = True
            producers = None
            if registry and after == registry.offset:
                changed, producers = registry.changed, sorted(registry.producers)
            elif self._last_block and self._last_block[:3] == (generation, after, head.offset):
                # A background read (or another tab) finished this exact block.
                _, _, _, changed, producers = self._last_block
            result = _catalog_data(
                db,
                head,
                stat.st_size,
                after,
                producers=producers,
                include=not prefetch and (changed or after < head.ordered_at),
                encoded=encoded,
                compact=compact,
            )
            db.commit()
            if registry and len(registry.producers) <= 256:
                self._last_block = (
                    head.generation,
                    registry.offset,
                    head.offset,
                    registry.changed,
                    sorted(registry.producers),
                )
            # Keep a live catalog through consecutive appends. The initial
            # load of a finished run can release all Python key objects.
            if registry and (not head.complete or (appending and len(registry.flags) <= 32_768)):
                if head.complete:
                    registry.schema = None
                registry.offset = head.offset
                self._registry = registry
            return result

    def read(
        self, generation: str, after: int, end: int, slots: list[int], *, delta: bool = False, preview: bool = False
    ) -> tuple[memoryview, int] | None:
        """Frames of LE uint32 slot, count and float64 x,y pairs. The high
        count bit marks older points that must never overwrite newer ones.
        Stop at a block boundary so a resumed request cannot split a step.
        Set delta for the HTTP stream to reuse the cached column differences.
        """
        spans: list[tuple[int, int]] = []

        def finish(data: memoryview, cursor: int) -> tuple[memoryview, int]:
            return (_join_deltas(data, spans) if delta else data), cursor

        selected = set(slots)
        output = bytearray()
        with cache_transaction(self, _SCHEMA) as db:
            head = _head(db)
            if not head or generation != head.generation or end > head.offset:
                return None
            pages = sorted({slot // PAGE_COLUMNS for slot in selected})
            if not pages:
                return memoryview(b""), end
            # Each input walks the existing (page, cursor) index. SQLite
            # merges them in cursor order and can stop at the response
            # boundary without sorting all the remaining page references.
            # Keep at most 32 KiB of compressed data per lookahead row.
            page_sql = (
                "SELECT cursor, page, older, CASE WHEN length(data)<=32768 THEN data ELSE rowid END "
                "FROM pages WHERE page=? AND cursor>? AND cursor<=?"
            )
            if len(pages) > 4 and (preview or (self._last_block and self._last_block[:3] == (generation, after, end))):
                # A single recent update has little to sort. Avoid planning
                # a compound query when many visible columns poll together.
                keys = ",".join("?" for _ in pages)
                sql = f"SELECT cursor, page, older, rowid FROM pages WHERE page IN ({keys}) AND cursor>? AND cursor<=?"
                args = (*pages, after, end)
            else:
                sql = " UNION ALL ".join(page_sql for _ in pages)
                args = tuple(k for page in pages for k in (page, after, end))
            batches = db.execute(sql + " ORDER BY cursor, page", args)
            previous = current = after
            boundary = 0
            for cursor, _, older, data in batches:
                if cursor != current:
                    if len(output) * 4 >= RESPONSE_BYTES * 3:
                        return finish(memoryview(output), current)
                    boundary = len(output)
                    previous, current = current, cursor
                if isinstance(data, int):
                    row = db.execute("SELECT data FROM pages WHERE rowid=?", (data,)).fetchone()
                    data = row[0] if row else None
                if not isinstance(data, bytes):
                    raise InvalidCache(db)
                if preview and data.startswith(b"\x00"):
                    return None  # independent large column frames
                encoded = delta and data.startswith(b"\x00")
                budget = RESPONSE_BYTES - len(output) if boundary else None
                for slot, values in _decode_page(data, selected, delta=encoded, budget=budget, db=db):
                    if values is None or (boundary and len(output) + 8 + len(values) > RESPONSE_BYTES):
                        return finish(memoryview(output)[:boundary], previous)
                    if preview and len(output) + 8 + len(values) > 16 << 10:
                        return None
                    mask = 0x80000000 if older else 0
                    output.extend(struct.pack("<II", slot, mask | (len(values) // 16)))
                    if encoded:
                        spans.append((len(output) // 4, (len(output) + len(values)) // 4))
                    output.extend(values)
        return finish(memoryview(output), end)


@index_cache(maxsize=4)
def metric_index(path: Path, cache: Path) -> MetricIndex:
    return MetricIndex(path, cache)
