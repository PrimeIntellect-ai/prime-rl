"""Incremental table summaries for in-flight rollouts.

The table never needs a transcript. Retain only the fields read by live_row
and an append cursor. The viewer still folds the selected trace in full.
"""

from __future__ import annotations

import hashlib
import io
import os
import secrets
import tempfile
import threading
import time
import zlib
from array import array
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import BinaryIO, NamedTuple

import msgspec
import numpy as np
import pyzstd

from prime_rl.dashboard.cache import (
    PREFIX_BYTES,
    ROW_PROBE,
    borrowed_offset,
    cache_path,
    check_cache_path,
    check_utf8,
    finish_line,
    prefix_hash,
)
from prime_rl.dashboard.projection import _string_parts, _text_chunks, _write_field, snippet
from prime_rl.dashboard.transcript import (
    DeferredMessage,
    decode_live_change,
    decode_live_message,
    decode_live_node,
    locate_live_message,
    transcript_progress,
)
from prime_rl.monitors.file.traces.live import (
    SNIPPET_CHARS,
    get_live_dir,
    get_pending_dir,
    live_row,
    message_text,
    pending_row,
    stage,
)


class _Message(msgspec.Struct):
    role: str | None = None
    content: msgspec.Raw = msgspec.Raw(b"null")


class _Node(msgspec.Struct):
    message: _Message | None = None


class _Delta(msgspec.Struct):
    trace: str
    open: dict[str, msgspec.Raw] | None = None
    dispatch: dict | None = None
    nodes: list[_Node] | None = None
    links: dict[str, msgspec.Raw] | None = None
    set: dict[str, msgspec.Raw] | None = None
    pending: list[msgspec.Raw] | None = None
    discard: bool = False


_decode = msgspec.json.Decoder(_Delta).decode
_SCALARS = ("num_turns", "num_branches", "num_input_tokens", "num_output_tokens", "stop_condition", "timing")


class _Stamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime: int
    ctime: int

    def grows(self, other: _Stamp) -> bool:
        return self.device == other.device and self.inode == other.inode and self.size > other.size

    def covers(self, other: _Stamp) -> bool:
        return self == other or self.grows(other)


def _stamp(stat: os.stat_result) -> _Stamp:
    return _Stamp(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class _Position(msgspec.Struct, array_like=True):
    """Locations of the last mutations contributing to a live table row.

    Store offsets, not messages, tasks, or token arrays. Restoring one row
    reads at most one record per table field, regardless of the turn count.
    """

    stamp: _Stamp
    offset: int
    records: list[int]
    nodes: int
    suffix_size: int
    fingerprint: bytes
    header_start: int | None = None


_FOLD_SLICE = 8 << 20
_MIN_CHECKPOINT = 32 << 20
_MAX_CHECKPOINT = 16 << 20
_READ_ERRORS = (FileNotFoundError, KeyError, IndexError, TypeError, ValueError, OverflowError)


def _positions(path: Path) -> dict[str, _Position]:
    try:
        check_cache_path(path)
        with path.open("rb") as f:
            expected = f.read(32)
            raw = f.read(_MAX_CHECKPOINT + 1)
        if len(raw) <= _MAX_CHECKPOINT and hashlib.sha256(raw).digest() == expected:
            return msgspec.msgpack.decode(raw, type=dict[str, _Position])
    except (OSError, msgspec.DecodeError):
        pass
    return {}


def _write_positions(path: Path, positions: dict[str, _Position]) -> None:
    try:
        if not positions:
            check_cache_path(path)
            path.unlink(missing_ok=True)
            return
        data = msgspec.msgpack.encode(positions)
        if len(data) > _MAX_CHECKPOINT:
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        check_cache_path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            tmp = Path(td) / "index"
            tmp.write_bytes(hashlib.sha256(data).digest() + data)
            tmp.chmod(0o600)
            tmp.replace(path)
    except (OSError, OverflowError, msgspec.EncodeError):
        pass  # A read-only or full cache must not block the live stream.


@dataclass(slots=True)
class _Tail:
    """A cursor at a complete newline, with a short checkpoint to detect a restart."""

    offset: int = 0
    checkpoint: bytes = b""
    stamp: _Stamp | None = None
    header: bytes = b""
    header_start: int = 0

    def lines(self, path: Path | str, stat: os.stat_result, *, limit: int = 0) -> Iterator[bytes]:
        current = _stamp(stat)
        with open(path, "rb", buffering=128 * 1024) as f:
            opened = _stamp(os.fstat(f.fileno()))
            if not opened.covers(current):
                raise FileNotFoundError(path)  # rotated between listing and open
            if self.stamp and (not current.grows(self.stamp) or not self._resume(f)):
                self.offset = 0
                self.checkpoint = self.header = b""
                self.header_start = 0
                f.seek(0)
            start = self.offset
            end = self.offset + limit if limit else stat.st_size
            check = transcript_progress.get()
            check_at = start
            while self.offset < stat.st_size:
                if check and self.offset >= check_at:
                    check()
                    check_at = self.offset + (128 << 10)
                left = stat.st_size - self.offset
                raw = f.readline(ROW_PROBE if left > ROW_PROBE else left)
                if not raw.endswith(b"\n"):
                    raw = finish_line(f, raw, left)
                    if not raw:
                        break
                if not self.offset:
                    # The writer places dispatch after any initial node arrays.
                    self.header_start = max(0, min(len(raw) - PREFIX_BYTES, raw.rfind(b'"dispatch"') - 128))
                yield raw
                self.offset += len(raw)
                self.checkpoint = raw[-64:]
                del raw
                if self.offset >= end and self.offset < stat.st_size:
                    # Only pause at a complete newline. Close even if a tab
                    # disappears and never asks for another page of this scan.
                    current = current._replace(size=self.offset)
                    break
            if start < self.header_start + PREFIX_BYTES and self.offset > start:
                self.header = prefix_hash(f, self.offset, self.header_start)
            self.stamp = current

    def _resume(self, f: BinaryIO) -> bool:
        if self.offset and prefix_hash(f, self.offset, self.header_start) != self.header:
            return False
        f.seek(self.offset - len(self.checkpoint))
        return f.read(len(self.checkpoint)) == self.checkpoint


def _committed(f: BinaryIO, limit: int) -> bytes:
    """Read a previously indexed record, rejecting an incomplete rewrite."""
    row = f.readline(min(limit, ROW_PROBE))
    if not row.endswith(b"\n"):
        row = finish_line(f, row, limit)
        if not row:
            raise FileNotFoundError("live record changed")
    return row


def _check_metadata(fields):
    # Raw checks the JSON syntax but can skip out-of-range numbers. Walk
    # large media objects without unescaping their already validated text.
    pending = list(fields)
    while pending:
        value = pending.pop()
        if len(value) >= 128 << 10:
            first = memoryview(value)[0]
            if first == ord('"'):
                continue
            if first == ord("{"):
                pending.extend(msgspec.json.decode(value, type=dict[str, msgspec.Raw]).values())
                continue
        msgspec.json.decode(value)


def _preview(raw: msgspec.Raw) -> str:
    if len(raw) >= 128 << 10 and memoryview(raw)[0] == ord("["):
        # The live table inserts a space between text parts. Validate even
        # media and fields after the preview without widening the whole row.
        check_utf8(memoryview(raw))
        prefix = ""
        for part in msgspec.json.decode(raw, type=list[msgspec.Raw]):
            if len(part) < 128 << 10:
                fields = msgspec.json.decode(part)
                if not isinstance(fields, dict):
                    continue
                text = fields.get("text", "")
            elif memoryview(part)[0] == ord("{"):
                fields = msgspec.json.decode(part, type=dict[str, msgspec.Raw])
                value = fields.pop("text", None)
                if fields:
                    _check_metadata(fields.values())
                if value is None:
                    continue
                if memoryview(value)[0] != ord('"'):
                    text = msgspec.json.decode(value)
                elif len(prefix) <= SNIPPET_CHARS:
                    text = _preview(value)
                else:
                    continue
            else:
                _check_metadata([part])
                continue
            if not isinstance(text, str):
                raise TypeError("expected text part to be a string")
            if text and len(prefix) <= SNIPPET_CHARS:
                prefix = snippet({"content": prefix + " " + text}, SNIPPET_CHARS + 1)
        return prefix
    if len(raw) < 128 << 10 or memoryview(raw)[0] != ord('"'):
        content = msgspec.json.decode(raw)
        return content if isinstance(content, str) else message_text({"content": content})
    prefix = ""
    for end, chunk, _ in _string_parts(raw):
        # Keep one extra character so _finish preserves a space at the cut.
        trailing = " " if chunk[-1:].isspace() else ""
        prefix = snippet({"content": prefix + chunk}, SNIPPET_CHARS + 1) + trailing
        if len(prefix) > SNIPPET_CHARS:
            # msgspec.Raw checks escapes, but can still contain invalid UTF-8.
            # Don't unescape another full message after finding the preview.
            check_utf8(memoryview(raw), end)
            break
    return prefix


@dataclass(slots=True)
class _Summary:
    dispatch: dict = field(default_factory=dict)
    trace: dict | None = None
    nodes: int = 0
    last: str = ""
    tail: _Tail = field(default_factory=_Tail)
    refs: dict[str, int] = field(default_factory=dict)

    def apply(self, delta: _Delta, offset: int, *, restoring: bool = False) -> None:
        if delta.dispatch is not None:
            self.dispatch = delta.dispatch
            self.refs["dispatch"] = offset
        if delta.discard:
            self.trace = None
            return
        if delta.open is not None:
            self.refs = {key: v for key, v in self.refs.items() if key == "dispatch"}
            self.refs["open"] = offset
            self.nodes = 0
            self.last = ""
            self.trace = {"id": msgspec.json.decode(delta.open["id"]) if "id" in delta.open else None}
        trace = self.trace
        if trace is None:
            if restoring:  # A dispatch may predate the most recent retry.
                return
            raise KeyError("open")
        # A dropped delta can invalidate a later link. Match EpisodeAssembly
        # without keeping the node graph in memory.
        if not restoring and delta.links and any(not -self.nodes <= int(i) < self.nodes for i in delta.links):
            raise IndexError("missing node")
        if delta.nodes:
            self.nodes += len(delta.nodes)
            for node in reversed(delta.nodes):
                message = node.message
                if message and message.role == "assistant":
                    text = _preview(message.content)
                    if text and not text.isspace():
                        self.last = text
                        self.refs["last"] = offset
                        break
        for changes in (delta.open, delta.set):
            if not changes:
                continue
            for key, raw in changes.items():
                if key in _SCALARS:
                    value = msgspec.json.decode(raw)
                elif key in ("agent", "usage"):
                    part = "name" if key == "agent" else "cost"
                    obj = msgspec.json.decode(raw) or {}
                    value = {part: obj[part]} if part in obj else {}
                elif key == "errors":
                    # live_row only needs the truth value and length of these lists.
                    value = range(len(msgspec.json.decode(raw) or []))
                else:
                    continue
                trace[key] = value
                self.refs[key] = offset
        if delta.pending is not None:
            trace["pending"] = range(len(delta.pending))
            self.refs["pending"] = offset

    def _finish(self, previous: str) -> None:
        # Normalize once per poll, even if the file had thousands of turns.
        if self.last is not previous:
            self.last = snippet({"content": self.last}, SNIPPET_CHARS)

    def fork(self) -> _Summary:
        # Only top-level keys change. The old row remains valid until the
        # new file snapshot has been processed and all links checked.
        return replace(self, trace=self.trace and self.trace.copy(), refs=self.refs.copy(), tail=replace(self.tail))

    def read(self, path: Path | str, stat: os.stat_result, *, limit: int = 0) -> None:
        previous = self.last
        for raw in self.tail.lines(path, stat, limit=limit):
            if not self.tail.offset:
                self.trace = None
                self.dispatch = {}
                self.refs.clear()
            if not raw.isspace():
                self.apply(_decode(raw), self.tail.offset)
            del raw
        if not self.tail.offset:
            self.trace = None
        self._finish(previous)

    def position(self) -> _Position:
        suffix = self.tail.checkpoint
        assert self.tail.stamp is not None
        return _Position(
            self.tail.stamp,
            self.tail.offset,
            sorted(set(self.refs.values())),
            self.nodes,
            len(suffix),
            hashlib.sha256(self.tail.header + suffix).digest(),
            self.tail.header_start,
        )

    @classmethod
    def restore(cls, path: Path | str, stamp: _Stamp, pos: _Position | None) -> _Summary:
        if not pos or not stamp.covers(pos.stamp):
            return cls()
        summary = cls()
        try:
            with open(path, "rb") as f:
                opened = _stamp(os.fstat(f.fileno()))
                if not opened.covers(stamp):
                    return cls()
                header_start = pos.header_start or 0
                header = prefix_hash(f, pos.offset, header_start)
                f.seek(pos.offset - pos.suffix_size)
                suffix = f.read(pos.suffix_size)
                # Older checkpoints saved only the suffix digest.
                data = suffix if pos.header_start is None else header + suffix
                if hashlib.sha256(data).digest() != pos.fingerprint:
                    return cls()
                for start in pos.records:
                    f.seek(start)
                    summary.apply(_decode(_committed(f, pos.offset - start)), start, restoring=True)
            if summary.trace is None:
                return cls()
        except _READ_ERRORS:
            return cls()
        summary._finish("")
        summary.tail = _Tail(pos.offset, suffix, pos.stamp, header, header_start)
        summary.nodes = pos.nodes
        return summary


_BODY_THRESHOLD = 2 << 20
_RECENT_NODES = 36
_BURST_INDEX_BYTES = 256 << 10
_PAGE_LIMIT = 4 << 20
_MEMORY_PAGE_LIMIT = 32 << 20


class LivePageFull(Exception):
    """Split this batch if temporary storage is unavailable."""


class _BodyWriter:
    def __init__(self, page=None, limit=None):
        self.page = page
        self.limit = limit
        self.size = 0

    def write(self, chunk):
        if self.limit is not None and self.size + len(chunk) > self.limit:
            raise LivePageFull
        if self.page is not None and self.page.write(chunk) != len(chunk):
            raise OSError("short live message write")
        self.size += len(chunk)


def _wide_width(message):
    text = message.get("content")
    count = len(text) if isinstance(text, str) else 0
    if isinstance(text, msgspec.Raw):
        count = sum(len(chunk) for chunk in _text_chunks(text))
    # The existing hint counts characters for long content, bytes otherwise.
    # Validate any remaining deferred fields even if the size is known.
    if count > _BODY_THRESHOLD:
        message = dict(message, content=None)
    counter = _BodyWriter()
    _write_field(counter, message, message)
    return count if count > _BODY_THRESHOLD else counter.size


class _BodyIndex:
    """Locations of nodes within one immutable prefix of a live file."""

    def __init__(self, sizes: tuple[int, ...] = (), total: int = 0) -> None:
        self.locations = array("Q")
        self.batches: dict[int, array] = {}
        self.batch_budget = _BURST_INDEX_BYTES
        self.recent = deque((None, width) for width in sizes)
        self.inline = sum(sizes)
        self.total = total

    def _unpack(self, parts, offset, raw, *, wire=False):
        """Measure each node before decoding the next in one large append."""
        # Leave half the budget for multi-node rows where missing offsets
        # could force an entire burst to be reread for each visible page.
        if len(parts) == 1 and self.batch_budget > _BURST_INDEX_BYTES // 2:
            # Escaped Unicode can shrink to an inline value. Direct decoding
            # is faster there than streaming and then decoding a second time.
            if wire and b"\\" in raw and b"\\u" in raw:
                wire = False
            node, located = locate_live_message(parts[0], raw, wire=wire)
            parts[0] = node
            if located is not None:
                start, message = located
                # Bind the value to its preceding field name too.
                data = memoryview(raw)[max(0, start - 64) : start + len(message)]
                self.remember_batch(offset, array("Q", (start, len(message), zlib.crc32(data))))
            yield node
            return
        # Reserve three uint64s per node (offset, size, checksum) plus
        # dictionary overhead per row. Over-budget rows keep normal reads.
        spans = None
        if 1 < len(parts) <= (self.batch_budget - 128) // 24:
            spans = array("Q")
            source = np.frombuffer(raw, dtype=np.uint8)
            start = -1
        check = transcript_progress.get()
        for i, part in enumerate(parts):
            if check and i % 1024 == 0:
                check()
            if spans is not None and (start < 0 or not raw.startswith(part, start)):
                # Locate the first node in the actual array, even if it also
                # appeared in metadata. Compact neighbors need only a comma.
                start = borrowed_offset(source, np.frombuffer(part, dtype=np.uint8))
                if start is None:
                    spans = None
            if spans is not None:
                spans.extend((start, len(part), zlib.crc32(part)))
                start += len(part) + 1
            node = parts[i] = decode_live_node(part)
            yield node
        if spans is not None:
            self.remember_batch(offset, spans)

    def remember_batch(self, offset: int, spans: array) -> None:
        cost = 128 + spans.__sizeof__()
        if cost <= self.batch_budget and offset not in self.batches:
            self.batches[offset] = spans
            self.batch_budget -= cost

    def observe(self, change: dict, offset: int, raw: bytes, prior=None) -> None:
        if "open" in change or change.get("discard"):
            self.locations = array("Q")
            self.batches.clear()
            self.batch_budget = _BURST_INDEX_BYTES
            self.recent.clear()
            self.inline = self.total = 0
        first = len(self.locations)
        batch = nodes = change.get("nodes", ())
        if nodes and isinstance(nodes[0], msgspec.Raw):
            nodes = self._unpack(nodes, offset, raw, wire=prior is not None)
        for node in nodes:
            self.locations.append(offset)
            message = node.get("message")
            text = message.get("content") if message else None
            if isinstance(message, DeferredMessage):
                # Measuring a long raw field can replace its content with a
                # short prefix. Keep the original until eviction is certain.
                width = _wide_width(message.copy())
                if width <= _BODY_THRESHOLD:
                    node["message"] = {
                        key: msgspec.json.decode(value) if isinstance(value, msgspec.Raw) else value
                        for key, value in message.items()
                    }
            elif isinstance(text, str) and len(text) > _BODY_THRESHOLD:
                width = len(text)
            else:
                width = len(msgspec.json.encode(message)) if message else 0
            self.recent.append((node, width))
            self.inline += width
            self.total += width
            if self.total > _BODY_THRESHOLD:
                while len(self.recent) > _RECENT_NODES or self.inline > _BODY_THRESHOLD:
                    old, size = self.recent.popleft()
                    self.inline -= size
                    if old is None:
                        continue  # This body still lives in the client's previous snapshot.
                    message = old.get("message")
                    if not message:
                        continue
                    # Branches, tool ownership and meta counts use only these.
                    skeleton = {k: message[k] for k in ("role", "tool_call_id") if k in message}
                    if isinstance(calls := message.get("tool_calls"), list) and calls:
                        skeleton["tool_calls"] = [
                            {"id": call.get("id")} if isinstance(call, dict) else {} for call in calls
                        ]
                    old["message"] = skeleton
                    old["deferred"] = True
                    if size > 48 << 10:
                        old["messageBytes"] = size
                    if prior is not None:
                        # An initial HTTP snapshot needs only the encoded
                        # skeleton. Drop the Python objects as each node leaves
                        # the inline tail, including within one big delta.
                        i = len(self.locations) - len(self.recent) - 1
                        destination = batch if i >= first else prior
                        at = i - first if i >= first else i
                        if 0 <= at < len(destination) and destination[at] is old:
                            old["semantic_parents"] = old.get("semantic_parents") or []
                            destination[at] = msgspec.Raw(msgspec.json.encode(old))

    def large_page(self, end: int, indices: list[int]) -> bool:
        # Estimate from source row lengths. Indexed batches need only the
        # requested node, not the whole row. No new per-message metadata.
        if end <= _PAGE_LIMIT:
            return False
        size = 0
        for i in set(indices):
            start = self.locations[i]
            spans = self.batches.get(start)
            if spans is not None:
                size += spans[3 * (i - bisect_left(self.locations, start)) + 1]
            else:
                j = bisect_right(self.locations, start, i + 1)
                size += (self.locations[j] if j < len(self.locations) else end) - start
            if size > _PAGE_LIMIT:
                return True
        return False

    def spooled_page(
        self, path: Path, tail: _Tail, indices: list[int], *, memory=False
    ) -> bytes | Iterator[bytes] | None:
        page = io.BytesIO() if memory else tempfile.TemporaryFile()
        try:
            limit = _MEMORY_PAGE_LIMIT if memory and len(set(indices)) > 1 else None
            writer = _BodyWriter(page, limit)
            try:
                self.load(path, tail, indices, encoded=True, page=writer)
            except FileNotFoundError:
                return None  # stale snapshot, not a spool failure
            size = writer.size
            page.seek(0)
            start = size if size <= _PAGE_LIMIT else min(size, 512 << 10)
            first = page.read(start)
            if len(first) != start:
                raise OSError("incomplete message page")
            if start == size:
                return first
            chunks = _body_chunks(page, size - start, first)
            page = None  # transfer ownership to the response
            return chunks
        finally:
            if page is not None:
                page.close()

    def load(self, path: Path, tail: _Tail, indices: list[int], *, encoded: bool = False, page=None) -> dict:
        if any(i < 0 or i >= len(self.locations) or self.locations[i] >= tail.offset for i in indices):
            raise IndexError("node out of range")
        messages = {}
        with path.open("rb", buffering=64 * 1024) as f:
            current = _stamp(os.fstat(f.fileno()))
            if not tail.stamp or not current.covers(tail.stamp) or not tail._resume(f):
                raise FileNotFoundError(path)
            if page is not None:
                page.write(b"{")
                separator = ""
            last_offset = -1
            direct = False
            for i in sorted(set(indices)):
                offset = self.locations[i]
                if offset != last_offset:
                    first = bisect_left(self.locations, offset)
                    last_offset = offset
                    change = None  # release any borrowed slices of the previous row
                    spans = self.batches.get(offset)
                    if not encoded and spans is not None and len(spans) == 3:
                        spans = None  # preserve whole-row validation for decoded callers
                    if spans is None:
                        f.seek(offset)
                        raw = _committed(f, tail.offset - offset)
                        many = first + 1 < len(self.locations) and self.locations[first + 1] == offset
                        change = decode_live_change(
                            raw,
                            raw_nodes=(many and len(raw) > 128 << 10) or len(raw) > 6 * _BODY_THRESHOLD,
                            wire=page is not None,
                        )
                        del raw
                if spans is not None:
                    # Never use an unverified offset after a rewrite.
                    direct = True
                    j = (i - first) * 3
                    at, size, checksum = spans[j : j + 3]
                    if offset + at + size > tail.offset:
                        raise FileNotFoundError(path)
                    prefix = min(64, at) if len(spans) == 3 else 0
                    f.seek(offset + at - prefix)
                    data = f.read(size + prefix)
                    if len(data) != size + prefix or zlib.crc32(data) != checksum:
                        raise FileNotFoundError(path)
                    node = msgspec.Raw(memoryview(data)[prefix:] if prefix else data)
                    del data
                else:
                    node = change["nodes"][i - first]
                if spans is not None and len(spans) == 3:
                    # A single-node index covers just the message field.
                    node = decode_live_message(node)
                elif isinstance(node, msgspec.Raw):
                    node = decode_live_node(node, wide=encoded, wire=page is not None)
                message = node.get("message")
                if page is not None:
                    page.write(f'{separator}"{i}":'.encode())
                    separator = ","
                    if isinstance(message, DeferredMessage):
                        _write_field(page, message, message)
                    else:
                        page.write(msgspec.json.encode(message))
                else:
                    if isinstance(message, DeferredMessage):
                        body = io.BytesIO()
                        _write_field(body, message, message)
                        message = msgspec.Raw(body.getvalue())
                    messages[i] = message
                del node, message
            if page is not None:
                page.write(b"}")
            if direct:
                after = _stamp(os.fstat(f.fileno()))
                if after != current and (not after.grows(current) or not tail._resume(f)):
                    raise FileNotFoundError(path)
        return messages


class LiveTranscript:
    """Retain incremental assemblies for the few open viewers, never the table."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tail = _Tail()
        self.dispatch: dict = {}
        self.traces: dict[str, dict] = {}

    def _apply(self, change: dict) -> None:
        """Fold append-only lists. Each change belongs to this reader, so
        link updates can reuse its node dicts.
        """
        tid = change["trace"]
        if change.get("discard"):
            self.traces.pop(tid, None)
            return
        if tid not in self.traces or "open" in change:
            self.traces[tid] = dict(
                change["open"], nodes=[], calls=[], request_rewrites=[], response_rewrites=[], pending=[]
            )
        trace = self.traces[tid]
        nodes = trace["nodes"]
        for i, parents in (change.get("links") or {}).items():
            i = int(i)
            node = nodes[i]
            if isinstance(node, msgspec.Raw):
                # Late links can target any earlier node. Decode it just
                # once even if many subsequent deltas add more parents.
                node = nodes[i] = msgspec.json.decode(node)
            node["semantic_parents"].extend(parents)
        for node in change.get("nodes", ()):
            if not isinstance(node, msgspec.Raw):
                node["semantic_parents"] = node.get("semantic_parents") or []
            nodes.append(node)
        for name in ("calls", "request_rewrites", "response_rewrites"):
            if name in change:
                trace[name].extend(change[name])
        trace.update(change.get("set") or {})
        if "pending" in change:
            trace["pending"] = change["pending"]

    def fold(
        self, path: Path, stat: os.stat_result, compact: bool, bodies: _BodyIndex | None = None, *, wire: bool = False
    ) -> tuple[dict, dict] | None:
        if self.tail.stamp != _stamp(stat):
            try:
                for raw in self.tail.lines(path, stat):
                    if not self.tail.offset:
                        self.traces.clear()
                        self.dispatch = {}
                    if raw.isspace():
                        continue
                    if compact:
                        delta = decode_live_change(raw, raw_nodes=bodies is not None and len(raw) > _BODY_THRESHOLD)
                    else:
                        delta = msgspec.json.decode(raw)
                    self.dispatch = delta.pop("dispatch", self.dispatch)
                    if bodies is not None:
                        previous = self.traces.get(delta["trace"]) if wire else None
                        prior = previous["nodes"] if previous else ()
                        bodies.observe(delta, self.tail.offset, raw, prior if wire else None)
                    self._apply(delta)
                    del raw, delta
            except _READ_ERRORS:
                self.tail = _Tail()
                self.traces.clear()
                return None
        if not self.tail.offset or len(self.traces) != 1:
            return None
        return self.dispatch, next(iter(self.traces.values()))

    def read(self, path: Path, stat: os.stat_result, compact: bool) -> tuple[dict, dict] | None:
        with self.lock:
            folded = self.fold(path, stat, compact)
            if folded is None:
                return None
            dispatch, trace = folded
            # Snapshot the growing fold before another poll can append to it.
            return dispatch, msgspec.json.decode(msgspec.json.encode(trace))


@lru_cache(maxsize=2)
def live_transcript(path: Path, compact: bool) -> LiveTranscript:
    return LiveTranscript()


def view_snapshot(dispatch: dict, trace: dict, version: str) -> dict:
    return {
        "id": None,
        "etag": version,
        "kind": dispatch.get("kind"),
        "env": {"name": dispatch.get("env")},
        "group": {"id": dispatch.get("group")},
        "live": {**dispatch, "stage": stage(trace)},
        "traces": [trace],
    }


@dataclass(slots=True)
class _ViewCursor:
    """Everything needed to validate the next append, without retaining messages."""

    tail: _Tail
    tid: str
    nodes: int
    phase: str
    error: bool
    body_tag: str | None = None
    body_sizes: tuple[int, ...] = ()
    body_total: int = 0

    def retain(self, index: _BodyIndex, result: dict) -> None:
        # Overlapping pollers may be at different points in the same file.
        # Budget each one's inline tail independently, retaining no messages.
        self.body_total = index.total
        self.body_sizes = tuple(size for _, size in islice(reversed(index.recent), _RECENT_NODES))[::-1]
        if self.body_total > _BODY_THRESHOLD:
            result["bodyTag"] = self.body_tag
            result["deferUntil"] = self.nodes - len(self.body_sizes)
        index.recent.clear()

    def append(self, path: Path, stat: os.stat_result, version: str, additions: _BodyIndex | None) -> dict | None:
        changes = []
        for raw in self.tail.lines(path, stat):
            if not self.tail.offset:
                return None  # the checkpoint changed
            if raw.isspace():
                continue
            change = decode_live_change(raw, raw_nodes=additions is not None and len(raw) > _BODY_THRESHOLD)
            if change["trace"] != self.tid or "open" in change or "dispatch" in change or change.get("discard"):
                return None
            for key in change.get("links") or {}:
                if not -self.nodes <= int(key) < self.nodes:
                    raise IndexError("missing node")
            if additions is not None:
                additions.observe(change, self.tail.offset, raw)
            self.nodes += len(change.get("nodes", ()))
            fields = change.get("set") or {}
            if "timing" in fields:
                self.phase = stage({"timing": fields["timing"]})
            if "errors" in fields:
                self.error = bool(fields["errors"])
            changes.append(change)
            del raw
        if not self.tail.offset:
            return None  # A replacement's first record is still being written.
        return {"etag": version, "changes": changes, "stage": "error" if self.error else self.phase}


def _body_chunks(page, size: int, first: bytes) -> Iterator[bytes]:
    with page:
        yield first
        while size:
            chunk = page.read(min(size, 512 << 10))
            if not chunk:
                raise EOFError("incomplete live message page")
            size -= len(chunk)
            yield chunk


class LiveViewer:
    """Each open browser owns its transcript. Recent cursors allow independently
    polling tabs to request only the changes since their last response.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.opens = threading.Lock()
        self.initial: tuple[str, bytes, bool] | None = None
        self.cursors: dict[tuple[str, bool], _ViewCursor] = {}
        self.bodies: dict[str, tuple[_Tail, _BodyIndex]] = {}

    def open_page(self, path: Path, stat: os.stat_result, version: str, *, zstd: bool) -> tuple[bytes, bool] | None:
        # Coalesce full opens only. Pollers and message pages never wait
        # on this lock. Keep at most 256 KiB per viewer (16 viewers).
        with self.opens:
            cached = None
            if self.initial and self.initial[0] == version:
                with self.lock:
                    cursor = self.cursors.get((version, True))
                    if (
                        cursor
                        and cursor.body_tag == version
                        and cursor.tail.stamp == _stamp(stat)
                        and version in self.bodies
                    ):
                        cached = self.initial
                # The file may have rotated while waiting for another tab.
                try:
                    if _stamp(path.stat()) != _stamp(stat):
                        cached = None
                except FileNotFoundError:
                    return None
            if cached is None:
                self.initial = None
                view = self.read(path, stat, version, None, paged=True, wire=True)
                if view is None:
                    return None
                data = msgspec.json.encode(view)
                del view
                if len(data) < 64 << 10:
                    # A tiny manifest can describe many megabytes of deferred messages.
                    if stat.st_size >= 64 << 10:
                        self.initial = version, data, False
                    return data, False
                if len(data) > 16 << 20:
                    return data, False
                packed = pyzstd.compress(data, 1)
                if len(packed) <= 256 << 10:
                    self.initial = version, packed, True
                return (packed, True) if zstd else (data, False)
        _, body, compressed = cached
        return (pyzstd.decompress(body), False) if compressed and not zstd else (body, compressed)

    def messages(self, path: Path, tag: str, indices: list[int], *, encoded: bool = False) -> dict | None:
        with self.lock:
            cached = self.bodies.get(tag)
        if cached is None:
            return None
        tail, bodies = cached
        try:
            return bodies.load(path, tail, indices, encoded=encoded)
        except _READ_ERRORS:
            return None

    def message_page(self, path: Path, tag: str, indices: list[int]) -> bytes | Iterator[bytes] | None:
        """Validate the entire selection before sending headers. Spool large
        pages one message at a time to avoid retaining every decoded string.
        """
        with self.lock:
            cached = self.bodies.get(tag)
        if cached is None:
            return None
        tail, bodies = cached
        try:
            if bodies.large_page(tail.offset, indices):
                try:
                    return bodies.spooled_page(path, tail, indices)
                except OSError:
                    # A full temp directory still permits an in-memory
                    # response without retaining all the decoded messages.
                    return bodies.spooled_page(path, tail, indices, memory=True)
            return msgspec.json.encode(bodies.load(path, tail, indices, encoded=True))
        except _READ_ERRORS:
            return None

    def read(
        self,
        path: Path,
        stat: os.stat_result,
        version: str,
        etag: str | None,
        *,
        paged: bool = False,
        wire: bool = False,
    ) -> dict | None:
        with self.lock:
            prior = self.cursors.get((etag, paged)) if etag else None
            previous = self.bodies.get(prior.body_tag) if paged and prior and prior.body_tag else None
        try:
            result = None
            bodies = None
            additions = None
            if prior and (previous or not paged) and prior.tail.stamp and _stamp(stat).grows(prior.tail.stamp):
                cursor = replace(prior, tail=replace(prior.tail))
                if previous:
                    bodies = previous[1]
                    additions = _BodyIndex(cursor.body_sizes, cursor.body_total)
                    additions.batch_budget = bodies.batch_budget
                result = cursor.append(path, stat, version, additions)
            if result is None:
                # The assembly is request-local. Transfer the snapshot directly
                # to the encoder without a serialize/deserialize copy.
                fresh = LiveTranscript()
                additions = None
                bodies = _BodyIndex() if paged else None
                folded = fresh.fold(path, stat, compact=True, bodies=bodies, wire=wire)
                if folded is None:
                    return None
                dispatch, trace = folded
                cursor = _ViewCursor(
                    fresh.tail,
                    next(iter(fresh.traces)),
                    len(trace["nodes"]),
                    stage({"timing": trace.get("timing")}),
                    bool(trace.get("errors")),
                    version if paged else None,
                )
                result = view_snapshot(dispatch, trace, version)
        except _READ_ERRORS:
            return None
        with self.lock:
            if bodies and cursor.body_tag:
                cursor.retain(additions or bodies, result)
                # Several tabs can request overlapping appends. Publish only
                # previously unseen positions and never shorten the prefix.
                if additions is not None and prior and len(bodies.locations) < cursor.nodes:
                    overlap = len(bodies.locations) - prior.nodes
                    for offset, spans in additions.batches.items():
                        bodies.remember_batch(offset, spans)
                    bodies.locations.extend(additions.locations[overlap:])
                current = self.bodies.get(cursor.body_tag)
                if len(bodies.locations) == cursor.nodes and (
                    current is None or current[0].offset <= cursor.tail.offset
                ):
                    self.bodies[cursor.body_tag] = cursor.tail, bodies
                    if len(self.bodies) > 4:
                        del self.bodies[next(iter(self.bodies))]
            self.cursors[version, paged] = cursor
            if len(self.cursors) > 8:
                del self.cursors[next(iter(self.cursors))]
        return result


@lru_cache(maxsize=16)
def live_viewer(path: Path) -> LiveViewer:
    return LiveViewer()


class LiveTable:
    """One cursor per live file. A page request advances the same scan as a poll.

    A budgeted first visit can return a partial table while a cold filesystem
    catches up. Only a completed scan retires missing rows and publishes an etag.
    """

    def __init__(self, run_dir: Path, cache: Path | None = None) -> None:
        self.run_dir = run_dir
        self.checkpoint = cache_path(run_dir, cache).with_suffix(".msgpack") if cache else None
        self.positions = _positions(self.checkpoint) if self.checkpoint else {}
        self.saved_at = 0.0
        self.saved_tag = None
        # Directory entry names are unique within a table. Pending files
        # end in .json and streams in .jsonl. Avoid constructing, hashing
        # and sorting Path objects for every file on every live poll.
        self.summaries: dict[str, _Summary] = {}
        self.pending: dict[str, tuple[_Stamp, dict]] = {}
        self.rejected: dict[str, _Stamp] = {}
        self.scan: Iterator[None] | None = None
        self.etag = ""
        # A client can miss any number of scans. A slot is stable while its file
        # remains visible. A returning file gets a fresh slot, including pending
        # placeholders unmasked by the loss of a streaming trace.
        self.epoch = secrets.token_hex(8) + "-"
        self.revision = self.next_slot = self.reordered = 0
        self.visible: dict[str, tuple[tuple, int, int]] = {}
        self.order: list[int] = []
        self.lock = threading.Lock()

    def _scan(self) -> Iterator[None]:
        stamps = []
        rejected = {}
        directory = get_live_dir(self.run_dir)
        pending = get_pending_dir(self.run_dir)
        for root, suffix, cache in ((pending, ".json", self.pending), (directory, ".jsonl", self.summaries)):
            try:
                with os.scandir(root) as entries:
                    files = [e for e in entries if e.name.endswith(suffix)]
            except FileNotFoundError:
                files = []
            present = {}
            is_pending = root == pending
            for entry in files:
                name = entry.name
                try:
                    stat = entry.stat()
                    stamp = _stamp(stat)
                    if self.rejected.get(name) == stamp:
                        rejected[name] = stamp
                        yield
                        continue
                    if is_pending:
                        previous = self.pending.get(name)
                        if previous is None or previous[0] != stamp:
                            with open(entry.path, "rb") as f:
                                dispatch = msgspec.json.decode(f.read(), type=dict)
                            self.pending[name] = stamp, dispatch
                    else:
                        summary = self.summaries.get(name)
                        if summary is None:
                            summary = _Summary.restore(entry.path, stamp, self.positions.pop(name, None))
                        elif summary.tail.stamp != stamp and stamp.size > _FOLD_SLICE:
                            summary = summary.fork()
                        while summary.tail.stamp != stamp:
                            summary.read(entry.path, stat, limit=_FOLD_SLICE)
                            if summary.tail.stamp != stamp:
                                yield
                        self.summaries[name] = summary
                    present[name] = cache[name]
                    stamps.append((name, stamp, len(present) if is_pending else 0))
                except FileNotFoundError:
                    cache.pop(name, None)
                except _READ_ERRORS:
                    # A dropped header, link target or malformed record cannot
                    # repair itself while the file is unchanged.
                    cache.pop(name, None)
                    rejected[name] = stamp
                yield
            if is_pending:
                # list_pending breaks equal-start ties by directory order,
                # which can change as new files are created.
                self.pending = present
            else:
                self.summaries = present
        self.rejected = rejected
        self.etag = hashlib.sha256(msgspec.json.encode(sorted(stamps))).hexdigest()[:16] if stamps else "0"

        self.positions.clear()
        if self.checkpoint and self.saved_tag != self.etag and time.monotonic() - self.saved_at > 10:
            total = sum(s.tail.offset for s in self.summaries.values())
            if total >= _MIN_CHECKPOINT:
                positions = {name: s.position() for name, s in self.summaries.items() if s.trace is not None}
                _write_positions(self.checkpoint, positions)
            elif self.checkpoint.exists():
                _write_positions(self.checkpoint, {})
            self.saved_tag = self.etag
            self.saved_at = time.monotonic()

    def _rows(self, cursor: str | None) -> dict:
        active = []
        streaming = set()
        for name in sorted(self.summaries):
            summary = self.summaries[name]
            if summary.trace is not None:
                active.append((name, summary.tail.stamp, summary.dispatch, summary))
                streaming.add(summary.dispatch.get("id"))
        entries = [
            (name, stamp, dispatch, None)
            for name, (stamp, dispatch) in self.pending.items()
            if dispatch.get("id") not in streaming
        ]
        entries.extend(active)
        entries.sort(key=lambda item: item[2].get("started") or 0)

        def row(dispatch, summary):
            if summary is None:
                return pending_row(dispatch)
            return {**live_row(dispatch, summary.trace), "last": summary.last}

        if cursor is None:
            return {"rows": [row(d, s) for _, _, d, s in entries]}

        since = 0
        if cursor.startswith(self.epoch):
            value = cursor[len(self.epoch) :]
            if len(value) <= 18 and value.isdecimal() and int(value) <= self.revision:
                since = int(value)

        self.revision += 1
        visible = {}
        order, slots, rows = [], [], []
        for name, stamp, dispatch, summary in entries:
            previous = self.visible.get(name)
            if previous is None:
                self.next_slot += 1
                slot = self.next_slot
                changed = self.revision
            else:
                old_stamp, slot, changed = previous
                if stamp != old_stamp:
                    changed = self.revision
            visible[name] = stamp, slot, changed
            order.append(slot)
            if changed > since:
                slots.append(slot)
                rows.append(row(dispatch, summary))
        self.visible = visible
        if order != self.order:
            self.reordered = self.revision
            self.order = order
        result = {"cursor": f"{self.epoch}{self.revision}", "slots": slots, "rows": rows}
        if not since or self.reordered > since:
            result["order"] = order
        return result

    def read(self, etag: str | None, *, progressive: bool, cursor: str | None = None) -> dict:
        with self.lock:
            deadline = time.monotonic() + (0.08 if self.scan is None else 0.6)
            if self.scan is None:
                self.scan = self._scan()
            for _ in self.scan:
                if progressive and time.monotonic() >= deadline:
                    break
            else:
                self.scan = None
                if self.etag == etag:
                    return {"unchanged": True}
            result = self._rows(cursor)
            result["time"] = time.time()
            if self.scan is not None:
                result["partial"] = True
            else:
                result["etag"] = self.etag
            return result


@lru_cache(maxsize=4)
def live_table(run_dir: Path, cache: Path | None = None) -> LiveTable:
    return LiveTable(run_dir, cache)
