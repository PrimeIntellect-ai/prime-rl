"""Share a bounded, immutable episode projection across viewers and timelines."""

from __future__ import annotations

import codecs
import hashlib
import os
import tempfile
import threading
from array import array
from collections.abc import Iterator
from contextlib import closing, suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
from typing import Literal, NamedTuple, TypedDict

import msgspec
import pyzstd

from prime_rl.dashboard.cache import check_utf8
from prime_rl.dashboard.transcript import INLINE_MESSAGE_BYTES, DeferredMessage, Sampling, read_transcript, string_cut

_INLINE = INLINE_MESSAGE_BYTES
_MESSAGE_FRAME = 16 << 10
_HEAD_MESSAGES = 48
RecordView = Literal["full", "encoded", "info", "wire_info", "bounds", "zstd", "stream", "lanes"]


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return "" if content is None else str(content)


def snippet(message: dict, limit: int = 240) -> str:
    """The original whitespace normalization without splitting an entire long result."""
    text = message_text(message)
    size = max(512, limit * 2)
    while True:
        prefix = " ".join(text[:size].split())
        if len(prefix) >= limit or size >= len(text):
            return prefix[:limit]
        size *= 2


class _SamplingTable:
    """Compact sampling rows, immutable once the transcript is ready."""

    _ROWS = 32
    _decode = msgspec.msgpack.Decoder(list[Sampling]).decode

    def __init__(self, rows: list[Sampling]):
        self.count = 0
        self.blocks = []
        self._last = -1, []
        self._extend(rows)

    def _extend(self, rows: list[Sampling]):
        # Only the last batch can end with a partial block.
        assert self.count % self._ROWS == 0
        self.count += len(rows)
        for start in range(0, len(rows), self._ROWS):
            block = rows[start : start + self._ROWS]
            # Bound scratch space for unusually large mixed masks. Keep
            # parent indices outside MessagePack's range lossless too.
            if sum(len(row.bits) for row in block if row.bits) <= 256 << 10:
                with suppress(OverflowError):
                    block = msgspec.msgpack.encode(block)
            self.blocks.append(block)

    def _block(self, i: int) -> list[Sampling]:
        # Keep the number and its rows together. Another reader may have
        # moved to a different block by the time this caller returns.
        previous, rows = self._last
        if previous != i:
            block = self.blocks[i]
            rows = self._decode(block) if isinstance(block, bytes) else block
            self._last = i, rows
        return rows

    def __len__(self):
        return self.count

    def __iter__(self):
        for i in range(len(self.blocks)):
            yield from self._block(i)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        block, row = divmod(index, self._ROWS)
        return self._block(block)[row]


@dataclass(slots=True)
class TokenLocations:
    trace: str = ""
    model: str | None = None
    flags: list[int] = field(default_factory=list)
    positions: array = field(default_factory=lambda: array("Q"))  # byte offset, length, token count
    ranges: dict[int, dict] = field(default_factory=dict)
    sampling: list[Sampling] | _SamplingTable | None = field(default_factory=list)


_BATCH_NODES = 1024  # A multiple of _SamplingTable._ROWS.


def _take_locations(nodes, location: TokenLocations | None) -> TokenLocations | None:
    sampling = []
    for node in nodes:
        entry = node.pop("_location", None)
        if entry is None:
            location = None
        elif location is not None:
            offset, size, bits, sample, pages = entry
            if pages:
                location.ranges[len(location.flags)] = pages
            if sample is not None:
                sampling.append(sample)
            location.flags.append(bits)
            location.positions.extend((offset, size, node["token_count"]))
    if location is not None and location.sampling is not None:
        if len(sampling) != len(nodes):
            location.sampling = None
        elif isinstance(location.sampling, _SamplingTable):
            location.sampling._extend(sampling)
        elif len(sampling) >= _BATCH_NODES:
            location.sampling = _SamplingTable(sampling)
        else:
            location.sampling = sampling
    return location


def _timeline_parts(nodes):
    masks = [node.pop("mask") for node in nodes]
    snippets = [node["message"].pop("content") for node in nodes if node.get("deferred")]
    return masks, snippets


class _NodeBuffer:
    """Release full node dicts periodically while reading long arrays.

    The projection spool is still collecting message bodies. Buffer the
    compressed nodes and timeline extras separately until that finishes.
    """

    def __init__(self):
        self.pending = []
        self.encoder = None
        self.head = _HEAD_MESSAGES
        self.tail = None

    def in_head(self, message):
        # Keep linked results with their tool calls, even when a single
        # turn spans more than one frame or node batch.
        if self.tail is None and message.get("role") != "tool":
            if self.head:
                self.head -= 1
            else:
                self.tail = len(self.pending)
        return self.tail is None

    def append(self, node):
        self.pending.append(node)
        if len(self.pending) == _BATCH_NODES:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        if self.encoder is None:
            self.encoder = pyzstd.ZstdCompressor(1)
            self.refs = array("q")
            self.location = TokenLocations()
            self.extras = []
            self.body = bytearray()
            self.size = 1
        nodes = self.pending
        self.location = _take_locations(nodes, self.location)
        self.refs.extend(node.pop("_body", -1) for node in nodes)
        self.extras.append(pyzstd.compress(msgspec.json.encode(_timeline_parts(nodes)), 1))
        raw = msgspec.json.encode(nodes)
        # Each batch contributes its contents and either the opening
        # bracket or a separator. The final bracket is reserved in size.
        begin = 0
        if self.size > 1:
            self.body.extend(self.encoder.compress(b","))
            begin = 1
        self.body.extend(self.encoder.compress(memoryview(raw)[begin:-1]))
        self.size += len(raw) - 1
        nodes.clear()
        if self.tail is not None:
            self.tail = 0

    def finish(self):
        if self.encoder is None and len(self.pending) < 128:
            return self.pending
        self.flush()
        self.body.extend(self.encoder.compress(b"]", self.encoder.FLUSH_FRAME))
        self.encoder = None
        return self


class RecordKey(NamedTuple):
    path: Path
    line: int
    offset: int
    chunk: Path
    device: int
    inode: int
    size: int
    mtime: int
    ctime: int


@dataclass(slots=True)
class RecordSource:
    """Validate offsets into a completed, immutable ChunkedJsonl record."""

    key: RecordKey
    checkpoint: bytes | None
    sealed: RecordKey | None = None

    @classmethod
    def capture(cls, key: RecordKey, stream) -> RecordSource:
        item = cls(key, None)
        # Bare files have no append guarantee. Compressed chunks never grow.
        if not isinstance(stream, pyzstd.SeekableZstdFile) and key.chunk != key.path:
            item.checkpoint = item._sample(stream)
        return item

    def _sample(self, stream) -> bytes:
        # Check both the record header and the end of the original prefix.
        n = min(512, self.key.size - self.key.offset)
        if n <= 0:
            return b""
        if isinstance(stream, pyzstd.SeekableZstdFile):
            start = stream.tell()
            try:
                stream.seek(self.key.offset)
                head = stream.read(n)
                stream.seek(self.key.size - n)
                return head + stream.read(n)
            finally:
                stream.seek(start)
        fd = stream.fileno()
        return os.pread(fd, n, self.key.offset) + os.pread(fd, n, self.key.size - n)

    def matches(self, current: RecordKey, stream) -> bool:
        if current == self.key or current == self.sealed:
            return True
        if not self.checkpoint or self.sealed or current[:4] != self.key[:4]:
            return False
        if isinstance(stream, pyzstd.SeekableZstdFile):
            # A background seal changes inodes but preserves uncompressed
            # offsets. Validate once, not once per visible page.
            if self._sample(stream) != self.checkpoint:
                return False
            self.sealed = current
            return True
        return current[:6] == self.key[:6] and current.size > self.key.size and self._sample(stream) == self.checkpoint


def _text_chunks(raw: msgspec.Raw):
    for _, text, _ in _string_parts(raw):
        yield text


def _string_parts(raw: msgspec.Raw) -> Iterator[tuple[int, str, memoryview | None]]:
    """Decode a JSON string without widening a whole long body to the
    size of its widest Unicode character.
    """
    view = memoryview(raw)
    start = 1
    while start < len(raw) - 1:
        end = min(start + (128 << 10), len(raw) - 1)
        # Include one byte of lookahead for a split UTF-8 character.
        chunk = bytearray(b'"')
        chunk.extend(view[start : end + 1])
        if b"\\" not in chunk:
            # The JSON parser has checked control characters. A literal
            # span only needs UTF-8 validation. Reuse its exact bytes.
            text, size = codecs.utf_8_decode(view[start:end], "strict", end == len(raw) - 1)
            end = start + size
            yield end, text, view[start:end]
        else:
            if end < len(raw) - 1:
                cut = string_cut(chunk, len(chunk) - 1)
                if cut <= 1:
                    raise msgspec.DecodeError("invalid string boundary")
                end = start + cut - 1
                chunk[cut:] = b'"'
            yield end, msgspec.json.decode(chunk), None
        start = end


def _write_field(body, value, message, *, part=False):
    if isinstance(value, dict):
        body.write(b"{")
        for i, (k, v) in enumerate(value.items()):
            if i:
                body.write(b",")
            body.write(msgspec.json.encode(k) + b":")
            if k == "text" and isinstance(v, msgspec.Raw):
                value[k] = _write_field(body, v, message, part=True)
            elif (
                isinstance(v, msgspec.Raw)
                or k in ("tool_calls", "function")
                or (k == "content" and isinstance(v, list))
            ):
                _write_field(body, v, message)
            else:
                body.write(msgspec.json.encode(v))
        body.write(b"}")
    elif isinstance(value, list):
        body.write(b"[")
        for i, v in enumerate(value):
            if i:
                body.write(b",")
            if isinstance(v, msgspec.Raw):
                value[i] = _write_field(body, v, message, part=True)
            elif value is message.get("content") and not (
                isinstance(v, dict) and isinstance(v.get("text"), msgspec.Raw)
            ):
                body.write(msgspec.json.encode(v))
            else:
                _write_field(body, v, message)
        body.write(b"]")
    elif isinstance(value, msgspec.Raw):
        content = value is message.get("content")
        prefix = leading = ""
        body.write(b'"')
        direct = getattr(message, "canonical", False)
        for _, text, literal in _string_parts(value):
            # Keep one character of lookahead for the normalized stub.
            if (content or part) and len(prefix) < 242:
                # Timeline snippets concatenate parts without a separator.
                if part and not prefix and text[:1].isspace():
                    leading = " "
                trailing = " " if text[-1:].isspace() else ""
                prefix = (" ".join((prefix + text).split()) + trailing)[:242]
            if direct:
                if len(prefix) >= 242 or not (content or part):
                    break
            else:
                body.write(literal if literal is not None else msgspec.json.encode(text)[1:-1])
        if direct:
            # A validated string with only canonical escapes already has
            # its final wire representation. Keep the output chunks bounded.
            view = memoryview(value)[1:-1]
            check_utf8(view)
            for i in range(0, len(view), 128 << 10):
                body.write(view[i : i + (128 << 10)])
        body.write(b'"')
        if content:
            message["content"] = prefix
        if part:
            return leading + prefix
    else:
        body.write(msgspec.json.encode(value))


def _large_body(file, message: dict) -> int:
    """Emit the same object, including field order, as a single JSON encode."""
    with pyzstd.ZstdFile(file, "wb", level_or_option=1) as body:
        _write_field(body, message, message)
        return body.tell()


# Only the fields used by project_episode_timeline. Judge inputs, task
# data, tool schemas and model call diagnostics can dwarf these records.
class _LaneCall(TypedDict, total=False):
    node: object
    time: object
    usage: object


class _LaneTrace(TypedDict, total=False):
    nodes: object
    calls: list[_LaneCall] | None
    timing: object
    agent: object
    errors: object
    is_completed: object
    is_timeout: object
    ok: object
    stop_condition: object
    usage: object
    num_input_tokens: object
    num_output_tokens: object
    reward: object
    rewards: object


class _LaneInput(TypedDict):
    traces: list[_LaneTrace]


def _lane_decode(raw, schema):
    try:
        return msgspec.json.decode(raw, type=schema)
    except msgspec.ValidationError:
        return msgspec.json.decode(raw)  # Preserve irregular legacy fields.


class _LaneNode(TypedDict, total=False):
    # Match generic JSON values, including integer precision and omitted fields.
    parent: object
    timestamp: object


class _Parent(msgspec.Struct):
    parent: int | None = None


def _trace_bounds(count: int, parents) -> tuple[int, int]:
    # The viewer starts a branch at each leaf, even on torn or cyclic traces.
    has_child = bytearray(count)
    for parent in parents:
        if parent is not None and 0 <= parent < count:
            has_child[parent] = 1
    return count, has_child.count(0)


class FramedRecord(dict):
    """Encode fresh annotation metadata around immutable nodes and calls."""

    def __init__(self, record: dict, source: Projection, packed: bool):
        super().__init__(record)
        self.source = source
        self.packed = packed
        self.frames = []
        self.payload_size = source.payload_size
        self.decoded_size = 0

    def chunks(self) -> Iterator[bytes]:
        # Coalesce small fields across traces before crossing the async
        # boundary. Never hold the projection lock across a yield.
        pending = []
        size = 0
        with closing(self.parts()) as parts:
            for part in parts:
                pending.append(part)
                size += len(part)
                if size >= 128 << 10:
                    yield b"".join(pending)
                    pending.clear()
                    size = 0
        if pending:
            yield b"".join(pending)

    def _wrapper(self) -> Iterator[bytes | memoryview]:
        # An encoded JSON string always escapes NUL. Only our raw field
        # markers can split this wrapper, even with arbitrary user text.
        data = msgspec.json.encode(self)
        self.decoded_size = self.payload_size + len(data) - len(self.frames)
        if len(data) < 128 << 10:
            yield from data.split(b"\0")
            return
        # Large tasks and judge requests may dwarf the framed fields.
        view = memoryview(data)
        pos = 0
        while (end := data.find(0, pos)) >= 0:
            yield view[pos:end]
            pos = end + 1
        yield view[pos:]

    def parts(self) -> Iterator[bytes]:
        for prefix, frame in zip(self._wrapper(), (*self.frames, None), strict=True):
            if self.packed:
                yield pyzstd.compress(prefix, 1)
            elif isinstance(prefix, bytes):
                yield prefix
            else:
                for i in range(0, len(prefix), 128 << 10):
                    yield bytes(prefix[i : i + (128 << 10)])
            if frame:
                # A Zstandard stream can concatenate independent frames.
                start, size = frame
                yield from self.source._frame_chunks(start, start + size, self.packed)


def record_tag(key) -> str:
    # Previously loaded tabs may refer to a different set of deferred
    # messages after a restart. Have them refresh the manifest once.
    return hashlib.blake2s(repr(key).encode(), person=b"pages-v2", digest_size=12).hexdigest()


def _pageable(message: dict) -> bool:
    # Irregular legacy messages can be displayed inline even if their
    # contents cannot be reduced to the timeline and tool-call stubs.
    calls = message.get("tool_calls")
    if calls and (not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls)):
        return False
    content = message.get("content")
    return not isinstance(content, list) or all(
        not isinstance(part, dict) or isinstance(part.get("text", ""), str) for part in content
    )


def _wire_info(raw: msgspec.Raw, depth=0):
    # Only dictionary values can be extended by a later annotation.
    # Keep large leaf values (e.g. judge requests) as borrowed JSON.
    if memoryview(raw)[0] != ord("{"):
        return raw
    if len(raw) < 128 << 10 or depth >= 2:
        return msgspec.json.decode(raw)
    fields = msgspec.json.decode(raw, type=dict[str, msgspec.Raw])
    for key, value in fields.items():
        if memoryview(value)[0] == ord("{"):
            fields[key] = _wire_info(value, depth + 1)
    return fields


def _wire_header(data: bytes, frames, info_only: bool) -> dict:
    record = msgspec.json.decode(data, type=dict[str, msgspec.Raw])
    traces = msgspec.json.decode(record["traces"], type=list[dict[str, msgspec.Raw]])
    record["traces"] = traces
    for name in ("id", "bodyTag"):
        if name in record:
            record[name] = msgspec.json.decode(record[name])
    for i, trace in enumerate(traces):
        if "id" in trace:
            trace["id"] = msgspec.json.decode(trace["id"])
        if "info" in trace:
            trace["info"] = _wire_info(trace["info"])
        if not info_only and i not in frames:
            trace["nodes"] = msgspec.json.decode(trace["nodes"])
    return record


class Projection:
    """A compressed manifest and seekable groups of deferred messages.
    The private spool is anonymous and removed on close.
    """

    def node_buffer(self):
        self._nodes = _NodeBuffer()
        return self._nodes

    def __init__(self, stream, key, annotated=False):
        self.annotated = annotated
        self.lock = threading.Lock()
        self.tag = record_tag(key)
        self.file = tempfile.SpooledTemporaryFile(max_size=1 << 20)
        self.reset()
        try:
            record = read_transcript(stream, timeline=True, projection=self)
            self._flush_messages()
        finally:
            self._nodes = None
            self._compressor = None
        self.boundaries = {}
        self.frames = {}
        self.refs = []
        self.payload_size = 0
        self.locations = self._store_traces(record)
        self.manifest = self._store(record)
        self.bounds = None
        self._validation = threading.Lock()
        self._timeline_lock = threading.Lock()
        self._small_timeline = None
        self._timeline_frame = None
        # Many small traces are cheaper to decode together.
        traces = record["traces"]
        self._wire_threshold = max(256 << 10, len(traces) * 4096)
        # The signal menu can seek trainer updates before the cohort table
        # is ready, even for inline records with no per-node offsets.
        ids = [t.get("id") for t in traces] if annotated and len(traces) <= 16 else []
        self.signal_traces = ids if all(isinstance(t, str) and 0 < len(t) <= 1024 for t in ids) else []
        if isinstance(key, RecordKey):
            # Large legacy episodes with inline trainer data have no token
            # locations. Reuse their immutable message spool on append too.
            if self.locations or len(self.offsets) > 1:
                self.source = RecordSource.capture(key, stream)
                if not self.locations and self.source.checkpoint and not self.source.checkpoint.endswith(b"\n"):
                    self.source.checkpoint = None
            else:
                self.source = RecordSource(key, None)

    def _store_traces(self, record) -> list[TokenLocations] | None:
        """Map token offsets and store immutable nodes and calls separately
        from annotation metadata and timeline-only masks and snippets.
        """
        locations = []
        self._inline_bounds = [None] * len(record["traces"])
        paged = len(self.offsets) > 1
        if paged:
            record["bodyTag"] = self.tag
        for i, trace in enumerate(record["traces"]):
            nodes = trace["nodes"]
            buffered = isinstance(nodes, _NodeBuffer)
            if paged:
                self.refs.append(nodes.refs if buffered else array("q", (node.pop("_body", -1) for node in nodes)))
            location = nodes.location if buffered else _take_locations(nodes, TokenLocations())
            # Embedded trainer fields still require the regular streaming decoder.
            if trace.pop("train_annotations", None) is not None or location is None:
                locations = None
            elif locations is not None:
                config = (trace.get("agent") or {}).get("config") or {}
                location.trace = trace.get("id") or ""
                location.model = (config.get("client") or {}).get("renderer_model_name")
                locations.append(location)
            if buffered:
                self.payload_size += nodes.size
                fields = {"nodes": self._save(nodes.body)}
                extras = [self._save(raw) for raw in nodes.extras]
            elif len(nodes) >= 128:
                extras = [self._store(_timeline_parts(nodes))]
                fields = {"nodes": self._store(nodes, payload=True)}
            else:
                # Inline nodes share the manifest with potentially large judge
                # and task data. Keep two counts so links don't inflate it again.
                self._inline_bounds[i] = _trace_bounds(len(nodes), (node["parent"] for node in nodes))
                continue
            if "calls" in trace:
                fields["calls"] = self._store(trace["calls"], payload=True)
            trace.update(dict.fromkeys(fields))
            self.frames[i] = fields, extras
        return locations

    def _save(self, packed):
        return self.file.tell(), self.file.write(packed)

    def _store(self, value, *, payload=False) -> tuple[int, int]:
        raw = msgspec.json.encode(value)
        if payload:
            self.payload_size += len(raw)
        packed = pyzstd.compress(raw, 1)
        del raw
        return self._save(packed)

    def _load(self, frame: tuple[int, int]) -> bytes:
        at, size = frame
        with self.lock:
            self.file.seek(at)
            data = self.file.read(size)
        return pyzstd.decompress(data)

    def __del__(self):
        if frame := getattr(self, "_timeline_frame", None):
            frame[0].close()
        if hasattr(self, "file"):
            self.file.close()

    def reset(self) -> None:
        self.file.seek(0)
        self.file.truncate()
        self.offsets = array("Q", [0])
        self.sizes = array("Q")
        self.body_frames = array("Q")
        self.body_starts = array("H")
        self._pending = bytearray()
        self._nodes = None
        self.inline = 0
        self._compressor = None

    def _flush_messages(self) -> None:
        if self._pending:
            self.file.write(self._compressor.compress(self._pending, self._compressor.FLUSH_FRAME))
            self.offsets.append(self.file.tell())
            self._pending.clear()

    def collect(self, node: dict) -> None:
        message = node.get("message")
        if not message:
            return
        raw = None if isinstance(message, DeferredMessage) else msgspec.json.encode(message)
        nodes = self._nodes
        head = nodes is None or nodes.in_head(message)
        if raw is not None and self.inline + len(raw) <= _INLINE:
            if not self.sizes or head or not _pageable(message):
                self.inline += len(raw)
                return

        if not self.sizes and nodes is not None and nodes.tail is not None:
            # Only rebalance records that already require paging. Reclaim
            # the rest of this agent's still-buffered batch so later agents
            # can open in one request too. Never rewrite encoded batches.
            for old in nodes.pending[nodes.tail :]:
                if (previous := old.get("message")) and _pageable(previous):
                    encoded = msgspec.json.encode(previous)
                    self.inline -= len(encoded)
                    self._defer(old, previous, encoded)
        self._defer(node, message, raw)

    def _defer(self, node, message, raw):
        if raw is not None and self._compressor is None:
            self._compressor = pyzstd.ZstdCompressor(1)
        # Adjacent small messages share a frame. Larger values remain
        # independently streamable, with no extra copy in the group buffer.
        if raw is None or len(self._pending) + len(raw) > _MESSAGE_FRAME:
            self._flush_messages()
        self.body_frames.append(len(self.offsets) - 1)
        self.body_starts.append(len(self._pending))
        if raw is None:
            size = _large_body(self.file, message)
            self.offsets.append(self.file.tell())
        else:
            size = len(raw)
            if size > _MESSAGE_FRAME:
                self.file.write(self._compressor.compress(raw, self._compressor.FLUSH_FRAME))
                self.offsets.append(self.file.tell())
            else:
                self._pending.extend(raw)
        node["deferred"] = True
        node["messageBytes"] = size
        node["_body"] = len(self.sizes)
        self.sizes.append(size)
        stub = {k: message[k] for k in ("role", "tool_call_id") if k in message}
        # Keep the next character too. Whitespace at the right edge of a
        # timeline snippet must survive normalization in the timeline builder.
        stub["content"] = snippet(message, 241)
        if isinstance(calls := message.get("tool_calls"), list) and calls:
            stub["tool_calls"] = [
                {k: call[k] for k in ("id", "tool_call_id") if k in call} if isinstance(call, dict) else {}
                for call in calls
            ]
        node["message"] = stub

    def _bounds(self) -> tuple[tuple[int, int], ...]:
        # Agent navigation needs only the node and branch counts. Trainer
        # sampling already records every parent when available.
        if self.locations and all(t.sampling is not None for t in self.locations):
            return tuple(_trace_bounds(len(t.flags), (s.parent for s in t.sampling)) for t in self.locations)
        bounds = self._inline_bounds.copy()
        for i, (fields, _) in self.frames.items():
            nodes = msgspec.json.decode(self._load(fields["nodes"]), type=list[_Parent])
            bounds[i] = _trace_bounds(len(nodes), (node.parent for node in nodes))
        return tuple(bounds)

    def record(self, timeline: bool = False, *, view: RecordView = "full") -> dict:
        if view == "bounds":
            with self._validation:
                if self.bounds is None:
                    self.bounds = self._bounds()
                return {"bounds": self.bounds}
        # Every caller gets its own copy. Annotation folding mutates it.
        data = self._load(self.manifest)
        if view == "lanes":
            record = _lane_decode(data, _LaneInput)
        elif len(data) >= self._wire_threshold and not timeline and view in ("zstd", "stream", "wire_info"):
            record = _wire_header(data, self.frames, view == "wire_info")
        else:
            record = msgspec.json.decode(data)
        del data
        if view in ("info", "wire_info"):
            return {
                "id": record.get("id"),
                "traces": [{"id": t.get("id"), "info": t.get("info")} for t in record["traces"]],
            }
        if not timeline and view in ("zstd", "stream"):
            if self.payload_size >= (128 << 10 if view == "zstd" else 4 << 20):
                record = FramedRecord(record, self, view == "zstd")
            view = "encoded"
        decode = msgspec.Raw if view == "encoded" and not timeline else msgspec.json.decode
        for i, trace in enumerate(record["traces"]):
            if i in self.frames:
                fields, extra = self.frames[i]
                if isinstance(record, FramedRecord):
                    for key in trace:
                        if key in fields:
                            record.frames.append(fields[key])
                            trace[key] = msgspec.Raw(b"\0")
                    continue
                for key, frame in fields.items():
                    if view == "lanes" and key == "calls":
                        trace[key] = _lane_decode(self._load(frame), list[_LaneCall] | None)
                    elif key != "nodes":
                        trace[key] = decode(self._load(frame))
                if view == "lanes" and not trace.get("calls"):
                    # No model calls means no activity spans or semantic
                    # edges. Only parent links and timestamps affect lanes.
                    trace["nodes"] = msgspec.json.decode(self._load(fields["nodes"]), type=list[_LaneNode])
                    continue
                trace["nodes"] = decode(self._load(fields["nodes"]))
                if timeline:
                    nodes = iter(trace["nodes"])
                    for batch in extra:
                        masks, snippets = msgspec.json.decode(self._load(batch))
                        texts = iter(snippets)
                        for mask in masks:
                            node = next(nodes)
                            node["mask"] = mask
                            if node.get("deferred"):
                                node["message"]["content"] = next(texts)
            elif not timeline:
                for node in trace["nodes"]:
                    del node["mask"]
                    if node.get("deferred"):
                        del node["message"]["content"]
        return record

    def _cached_timeline(self) -> bytes | None:
        if self._timeline_frame is not None:
            frame, size = self._timeline_frame
            try:
                frame.seek(0)
                data = frame.read(size)
                if len(data) == size:
                    return data
            except OSError:
                pass
            self._timeline_frame = None
            with suppress(OSError):
                frame.close()
        return None

    def compact_timeline(self, project, *, zstd=False) -> tuple[bytes, bool]:
        """Share one compact timeline build per immutable transcript."""
        with self._timeline_lock:
            if self._small_timeline is not None:
                return self._small_timeline, False
            packed = self._cached_timeline()
            if packed is None:
                body = msgspec.json.encode(project(self.record(timeline=True, view="lanes"), compact=True))
                if len(body) < 32768:
                    # A sparse timeline can summarize many thousands of
                    # nodes. Reuse it even when compression is unnecessary.
                    self._small_timeline = body
                    return body, False
                packed = pyzstd.compress(body, 1)
                # A full temp directory during rollover must never disturb
                # readers seeking into the original message spool.
                with suppress(OSError):
                    frame = tempfile.SpooledTemporaryFile(max_size=64 << 10)
                    try:
                        if frame.write(packed) == len(packed):
                            frame.flush()
                            self._timeline_frame = frame, len(packed)
                    finally:
                        if self._timeline_frame is None:
                            frame.close()
                if not zstd:
                    return body, False
        return (packed, True) if zstd else (pyzstd.decompress(packed), False)

    def _selection(self, trace: int, indices: list[int]) -> dict[int, int]:
        # Resolve every reference before sending any response headers.
        if not 0 <= trace < len(self.refs):
            raise IndexError(trace)
        refs = {}
        for i in indices:
            if not 0 <= i < len(self.refs[trace]) or (ref := self.refs[trace][i]) < 0:
                raise IndexError(i)
            refs[i] = ref
        return refs

    def messages(self, trace: int, indices: list[int]) -> dict:
        return self._messages(self._selection(trace, indices))

    def message_page(self, trace: int, indices: list[int], *, packed=False) -> bytes | Iterator[bytes] | FramedRecord:
        refs = self._selection(trace, indices)
        if packed and any(self.sizes[ref] >= 128 << 10 for ref in refs.values()):
            # Reuse independent body frames without decompressing and then
            # recompressing them. A short frame can also contain unrequested
            # siblings, so copy only the selected small messages into JSON.
            page = FramedRecord(dict.fromkeys(refs, msgspec.Raw(b"\0")), self, True)
            page.payload_size = 0
            small = {}
            for i, ref in refs.items():
                if self.sizes[ref] <= _MESSAGE_FRAME:
                    small[i] = ref
                else:
                    frame = self.body_frames[ref]
                    start = self.offsets[frame]
                    page.frames.append((start, self.offsets[frame + 1] - start))
                    page.payload_size += self.sizes[ref]
            page.update(self._messages(small))
            return page
        if sum(self.sizes[ref] for ref in refs.values()) > 4 << 20:
            return self._message_chunks(refs)
        return msgspec.json.encode(self._messages(refs))

    def _selection_data(self, refs: dict[int, int], *, streaming=False):
        """Reuse just the most recent short frame for adjacent requests."""
        previous = -1
        data = b""
        for i, ref in refs.items():
            frame = self.body_frames[ref]
            size = self.sizes[ref]
            if streaming and size > _MESSAGE_FRAME:
                yield i, self._frame_chunks(self.offsets[frame], self.offsets[frame + 1])
                continue
            if previous != frame:
                start = self.offsets[frame]
                data = self._load((start, self.offsets[frame + 1] - start))
                previous = frame
            offset = self.body_starts[ref]
            if offset + size > len(data):
                raise EOFError("incomplete message frame")
            yield i, data[offset : offset + size]

    def _messages(self, refs: dict[int, int]) -> dict:
        return {i: msgspec.Raw(data) for i, data in self._selection_data(refs)}

    def _message_chunks(self, refs: dict[int, int]) -> Iterator[bytes]:
        """Bound compressed reads and expanded chunks. Release the spool
        lock before every yield, including when the browser disconnects.
        """
        prefix = b"{"
        with closing(self._selection_data(refs, streaming=True)) as entries:
            for i, data in entries:
                yield prefix + f'"{i}":'.encode()
                prefix = b","
                if isinstance(data, bytes):
                    yield data
                else:
                    yield from data
        yield b"}"

    def _frame_chunks(self, start: int, end: int, packed=False) -> Iterator[bytes]:
        chunk = 512 << 10
        decoder = None if packed else pyzstd.ZstdDecompressor()
        while start < end or (decoder is not None and not decoder.eof):
            raw = b""
            if decoder is None or decoder.needs_input:
                with self.lock:
                    self.file.seek(start)
                    raw = self.file.read(min(chunk, end - start))
                if not raw:
                    raise EOFError("incomplete message frame")
                start += len(raw)
            if decoder is None:
                yield raw
            elif data := decoder.decompress(raw, chunk):
                yield data


# Coalesce cold reads of the same episode. Distinct readers can progress
# concurrently. Never hold the LRU lock across filesystem reads or decoding.
_lock = threading.Lock()
_builds = [threading.Lock() for _ in range(4)]
_cache: dict[RecordKey, Projection] = {}


def cached_projection(key: RecordKey, stream) -> Projection | None:
    with _lock:
        previous = key if key in _cache else next((k for k in reversed(_cache) if k[:2] == key[:2]), None)
        if previous is None:
            return None
        prior = _cache[previous]
    if not prior.source.matches(key, stream):
        return None
    prior.last_used = monotonic_ns()
    return prior


def snapshot(path: Path, line: int, tag: str) -> Projection | None:
    with _lock:
        for key, item in _cache.items():
            if key[:2] == (path, line) and item.tag == tag:
                # Scrolling in a tab keeps its spool hot. Preserve insertion
                # order so an older tab cannot shadow a newer revision.
                item.last_used = monotonic_ns()
                return item
    return None


def record_key(path: Path, line: int, stream) -> RecordKey:
    # Use the actual plain or sealed descriptor, not the path which can be
    # replaced between stat and open.
    st = os.fstat(stream.fileno())
    chunk = Path(stream.name)
    if isinstance(stream, pyzstd.SeekableZstdFile):
        chunk = chunk.with_suffix("")
    return RecordKey(path, line, stream.tell(), chunk, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def projection(path: Path, line: int, stream, annotated=False) -> Projection:
    key = record_key(path, line, stream)
    item = cached_projection(key, stream)
    if item is not None:
        return item
    with _builds[hash(key[:4]) % len(_builds)]:
        item = cached_projection(key, stream)
        if item is None:
            item = Projection(stream, key, annotated)
            with _lock:
                item.last_used = monotonic_ns()
                _cache[key] = item
                if len(_cache) > 8:
                    del _cache[min(_cache, key=lambda k: _cache[k].last_used)]
        return item
