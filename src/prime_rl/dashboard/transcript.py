"""Read the fields displayed in the transcript without materializing training arrays."""

from __future__ import annotations

import re
from contextvars import ContextVar
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np

from prime_rl.dashboard.cache import borrowed_offset, check_utf8

if TYPE_CHECKING:
    from collections.abc import Callable

    from prime_rl.dashboard.projection import Projection, _NodeBuffer


class _Node(msgspec.Struct):
    message: dict | None = None
    timestamp: float | None = None
    parent: int | None = None
    sampled: bool | None = None
    semantic_parents: list | None = None
    token_ids: msgspec.Raw = msgspec.Raw(b"null")
    mask: msgspec.Raw = msgspec.Raw(b"null")


class _LocatedNode(_Node):
    logprobs: msgspec.Raw = msgspec.Raw(b"null")
    is_content: msgspec.Raw = msgspec.Raw(b"null")
    advantages: msgspec.Raw = msgspec.Raw(b"null")
    trainer_logprobs: msgspec.Raw = msgspec.Raw(b"null")
    entropies: msgspec.Raw = msgspec.Raw(b"null")


class _Trace(msgspec.Struct):
    nodes: list[_Node] = []
    id: Any = msgspec.UNSET
    agent: Any = msgspec.UNSET
    calls: Any = msgspec.UNSET
    errors: Any = msgspec.UNSET
    info: Any = msgspec.UNSET
    is_completed: Any = msgspec.UNSET
    is_timeout: Any = msgspec.UNSET
    is_truncated: Any = msgspec.UNSET
    metrics: Any = msgspec.UNSET
    num_branches: Any = msgspec.UNSET
    num_input_tokens: Any = msgspec.UNSET
    num_output_tokens: Any = msgspec.UNSET
    num_total_tokens: Any = msgspec.UNSET
    num_turns: Any = msgspec.UNSET
    ok: Any = msgspec.UNSET
    reward: Any = msgspec.UNSET
    rewards: Any = msgspec.UNSET
    stop_condition: Any = msgspec.UNSET
    task: Any = msgspec.UNSET
    timing: Any = msgspec.UNSET
    tools: Any = msgspec.UNSET
    usage: Any = msgspec.UNSET


class _Episode(msgspec.Struct):
    traces: list[_Trace] = []
    id: Any = msgspec.UNSET
    errors: Any = msgspec.UNSET
    group: Any = msgspec.UNSET
    num_input_tokens: Any = msgspec.UNSET
    num_output_tokens: Any = msgspec.UNSET
    num_total_tokens: Any = msgspec.UNSET
    ok: Any = msgspec.UNSET
    task: Any = msgspec.UNSET


class _Change(msgspec.Struct):
    trace: str
    open: Any = msgspec.UNSET
    dispatch: Any = msgspec.UNSET
    discard: Any = msgspec.UNSET
    nodes: list[_Node] = []
    calls: Any = msgspec.UNSET
    set: Any = msgspec.UNSET
    pending: Any = msgspec.UNSET
    links: Any = msgspec.UNSET


_decode_episode = msgspec.json.Decoder(_Episode).decode
_decode_change = msgspec.json.Decoder(_Change).decode


def _fields(record: msgspec.Struct) -> dict:
    return {key: value for key in record.__struct_fields__ if (value := getattr(record, key)) is not msgspec.UNSET}


def _number_count(raw: msgspec.Raw) -> int | None:
    """A validated flat array of numbers, or None for general JSON.

    On long arrays, signs, digits, decimal points and brackets lie between
    '+' and 'e'. This excludes strings, objects, booleans, and nulls. Check
    separately for nested arrays. Count commas without allocating objects
    for the whole sequence or copying a large input.
    """
    if len(raw) < 3:
        return 0 if bytes(raw) == b"[]" else None
    if len(raw) < 4096:
        data = bytes(raw)
        if data == b"null":
            return 0
        # Skip NumPy setup on short generations. Keep the historical
        # tolerance for whitespace on arrays shorter than 512 bytes.
        allowed = b"0123456789+-.Ee,] \t\r\n" if len(data) < 512 else b"0123456789+-.Ee,]"
        if data[0] != ord("[") or data[1:].translate(None, allowed):
            return None
        commas = data.count(b",")
        return commas + 1 if commas or data[1:-1].strip() else 0
    view = np.frombuffer(raw, dtype=np.uint8)
    if view[0] != 91:
        return None
    # Bound temporary comparison masks even for a multi-million-token node.
    count = 1
    for start in range(1, len(view), 256 << 10):
        block = view[start : start + (256 << 10)]
        if block.min() < 43 or block.max() > 101 or np.any(block == 91):
            return None
        count += int(np.count_nonzero(block == 44))
    return count


def _token_count(raw: msgspec.Raw) -> int:
    # Decoding a few IDs is faster than copying and scanning the array.
    # A valid number beyond the decoder's range is still countable below.
    if len(raw) < 128:
        try:
            return len(msgspec.json.decode(raw) or ())
        except msgspec.DecodeError:
            pass
    # The JSON decoder already validated this field. A flat numeric array
    # with at least two elements has exactly one fewer comma than tokens.
    # Do not allocate a Python int for each token just to get its length.
    if len(raw) >= 512 and (count := _number_count(raw)) is not None:
        return count
    if len(raw) >= 32:
        data = bytes(raw)
        if data.startswith(b"[") and b'"' not in data and b"{" not in data and data.find(b"[", 1) < 0:
            commas = data.count(b",")
            if commas:
                return commas + 1
    return len(msgspec.json.decode(raw) or ())


_BOOL_VALUES = bytes(0 if c in b"f0" else 1 if c in b"t1" else 2 for c in range(256))


def _repeated(view: memoryview, word: bytes) -> bool:
    """Check a constant JSON array in bounded blocks, ignoring its final missing comma."""
    end = len(view) - 1
    if end % len(word) or view[1 : 1 + len(word)] != word:
        return False
    block = word * min(end // len(word), (128 << 10) // len(word))
    for i in range(1, end, len(block)):
        part = bytes(view[i : min(end, i + len(block))])
        if part != block[: len(part)]:
            return False
    return True


def _compact_mask(raw: msgspec.Raw) -> np.ndarray | None:
    """Convert a validated flat JSON mask to one byte per position."""
    if len(raw) < 512:
        return None
    view = memoryview(raw)
    end = len(view) - 1
    if view[0] != ord("[") or view[end] != ord("]"):
        return None
    # The writer often emits constant arrays of millions of entries.
    for value, word in ((True, b"true,"), (False, b"false,"), (True, b"1,"), (False, b"0,")):
        if _repeated(view, word):
            # A read-only, zero-stride view repeats one byte for every position.
            return np.ndarray((end // len(word),), dtype=bool, buffer=b"\x01" if value else b"\x00", strides=(0,))

    # Keep only the initial letter of each boolean or the digits 0/1.
    # Nested structures, quotes or nulls leave a sentinel. Checking the
    # number of commas rejects multi-digit numbers and exponents.
    flags = bytearray()
    count = 1
    for i in range(1, end, 128 << 10):
        chunk = bytes(view[i : min(end, i + (128 << 10))])
        values = chunk.translate(_BOOL_VALUES, b"rueals, \t\r\n")
        if b"\x02" in values:
            return None
        count += chunk.count(b",")
        flags.extend(values)
    return np.frombuffer(flags, dtype=bool) if len(flags) == count else None


def _pack_sampling(raw: msgspec.Raw | bytes) -> tuple[int, int, bytes | None]:
    flags = msgspec.json.decode(raw) or ()
    m, sampled = len(flags), sum(map(bool, flags))
    bits = None if sampled in (0, m) else np.packbits(np.asarray(flags, dtype=bool)).tobytes()
    return m, sampled, bits


# Cache only small copied keys. Borrowed msgspec.Raw objects would keep
# the entire source block alive and prevent the reader from advancing.
_short_sampling = lru_cache(maxsize=128)(_pack_sampling)


class Sampling(msgspec.Struct, array_like=True):
    """Just enough metadata for a trainer update, even one that arrives later."""

    parent: int | None
    length: int
    sampled: int
    bits: bytes | None
    probabilities: int
    position: tuple[int, int] | None

    @classmethod
    def from_node(
        cls, node: _LocatedNode, raw: memoryview, offset: int, mask: np.ndarray | None = None, *, short=False
    ) -> Sampling | None:
        if short and node.logprobs in _ABSENT and node.mask in _ABSENT:
            return cls(node.parent, 0, 0, None, 0, None)
        n = _number_count(node.logprobs)
        if n is None:
            return None
        position = None
        # Short pages always read the original node fields. Only long pages
        # use this offset to distinguish [] from null without sampling logits.
        if n or (not short and bytes(node.logprobs) != b"null"):
            position = _array_span(node.logprobs, np.frombuffer(raw, dtype=np.uint8), offset)
            if position is None:
                return None
        if mask is None:
            m, sampled, bits = _short_sampling(bytes(node.mask)) if len(node.mask) < 512 else _pack_sampling(node.mask)
        elif mask.strides == (0,):
            return cls(node.parent, len(mask), len(mask) if mask[0] else 0, None, n, position)
        else:
            m, sampled = len(mask), int(np.count_nonzero(mask))
            bits = None if sampled in (0, m) else np.packbits(np.asarray(mask, dtype=bool)).tobytes()
        return cls(node.parent, m, sampled, bits, n, position)

    def rank(self, stop: int) -> int:
        """Number of sampled tokens strictly before stop."""
        if stop >= self.length:
            return self.sampled
        if self.bits is None:
            return stop if self.sampled else 0
        whole, partial = divmod(stop, 8)
        prefix = np.frombuffer(self.bits, dtype=np.uint8, count=whole)
        return int(np.bitwise_count(prefix).sum()) + (self.bits[whole] >> (8 - partial)).bit_count()

    def mask(self) -> np.ndarray:
        if self.bits is None:
            return np.broadcast_to(self.sampled > 0, (self.length,))
        return np.unpackbits(np.frombuffer(self.bits, dtype=np.uint8), count=self.length).view(bool)


def _timeline_mask(raw: msgspec.Raw) -> list[bool] | None:
    """The timeline reads only whether a nonempty mask has any sampled position."""
    if len(raw) >= 32:
        data = bytes(raw)
        if data.startswith(b"[") and b'"' not in data:
            if b"true" in data:
                return [True]
            if data.count(b"false") * 6 + 1 == len(data):
                return [False]
    values = msgspec.json.decode(raw)
    return [any(values)] if isinstance(values, list) and values else None


def _array_span(field: msgspec.Raw, source: np.ndarray, offset: int) -> tuple[int, int] | None:
    # msgspec.Raw normally borrows the input. Only seek within a verified
    # subview and fall back to the regular decoder if a field was copied.
    data = np.frombuffer(field, dtype=np.uint8)
    start = borrowed_offset(source, data)
    if start is None:
        return None
    if len(data) < 2 or data[0] != ord("[") or data[-1] != ord("]"):
        return None
    return offset + start, len(data)


def _array_spans(node: _LocatedNode, raw: memoryview, offset: int, *, short=False) -> dict | None:
    """Locate token arrays in long generations without scanning them again.

    msgspec.Raw borrows from the decode buffer. Use only the relative
    position of a verified subview. If it was copied, use whole-node reads.
    """
    source = np.frombuffer(raw, dtype=np.uint8)
    fields = {}
    names = ("token_ids", "mask", "is_content")
    if short:
        # Short generations in large tool results use the ordinary overlay
        # decoder, including empty, null and irregularly sized arrays.
        names += ("logprobs", "advantages", "trainer_logprobs", "entropies")
    for name in names:
        field = getattr(node, name)
        if len(field) == 4 and bytes(field) == b"null":
            fields[name] = None
            continue
        span = _array_span(field, source, offset)
        if span is None:
            return None
        fields[name] = span
    if short:
        # Read in source order. A backward seek replays the zstd frame.
        return dict(sorted(fields.items(), key=lambda item: item[1] or ()))
    return fields


def _prefix(raw: msgspec.Raw, count: int, mask: np.ndarray | None = None) -> bool:
    if not count:
        return False
    if mask is None and len(raw) > 32:
        if memoryview(raw)[:6] == b"[true,":
            return True
        mask = _compact_mask(raw)
    if mask is not None:
        return bool(mask[0] or mask[:count].any())
    values = msgspec.json.decode(raw)
    return isinstance(values, list) and any(values[:count])


_MEDIA = ("image_url", "input_audio", "audio_url", "video_url")
INLINE_MESSAGE_BYTES = 2 << 20
_WIRE_FIELD = 128 << 10
_read_fields = msgspec.json.Decoder(dict[str, msgspec.Raw]).decode
_read_parts = msgspec.json.Decoder(list[msgspec.Raw]).decode


class _WideNode(_LocatedNode):
    message: msgspec.Raw = msgspec.Raw(b"null")


class _LiveNode(_Node):
    message: msgspec.Raw = msgspec.Raw(b"null")


class _LiveParts(_Change):
    nodes: list[msgspec.Raw] = []


_decode_live_node = msgspec.json.Decoder(_LiveNode).decode
_decode_parts = msgspec.json.Decoder(_LiveParts).decode


def _part(raw: msgspec.Raw, borrow=False):
    if memoryview(raw)[0] != ord("{"):
        return raw if borrow and memoryview(raw)[0] == ord('"') else msgspec.json.decode(raw)
    fields = {}
    for name, value in _read_fields(raw).items():
        if name not in _MEDIA:
            if borrow and name == "text" and memoryview(value)[0] == ord('"'):
                fields[name] = value
            else:
                fields[name] = msgspec.json.decode(value)
            continue
        # Raw validates the JSON escapes, but not the UTF-8. Validate
        # discarded media without retaining a copy of its decoded text.
        check_utf8(memoryview(value))
    return fields


class DeferredMessage(dict):
    """Large string values borrow the source buffer until Projection.collect."""

    canonical = False


def _compact(fields, size):
    # A missing entry (duplicate key), escaped key or extra whitespace
    # would leave source bytes unaccounted for. Keep the ordinary decoder
    # in those cases so a hidden invalid value still rejects the page.
    return size == 1 + sum(4 + len(k.encode()) + len(v) for k, v in fields.items())


def _canonical_strings(raw: msgspec.Raw) -> bool:
    # Only Unicode and slash escapes can shrink a re-encoded string.
    # Include the preceding byte to catch split escapes.
    view = memoryview(raw)
    for start in range(0, len(view), _BLOCK):
        part = bytes(view[max(0, start - 1) : start + _BLOCK])
        if b"\\" in part and ((b"u" in part and b"\\u" in part) or (b"/" in part and b"\\/" in part)):
            return False
    return True


def _wide_message(raw: msgspec.Raw, *, wire=False, paged=False) -> dict | None:
    """Discard media before decoding, and defer oversized text to the spool."""
    if len(raw) < (_WIRE_FIELD if wire else INLINE_MESSAGE_BYTES):
        return msgspec.json.decode(raw, type=dict | None)
    # Even if every character is a Unicode escape, the string cannot fit inline.
    # Large live pages already have a spool. Their text never needs to
    # fit an inline preview, even when every character is an escape.
    limit = _WIRE_FIELD if wire else 6 * INLINE_MESSAGE_BYTES + 2
    # A very large unescaped body already streams as literal spans.
    canonical = paged and (len(raw) <= limit or b"\\" in bytes(memoryview(raw)[:_BLOCK])) and _canonical_strings(raw)
    if canonical:
        limit = INLINE_MESSAGE_BYTES + 2
    deferred = False

    def field(key, value):
        nonlocal deferred
        if (
            key in ("content", "reasoning_content", "reasoning", "arguments")
            and len(value) > limit
            and memoryview(value)[0] == ord('"')
        ):
            deferred = True
            return value
        return msgspec.json.decode(value)

    def call(value, nested=False):
        if len(value) <= limit or memoryview(value)[0] != ord("{"):
            return msgspec.json.decode(value)
        fields = _read_fields(value)
        if canonical and not _compact(fields, len(value)):
            return msgspec.json.decode(value)
        return {k: call(v, True) if k == "function" and not nested else field(k, v) for k, v in fields.items()}

    fields = _read_fields(raw)
    if wire:
        if not _compact(fields, len(raw)):
            return msgspec.json.decode(raw, type=dict | None)
        # Preserve full validation of media, multipart and tool arguments.
        result = {key: field(key, value) for key, value in fields.items()}
        return DeferredMessage(result) if deferred else result

    result = {}
    for key, value in fields.items():
        if key == "content" and memoryview(value)[0] == ord("["):
            parts = _read_parts(value)
            # Keep arrays of tiny parts on the bulk encoder.
            borrow = len(value) > limit and any(len(part) > 8192 for part in parts)
            parts = [_part(part, borrow and len(part) > 8192) for part in parts]
            if borrow:
                # A large array can consist entirely of discarded media.
                # Count only retained strings when deciding whether to spool.
                texts = (part.get("text") if isinstance(part, dict) else part for part in parts)
                if sum(len(t) - 2 for t in texts if isinstance(t, msgspec.Raw)) > limit:
                    deferred = True
                else:
                    for i, part in enumerate(parts):
                        if isinstance(part, msgspec.Raw):
                            parts[i] = msgspec.json.decode(part)
                        elif isinstance(part, dict) and isinstance(part.get("text"), msgspec.Raw):
                            part["text"] = msgspec.json.decode(part["text"])
            result[key] = parts
        elif key == "tool_calls" and len(value) > limit and memoryview(value)[0] == ord("["):
            result[key] = [call(part) for part in _read_parts(value)]
        else:
            result[key] = field(key, value)
    if deferred:
        result = DeferredMessage(result)
        result.canonical = canonical
    return result


_ABSENT = (msgspec.Raw(b"null"), msgspec.Raw(b"[]"))


def _unannotated(node) -> bool:
    return node.trainer_logprobs in _ABSENT and node.advantages in _ABSENT and node.entropies in _ABSENT


def _node(node: _Node, timeline: bool, mask: np.ndarray | None = None, *, wire=False) -> dict:
    message = node.message
    if isinstance(message, msgspec.Raw):
        message = _wide_message(message, wire=wire, paged=isinstance(node, _WideNode))
    item = {
        "message": message,
        "timestamp": node.timestamp,
        "parent": node.parent,
        "sampled": node.sampled,
        "semantic_parents": node.semantic_parents,
    }
    short = None
    if timeline:
        if mask is None and isinstance(node, _LocatedNode) and len(node.mask) < 512:
            # The timeline considers every position. Reuse a short decoded
            # mask for coverage, which stops at the last recorded token.
            try:
                values = msgspec.json.decode(node.mask)
            except msgspec.DecodeError:
                item["mask"] = _timeline_mask(node.mask)
            else:
                short = values if isinstance(values, list) else ()
                item["mask"] = [any(short)] if short else None
        else:
            item["mask"] = _timeline_mask(node.mask) if mask is None else [bool(mask[0] or mask.any())]
    n = item["token_count"] = _token_count(node.token_ids)
    if isinstance(node, _LocatedNode) and _unannotated(node):
        if short is None:
            sampled = _prefix(node.mask, n, mask)
        elif n >= len(short):
            sampled = bool(short and item["mask"][0])
        else:
            sampled = any(short[:n])
        content = sampled if node.mask == node.is_content else _prefix(node.is_content, n)
        item["_bits"] = int(sampled) | (2 if content else 0)
    # Non-text parts are displayed and copied as [type]. Don't duplicate
    # the image/audio payload in every observer of a multimodal trace.
    content = (item["message"] or {}).get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                for key in _MEDIA:
                    part.pop(key, None)
    return item


def decode_transcript(raw: bytes, *, timeline: bool = False) -> dict:
    rec = _fields(_decode_episode(raw))
    traces = [_fields(trace) for trace in rec["traces"]]
    for trace in traces:
        trace["nodes"] = [_node(node, timeline) for node in trace["nodes"]]
    rec["traces"] = traces
    return rec


def locate_live_message(part: msgspec.Raw, row: bytes, *, wire=False) -> tuple[dict, tuple[int, msgspec.Raw] | None]:
    """Capture the same message the full live decoder would use."""
    wide = len(part) > 6 * INLINE_MESSAGE_BYTES
    if not wide:
        # Fast path for a small prompt before a large token vector. The
        # first literal key must own the decoded value. Earlier duplicates
        # (including escaped spellings) need full typed validation.
        key = b'"message"'
        first = row.find(key, 0, 8192)
        if first < 0 or row.count(b'"nodes"', 0, first) != 1 or row.find(b"\\u", 0, first) >= 0:
            return decode_live_node(part), None
        if not wire:
            # Skip the longer prefix search on a plain text body.
            probe = min(len(row) // 2, 1 << 20)
            if row.count(b",", probe, probe + 128) < 2 or row.find(b'"token_ids":[', first, 1 << 20) < 0:
                return decode_live_node(part), None
    item = _decode_live_node(part)
    message = item.message
    start = borrowed_offset(np.frombuffer(row, dtype=np.uint8), np.frombuffer(message, dtype=np.uint8))
    if start is None or (not wide and start != first + len(key) + 1):
        return decode_live_node(part), None
    if not wide and len(message) >= INLINE_MESSAGE_BYTES:
        # Keep a large string in its source buffer while measuring a
        # paged HTTP response. A regular snapshot needs a decoded value.
        return (_node(item, False, wire=True) if wire else decode_live_node(part)), None
    # The checksum includes this prefix. Longer padding and escaped
    # field names keep the normal whole-row read.
    prefix = row[max(0, start - 64) : start]
    located = (start, message) if prefix.rstrip().removesuffix(b":").rstrip().endswith(b'"message"') else None
    return _node(item, False), located


def decode_live_message(raw: msgspec.Raw) -> dict:
    return _node(_LiveNode(message=raw), False)


def decode_live_node(raw: msgspec.Raw, *, wide=True, wire=False) -> dict:
    threshold = 6 * INLINE_MESSAGE_BYTES
    if wire and _WIRE_FIELD < len(raw) <= threshold and _compact(_read_fields(raw), len(raw)):
        return _node(_decode_live_node(raw), False, wire=True)
    decoder = _decode_live_node if wide and len(raw) > threshold else _decode_node
    return _node(decoder(raw), False)


def decode_live_change(raw: bytes, *, raw_nodes: bool = False, wire=False) -> dict:
    if raw_nodes:
        return _fields(_decode_parts(raw))
    # Only previously committed rows include the terminating newline.
    if wire and len(raw) > _WIRE_FIELD and _compact(_read_fields(raw), len(raw) - 1):
        parts = _decode_parts(raw)
        if len(parts.nodes) == 1:
            return _fields(parts)
    delta = _fields(_decode_change(raw))
    delta["nodes"] = [_node(node, False) for node in delta["nodes"]]
    return delta


# The writer uses compact JSON. Large records consist mostly of training
# arrays in nodes. Let msgspec validate and project a node at a time, so a
# record can be much bigger than the dashboard's memory budget.
_BLOCK = 128 << 10
transcript_progress: ContextVar[Callable[[], None] | None] = ContextVar("transcript_progress", default=None)
_MARKS = re.compile(rb'["{}\[\]]')
# A key character can occupy six bytes as a JSON Unicode escape.
_KEY_BYTES = 2 + 6 * len("traces")
_SPACE = re.compile(rb"[ \t\r]*")


def _escaped(data: bytes | bytearray, pos: int) -> bool:
    """An odd number of backslashes escapes a quote."""
    start = pos
    while start and data[start - 1] == ord("\\"):
        start -= 1
        if pos - start == 8:
            # Skip complete pairs in bulk on very long literal runs.
            while pos >= 4096 and data.endswith(b"\\" * 4096, 0, pos):
                pos -= 4096
            tail = data[max(0, pos - 4096) : pos]
            return bool((len(tail) - len(tail.rstrip(b"\\"))) % 2)
    return bool((pos - start) % 2)


def string_cut(data: bytes | bytearray, stop: int) -> int:
    """Leave any split UTF-8 character or JSON escape for the next chunk."""
    if stop <= 0:
        return 0
    while stop > 0 and data[stop] & 0xC0 == 0x80:
        stop -= 1
    # A partial Unicode escape occupies up to five bytes. A preceding
    # high surrogate must travel with the low half of its UTF-16 pair.
    escape = data.rfind(b"\\u", max(0, stop - 5), stop)
    if escape >= 0:
        stop = escape
    stop -= _escaped(data, stop)
    if stop >= 6 and data[stop - 6 : stop - 3].lower() == b"\\ud" and data[stop - 3] in b"89abAB":
        stop -= 6
        # An escaped backslash can itself look like the start of an escape.
        stop -= _escaped(data, stop)
    return stop


def _header_marks(data: bytearray, start: int):
    # Most of a large prompt may contain no structural characters.
    while start < len(data):
        end = min(start + (64 << 10), len(data))
        if end - start < 16384 or any(data.find(c, start, end) >= 0 for c in b'"{}[]'):
            yield from _MARKS.finditer(data, start, end)
        start = end


class _Header:
    """Recognize only arrays at traces[*].nodes. Other fields, including
    nested 'nodes' keys, remain in the header for normal typed decoding.
    """

    def __init__(self):
        self.data = bytearray()
        self.depth = 0
        self.quoted = None
        self.key = None
        self.traces = False
        self.seen = 0

    def add(self, data: bytearray, start: int, index: int) -> int | None:
        header = self.data
        offset = len(header)
        header.extend(memoryview(data)[start:])
        # Most headers end in the potentially very long calls array.
        # Skip lexical work until another plausible nodes key appears.
        # A previous nodes marker isn't a new key. Only a split key may
        # require looking back into an already scanned prefix.
        check = max(self.seen if self.quoted is None else self.quoted, offset - _KEY_BYTES)
        if self.key != "nodes" and (
            header.find(b'"', check) < 0 or (header.find(b'"nodes"', check) < 0 and header.find(b"\\u00", check) < 0)
        ):
            return None
        for mark in _header_marks(header, self.seen):
            pos = mark.start()
            c = header[pos]
            if c == ord('"'):
                if self.quoted is None:
                    self.quoted = pos
                elif not _escaped(header, pos):
                    self.key = None
                    if self.depth in (1, 3) and pos - self.quoted < _KEY_BYTES:
                        raw = header[self.quoted : pos + 1]
                        if raw in (b'"nodes"', b'"traces"') or b"\\" in raw:
                            self.key = msgspec.json.decode(raw)
                    self.quoted = None
            elif self.quoted is None:
                if c == ord("["):
                    if self.depth == 1:
                        self.traces = self.key == "traces"
                    elif self.depth == 3 and self.traces and self.key == "nodes":
                        break
                elif c == ord("]") and self.depth == 2:
                    self.traces = False
                self.depth += 1 if c in (ord("["), ord("{")) else -1
                self.key = None
        else:
            self.seen = len(header)
            return None
        del header[pos:]
        # A one-element array preserves type checking for malformed scalar
        # nodes fields. Decoding also preserves the last of duplicate keys.
        header.extend(f"[{index}]".encode())
        self.seen = len(header)
        self.key = None
        return start + pos - offset + 1


class _TraceRef(_Trace):
    train_annotations: Any = msgspec.UNSET
    nodes: tuple[int] | msgspec.UnsetType = msgspec.UNSET


class _EpisodeRef(_Episode):
    traces: list[_TraceRef] = []


_decode_header = msgspec.json.Decoder(_EpisodeRef).decode
_decode_node = msgspec.json.Decoder(_Node).decode
_locate_small = msgspec.json.Decoder(_LocatedNode).decode
_locate_wide = msgspec.json.Decoder(_WideNode).decode


def _locate_node(raw):
    return _locate_small(raw) if len(raw) < INLINE_MESSAGE_BYTES else _locate_wide(raw)


_VALUE_MARKS = re.compile(rb'["\[\],]')
_NODE_END = re.compile(rb"}[ \t\r]*(?:\]|,[ \t\r]*\{)")


class _Record:
    """Unconsumed bytes of a single JSONL record."""

    def __init__(self, stream, first: bytes, decode_node, collect, node_buffer=None):
        self.node_buffer = node_buffer
        self.decode_node = decode_node
        self.collect = collect
        self.stream = stream
        self.data = bytearray(first)
        self.base = stream.tell() - len(first)
        self.done = first.endswith(b"\n")

    def advance(self, consumed: int) -> None:
        if check := transcript_progress.get():
            check()
        del self.data[:consumed]
        self.base += consumed
        if self.collect is None:
            # A summary scan continues at the next line on this same stream.
            block = self.stream.readline(_BLOCK)
            self.done = not block or block.endswith(b"\n")
            self.data.extend(block)
            return
        # Direct transcript reads do not need the next row. A block read
        # is much faster than repeated 8 KiB readline calls on seekable zstd.
        block = self.stream.read(_BLOCK)
        newline = block.find(b"\n")
        self.done = not block or newline >= 0
        self.data.extend(block if newline < 0 else block[: newline + 1])

    def boundary(self, start: int, siblings: list[int] | None = None) -> int:
        """Find the matching brace if nested objects or message text
        contain too many apparent node boundaries for speculative decoding.
        """
        data = self.data
        pos, depth, quoted, escape = start, 0, 0, False
        while True:
            end = min(pos + (32 << 10), len(data))
            if data.find(b"{", pos, end) < 0 and data.find(b"}", pos, end) < 0:
                # In valid JSON, a backslash can only occur inside a string.
                # Only quotes after the last escape affect the next fragment.
                tail = data[pos + escape : end]
                after = tail.rfind(b"\\") + 1
                if after:
                    quoted = 1
                    after += _escaped(tail, after)
                if tail.find(b'"', after) >= 0:
                    quoted ^= tail.count(b'"', after) % 2
                escape = after > len(tail)
            else:
                # Eliminate escaped quotes, keeping all offsets intact.
                fragment = data[pos:end]
                if escape:
                    fragment[0] = 0
                fragment = fragment.replace(b"\\\\", b"  ").replace(b'\\"', b"  ")
                escape = fragment[-1] == ord("\\")
                chars = np.frombuffer(fragment, dtype=np.uint8)
                # The parity of preceding unescaped quotes tells us which
                # braces are structural, including across chunk boundaries.
                quotes = np.flatnonzero(chars == ord('"'))
                braces = np.flatnonzero((chars == ord("{")) | (chars == ord("}")))
                braces = braces[quotes.searchsorted(braces) % 2 == quoted]
                quoted ^= len(quotes) % 2
                if len(braces):
                    levels = depth + np.cumsum(np.where(chars[braces] == ord("{"), 1, -1))
                    match = np.flatnonzero(levels == 0)
                    if len(match):
                        if siblings is not None:
                            # The same block may contain many more siblings.
                            # Keep their candidate closing braces in pop order.
                            siblings.extend((braces[match[:0:-1]] + pos).tolist())
                        return pos + int(braces[match[0]]) + 1
                    depth = int(levels[-1])
            if end < len(data):
                pos = end
                continue
            if self.done:
                raise msgspec.DecodeError("incomplete node")
            pos = len(data)
            self.advance(0)

    def nonspace(self, start: int) -> int:
        while True:
            pos = _SPACE.match(self.data, start).end()
            if pos < len(self.data):
                return pos
            if self.done:
                raise msgspec.DecodeError("incomplete node array")
            self.advance(0)
            start = pos

    def legacy_value(self, start: int) -> int:
        """Summaries accept arbitrary node values. Keep only the current
        value in memory and leave the stream positioned on the same row.
        """
        data = self.data
        depth = 0
        quoted = False
        pos = start
        while True:
            for match in _VALUE_MARKS.finditer(data, pos):
                i = match.start()
                c = data[i]
                if c == ord('"'):
                    if not _escaped(data, i):
                        quoted = not quoted
                elif not quoted:
                    if c == ord("["):
                        depth += 1
                    elif depth == 0:
                        self.decode_node(memoryview(data)[start:i])
                        return i
                    elif c == ord("]"):
                        depth -= 1
            if self.done:
                raise msgspec.DecodeError("incomplete node")
            pos = len(data)
            self.advance(0)

    def nodes(self, start: int) -> tuple[list | _NodeBuffer, int]:
        """Validate each node before passing its borrowed slice to the collector."""
        data = self.data
        nodes = self.node_buffer() if self.node_buffer else []
        siblings = []
        separator = b'},{"'
        start = self.nonspace(start)
        if data[start] == ord("]"):
            return nodes, start + 1
        while True:
            if start >= _BLOCK and not self.done:
                self.advance(start)
                siblings.clear()
                start = 0

            if data[start] != ord("{"):
                if self.collect is not None:
                    raise msgspec.DecodeError("expected node object")
                siblings.clear()
                pos = self.legacy_value(start)
                if data[pos] == ord("]"):
                    return nodes, pos + 1
                start = self.nonspace(pos + 1)
                continue

            # Guess the end from common JSON separators. Nested objects can
            # use them too, so the whole slice must decode as a single node.
            guessed = not siblings
            end = data.find(separator, start) if guessed else siblings.pop()
            if end < 0 and separator == b'},{"':
                end = data.find(b'}, {"', start)
                if end >= 0:
                    separator = b'}, {"'
            if end < 0 and not self.done and len(data) - start < 8 * _BLOCK:
                # Tool results can span several reads. Avoid extra lookahead
                # on alternate separators or at the end of a short node array.
                limit = _BLOCK if self.collect is None or _NODE_END.search(data, start) else 8 * _BLOCK
                while end < 0 and not self.done and len(data) - start < limit:
                    # Include a separator that straddles the previous edge.
                    resume = max(0, len(data) - start - len(separator) + 1)
                    self.advance(start)
                    start = 0
                    end = data.find(separator, resume)
            if end >= 0:
                try:
                    node = self.decode_node(memoryview(data)[start : end + 1])
                except msgspec.DecodeError:
                    end = -1
                    siblings.clear()
            if end < 0:
                guessed = False
                end = self.boundary(start, siblings) - 1
                node = self.decode_node(memoryview(data)[start : end + 1])
            if self.collect is not None:
                nodes.append(self.collect(node, self.base + start, memoryview(data)[start : end + 1]))
            del node  # Release Raw views before growing the buffer.
            if guessed:
                start = end + len(separator) - 2  # The next opening brace.
                continue
            pos = self.nonspace(end + 1)
            if data[pos] == ord("]"):
                return nodes, pos + 1
            if data[pos] != ord(","):
                raise msgspec.DecodeError("expected node delimiter")
            start = self.nonspace(pos + 1)

    def discard_nodes(self, start: int) -> int:
        """Validate whole blocks of compact nodes before looking for individual boundaries."""
        data = self.data
        while True:
            while not self.done and len(data) - start < 4 * _BLOCK:
                self.advance(start - 1)
                start = 1
            cut = data.rfind(b"},{", start)
            if cut < start:
                # Avoid one decoder call per primitive for legacy arrays.
                # Require a nonempty value on each side of the cut.
                cut = data.rfind(b"],", start, len(data) - 1)
                if cut < start:
                    cut = data.rfind(b",", start + 1, len(data) - 1) - 1
                if cut < start or data[cut] in b" \t\r," or data[cut + 2] in b" \t\r,]":
                    break
            # A delimiter in a nested value or escaped text cannot stand
            # in for a top-level comma in a complete valid array.
            data[cut + 1] = ord("]")
            try:
                self.decode_node(memoryview(data)[start - 1 : cut + 2])
            except msgspec.DecodeError:
                data[cut + 1] = ord(",")
                break
            data[cut + 1] = ord("[")
            start = cut + 2
        return self.nodes(start)[1]

    def header(self) -> tuple[bytearray, list]:
        header = _Header()
        arrays = []
        pos = 0
        while True:
            start = header.add(self.data, pos, len(arrays))
            if start is None:
                if self.done:
                    break
                self.advance(len(self.data))
                pos = 0
                continue
            if self.collect is None:
                pos = self.discard_nodes(start)
            else:
                nodes, pos = self.nodes(start)
                arrays.append(nodes.finish() if self.node_buffer else nodes)

        return header.data, arrays

    def read(self, decode_header) -> dict:
        header, arrays = self.header()
        rec = _fields(decode_header(header))
        traces = [_fields(t) for t in rec["traces"]]
        for trace in traces:
            trace["nodes"] = arrays[trace["nodes"][0]] if "nodes" in trace else []
        rec["traces"] = traces
        return rec


_validate_node = msgspec.json.Decoder(msgspec.Raw).decode


def summary_header(stream, first: bytes) -> bytes | bytearray | None:
    """Validate node arrays in batches, returning just the episode header.

    A malformed row ending in a newline is a permanent error (None). An
    unfinished row returns empty bytes so the summary reader retries it.
    """
    reader = _Record(stream, first, _validate_node, None)
    try:
        header, _ = reader.header()
        return header
    except (msgspec.DecodeError, UnicodeDecodeError):
        while not reader.done:
            reader.advance(len(reader.data))
        return None if reader.data.endswith(b"\n") else b""


def read_nodes(stream, decode_node, collect, decode_header, *, node_buffer=None):
    """Consume a large record node by node. Return its original bytes for
    the regular decoder when small. The collector must not retain views
    into the input buffer. A node buffer may consume and compress a
    long array in batches before the enclosing record is complete.
    """
    first = stream.readline(_BLOCK)
    if len(first) < _BLOCK or first.endswith(b"\n"):
        return first
    return _Record(stream, first, decode_node, collect, node_buffer).read(decode_header)


def read_transcript(stream, *, timeline: bool = False, projection: Projection | None = None) -> dict:
    # A request may have queued behind a different projection build.
    if check := transcript_progress.get():
        check()

    def collect(node, offset, raw):
        mask = _compact_mask(node.mask) if projection is not None else None
        item = _node(node, timeline, mask)
        if projection is not None:
            if (bits := item.pop("_bits", None)) is not None:
                short = item["token_count"] < 4096
                sample = Sampling.from_node(node, raw, offset, mask, short=short) if projection.annotated else None
                ranges = _array_spans(node, raw, offset, short=short) if not short or len(raw) > 256 << 10 else None
                item["_location"] = offset, len(raw), bits, sample, ranges
            projection.collect(item)
        return item

    data = read_nodes(
        stream,
        _locate_node if projection else _decode_node,
        collect,
        _decode_header,
        node_buffer=projection.node_buffer if projection and timeline else None,
    )
    if isinstance(data, dict):
        if projection is None:
            for trace in data["traces"]:
                trace.pop("train_annotations", None)
        return data
    record = decode_transcript(data, timeline=timeline)
    if projection is not None:
        projection.reset()
        for trace in record["traces"]:
            for node in trace["nodes"]:
                projection.collect(node)
    return record
