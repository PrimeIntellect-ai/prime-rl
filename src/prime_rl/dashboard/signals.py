"""On-demand token overlays. A menu needs coverage, not a multi-million-token response."""

from __future__ import annotations

import io
import tempfile
import threading
from array import array
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import msgspec
import numpy as np
import pyzstd

from prime_rl.dashboard import transcript
from prime_rl.dashboard.branches import BranchPaths
from prime_rl.monitors.file.traces.chunks import open_chunk
from prime_rl.monitors.file.traces.update import STREAM_FIELDS

try:
    import orjson
except ImportError:
    orjson = None


_NULL = msgspec.Raw(b"null")
_EMPTY = np.empty(0, dtype=np.float64)
PAGE_TOKENS = 2048
_COLUMN_VALUES = 32768
_TOKEN_READ_LOCKS = [threading.Lock() for _ in range(32)]


def _mask(raw: msgspec.Raw) -> np.ndarray:
    mask = transcript._compact_mask(raw)
    if mask is not None:
        return mask
    return np.asarray(msgspec.json.decode(raw) or (), dtype=bool)


SIGNAL_FIELDS = {
    "advantage": ("advantages",),
    "entropy": ("entropies",),
    "mismatch_kl": ("logprobs", "trainer_logprobs"),
    "stable_mask": ("logprobs", "trainer_logprobs"),
    "mask": ("mask",),
    "is_content": ("is_content",),
}


def _short_decimals(values: np.ndarray) -> list[float | None]:
    if orjson is None or values.dtype != np.float32 or len(values) < 64 or values.ndim != 1:
        return [float(str(v)) for v in values]
    # NumPy mode emits shortest float32 round trips without widening to
    # float64 first. Limit the temporary JSON even on full episode requests.
    result = []
    for start in range(0, len(values), _COLUMN_VALUES):
        part = np.require(values[start : start + _COLUMN_VALUES], requirements=("C", "A"))
        result.extend(msgspec.json.decode(orjson.dumps(part, option=orjson.OPT_SERIALIZE_NUMPY)))
    return result


def float_values(values: np.ndarray) -> list[float | None]:
    """Shortest float32 round trips. Stream masks and quantized logits often repeat."""
    if values.dtype != np.float32:
        if values.dtype.kind != "f" or np.isfinite(values).all():
            return values.tolist()  # Inline JSON values retain their original number types.
    elif len(values) > 512 and len(np.unique(values[:4096])) < min(4096, len(values)) // 4:
        # Deduplicate bit patterns so positive and negative zero stay distinct.
        unique, positions = np.unique(values.view(np.uint32), return_inverse=True)
        if len(unique) < len(values) // 2:
            table = np.array([float(str(v)) if np.isfinite(v) else None for v in unique.view(np.float32)], dtype=object)
            return table[positions].tolist()
    result = _short_decimals(values)
    for i in np.flatnonzero(~np.isfinite(values)):
        result[i] = None
    return result


def _credit(raw: msgspec.Raw, *, nullable=False) -> list | np.ndarray:
    """Pack a large array of JSON floats without materializing all tokens as Python objects.
    Decode bounded groups with the same JSON parser to keep exact rounding.
    """
    view = memoryview(raw)
    if len(raw) < 64 << 10 or view[0] != ord("["):
        return msgspec.json.decode(raw)
    # A complete branch can receive the same JSON float at every token.
    width = bytes(view[:65]).find(b",")
    if width > 0 and view[1] in b"-0123456789" and transcript._repeated(view, bytes(view[1 : width + 1])):
        word = bytes(view[1:width])
        number = msgspec.json.decode(word)
        if type(number) is float and word.strip() == word:
            return np.broadcast_to(number, ((len(raw) - 1) // width,))
    numeric = transcript._number_count(raw) is not None
    if not numeric and not nullable:
        return msgspec.json.decode(raw)

    values = array("d")
    for block in _array_blocks(lambda at, n: bytes(view[at : at + n]), len(view)):
        data = msgspec.json.decode(block)
        if numeric:
            # At most one point and one exponent per JSON number. Either
            # count by itself can prove there are no integers to keep exact.
            chars = np.frombuffer(block, dtype=np.uint8)
            if np.count_nonzero(chars == ord(".")) == len(data) or (
                np.count_nonzero(chars == ord("e")) + np.count_nonzero(chars == ord("E")) == len(data)
            ):
                values.fromlist(data)
                continue
        if not set(map(type, data)) <= ({float, type(None)} if nullable else {float}):
            del values, data
            return msgspec.json.decode(raw)
        # Legacy branch streams use null at unsampled positions. NaN
        # preserves their mask and falls back to a previous complete span.
        values.frombytes(memoryview(np.fromiter(data, dtype=np.float64, count=len(data))).cast("B"))
    return np.frombuffer(values, dtype=np.float64)


def packed_update(raw: bytes | bytearray) -> dict:
    """Legacy streams and token_advantages can contain large inline arrays."""
    if len(raw) < 64 << 10 or b'"branches"' not in raw:
        return msgspec.json.decode(raw)
    try:
        fields = msgspec.json.decode(raw, type=dict[str, msgspec.Raw])
        branches = msgspec.json.decode(fields.pop("branches"), type=list[dict[str, msgspec.Raw]])
    except (msgspec.DecodeError, KeyError):
        return msgspec.json.decode(raw)

    def unpack(name, value):
        if name == "token_advantages":
            return _credit(value)
        if name in STREAM_FIELDS:
            return _credit(value, nullable=True)
        return msgspec.json.decode(value)

    row = {k: msgspec.json.decode(v) for k, v in fields.items()}
    row["branches"] = [{k: unpack(k, v) for k, v in branch.items()} for branch in branches]
    return row


class _Node(msgspec.Struct):
    parent: int | None = None
    token_ids: msgspec.Raw = _NULL
    mask: msgspec.Raw = _NULL
    is_content: msgspec.Raw = _NULL
    advantages: msgspec.Raw = _NULL
    trainer_logprobs: msgspec.Raw = _NULL
    entropies: msgspec.Raw = _NULL
    logprobs: msgspec.Raw = _NULL


class _Trace(msgspec.Struct):
    id: str | None = None
    agent: dict | None = None
    train_annotations: dict | None = None
    nodes: list[_Node] = []


class _Episode(msgspec.Struct):
    traces: list[_Trace] = []


class _TraceRef(_Trace):
    nodes: tuple[int] | msgspec.UnsetType = msgspec.UNSET


class _EpisodeRef(_Episode):
    traces: list[_TraceRef] = []


_decode = msgspec.json.Decoder(_Episode).decode
_read_header = msgspec.json.Decoder(_EpisodeRef).decode
_read_node = msgspec.json.Decoder(_Node).decode
_FIELDS = ("token_ids", "mask", "is_content", "logprobs", *STREAM_FIELDS)


@dataclass(frozen=True, slots=True)
class BinaryValues:
    """A validated range of float32 values in an annotation chunk."""

    directory: Path
    chunk: int
    offset: int
    count: int
    missing: Callable[[], None] | None = field(default=None, compare=False, repr=False)

    def __len__(self):
        return self.count


class _Readers:
    """A few read-ahead windows cover interleaved trainer streams."""

    def __init__(self):
        self.files = {}

    def close(self):
        for f in self.files.values():
            f.close()

    def read(self, values: BinaryValues, start: int, count: int) -> np.ndarray | None:
        stream = self.files.pop(values, None)
        if stream is None:
            if len(self.files) == 6:
                self.files.pop(next(iter(self.files))).close()
            stream = io.BufferedReader(open_chunk(values.directory, values.chunk, ".bin"), buffer_size=256 << 10)
        self.files[values] = stream
        at = values.offset + start * 4
        if stream.tell() != at:
            stream.seek(at)
        data = np.empty(count, dtype=np.float32)
        view = memoryview(data).cast("B")
        for i in range(0, len(view), 256 << 10):
            piece = view[i : i + (256 << 10)]
            if stream.readinto(piece) != len(piece):
                return None
        return data


@dataclass(slots=True)
class _Candidate:
    values: BinaryValues | list | np.ndarray
    start: int
    previous: object


@dataclass(slots=True)
class _Streams:
    """The mask and lengths needed to project branch updates onto one node."""

    parent: int | None
    tokens: int
    sampled: int
    content: bool
    probabilities: int | None = None
    mask: np.ndarray | None = None
    at: tuple[int, int] | None = None
    direct: bool = False
    fields: dict | None = None
    replacements: dict = field(default_factory=dict)

    @classmethod
    def read(cls, node: _Node, store) -> _Streams:
        mask = _mask(node.mask)
        tokens = transcript._token_count(node.token_ids)
        sampled = int(np.count_nonzero(mask))
        direct = not transcript._unannotated(node)
        same = node.mask == node.is_content
        content = bool(np.any((mask if same else _mask(node.is_content))[:tokens]))
        # Keep only the fields needed to map branch streams. Raw fields are
        # views into the reader's buffer and must not outlive this node.
        fields = {name: memoryview(getattr(node, name)) for name in _FIELDS}
        if tokens > 2 * _JSON_VALUES:
            for name, raw in fields.items():
                if len(raw) > 256 << 10 and raw[0] == ord("["):
                    if same and name == "is_content":
                        fields[name] = fields["mask"]
                    else:
                        fields[name] = _Column.store_json(store, raw, mask if name == "mask" else None)
        return cls(node.parent, tokens, sampled, content, mask=mask, at=store(fields), direct=direct)

    def resolve(self, readers: _Readers) -> None:
        """Try branch assignments newest first. An incomplete stream or
        a nonfinite sampled value leaves the previous assignment intact.
        """
        for name, candidate in list(self.replacements.items()):
            while isinstance(candidate, _Candidate):
                data, start = candidate.values, candidate.start
                if isinstance(data, BinaryValues):
                    try:
                        part = readers.read(data, start, self.tokens)
                    except (OSError, EOFError, pyzstd.SeekableFormatError, pyzstd.ZstdError):
                        part = None
                    if part is None and data.missing:
                        data.missing()
                else:
                    part = data[start : start + self.tokens]
                if isinstance(part, np.ndarray):
                    size = min(len(part), len(self.mask))
                    values = part[:size] if self.sampled == len(self.mask) else part[:size][self.mask[:size]]
                    if len(values) and np.isfinite(values).all():
                        candidate = values
                        break
                elif part is not None:
                    values = [x for x, keep in zip(part, self.mask) if keep]
                    if values and None not in values:
                        candidate = values
                        break
                candidate = candidate.previous
            if candidate is None:
                del self.replacements[name]
            elif isinstance(candidate, float) and self.sampled < 256:
                # Avoid the cost of a broadcast array on short nodes.
                self.replacements[name] = [candidate] * self.sampled
            else:
                self.replacements[name] = candidate

    def values(self, name: str) -> np.ndarray:
        if name in self.replacements:
            data = self.replacements[name]
            if isinstance(data, np.ndarray):
                return data
            if isinstance(data, (int, float)):
                return np.broadcast_to(float(data), (self.sampled,))
        elif self.fields is None:
            return _EMPTY
        else:
            raw = self.fields[name]
            if isinstance(raw, _Column):
                return raw.numbers()
            data = msgspec.json.decode(raw) or ()
        return np.asarray(data, dtype=np.float64)

    def store_overrides(self, store) -> tuple[int, int]:
        # Plain binary fields distinguish float32 from list updates. Decoding
        # msgpack.Ext with msgspec 0.21.1 retains a bytes object per field.
        out = {}
        for name, data in self.replacements.items():
            count = self.sampled
            if isinstance(data, np.ndarray) and data.dtype == np.float64 and data.strides == (0,) and len(data):
                count, data = len(data), float(data[0])
            if isinstance(data, np.ndarray):
                if (
                    self.tokens > PAGE_TOKENS
                    and len(data) > 2 * _COLUMN_VALUES
                    and data.dtype in (np.float32, np.float64)
                ):
                    # A visible token page should never unpack all three
                    # trainer streams just to read one small contiguous span.
                    blocks = [
                        store({"values": data[start : start + _COLUMN_VALUES].tobytes()})
                        for start in range(0, len(data), _COLUMN_VALUES)
                    ]
                    data = {"blocks": blocks, "dtype": data.dtype.str, "count": len(data)}
                else:
                    data = {"f64": data.tobytes()} if data.dtype == np.float64 else data.tobytes()
            elif isinstance(data, (int, float)):
                # Keep the JSON spelling so integers outside MessagePack range survive.
                data = {"constant": msgspec.json.encode(data), "count": count}
            out[name] = data
        return store(out)


def _has(stream) -> bool:
    return stream is not None and len(stream) > 0


def _project(nodes: list[_Streams], updates: list[dict]) -> None:
    """Mirror fold_trace_updates on packed float32 spans. A later branch
    overwrites a node only if every sampled position is covered.
    """
    if not updates:
        return
    paths = BranchPaths(n.parent for n in nodes)
    for update in updates:
        info = update.get("info") or {}
        branches = update.get("branches") or []
        advantage = info.get("advantage")
        if isinstance(advantage, (int, float)) and not any(
            _has(b.get("advantages")) or _has(b.get("token_advantages")) for b in branches
        ):
            credited = info.get("advantage_branches")
            indices = range(len(nodes)) if credited is None else paths.union(credited)
            for i in indices:
                n = nodes[i]
                if n.sampled:
                    n.replacements["advantages"] = advantage
        seen = set()
        for b in sorted(branches, key=lambda item: item.get("index", -1)):
            index = b.get("index")
            credit = b.get("token_advantages")
            if not _has(credit) or not isinstance(index, int) or not 0 <= index < len(paths):
                continue
            pos = 0
            for i in paths.path(index, seen):
                n = nodes[i]
                if n.sampled:
                    n.replacements["advantages"] = credit[pos : pos + n.sampled]
                    pos += n.sampled
        for b in branches:
            index = b.get("index")
            if not isinstance(index, int) or not 0 <= index < len(paths):
                continue
            path = None
            for name in STREAM_FIELDS:
                data = b.get(name)
                if not _has(data):
                    continue
                if path is None:
                    path = paths.path(index)
                pos = 0
                for i in path:
                    n = nodes[i]
                    end = pos + n.tokens
                    if end > len(data):
                        break
                    if n.sampled:
                        n.replacements[name] = _Candidate(data, pos, n.replacements.get(name))
                    pos = end


def _decimal(value) -> float:
    return float(str(value)) if isinstance(value, np.float32) else float(value)


def _candidates(delta: np.ndarray, extra: float = 0) -> np.ndarray:
    # exp(d)-d-1 is convex, but evaluating it in floating point need not
    # preserve the order of almost equal values. Retain the neighborhood
    # of each extreme for the browser, including all close-to-zero ties.
    lo, hi = float(delta.min()), float(delta.max())
    margin = extra + 1e-6 * max(1, abs(lo), abs(hi))
    return (delta >= hi - margin) | (delta <= lo + margin)


def _decimal_deltas(t, p, candidates):
    selected = t[candidates]
    if len(selected) > 32:
        unique, idx = np.unique(selected, return_inverse=True)
        short = np.asarray(_short_decimals(unique))[idx]
    else:
        short = np.asarray([float(str(v)) for v in selected])
    return short - p[candidates]


def _extreme_deltas(trainer: np.ndarray, logprobs: np.ndarray) -> np.ndarray | None:
    good = np.isfinite(trainer)
    good &= np.isfinite(logprobs)
    if np.all(good):
        t, p = trainer, logprobs
    elif np.any(good):
        t, p = trainer[good], logprobs[good]
    else:
        return None
    del good
    step = 65536
    delta = np.subtract(t, p, dtype=np.float64)
    if t.dtype == np.float32:
        # Binary trainer values are displayed as short float32 decimals.
        # Converting to decimal moves a value by less than an ulp. Only
        # candidates within two ulps of either extreme can affect the scale.
        margin = 2 * max(1.0, float(np.max(np.abs(t)))) * np.finfo(np.float32).eps
        candidates = _candidates(delta, float(margin))
        # Keep np.unique's whole-array choice of sign for mixed +0 and -0.
        if len(t) <= step or (np.any(t.view(np.uint32) == 0) and np.any(t.view(np.uint32) == 1 << 31)):
            delta = _decimal_deltas(t, p, candidates)
        else:
            # The global extremes are known. Compact into the same buffer so
            # even a million ties need only a small inverse table at a time.
            end = 0
            for start in range(0, len(t), step):
                block = slice(start, start + step)
                values = _decimal_deltas(t[block], p[block], candidates[block])
                delta[end : end + len(values)] = values
                end += len(values)
            delta = delta[:end]
    if len(delta) > step:
        # Repeated values need no sort or candidate mask. Compare the
        # bits so mixed positive and negative zeros still use np.unique.
        words = delta.view(np.uint64)
        if words.min() == words.max():
            return delta[:1].copy()
    return np.unique(delta[_candidates(delta)])


def _peak(values: np.ndarray, lengths, *, absolute=False):
    if not len(values):
        return 0.0, False
    span = values[:1] if values.strides == (0,) else values
    finite = np.isfinite(span)
    peak = np.max(np.abs(span) if absolute else span, where=finite, initial=0)
    return _decimal(peak), len(values) in lengths and finite.any()


def _overlap(trainer, inference, lengths, mask) -> bool:
    if not len(trainer) or not len(inference) or len(trainer) not in lengths or len(inference) not in lengths:
        return False
    # Compare in sampled space when either field is sparse, without
    # expanding both streams into token-sized masks.
    left, right = np.isfinite(trainer), np.isfinite(inference)
    if len(left) != len(right):
        if len(left) > len(right):
            left, right = right, left
        right = right[: len(mask)][mask]
    left &= right
    return bool(left.any())


def _combined(deltas: list[np.ndarray]) -> list | np.ndarray:
    if not deltas:
        return []
    if len(deltas) == 1:
        values = deltas[0]
    else:
        values = np.concatenate(deltas)
        values = np.unique(values[_candidates(values)])
    # Keep a dense array for large near-ties. Only the browser evaluating
    # Math.exp can resolve the maximum at floating-point precision.
    if len(values) > 4096 and np.isfinite(values).all():
        return values
    return values.tolist()


def _coverage(nodes, eps: float, read_logits=None) -> dict:
    """Per-node menu bits. Use a witness for the menu only. Colors always
    use the maximum over the entire trace, computed in complete().
    """
    max_adv, max_entropy, annotated = 0.0, 0.0, 0
    deltas = []
    flags = []
    mismatch = deferred = False
    for n in nodes:
        mask = n.mask[: n.tokens]
        sampled = n.sampled if len(mask) == len(n.mask) else np.count_nonzero(mask)
        lengths = n.tokens, sampled
        # Inline arrays can be very long. Release each before opening the
        # next, except for the two logit streams that must be compared.
        a = n.values("advantages")
        bits = 32 if len(a) else 0
        advantage, has_adv = _peak(a, lengths, absolute=True)
        del a
        entropy, has_entropy = _peak(n.values("entropies"), lengths)
        max_adv = max(max_adv, advantage)
        max_entropy = max(max_entropy, entropy)
        t = n.values("trainer_logprobs")
        if not len(t):
            p = ()
        elif read_logits is None:
            p = n.values("logprobs")
        elif len(t) == n.probabilities and not mismatch:
            p = read_logits(len(flags))
        else:
            # The projected array was verified to contain only numbers.
            # Its length suffices for alignment. Once a nonzero KL is
            # certain, only the Mismatch overlay needs the exact maximum.
            p = np.broadcast_to(0.0, (n.probabilities,))
            deferred |= len(t) == len(p)
        annotated += bool(len(t))
        if len(t) and len(t) == len(p) and not mismatch:
            bounds = _extreme_deltas(t, p)
            if bounds is not None:
                deltas.append(bounds)
                mismatch = read_logits is not None and bool(np.any(np.abs(bounds) > 1e-5))
        if n.tokens:
            if sampled:
                bits |= 1
            if n.content:
                bits |= 2
            if has_adv:
                bits |= 4
            if has_entropy:
                bits |= 8
            if _overlap(t, p, lengths, mask):
                bits |= 16
        flags.append(bits)
        del t, p, mask
    return {
        **({"deferred": True} if deferred else {}),
        "flags": flags,
        "annotated": annotated,
        "maxAbsAdv": max_adv,
        "maxEntropy": max_entropy,
        "deltas": _combined(deltas),
        "eps": eps if annotated else 0.1,
    }


def _array_blocks(read, size: int):
    """Read a long array at complete value boundaries. Keep both outer brackets
    from the source so a truncated final block is detected.
    """
    carry = b""
    for start in range(0, size, 128 << 10):
        block = read(start, min(128 << 10, size - start))
        stop = start + len(block)
        if stop == size:
            yield carry + block
            return
        cut = block.rfind(b",")
        if cut < 0 or b'"' in block or block.find(b"[", 0 if start else 1) >= 0 or b"{" in block:
            # The remaining legacy values may themselves contain commas.
            yield carry + block + read(stop, size - stop)
            return
        yield carry + block[:cut] + b"]"
        carry = b"[" + block[cut + 1 :]


def _array_cuts(read, at: int, size: int, first: int | None = None, through: int | None = None, previous=None):
    """Locate complete pages of a validated, flat JSON array in bounded reads."""
    # Resume at a whole page. Never modify a published index while a
    # concurrent request is using it or a short read could abort this scan.
    cuts = array("Q", previous) if previous is not None else array("Q", [at + 1])
    begin = cuts[-1] if previous is not None else at
    skip = PAGE_TOKENS - 1
    raw, window, commas = None, at, 0
    for pos in range(begin, at + size, 128 << 10):
        block = read(pos, min(128 << 10, at + size - pos))
        if b'"' in block or b"{" in block or block.find(b"[", 1 if pos == at else 0) >= 0:
            return None, block if len(block) == size else None, at, 0
        separators = np.flatnonzero(np.frombuffer(block, dtype=np.uint8) == ord(","))
        cuts.extend((pos + 1 + separators[skip::PAGE_TOKENS]).tolist())
        skip = (skip - len(separators)) % PAGE_TOKENS
        commas += len(separators)
        # Retain the requested window to avoid a second seek on most pages.
        if raw is None and first is not None and first < len(cuts):
            raw, window = block, pos
        if through is not None and through < len(cuts) and pos + len(block) < at + size:
            return cuts, raw, window, commas
    cuts.append(at + size)
    return cuts, raw, window, commas


_JSON_PAGES = 4
_JSON_VALUES = _JSON_PAGES * PAGE_TOKENS


class _Column:
    """A paged token field. Raw JSON preserves number types, nulls and
    sparse stream alignment. Binary trainer fields reuse the last block.
    """

    def __init__(self, read, data):
        self.read = read
        self.blocks = data["blocks"]
        self.count = data["count"]
        self.ranks = data.get("ranks")
        self.dtype = np.dtype(data["dtype"]) if "dtype" in data else None
        self.width = _COLUMN_VALUES if self.dtype else _JSON_VALUES
        self.current = None

    @staticmethod
    def store_json(write, view: memoryview, mask: np.ndarray | None = None):
        cuts, _, _, commas = _array_cuts(lambda pos, n: bytes(view[pos : pos + n]), 0, len(view))
        if cuts is None or commas < _JSON_VALUES:
            return view
        blocks = []
        previous = None
        for i in range(0, len(cuts) - 1, _JSON_PAGES):
            stop = cuts[min(i + _JSON_PAGES, len(cuts) - 1)] - 1
            part = b"".join((b"[", view[cuts[i] : stop], b"]"))
            blocks.append(blocks[-1] if part == previous else write({"json": part}))
            previous = part
        data = {"blocks": blocks, "count": commas + 1}
        if mask is not None:
            ranks = [0]
            for i in range(0, len(mask), _JSON_VALUES):
                ranks.append(ranks[-1] + int(np.count_nonzero(mask[i : i + _JSON_VALUES])))
            data["ranks"] = ranks
        return data

    def __len__(self):
        return self.count

    def raws(self):
        for at in self.blocks:
            yield self.read(at)["json"]

    def numbers(self) -> np.ndarray:
        out = np.empty(self.count, dtype=np.float64)
        for i, raw in enumerate(self.raws()):
            out[i * _JSON_VALUES : (i + 1) * _JSON_VALUES] = msgspec.json.decode(raw)
        return out

    def __getitem__(self, span: slice) -> list | np.ndarray:
        start, stop, stride = span.indices(self.count)
        if stride != 1:
            raise ValueError("expected a contiguous token range")
        result = [] if self.dtype is None else np.empty(max(0, stop - start), dtype=self.dtype)
        cursor = start
        while cursor < stop:
            block, offset = divmod(cursor, self.width)
            size = min(self.width - offset, stop - cursor)
            if self.dtype is None:
                values = msgspec.json.decode(self.read(self.blocks[block])["json"])
                result.extend(values[offset : offset + size])
            else:
                if block != self.current:
                    self.values = np.frombuffer(self.read(self.blocks[block])["values"], dtype=self.dtype)
                    self.current = block
                result[cursor - start : cursor - start + size] = self.values[offset : offset + size]
            cursor += size
        return result

    def rank(self, stop: int) -> int:
        if stop >= self.count:
            return self.ranks[-1]
        block, extra = divmod(stop, _JSON_VALUES)
        return self.ranks[block] + sum(map(bool, self[stop - extra : stop]))


class _Archive:
    def __init__(self):
        self.lock = threading.Lock()
        self.storage = tempfile.SpooledTemporaryFile(max_size=4 << 20)
        self.traces = []

    def __del__(self):
        if hasattr(self, "storage"):
            self.storage.close()

    def _store(self, data: dict) -> tuple[int, int]:
        at = self.storage.seek(0, 2)
        try:
            encoded = msgspec.msgpack.encode(data)
        except OverflowError:
            # Legacy JSON streams may contain integers beyond MessagePack's
            # 64-bit range. Preserve their spelling instead of rounding.
            for name in STREAM_FIELDS:
                if isinstance(data.get(name), list):
                    data[name] = {"json": msgspec.json.encode(data[name])}
            encoded = msgspec.msgpack.encode(data)
        size = self.storage.write(pyzstd.compress(encoded, 1))
        return at, size

    def _read(self, location: tuple[int, int]) -> dict:
        at, size = location
        with self.lock:
            self.storage.seek(at)
            data = self.storage.read(size)
        return msgspec.msgpack.decode(pyzstd.decompress(data))

    def _fields(self, location: tuple[int, int], *, trainer=False) -> dict:
        fields = self._read(location)
        for name, data in fields.items():
            if trainer and isinstance(data, bytes):
                fields[name] = np.frombuffer(data, dtype=np.float32)
            elif isinstance(data, dict):
                if "blocks" in data:
                    fields[name] = _Column(self._read, data)
                elif "json" in data:
                    fields[name] = msgspec.json.decode(data["json"])
                elif "constant" in data:
                    fields[name] = np.broadcast_to(msgspec.json.decode(data["constant"]), (data["count"],))
                else:
                    fields[name] = np.frombuffer(data["f64"], dtype=np.float64)
        return fields

    def _finish(self, nodes: list[_Streams], locations, sampling=None):
        # Read inference logits for normalization only where a trainer
        # stream can use them. Unannotated nodes need just the mask bits.
        with closing(_Readers()) as readers:
            for i, node in enumerate(nodes):
                if sampling is not None:
                    node.mask = sampling[i].mask()
                node.resolve(readers)
                if node.at is not None and (node.direct or "trainer_logprobs" in node.replacements):
                    node.fields = self._fields(node.at)
                    for name in ("token_ids", "mask", "is_content"):
                        del node.fields[name]
                yield node
                extra = node.store_overrides(self._store) if node.replacements else None
                if sampling is None:
                    locations.append((node.at, extra, node.tokens))
                elif extra:
                    locations[i] = extra
                # Release all arrays before resolving the next node.
                node.mask = node.fields = None
                node.replacements.clear()

    def ids(self, trace: int, path: list[int], *, split: bool = False):
        for raw in self.raw_ids(trace, path, split=split):
            yield msgspec.json.decode(raw) or []

    def complete(self, trace: int) -> dict:
        return self.traces[trace]


class SignalIndex(_Archive):
    """Private token pages for the selected episode. The file spills out
    of RAM at 4 MiB and is removed by the OS when the index is released.
    """

    def __init__(self, raw, updates, eps: float, fallback_model: str | None = None, *, batched=False) -> None:
        super().__init__()
        self.locations = []
        self.models = []
        self.has_ids = []
        stream = io.BytesIO(raw) if isinstance(raw, bytes) else raw
        record = transcript.read_nodes(stream, _read_node, self._collect, _read_header)
        if isinstance(record, bytes):
            traces = [
                {**msgspec.structs.asdict(trace), "nodes": [self._collect(n) for n in trace.nodes]}
                for trace in _decode(record).traces
            ]
        else:
            traces = record["traces"]
        if batched:
            with updates(trace["id"] or "" for trace in traces) as read:
                self._build(traces, read, eps, fallback_model)
        else:
            self._build(traces, updates, eps, fallback_model)

    def _build(self, traces, updates, eps, fallback_model):
        for trace in traces:
            nodes = trace["nodes"]
            changes = updates(trace["id"] or "")
            _project(nodes, changes)
            changed = bool(changes)
            del changes
            self.has_ids.append(any(n.tokens for n in nodes))
            locations = []
            coverage = _coverage(self._finish(nodes, locations), eps)
            if not changed or not coverage["annotated"]:
                existing = trace["train_annotations"] or {}
                coverage["annotated"] = existing.get("nodes", 1) if trace["train_annotations"] is not None else 0
                coverage["eps"] = existing.get("eps", 0.1)
            self.traces.append(coverage)
            config = (trace["agent"] or {}).get("config") or {}
            self.models.append((config.get("client") or {}).get("renderer_model_name") or fallback_model)
            self.locations.append(locations)
            nodes.clear()

    def _collect(self, node: _Node, offset=None, raw=None) -> _Streams:
        return _Streams.read(node, self._store)

    def token_count(self, trace: int, i: int) -> int:
        return self.locations[trace][i][2]

    def id_ranges(self, trace, spans):
        for i, start, stop in spans:
            at, _, _ = self.locations[trace][i]
            raw = self._fields(at)["token_ids"]
            yield (raw if isinstance(raw, _Column) else msgspec.json.decode(raw))[start:stop]

    def raw_ids(self, trace: int, path: list[int], *, split: bool = False):
        """Visit each recorded ID once, preserving the viewer's branch order."""
        for i in path:
            at, _, _ = self.locations[trace][i]
            raw = self._fields(at)["token_ids"]
            if isinstance(raw, _Column):
                if split:
                    yield from raw.raws()
                else:
                    yield b"[" + b",".join(block[1:-1] for block in raw.raws()) + b"]"
            elif split and len(raw) > 256 << 10 and raw.startswith(b"["):
                yield from _array_blocks(lambda start, n, source=raw: source[start : start + n], len(raw))
            else:
                yield raw
            del raw  # Release this array before unpacking the next node.

    def pages(self, trace, parts, signal):
        for index, part in parts:
            yield self.page(trace, index, signal, part)

    def page(self, trace: int, index: int, signal: str, part: int = 0) -> dict:
        if not 0 <= trace < len(self.locations) or not 0 <= index < len(self.locations[trace]):
            raise IndexError((trace, index))
        at, extra, count = self.locations[trace][index]
        start = part * PAGE_TOKENS
        if not 0 <= start < max(1, count):
            raise IndexError(part)
        packed = self._fields(at)
        if extra and signal not in ("mask", "is_content"):
            packed.update(self._fields(extra, trainer=True))
        return _slice(packed, count, start, signal)


def _slice(packed, count, start, signal):
    stop = min(start + PAGE_TOKENS, count)
    mask = packed["mask"] if isinstance(packed["mask"], _Column) else msgspec.json.decode(packed["mask"])
    out = {"mask": mask[start:stop] if mask is not None and count > PAGE_TOKENS else mask}
    ranks = None
    for name in {"token_ids", *SIGNAL_FIELDS[signal]} - {"mask"}:
        encoded = packed[name]
        values = encoded if isinstance(encoded, (list, _Column, np.ndarray)) else msgspec.json.decode(encoded)
        if count > PAGE_TOKENS and values is not None:
            if name in ("token_ids", "is_content") or len(values) == count:
                values = values[start:stop]
            else:
                # Sparse streams align only with sampled positions. A
                # mismatch must remain unavailable even in a short page.
                if ranks is None:
                    if isinstance(mask, _Column):
                        rank, total = mask.rank(start), mask.rank(count)
                    else:
                        rank = sum(map(bool, (mask or [])[:start]))
                        total = sum(map(bool, (mask or [])[:count]))
                    ranks = (rank, rank + sum(map(bool, out["mask"] or [])), total)
                a, b, total = ranks
                values = values[a:b] if len(values) == total else None
        out[name] = float_values(values) if isinstance(values, np.ndarray) else values
    return out


class LocatedSignals(_Archive):
    """Reuse transcript coverage and offsets. The trainer only needs
    sampling metadata to map its streams onto nodes. Defer reading the
    original arrays until a visible page or the full KL scale needs them.
    """

    def __init__(self, locations, source, fallback_model, boundaries=None):
        super().__init__()
        self.locations = locations
        self.boundaries = boundaries if boundaries is not None else {}
        self.extras = {}
        self._windows = {}
        self.scale_lock = threading.Lock()
        self.source = source
        self.models = [t.model or fallback_model for t in locations]
        self.has_ids = [any(t.positions[2::3]) for t in locations]
        self.traces = [
            {"flags": t.flags, "annotated": 0, "maxAbsAdv": 0.0, "maxEntropy": 0.0, "deltas": [], "eps": 0.1}
            for t in locations
        ]

    @staticmethod
    def _fetch(stream, at, size):
        if stream.tell() != at:
            stream.seek(at)
        data = stream.read(size)
        if len(data) != size:
            raise EOFError("incomplete token array")
        return data

    def _remember(self, at, data):
        with self.lock:
            if len(self._windows) >= 6:
                self._windows.pop(next(iter(self._windows)))
            self._windows[at, len(data)] = data

    def _window(self, stream, lo, length):
        # Only immutable sealed chunks, after source validation, can share
        # raw pages between requests. Keep at most six 256 KiB windows.
        if length > 256 << 10 or not isinstance(stream, pyzstd.SeekableZstdFile):
            return self._fetch(stream, lo, length)
        with _TOKEN_READ_LOCKS[hash((id(self), lo)) % len(_TOKEN_READ_LOCKS)]:
            with self.lock:
                for (start, size), data in self._windows.items():
                    if start <= lo and lo + length <= start + size:
                        return data[lo - start : lo - start + length]
            data = self._fetch(stream, lo, length)
            self._remember(lo, data)
            return data

    def _logits(self, stream, position):
        at, size = position
        if size <= 256 << 10:
            return np.frombuffer(array("d", msgspec.json.decode(self._fetch(stream, at, size))), dtype=np.float64)
        values = array("d")
        for block in _array_blocks(lambda start, n: self._fetch(stream, at + start, n), size):
            values.fromlist(msgspec.json.decode(block))
        return np.frombuffer(values, dtype=np.float64)

    def annotate(self, trace: int, updates, eps: float):
        loc = self.locations[trace]
        nodes = [
            _Streams(
                sample.parent, self.token_count(trace, i), sample.sampled, bool(loc.flags[i] & 2), sample.probabilities
            )
            for i, sample in enumerate(loc.sampling)
        ]
        _project(nodes, updates)
        extras = {}
        with self.source() as stream:
            self.traces[trace] = _coverage(
                self._finish(nodes, extras, loc.sampling), eps, lambda i: self._logits(stream, loc.sampling[i].position)
            )
        self.extras[trace] = extras

    def complete(self, trace: int) -> dict:
        result = self.traces[trace]
        if not result.get("deferred"):
            return result
        with self.scale_lock:
            result = self.traces[trace]
            if not result.get("deferred"):
                return result
            loc = self.locations[trace]
            deltas = []
            with self.source() as stream:
                for i, ref in self.extras[trace].items():
                    data = self._fields(ref, trainer=True).get("trainer_logprobs")
                    if data is None:
                        continue
                    if isinstance(data, _Column):
                        data = data[:]
                    t = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=np.float64)
                    if len(t) and len(t) == loc.sampling[i].probabilities:
                        bounds = _extreme_deltas(t, self._logits(stream, loc.sampling[i].position))
                        if bounds is not None:
                            deltas.append(bounds)
            full = {**result, "deltas": _combined(deltas)}
            del full["deferred"]
            self.traces[trace] = full
            return full

    def token_count(self, trace: int, i: int) -> int:
        return self.locations[trace].positions[3 * i + 2]

    def id_ranges(self, trace, spans):
        loc = self.locations[trace]
        with self.source() as stream:
            for i, start, stop in spans:
                if i in loc.ranges:
                    yield self._range(stream, loc.ranges[i]["token_ids"], start, stop)
                else:
                    at, size = loc.positions[3 * i : 3 * i + 2]
                    node = _read_node(self._fetch(stream, at, size))
                    yield msgspec.json.decode(node.token_ids)[start:stop]

    def raw_ids(self, trace, path, *, split=False):
        loc = self.locations[trace]
        with self.source() as stream:
            for i in path:
                if i in loc.ranges:
                    position = loc.ranges[i]["token_ids"]
                    if position is None:
                        yield _NULL
                        continue
                    at, size = position
                    if split and size > 256 << 10:
                        yield from _array_blocks(lambda start, n, base=at: self._fetch(stream, base + start, n), size)
                    else:
                        yield self._window(stream, at, size)
                else:
                    at, size = loc.positions[3 * i : 3 * i + 2]
                    node = _read_node(self._fetch(stream, at, size))
                    yield node.token_ids

    def _range(self, stream, position, start, stop, windows=None, ahead=0):
        if position is None:
            return None
        at, size = position
        first = start // PAGE_TOKENS
        required = (stop + PAGE_TOKENS - 1) // PAGE_TOKENS
        cuts = self.boundaries.get(at)
        raw = None
        window = at
        if cuts is None or (required >= len(cuts) and cuts[-1] < at + size):
            # Annotation snapshots of the same immutable episode share source
            # offsets. Only one reader should scan a large array on a miss.
            with _TOKEN_READ_LOCKS[hash((id(self.boundaries), at)) % len(_TOKEN_READ_LOCKS)]:
                cuts = self.boundaries.get(at)
                if cuts is None or (required >= len(cuts) and cuts[-1] < at + size):
                    # A huge generation can be opened before scanning all
                    # of its token IDs, masks and inference probabilities.
                    through = required + ahead if size > 1 << 20 else None
                    cuts, raw, window, _ = _array_cuts(
                        lambda pos, n: self._fetch(stream, pos, n), at, size, first, through, cuts
                    )
                    if cuts is not None:
                        self.boundaries[at] = cuts
                        if through is not None and raw is not None and isinstance(stream, pyzstd.SeekableZstdFile):
                            self._remember(window, raw)
                    else:
                        self.boundaries.pop(at, None)
            if cuts is None:
                return msgspec.json.decode(raw if raw is not None else self._fetch(stream, at, size))[start:stop]
        # A sampled page can straddle two 2048-value blocks.
        end = min(required, len(cuts) - 1)
        if first >= end or start >= stop:
            return []
        lo, hi = cuts[first], cuts[end] - 1
        if windows is not None and at in windows:
            window, raw = windows[at]
        if raw is None or lo < window or hi > window + len(raw):
            # A backward seek into a sealed frame decodes its prefix again.
            # Retain a short lookahead per field for this node and request.
            length = hi - lo
            if ahead:
                last = cuts[min(end + ahead, len(cuts) - 1)] - 1
                length = max(length, min(256 << 10, last - lo))
            raw, window = self._window(stream, lo, length), lo
        if windows is not None and len(raw) <= 256 << 10:
            windows[at] = window, raw
        data = raw[lo - window : hi - window]
        base = first * PAGE_TOKENS
        return msgspec.json.decode(b"[" + data + b"]")[start - base : stop - base]

    def _long_page(self, stream, loc, i, signal, updates, count, start, windows, ahead):
        stop = min(start + PAGE_TOKENS, count)
        result = {
            name: self._range(stream, position, start, stop, windows, ahead)
            for name, position in loc.ranges[i].items()
            if name != "is_content" or signal == "is_content"
        }
        if signal in ("mask", "is_content"):
            return result
        sample = loc.sampling[i]
        for name in SIGNAL_FIELDS[signal]:
            values = updates.get(name)
            n = sample.probabilities if name == "logprobs" else len(values) if values is not None else None
            if n == count:
                lo, hi = start, stop
            elif n == sample.rank(count):
                lo, hi = sample.rank(start), sample.rank(stop)
            else:
                result[name] = None
                continue
            if name == "logprobs":
                result[name] = self._range(stream, sample.position, lo, hi, windows, ahead)
            elif isinstance(values, (np.ndarray, _Column)):
                result[name] = float_values(values[lo:hi])
            else:
                result[name] = values[lo:hi]
        return result

    def pages(self, trace, parts, signal):
        loc = self.locations[trace]
        with self.source() as stream:
            current = None
            through = 0
            windows = None
            sealed = isinstance(stream, pyzstd.SeekableZstdFile) and isinstance(parts, (list, tuple))
            for k, (i, part) in enumerate(parts):
                if not 0 <= i < len(loc.flags):
                    raise IndexError(i)
                at, size, count = loc.positions[3 * i : 3 * i + 3]
                start = part * PAGE_TOKENS
                if not 0 <= start < max(1, count):
                    raise IndexError(part)
                ranges = loc.ranges.get(i)
                short = ranges and "logprobs" in ranges
                long = ranges and not short and (signal in ("mask", "is_content") or loc.sampling is not None)
                if current != i:
                    if short:
                        fields = {name: self._window(stream, *span) if span else _NULL for name, span in ranges.items()}
                    elif long:
                        fields = {}
                    else:
                        node = _read_node(self._fetch(stream, at, size))
                        fields = {name: getattr(node, name) for name in _FIELDS}
                    if signal not in ("mask", "is_content") and (extra := self.extras.get(trace, {}).get(i)):
                        fields.update(self._fields(extra, trainer=True))
                    current = i
                if long:
                    if sealed and k >= through:
                        through = k + 1
                        while through < len(parts) and parts[through] == (i, part + through - k):
                            through += 1
                        windows = {} if through > k + 1 else None
                    ahead = max(0, through - k - 1)
                    yield self._long_page(stream, loc, i, signal, fields, count, start, windows, ahead)
                else:
                    yield _slice(fields, count, start, signal)
