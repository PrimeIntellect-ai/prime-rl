"""The wire format of sparse weight updates (``docs/sparse-weight-updates.md``), which the trainer writes and engines
read. A part holds one trainer rank's changes of the tensors of one dtype, in one fixed-size buffer:

    header: where the log has which update | layout | log

The log is a ring with the last updates, as many as fit. Each has

    index: pages' first change, changes, checksums; pieces' checksums | offsets | values
"""

import json
import struct
from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np

MAGIC = b"SPARSEWT"
FORMAT = 2
HEADER_BYTES = 4096
MAX_UPDATES = 64
"""In a log."""

PAGE = 1 << 16
"""Elements per page: a change is its offset in its page, as u16."""

CHECKSUM_BLOCK = 1 << 16
ITEMSIZES = {"BF16": 2, "F32": 4, "I64": 8, "I32": 4, "F8_E4M3": 1, "U8": 1}
"""Bytes per value of the dtypes that a part can have."""


MXFP8, FP8_BLOCKS = "mxfp8", "fp8_128x128"
"""The formats of weights that engines keep as E4M3 values and scales, instead of as the checkpoint has them."""

SCALE_BLOCKS = {MXFP8: (1, 32), FP8_BLOCKS: (128, 128)}
"""The rows and columns of weights that share a scale: a power of two in MXFP8 (U8), any number in FP8 blocks (F32)."""


def quantized_names(name: str, kind: str) -> tuple[str, str]:
    """What the values and the scales of a checkpoint tensor in the format ``kind`` are called."""
    return f"{name}:{kind}", f"{name}:{kind}_scale"


class Piece(NamedTuple):
    """Consecutive elements of a checkpoint tensor (flattened, row-major) that one trainer rank holds."""

    name: str
    shape: tuple[int, ...]
    start: int
    count: int


class Update(NamedTuple):
    """Where the log has what a version changed."""

    version: int
    base_version: int
    num_changes: int
    index_at: int
    index_checksum: int


@dataclass(frozen=True)
class Header:
    num_pages: int
    num_pieces: int
    layout_at: int
    layout_bytes: int
    layout_checksum: int
    log_at: int
    log_bytes: int
    updates: tuple[Update, ...] = ()
    """In ascending order. Those that the ring has overwritten are not among them."""

    STRUCT = struct.Struct(f"<8s{10 + 5 * MAX_UPDATES}Q")

    def pack(self) -> bytes:
        fields = [self.num_pages, self.num_pieces, self.layout_at, self.layout_bytes, self.layout_checksum]
        fields += [self.log_at, self.log_bytes, len(self.updates), *(x for update in self.updates for x in update)]
        fields += [0] * (5 * (MAX_UPDATES - len(self.updates)))
        words = np.frombuffer(self.STRUCT.pack(MAGIC, FORMAT, *fields, 0), "<u8")[:-1]
        return self.STRUCT.pack(MAGIC, FORMAT, *fields, checksum(words))

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        magic, version, *fields = cls.STRUCT.unpack_from(data)
        if magic != MAGIC or version != FORMAT:
            raise ValueError("not a sparse weight update of a format this engine reads")
        if checksum(np.frombuffer(data[: cls.STRUCT.size], "<u8")[:-1]) != fields[-1]:
            raise ValueError("the header does not match its checksum")
        num_updates, words = fields[7], fields[8:]
        return cls(*fields[:7], tuple(Update(*words[5 * i : 5 * i + 5]) for i in range(num_updates)))

    @property
    def index_bytes(self) -> int:
        return 16 * self.num_pages + 8 * self.num_pieces

    def changes_at(self, update: Update) -> tuple[int, int]:
        """Where the offsets and the values of an update are."""
        offsets_at = update.index_at + self.index_bytes
        return offsets_at, offsets_at + -(-2 * update.num_changes // 8) * 8

    def updates_to(self, version: int, held: int | None) -> tuple[Update, ...] | None:
        """The updates that lead from the ``held`` version to ``version``, or None if the log does not have them all.
        With None as the held one, all that the log has: they lead there from any version that is not older. The last
        one is always that of ``version``: writing it again does no harm."""
        by_version = {update.version: update for update in self.updates}
        if version not in by_version:
            raise RuntimeError(f"Told to read v{version}, but the log has {sorted(by_version)}")
        chain = [by_version[version]]
        if version == held:
            return tuple(chain)
        while chain[0].base_version not in (held, chain[0].version) and chain[0].base_version in by_version:
            chain.insert(0, by_version[chain[0].base_version])
        return tuple(chain) if held in (None, chain[0].base_version) else None


def checksum(words: np.ndarray) -> int:
    """Position-weighted sum of little-endian u64 words, modulo 2^64."""
    total = 0
    for start in range(0, len(words), CHECKSUM_BLOCK):
        block = words[start : start + CHECKSUM_BLOCK]
        total += int((block * np.arange(start + 1, start + 1 + len(block), dtype=np.uint64)).sum(dtype=np.uint64))
    return total % 2**64


@dataclass(frozen=True)
class Layout:
    """The pieces of a part, the same in every version. A piece's pages cover it from its first element on."""

    dtype: str
    pieces: tuple[Piece, ...]

    def encode(self) -> bytes:
        data = json.dumps({"dtype": self.dtype, "pieces": self.pieces}, separators=(",", ":")).encode()
        return data + b" " * (-len(data) % 8)

    @classmethod
    def decode(cls, data: bytes) -> "Layout":
        layout = json.loads(data)
        pieces = (Piece(name, tuple(shape), start, count) for name, shape, start, count in layout["pieces"])
        return cls(layout["dtype"], tuple(pieces))

    @cached_property
    def numel(self) -> int:
        return sum(piece.count for piece in self.pieces)

    @cached_property
    def first_pages(self) -> np.ndarray:
        """Each piece's first page, and the number of pages at the end."""
        return np.cumsum([0, *(-(-piece.count // PAGE) for piece in self.pieces)])

    @cached_property
    def page_pieces(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.pieces)), np.diff(self.first_pages))

    @cached_property
    def page_places(self) -> np.ndarray:
        """Each page's first element in the copy of all weights, where the pieces follow one another, and its end."""
        sizes = np.full(len(self.page_pieces), PAGE)
        pages = np.diff(self.first_pages)
        nonempty = pages > 0
        ends = np.array([piece.count for piece in self.pieces], np.int64)
        sizes[self.first_pages[1:][nonempty] - 1] = ends[nonempty] - (pages[nonempty] - 1) * PAGE
        return np.concatenate([[0], np.cumsum(sizes)])

    @cached_property
    def page_starts(self) -> np.ndarray:
        """The index of each page's first element in its checkpoint tensor."""
        starts = np.array([piece.start for piece in self.pieces], np.int64)
        in_piece = np.arange(len(self.page_pieces)) - self.first_pages[self.page_pieces]
        return starts[self.page_pieces] + in_piece * PAGE


class Index:
    """The part of an update that says where each page's changes are, as arrays that share its memory."""

    def __init__(self, data: np.ndarray, num_pages: int, num_pieces: int):
        self.words = data.view("<u8")
        ends = np.cumsum([4 * num_pages, 4 * num_pages, 8 * num_pages, 8 * num_pieces])
        first, counts, checksums, states = np.split(data, ends[:-1])
        self.first, self.counts = first.view("<u4"), counts.view("<u4")
        self.checksums, self.states = checksums.view("<u8"), states.view("<u8")


class PartBuffer:
    """The trainer's side of a part: writes the header, and finds room in the log."""

    def __init__(self, layout: Layout, itemsize: int, capacity: int):
        """With room for ``capacity`` changes in one update or in up to ``MAX_UPDATES``."""
        self.layout, self.itemsize, self.capacity = layout, itemsize, capacity
        self._encoded = layout.encode()
        self.header = Header(
            num_pages=len(layout.page_pieces),
            num_pieces=len(layout.pieces),
            layout_at=HEADER_BYTES,
            layout_bytes=len(self._encoded),
            layout_checksum=checksum(np.frombuffer(self._encoded, "<u8")),
            log_at=-(-(HEADER_BYTES + len(self._encoded)) // 4096) * 4096,
            log_bytes=0,
        )
        log_bytes = self._num_bytes(capacity) + (MAX_UPDATES - 1) * self._num_bytes(0)
        self.header = replace(self.header, log_bytes=log_bytes)
        self.num_bytes = self.header.log_at + self.header.log_bytes

    def _num_bytes(self, num_changes: int) -> int:
        size = self.header.index_bytes + -(-2 * num_changes // 8) * 8 + self.itemsize * num_changes
        return -(-size // 64) * 64

    def attach(self, data: np.ndarray) -> None:
        """Use ``data`` (``num_bytes`` of u8) as the buffer, and write the layout into it."""
        self.data = data
        self._end = self.header.log_at
        data[self.header.layout_at :][: self.header.layout_bytes] = np.frombuffer(self._encoded, np.uint8)
        self._write_header(())

    def _write_header(self, updates: tuple[Update, ...]) -> None:
        self.header = replace(self.header, updates=updates)
        self.data[: Header.STRUCT.size] = np.frombuffer(self.header.pack(), np.uint8)

    def begin(self, version: int, base_version: int, num_changes: int) -> tuple[Update, Index]:
        """Make room for an update, over the oldest ones, and return its index to be filled in."""
        size = self._num_bytes(num_changes)
        start = self._end if self._end + size <= self.num_bytes else self.header.log_at
        self._end = start + size
        kept = self.header.updates
        for position, update in enumerate(self.header.updates):
            if update.index_at < self._end and start < update.index_at + self._num_bytes(update.num_changes):
                kept = self.header.updates[position + 1 :]
        # Nothing leads from an older version to one that is its own base
        kept = () if version == base_version else kept[-(MAX_UPDATES - 1) :]
        self._write_header(kept)
        index = Index(self.data[start:][: self.header.index_bytes], self.header.num_pages, self.header.num_pieces)
        return Update(version, base_version, num_changes, start, 0), index

    def seal(self, update: Update, index: Index) -> None:
        """Add an update to the header, once its index and its changes are in place."""
        update = update._replace(index_checksum=checksum(index.words))
        self._write_header((*self.header.updates, update))


def held_pages(layout: Layout, rows: dict[str, tuple[int, int]]) -> np.ndarray:
    """The pages that hold elements of ``rows``: checkpoint tensor to its rows ``[begin, end)``, where a row is the
    last dimension of the tensor."""
    pages = []
    for index, piece in enumerate(layout.pieces):
        if piece.name not in rows:
            continue
        width = piece.shape[-1] if piece.shape else 1
        begin, end = (row * width - piece.start for row in rows[piece.name])
        begin, end = max(begin, 0), min(end, piece.count)
        if begin < end:
            first = layout.first_pages[index]
            pages.append(np.arange(first + begin // PAGE, first + -(-end // PAGE)))
    return np.concatenate(pages) if pages else np.empty(0, np.int64)


def runs(first: np.ndarray, counts: np.ndarray, max_gap: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """The first and end changes of the ranges that cover the changes of some pages, joined across gaps of up to
    ``max_gap`` changes that nobody asked for."""
    held = np.flatnonzero(counts)
    held = held[np.argsort(first[held], kind="stable")]
    begins = first[held].astype(np.int64)
    ends = begins + counts[held]
    apart = begins[1:] - ends[:-1] > max_gap
    starts_run = np.concatenate([[True], apart])[: len(held)]
    ends_run = np.concatenate([apart, [True]])[: len(held)]
    return begins[starts_run], ends[ends_run]
