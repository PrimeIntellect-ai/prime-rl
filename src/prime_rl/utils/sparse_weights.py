"""The wire format of sparse weight updates (``docs/sparse-weight-updates.md``), which the trainer writes and engines
read. A part holds one trainer rank's changes of the tensors of one dtype, in one fixed-size buffer:

    header | index: pages' first change, changes, checksums; pieces' checksums | layout | offsets | values
"""

import json
import struct
from dataclasses import astuple, dataclass, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np

MAGIC = b"SPARSEWT"
FORMAT = 1
HEADER_BYTES = 4096
PAGE = 1 << 16
"""Elements per page: a change is its offset in its page, as u16."""

ITEMSIZES = {"BF16": 2, "F32": 4, "I64": 8, "I32": 4}
"""Bytes per value of the dtypes that a part can have."""


class Piece(NamedTuple):
    """Consecutive elements of a checkpoint tensor (flattened, row-major) that one trainer rank holds."""

    name: str
    shape: tuple[int, ...]
    start: int
    count: int


@dataclass(frozen=True)
class Header:
    format: int
    version: int
    base_version: int
    num_changes: int
    num_pages: int
    num_pieces: int
    index_at: int
    layout_at: int
    layout_bytes: int
    offsets_at: int
    values_at: int
    capacity: int
    index_checksum: int
    layout_checksum: int
    header_checksum: int = 0

    STRUCT = struct.Struct("<8s15Q")

    def pack(self) -> bytes:
        words = np.frombuffer(self.STRUCT.pack(MAGIC, *astuple(self)[:-1], 0), "<u8")[:-1]
        return self.STRUCT.pack(MAGIC, *astuple(self)[:-1], checksum(words))

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        magic, *fields = cls.STRUCT.unpack_from(data)
        header = cls(*fields)
        if magic != MAGIC or header.format != FORMAT:
            raise ValueError("not a sparse weight update of a format this engine reads")
        if header.pack() != data[: cls.STRUCT.size]:
            raise ValueError("the header does not match its checksum")
        return header


def checksum(words: np.ndarray) -> int:
    """Position-weighted sum of little-endian u64 words, modulo 2^64."""
    return int((words * np.arange(1, len(words) + 1, dtype=np.uint64)).sum(dtype=np.uint64))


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
        ends = np.array([piece.count for piece in self.pieces], np.int64)
        sizes[self.first_pages[1:] - 1] = ends - (np.diff(self.first_pages) - 1) * PAGE
        return np.concatenate([[0], np.cumsum(sizes)])

    @cached_property
    def page_starts(self) -> np.ndarray:
        """The index of each page's first element in its checkpoint tensor."""
        starts = np.array([piece.start for piece in self.pieces], np.int64)
        in_piece = np.arange(len(self.page_pieces)) - self.first_pages[self.page_pieces]
        return starts[self.page_pieces] + in_piece * PAGE


class Index:
    """The part of a buffer that says where each page's changes are, as arrays that share its memory."""

    def __init__(self, data: np.ndarray, num_pages: int, num_pieces: int):
        self.words = data.view("<u8")
        ends = np.cumsum([4 * num_pages, 4 * num_pages, 8 * num_pages, 8 * num_pieces])
        first, counts, checksums, states = np.split(data, ends[:-1])
        self.first, self.counts = first.view("<u4"), counts.view("<u4")
        self.checksums, self.states = checksums.view("<u8"), states.view("<u8")

    @staticmethod
    def num_bytes(num_pages: int, num_pieces: int) -> int:
        return 16 * num_pages + 8 * num_pieces


class PartBuffer:
    """The trainer's side of a part: the sections of its buffer, and its header."""

    def __init__(self, layout: Layout, itemsize: int, capacity: int):
        self.layout = layout
        encoded = layout.encode()
        num_pages, num_pieces = len(layout.page_pieces), len(layout.pieces)
        index_bytes = Index.num_bytes(num_pages, num_pieces)
        layout_at = HEADER_BYTES + index_bytes
        offsets_at = -(-(layout_at + len(encoded)) // 4096) * 4096
        values_at = -(-(offsets_at + 2 * capacity) // 4096) * 4096
        self.header = Header(
            format=FORMAT,
            version=0,
            base_version=0,
            num_changes=0,
            num_pages=num_pages,
            num_pieces=num_pieces,
            index_at=HEADER_BYTES,
            layout_at=layout_at,
            layout_bytes=len(encoded),
            offsets_at=offsets_at,
            values_at=values_at,
            capacity=capacity,
            index_checksum=0,
            layout_checksum=checksum(np.frombuffer(encoded, "<u8")),
        )
        self.num_bytes = values_at + itemsize * capacity
        self._encoded = encoded

    def attach(self, data: np.ndarray) -> None:
        """Use ``data`` (``num_bytes`` of u8) as the buffer, and write the layout into it."""
        header = self.header
        self.data = data
        self.index = Index(data[header.index_at : header.layout_at], header.num_pages, header.num_pieces)
        data[header.layout_at : header.layout_at + header.layout_bytes] = np.frombuffer(self._encoded, np.uint8)

    def seal(self, version: int, base_version: int, num_changes: int) -> None:
        """Write the header, once the index and the changes are in place."""
        header = replace(
            self.header,
            version=version,
            base_version=base_version,
            num_changes=num_changes,
            index_checksum=checksum(self.index.words),
        )
        self.data[: Header.STRUCT.size] = np.frombuffer(header.pack(), np.uint8)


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
