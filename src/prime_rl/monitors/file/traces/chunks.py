"""Chunked JSONL — an append-only stream split into numbered files, sealed as it grows.

    stream/00000.jsonl.zst   sealed: zstd in seekable frames, so a reader still lands on one line
    stream/00001.jsonl       live: plain text, so it can be tailed

A line never spans chunks. Once a chunk reaches its size the writer moves on and seals it
in the background: the compressed twin is written beside it and the plain file removed
only once the twin is complete, so a reader that misses the plain file finds the sealed
one. ``zstd -dcf stream/*.jsonl* | jq`` reads a whole stream, sealed and live alike.
Annotation streams keep their float32 values in ``.bin`` chunks beside the lines, chunked
and sealed the same way.
"""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import pyzstd

LEVEL = 3
"""zstd level: ~7x on episode records at hundreds of MB/s, so sealing keeps up with a run."""

FRAME_BYTES = 4 << 20
"""Independent frames in a sealed chunk: a seek decompresses one of these, not the chunk."""


def chunk_path(directory: Path, number: int, suffix: str = ".jsonl") -> Path:
    return directory / f"{number:05d}{suffix}"


def chunk_numbers(directory: Path, suffix: str = ".jsonl") -> dict[int, bool]:
    """Chunk number -> whether its plain file is present (a sealed chunk has none)."""
    numbers: dict[int, bool] = {}
    for path in directory.glob(f"*{suffix}*"):
        number = int(path.name.split(".", 1)[0])
        numbers[number] = numbers.get(number, False) or path.suffix == suffix
    return numbers


def open_chunk(directory: Path, number: int, suffix: str = ".jsonl") -> BinaryIO:
    """A chunk for seeking reads, whether still plain or already sealed."""
    path = chunk_path(directory, number, suffix)
    try:
        return open(path, "rb")
    except FileNotFoundError:
        return pyzstd.SeekableZstdFile(path.with_name(path.name + ".zst"), "rb")


def drop_torn_tail(path: Path) -> None:
    """Cut a last line that a crash left without its newline: the next append would continue it, and
    readers would lose both records."""
    if not path.is_file():
        return
    with open(path, "r+b") as f:
        size = end = f.seek(0, 2)
        newline = -1
        while end and newline < 0:
            start = max(0, end - (1 << 20))
            f.seek(start)
            newline = f.read(end - start).rfind(b"\n")
            end = start
        keep = end + newline + 1
        if keep < size:
            f.truncate(keep)


def seal(path: Path) -> None:
    """Compress a finished chunk beside itself, then drop the plain file."""
    target = path.with_name(path.name + ".zst")
    partial = target.with_name(target.name + ".tmp")
    with (
        open(path, "rb") as src,
        pyzstd.SeekableZstdFile(partial, "wb", level_or_option=LEVEL, max_frame_content_size=FRAME_BYTES) as dst,
    ):
        shutil.copyfileobj(src, dst, 1 << 20)
    partial.replace(target)
    path.unlink()


_MAX_CONCURRENT_SEALS = 2


class ChunkedJsonl:
    """Appends records to the live chunk of a stream and reports where each one landed:
    JSONL lines by default, raw bytes in ``.bin`` chunks."""

    def __init__(self, directory: Path, max_bytes: int, compress: bool, suffix: str = ".jsonl") -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.max_bytes = max_bytes
        self.compress = compress
        self.suffix = suffix
        self._sealing = (
            ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_SEALS, thread_name_prefix="chunk-seal") if compress else None
        )
        numbers = chunk_numbers(directory, suffix)
        last = max(numbers, default=-1)
        # A relaunch appends to the live chunk it finds and starts a new one after a sealed
        # last chunk; anything else still plain was left mid-seal by a crash.
        self.number = last if numbers.get(last) else last + 1
        for number, plain in numbers.items():
            if plain and number != self.number and compress:
                self._seal(number)
        path = chunk_path(directory, self.number, suffix)
        if suffix == ".jsonl":
            drop_torn_tail(path)
        self.file = open(path, "ab")
        self.size = self.file.tell()

    def append(self, *parts: bytes) -> tuple[int, int]:
        """Write one record, given in parts so a long line is never copied to add its
        newline; returns ``(chunk, offset)``, the address a reader seeks to."""
        size = sum(map(len, parts))
        if self.size and self.size + size > self.max_bytes:
            self._roll()
        offset = self.size
        for part in parts:
            self.file.write(part)
        self.size += size
        return self.number, offset

    def flush(self) -> None:
        self.file.flush()

    def close(self) -> None:
        """Seal the live chunk too, so a finished run keeps nothing plain."""
        try:
            if self.file.closed:
                return
            self.file.close()
            if not self.size:
                chunk_path(self.directory, self.number, self.suffix).unlink()
            elif self.compress:
                self._seal(self.number)
        finally:
            if self._sealing is not None:
                self._sealing.shutdown()

    def _roll(self) -> None:
        self.file.close()
        if self.compress:
            self._seal(self.number)
        self.number += 1
        self.file = open(chunk_path(self.directory, self.number, self.suffix), "ab")
        self.size = 0

    def _seal(self, number: int) -> None:
        assert self._sealing is not None
        self._sealing.submit(_seal_or_keep_plain, chunk_path(self.directory, number, self.suffix))


def _seal_or_keep_plain(path: Path) -> None:
    try:
        seal(path)
    except Exception:
        # The plain file is still readable and will be retried on relaunch.
        logging.getLogger(__name__).exception("Failed to seal %s", path)
