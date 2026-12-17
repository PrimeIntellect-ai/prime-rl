"""Read-only cursors over the byte ranges selected in the logs tab."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISLNK, S_ISREG
from typing import BinaryIO

from prime_rl.dashboard.cache import PREFIX_BYTES, prefix_hash
from prime_rl.dashboard.discovery import descriptor_path, resolved_directory

# The browser can select hundreds of workers. Limit both the per-file delta
# and the sum of all file data in a single response.
TAIL_BYTES = 262144
MAX_LOG_CHUNK = 2_000_000
PAGE_BYTES = 4 * 1024 * 1024


@dataclass
class LogCursor:
    id: str
    head: int = 0
    end: int = 0
    version: str = ""
    anchor: str = ""


def _version(stat: os.stat_result) -> str:
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


def _anchor(f: BinaryIO, end: int, data: bytes = b"") -> str:
    """Also detect copy-truncate followed by growth past the old cursor."""
    size = min(end, 96)
    if len(data) < size:
        f.seek(end - size)
        data = f.read(size)
    return hashlib.blake2s(data[-size:], digest_size=12).hexdigest()


def _backward(f: BinaryIO, end: int) -> tuple[int, bytes, bool]:
    """Prefer a complete first line. Flag a split if one line spans a page."""
    start = max(0, end - TAIL_BYTES)
    f.seek(start - bool(start))
    data = f.read(end - f.tell())
    if not start:
        return 0, data, False
    cut = data.find(b"\n")
    if 0 <= cut < len(data) - 1:
        return start + cut, data[cut + 1 :], False
    return start, data[1:], True


def log_listing(base: Path, relative: Path):
    """Yield the same lexicographic path order as sorted(rglob("*.log")).

    scandir already knows the parent and usually the file type. Resolve
    the root and actual symlinks only, rather than walking every ancestor
    again for every stdout/stderr pair in the rank tree.
    """
    base = resolved_directory(base)
    root = resolved_directory(base / relative)
    if not root.is_relative_to(base):
        return

    def visit(directory: str, parts: tuple[str, ...]):
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    yield from visit(entry.path, (*parts, entry.name))
                elif entry.name.endswith(".log"):
                    if entry.is_symlink() and not Path(entry.path).resolve().is_relative_to(base):
                        continue
                    info = entry.stat()
                    if S_ISREG(info.st_mode):
                        yield (*parts, entry.name), info.st_size
            except (OSError, RuntimeError):
                continue  # concurrent rotation or dangling/circular link

    yield from visit(str(root), ())


class LogPageFull(Exception):
    """Resume this cursor at the start of the next page."""


class LogFiles:
    """Parent resolution cache scoped to a single batched follow request."""

    def __init__(self, base: Path):
        self.base = resolved_directory(base)
        self.parents: dict[str, str | None] = {}

    def read(self, cursor: LogCursor, older: bool, remaining: int = PAGE_BYTES):
        parent, name = os.path.split(cursor.id)
        if not name.endswith(".log"):
            return None
        if parent not in self.parents:
            directory = resolved_directory(self.base / parent)
            self.parents[parent] = str(directory) if directory.is_relative_to(self.base) else None
        parent_path = self.parents[parent]
        if parent_path is None:
            return None
        path = os.path.join(parent_path, name)
        info = os.lstat(path)
        if S_ISLNK(info.st_mode):
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(self.base):
                return None
            path = str(resolved)
            info = os.stat(path)
        if not S_ISREG(info.st_mode):
            return None
        if not older and cursor.end == info.st_size and cursor.version == _version(info):
            return None
        return _log_chunk(path, cursor, older, remaining)


def _open_log(path: str, flags: int) -> int:
    # A leaf replaced by a FIFO during rotation must not block the worker.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))


def _same_log(path: str, fd: int, info: os.stat_result) -> bool:
    # The checked path already resolves in-run symlinks. A cached parent
    # could have been replaced between cursors, or just before open.
    if target := descriptor_path(fd):
        return target == path
    return os.path.realpath(path, strict=True) == path and os.path.samestat(info, os.lstat(path))


def _log_chunk(path: str, cursor: LogCursor, older: bool, remaining: int) -> tuple[dict, bytes] | None:
    """Follow append-only files, restarting at the tail after rotation."""
    with open(path, "rb", opener=_open_log) as f:
        stat = os.fstat(f.fileno())
        if not S_ISREG(stat.st_mode) or not _same_log(path, f.fileno(), stat):
            return None
        version = _version(stat)
        valid = (
            0 <= cursor.head <= cursor.end <= stat.st_size
            and cursor.version.rsplit(":", 2)[0] == version.rsplit(":", 2)[0]
        )
        prefix = ""
        if valid and cursor.version != version:
            previous = _anchor(f, cursor.end)
            # Accept suffix-only cursors from existing tabs until their next append.
            if len(cursor.anchor) > len(previous):
                prefix = prefix_hash(f, cursor.end).hex()
            valid = cursor.anchor == previous + prefix
        left = False
        if older or not valid:
            op = "older" if valid else "tail"
            end = cursor.head if valid else stat.st_size
            if not end and valid:
                return None
            start, data, left = _backward(f, end)
            if start + len(data) != end:
                raise OSError("log truncated during read")
        else:
            op = "append"
            start = cursor.end
            size = min(stat.st_size - start, MAX_LOG_CHUNK)
            if size > remaining:
                raise LogPageFull
            f.seek(start)
            data = f.read(size)
            end = start + len(data)
        if op == "older":
            anchor = cursor.anchor
        else:
            if not valid or not prefix or cursor.end < PREFIX_BYTES:
                prefix = prefix_hash(f, end).hex()
            anchor = _anchor(f, end, data) + prefix
        header = {"op": op, "start": start, "end": end, "left": left, "version": version, "anchor": anchor}
        if op == "append" and start < end < stat.st_size:
            header["more"] = True
        return header, data
