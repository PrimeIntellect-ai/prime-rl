"""Disposable dashboard indexes. Never create files in a run directory."""

import codecs
import errno
import hashlib
import io
import os
import sqlite3
import stat
import tempfile
import threading
from contextlib import closing, contextmanager
from functools import lru_cache, wraps
from inspect import signature
from pathlib import Path
from typing import BinaryIO
from weakref import WeakValueDictionary

import msgspec
import numpy as np
import pyzstd

PREFIX_BYTES = 1024


# BufferedReader.readline joins all fragments at once. On the rare long
# record, first locate its end with bounded scratch space.
ROW_PROBE = 1 << 20


def finish_line(f: BinaryIO, prefix: bytes, limit: int, *, allow_tail: bool = False) -> bytes:
    """Finish a probe without reading past a snapshot or buffering a partial append.

    The stream is just past a newline-free prefix. The limit counts bytes
    from the start of that prefix. Only the legacy start-time probe accepts
    a valid JSON object without its final newline.
    """
    n = len(prefix)
    if n >= limit:
        return prefix if allow_tail else b""
    at = f.tell() - n
    block = bytearray(256 << 10)
    view = memoryview(block)
    complete = False
    while n < limit:
        size = f.readinto(view[: limit - n])
        if not size:
            break
        end = block.find(b"\n", 0, size) + 1
        if end:
            n += end
            complete = True
            break
        n += size
    if not complete and not allow_tail:
        return b""
    f.seek(at)
    row = f.read(n)
    if len(row) != n or row.endswith(b"\n") != complete or row.find(b"\n", 0, -1) >= 0:
        raise FileNotFoundError("record changed during scan")
    return row


def prefix_hash(f: BinaryIO, offset: int, start: int = 0) -> bytes:
    """Fingerprint a bounded window of the committed prefix without moving the cursor.

    A restarted producer can reuse an inode, grow past the last offset and
    finish a row with the same counters as before. Check both ends on growth.
    """
    size = min(offset - start, PREFIX_BYTES)
    if size <= 0:
        return b""
    if hasattr(os, "pread") and isinstance(f, io.BufferedReader) and isinstance(f.raw, io.FileIO):
        raw = os.pread(f.fileno(), size, start)
    else:
        # A compressed stream's descriptor would address the encoded bytes.
        pos = f.tell()
        try:
            f.seek(start)
            raw = f.read(size)
        finally:
            f.seek(pos)
    if len(raw) != size:
        raise FileNotFoundError("source truncated during read")  # The requested snapshot no longer exists.
    return hashlib.sha256(raw).digest()[:16]


def borrowed_offset(source: np.ndarray, data: np.ndarray) -> int | None:
    """A decoded slice supplies a byte offset only if it borrows the original buffer."""
    start = data.ctypes.data - source.ctypes.data
    return start if np.shares_memory(source, data) and 0 <= start <= source.nbytes - data.nbytes else None


def check_utf8(view: memoryview, start: int = 0) -> None:
    """Validate in bounded pieces so one emoji cannot widen an entire document."""
    if len(view) - start >= 8192 and np.frombuffer(view, dtype=np.uint8, offset=start).max() < 128:
        return
    while start < len(view):
        last = min(start + (128 << 10), len(view))
        start += codecs.utf_8_decode(view[start:last], "strict", last == len(view))[1]


def index_cache(maxsize: int):
    """Coalesce simultaneous cold opens without blocking unrelated runs.

    lru_cache alone runs its factory more than once on concurrent misses.
    That gives different requests different locks on the same database.
    """

    def decorate(factory):
        parameters = signature(factory)
        gates = WeakValueDictionary()
        live = WeakValueDictionary()
        lock = threading.Lock()

        @lru_cache(maxsize=maxsize)
        def cached(key):
            # A busy reader may outlive its LRU slot while another tab
            # compares several runs. Keep sharing it until its last user
            # releases it, without pinning idle indexes in memory.
            with lock:
                index = live.get(key)
            if index is None:
                index = factory(*key)
                with lock:
                    live[key] = index
            return index

        @wraps(factory)
        def get(*args, **kwargs):
            key = parameters.bind(*args, **kwargs).args if kwargs else args
            with lock:
                gate = gates.setdefault(key, threading.Lock())
            with gate:
                return cached(key)

        return get

    return decorate


@index_cache(maxsize=1)
def _temporary_cache() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="prime-dashboard-")


def cache_path(source: Path, directory: Path) -> Path:
    digest = hashlib.sha256(os.fsencode(source.resolve())).hexdigest()[:32]
    return directory / f"{digest}.sqlite3"


_LAYOUT = "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"


@lru_cache(maxsize=8)
def _layout(schema: str) -> frozenset[tuple[str]]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema)
        return frozenset(db.execute(_LAYOUT))


class _IncompleteSchema(Exception):
    pass


class InvalidCache(sqlite3.DatabaseError):
    def __init__(self, db: sqlite3.Connection):
        super().__init__("missing or malformed dashboard cache data")
        self.db = db


def decode_blob(db, data, decode=msgspec.msgpack.decode, **options):
    """Only errors decoding stored bytes invalidate a cache, never errors reading the run."""
    if not isinstance(data, (bytes, memoryview, msgspec.Raw)):
        raise InvalidCache(db)
    try:
        return decode(data, **options) if options else decode(data)
    except (msgspec.DecodeError, UnicodeDecodeError, pyzstd.ZstdError) as error:
        raise InvalidCache(db) from error


def check_cache_path(path: Path) -> None:
    """Cache files and SQLite journals may contain private run data."""
    parent = path.parent.lstat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        raise PermissionError("dashboard cache directory is not private")
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.geteuid() or entry.st_nlink != 1:
        raise PermissionError("expected an owned cache file without links")


def _connect(path: Path, schema: str, timeout: float) -> sqlite3.Connection:
    try:
        check_cache_path(path)
    except FileNotFoundError:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        check_cache_path(path)
    db = sqlite3.connect(path, timeout=timeout)
    try:
        db.execute("BEGIN")
        layout = frozenset(db.execute(_LAYOUT))
        if not layout:
            # A cleaner may remove the database while a reader remains cached.
            # Publish the whole schema atomically to other readers.
            db.rollback()
            db.executescript("BEGIN IMMEDIATE;\n" + schema + "\nCOMMIT;")
            db.execute("BEGIN")
        elif layout != _layout(schema):
            # Filling a missing table could leave its old progress cursor intact.
            raise _IncompleteSchema
        return db
    except BaseException:
        db.close()
        raise


def _needs_fallback(error: BaseException) -> bool:
    if isinstance(error, (PermissionError, FileExistsError, NotADirectoryError, _IncompleteSchema)):
        return True
    if isinstance(error, OSError):
        return error.errno == errno.EROFS
    # Inspect the primary SQLite result. Busy or full storage must never
    # trigger a second index build.
    return getattr(error, "sqlite_errorcode", 0) & 0xFF in {
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_READONLY,
        sqlite3.SQLITE_CORRUPT,
        sqlite3.SQLITE_NOTADB,
    }


def _fallback(database: Path) -> Path:
    key = hashlib.sha256(os.fsencode(database.absolute())).hexdigest()[:32]
    return Path(_temporary_cache().name) / f"{key}.sqlite3"


@contextmanager
def cache_transaction(index, schema: str, timeout: float = 5):
    """Start a verified read transaction, ready to upgrade after a rollback."""
    path = index.database
    try:
        db = _connect(path, schema, timeout)
    except (OSError, sqlite3.DatabaseError, _IncompleteSchema) as error:
        if not _needs_fallback(error):
            raise
        path = _fallback(path)
        db = _connect(path, schema, timeout)
        index.database = path
    try:
        with closing(db):
            yield db
    except sqlite3.DatabaseError as error:
        # A damaged data page can fail after a caller has consumed rows.
        # The next poll can recover without mixing two generations.
        # Episode and summary transactions can be nested. Only move the affected index.
        if _needs_fallback(error) or (isinstance(error, InvalidCache) and error.db is db):
            index.database = _fallback(path)
        raise
