"""Config documents. Keep only small projections and a bounded compressed cache."""

import os
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path

import msgspec
import pyzstd

from prime_rl.dashboard.cache import check_utf8
from prime_rl.dashboard.metadata import version

_ORDER = ["rl", "sft", "eval", "orchestrator", "trainer", "inference"]
_INLINE_BYTES = 128 * 1024


def rank(name: str) -> tuple[int, str]:
    stem = name.split("/")[0].removesuffix(".toml")
    return (_ORDER.index(stem) if stem in _ORDER else len(_ORDER), name)


def sources(base: Path) -> Iterator[tuple[str, Path]]:
    """Find legacy and nested dumps. The caller applies API order."""
    pending = [base]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for e in entries:
                    if e.is_dir(follow_symlinks=False):
                        pending.append(Path(e.path))
                    elif e.name.endswith(".json") and e.is_file():
                        path = Path(e.path)
                        if e.is_symlink() and not path.resolve().is_relative_to(base.resolve()):
                            continue
                        yield str(path.relative_to(base).with_suffix("")), path
        except OSError:
            continue


# Legacy API clients receive JSON serialized *inside* a JSON string.
# Cache large normalized dumps in their compressed wire-independent form,
# never the decoded object tree (even a single one can reach 100+ MiB).
_cache: OrderedDict[Path, tuple[tuple, bytes]] = OrderedDict()
_lock = threading.Lock()


def _dump(path: Path, *, raw: bool, limit: int | None = None) -> bytes | None:
    try:
        stamp = version(path)
        if limit is not None and stamp[2] > limit:
            return None
        if stamp[2] > _INLINE_BYTES:
            with _lock:
                entry = _cache.get(path)
                if entry and entry[0] == stamp:
                    _cache.move_to_end(path)
                    packed = entry[1]
                else:
                    packed = None
            if packed is not None:
                return pyzstd.decompress(packed)
        if limit is None:
            data = path.read_bytes()
        else:
            with path.open("rb") as source:
                data = source.read(limit + 1)
            if len(data) > limit:
                return None
        if raw and len(data) > _INLINE_BYTES:
            # The browser parses this directly. Validate and compact the
            # source without allocating an object per JSON value on the server.
            # format(bytes) checks JSON syntax but accepts invalid UTF-8.
            check_utf8(memoryview(data))
            return msgspec.json.format(data, indent=-1)
        normalized = msgspec.json.encode(msgspec.json.decode(data))
        if len(normalized) > _INLINE_BYTES:
            packed = pyzstd.compress(normalized, 1)
            if len(packed) <= 2 * 1024 * 1024:
                with _lock:
                    _cache[path] = stamp, packed
                    _cache.move_to_end(path)
                    if len(_cache) > 4:
                        _cache.popitem(last=False)
        return normalized
    except (OSError, ValueError, RecursionError):
        return b"{}"


def resolved(base: Path, *, raw: bool = False, inline: bool = False) -> bytes | None:
    """A manifest preview must not walk or fetch a large set of inactive dumps."""
    items = {}
    remaining = _INLINE_BYTES
    for name, path in sources(base):
        size = None
        if inline:
            try:
                size = path.stat().st_size
            except OSError:
                return None
            remaining -= size
            if remaining < 0 or len(items) >= 24:
                return None
        items[name] = path, size
    parts = {}
    for name in sorted(items, key=rank):
        path, size = items[name]
        data = _dump(path, raw=raw, limit=size)
        if data is None:
            return None
        parts[name] = msgspec.Raw(data)
    return msgspec.json.encode(parts)


def text_preview(path: Path) -> bytes | None:
    if path.stat().st_size > _INLINE_BYTES:
        return None
    # A concurrent replacement may be much larger than the stat result.
    with path.open("rb") as source:
        data = source.read(_INLINE_BYTES + 1)
    if len(data) > _INLINE_BYTES:
        return None
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def text_blocks(path: Path) -> Iterator[bytes]:
    """Match read_bytes().replace(CRLF, LF).replace(CR, LF) across reads."""
    with path.open("rb") as source:
        cr = False
        while part := source.read(256 << 10):
            if cr and part.startswith(b"\n"):
                part = part[1:]
            cr = part.endswith(b"\r")
            yield part.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def resolved_blocks(base: Path) -> Iterator[bytes]:
    """Keep just the current source and a small group of output fragments."""
    items = dict(sources(base))
    part = bytearray(b"{")
    for i, name in enumerate(sorted(items, key=rank)):
        if i:
            part += b","
        part += msgspec.json.encode(name) + b":"
        data = _dump(items[name], raw=True) or b"{}"
        for start in range(0, len(data), _INLINE_BYTES):
            part += data[start : start + _INLINE_BYTES]
            if len(part) >= _INLINE_BYTES:
                yield bytes(part)
                part.clear()
        del data
    part += b"}"
    yield bytes(part)
