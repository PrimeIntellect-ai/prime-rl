"""Discovery snapshots shared by the picker, console and API."""

import hashlib
import os
import stat
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import msgspec

# Multiple picker requests can overlap outside the catalog lock.
_metadata_workers = threading.Lock()


def descriptor_path(fd: int) -> str | None:
    """Return the kernel's resolved path when procfs is available."""
    if hasattr(os, "O_PATH"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return None
        if os.path.isabs(target) and not target.endswith(" (deleted)"):
            return target
    return None


def resolved_directory(path: Path) -> Path:
    # Linux can canonicalize a directory in one lookup, without walking
    # every ancestor in Python for each root or rank. Keep the normal path checks
    # on other platforms, unavailable procfs or a directory being deleted.
    if hasattr(os, "O_PATH"):
        try:
            fd = os.open(path, os.O_PATH | os.O_DIRECTORY)
            try:
                if target := descriptor_path(fd):
                    return Path(target)
            finally:
                os.close(fd)
        except OSError:
            pass
    return path.resolve()


def directory_map(paths, read, *, worker=None, entries=None, gate=_metadata_workers):
    """Overlap independent, slow root operations without retaining workers."""
    if len(paths) < 8:
        return list(map(read, paths))
    start = monotonic()
    result = [read(path) for path in paths[:2]]
    # A large local listing can take longer than a remote stat.
    work = sum(map(entries, result)) if entries else 0
    if monotonic() - start < 0.0005 + work * 0.00005:
        result.extend(map(read, paths[2:]))
        return result
    try:
        with gate, ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(2, len(paths), 64):
                result.extend(pool.map(worker or read, paths[i : i + 64]))
    except RuntimeError:
        result.extend(map(read, paths[len(result) :]))
    return result


def run_reference(path: str | Path, info: os.stat_result) -> str:
    """Bind active reads to a discovered directory independently of its picker label."""
    raw = os.fsencode(path)
    if not os.path.isabs(raw):
        raw = os.fsencode(Path(path).absolute())
    key = raw + f"\0{info.st_dev}:{info.st_ino}".encode()
    return "." + hashlib.blake2s(key, digest_size=16).hexdigest()


_STAMP = struct.Struct("=QQqq")
# Share single-marker tuples for directories with linked markers.
_MARKERS = {name: (name,) for name in ("configs", "logs", "monitors", "traces.jsonl")}


class _Entry(NamedTuple):
    stamp: bytes | tuple[int, int, int, int] | None
    path: Path | None
    mtime: float
    reference: str
    targets: tuple[str, ...] = ()


def _inspect(entry: os.DirEntry, cached: _Entry | None, root: str) -> _Entry:
    # Readdir often supplies the stat too. Directory changes (including
    # adding/removing a run marker) invalidate the result, even if the
    # parent output directory hasn't changed.
    info = entry.stat()
    # Keep the four stat fields in one allocation per cached directory.
    # Fall back losslessly for wider inode IDs or timestamps.
    try:
        stamp = _STAMP.pack(info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
    except struct.error:
        stamp = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
    if cached is not None and cached.stamp == stamp:
        if not cached.targets:
            return cached
        found = any(os.path.exists(entry.path + os.sep + marker) for marker in cached.targets)
        if found == (cached.path is not None):
            return cached
    cacheable = True
    missing = ()
    prefix = entry.path + os.sep
    for marker in _MARKERS:
        child = prefix + marker
        try:
            if stat.S_ISLNK(os.lstat(child).st_mode):
                # Recheck the target even if the enclosing directory did not
                # change. A valid ordinary marker needs no such probes.
                if not os.path.exists(child):
                    missing += _MARKERS[marker]
                    continue
                targets = _MARKERS[marker]
            else:
                targets = ()
        except FileNotFoundError:
            continue
        except OSError:
            cacheable = False
            continue
        # Share the root and basename strings across the snapshot.
        path = Path(root, entry.name)
        return _Entry(stamp if cacheable else None, path, info.st_mtime, run_reference(entry.path, info), targets)
    return _Entry(stamp if cacheable else None, None, info.st_mtime, "", missing)


def _collect(scan, old: dict[str, _Entry], items: dict[str, _Entry], root: str) -> bool:
    changed = False
    for entry in scan:
        if entry.name.startswith("."):
            continue
        try:
            if not entry.is_dir():
                continue
            prior = old.get(entry.name)
            item = _inspect(entry, prior, root)
        except OSError:
            continue
        items[entry.name] = item
        changed |= item is not prior
    return changed


def _read_root(scan, old: dict[str, _Entry], items: dict[str, _Entry], root: str) -> bool:
    # Probe ordinary local directories serially. On a large, high-latency
    # mount overlap bounded batches of independent metadata lookups.
    start = monotonic()
    changed = _collect(islice(scan, 16), old, items, root)
    if not items or monotonic() - start < 0.004:
        return _collect(scan, old, items, root) or changed
    batch = list(islice(scan, 128))
    if len(batch) < 32:
        return _collect(batch, old, items, root) or changed

    def read(entries):
        page = {}
        dirty = _collect(entries, old, page, root)
        return page, dirty

    try:
        with _metadata_workers, ThreadPoolExecutor(max_workers=4) as pool:
            while batch:
                for page, dirty in pool.map(read, (batch[i : i + 8] for i in range(0, len(batch), 8))):
                    items.update(page)
                    changed |= dirty
                batch = list(islice(scan, 128))
    except RuntimeError:
        # A process near its thread limit can still finish serially.
        changed |= _collect(batch, old, items, root)
        changed |= _collect(scan, old, items, root)
    return changed


class Catalog:
    def __init__(self, entries: dict[Path, dict[str, _Entry]]) -> None:
        self.paths: dict[str, Path] = {}
        self.references: dict[str, str] = {}
        self.modified: dict[str, float] = {}
        if len(entries) == 1:
            # No name collisions or displacement are possible in one root.
            base, children = next(iter(entries.items()))
            for name in sorted(children):
                item = children[name]
                if item.path is not None:
                    self.paths[name] = item.path
                    self.references[item.reference] = name
                    self.modified[name] = item.mtime
            self.by_base = {base: list(self.paths)}
        else:
            self.by_base = self._group(entries)
        self.names = sorted(self.paths, key=self.modified.__getitem__, reverse=True)
        self.version = hashlib.blake2s(msgspec.json.encode(self.names), digest_size=16).hexdigest()

    def _group(self, entries: dict[Path, dict[str, _Entry]]) -> dict[Path, list[str]]:
        groups: dict[str, list[tuple[Path, _Entry]]] = {}
        for base, children in entries.items():
            for name in sorted(children):
                item = children[name]
                if item.path is not None:
                    groups.setdefault(name, []).append((base, item))

        labels: dict[Path, set[str]] = {base: set() for base in entries}
        displaced: list[tuple[Path, float]] = []
        for name, runs in groups.items():
            for base, item in runs:
                key = name if len(runs) == 1 else f"{base.name}:{name}"
                assert item.path is not None
                # Two projects can both use an output directory named 'outputs'.
                # Keep the original winner for existing links, and give any
                # previously shadowed runs distinct, addressable names.
                if key in self.paths:
                    previous = self.paths[key]
                    labels[previous.parent].remove(key)
                    displaced.append((previous, self.modified[key]))
                self.paths[key] = item.path
                self.references[item.reference] = key
                self.modified[key] = item.mtime
                labels[base].add(key)

        suffix: dict[str, int] = {}
        for path, modified in displaced:
            root = path.parent
            number = suffix.get(path.name, 1)
            while True:
                number += 1
                key = f"{root.name}@{number}:{path.name}"
                if key not in self.paths:
                    break
            suffix[path.name] = number
            self.paths[key] = path
            self.references[entries[root][path.name].reference] = key
            self.modified[key] = modified
            labels[root].add(key)
        return {base: sorted(names) for base, names in labels.items()}


class Discovery:
    """Keep only the previous pass. The caller serializes scans."""

    def __init__(self):
        self.previous: dict[Path, dict[str, _Entry]] = {}
        self.catalog = Catalog({})
        self.scanned = False
        self.scan_started = 0
        self.scan_finished = 0.0

    def scan(self, bases: list[Path]) -> Catalog:
        current: dict[Path, dict[str, _Entry]] = {}
        changed = list(self.previous) != bases

        def read(base, small=False):
            old = self.previous.get(base, {})
            if small and len(old) >= 128:
                return None
            items: dict[str, _Entry] = {}
            try:
                with os.scandir(base) as scan:
                    if small:
                        entries = list(islice(scan, 128))
                        if len(entries) == 128:
                            return None
                        dirty = _collect(entries, old, items, str(base))
                    else:
                        dirty = _read_root(iter(scan), old, items, str(base))
            except OSError:
                if small:
                    return None
                dirty = bool(items)  # partial listing on an unavailable mount
            return items, dirty or len(items) != len(old)

        # Large roots parallelize their own batches. Never start nested
        # pools or strand a large listing on one worker among small ones.
        pages = directory_map(bases, read, worker=lambda base: read(base, True), entries=lambda page: len(page[0]))
        for base, page in zip(bases, pages, strict=True):
            current[base], dirty = page if page is not None else read(base)
            changed |= dirty
        if changed:
            self.previous = current
            self.catalog = Catalog(current)
        self.scanned = True
        return self.catalog
