"""Small, versioned projections of files shared by all dashboard tabs."""

import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import msgspec
import numpy as np

from prime_rl.dashboard.cache import borrowed_offset

# Bound even the worst case where every selected field is a huge string.
# Store only the small encoded projections. No parsed file, task, or raw
# msgspec view may keep the underlying config alive between requests.
_LIMIT = 128
_MAX_BYTES = 64 * 1024
_cache: OrderedDict[tuple, tuple[tuple, bytes]] = OrderedDict()
_lock = threading.Lock()


def version(path: Path, info: os.stat_result | None = None) -> tuple:
    s = info or path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def read_json(path: Path):
    try:
        return msgspec.json.decode(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return {}


def project(path: Path, projection: Callable[[bytes], dict], *, info: os.stat_result | None = None) -> dict:
    key = path, projection
    try:
        stamp = version(path, info)
        with _lock:
            entry = _cache.get(key)
            if entry and entry[0] == stamp:
                _cache.move_to_end(key)
                return msgspec.json.decode(entry[1])
        if projection is header and path.name == "eval.json" and stamp[2] > 512 << 10:
            value = _eval_header(path, stamp)
            if value is None:  # rotated or rewritten during a paged read
                stamp = version(path)
                value = _eval_header(path, stamp)
                if value is None:
                    return {}
        else:
            value = projection(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return {}  # missing or still being written
    compact = msgspec.json.encode(value)
    if len(compact) <= _MAX_BYTES:
        with _lock:
            _cache[key] = stamp, compact
            _cache.move_to_end(key)
            if len(_cache) > _LIMIT:
                _cache.popitem(last=False)
    return value


def plan_totals(raw: bytes) -> dict:
    """Only one env's step counts are materialized at a time."""
    steps = msgspec.json.decode(raw, type=dict[str, msgspec.Raw])
    return {env: sum(msgspec.json.decode(data, type=dict[str, int]).values()) for env, data in steps.items()}


class _Named(msgspec.Struct):
    name: str | None = None


class _Taskset(msgspec.Struct):
    id: str | None = None
    tasks: msgspec.Raw = msgspec.Raw(b"null")


class _Env(msgspec.Struct):
    id: str | None = None
    taskset: _Taskset | None = None


class _Select(msgspec.Struct):
    limit: int | None = None


_TASK_PAGE = 64 * 1024
_task_page = msgspec.json.Decoder(list[msgspec.Raw]).decode
_NON_STRUCTURAL = bytes(range(256)).translate(None, b'"[]{},')
# Signed bytes for opening (+1), closing (-1), comma and quote (0).
_DEPTH = bytes.maketrans(b'[]{},"', bytes((1, 255, 1, 255, 0, 0)))


_check_page = msgspec.json.Decoder(msgspec.Raw).decode
_TASKS = re.compile(rb'[{,]\s*"tasks"\s*:\s*\[')


def _task_prefix(page: bytes, *, validated: bool = False) -> tuple[int, int]:
    # Common entries share their first bytes. Accept only a whole page
    # of JSON elements, even if the proposed comma is inside a string.
    for width in (12, 6, 4, 2, 0):
        cut = page.rfind(b"," + page[:width], len(page) // 2)
        if cut >= 0:
            break
    if cut < 0:
        return 0, 0
    try:
        # Without strings or arrays, objects can only be empty.
        if b'"' not in page and b"[" not in page:
            if not validated:
                _check_page(b"[" + page[:cut] + b"]")
                if not page[:cut].strip():
                    return 0, 0
            return cut + 1, page.count(b",", 0, cut + 1)
        return cut + 1, len(_task_page(b"[" + page[:cut] + b"]"))
    except msgspec.DecodeError:
        return 0, 0


def _task_count(raw: msgspec.Raw) -> int:
    """Count large task arrays without keeping a Raw object per task."""
    # Preserve dictionary semantics (including duplicate keys).
    if len(raw) < min(_TASK_PAGE, 4096) or memoryview(raw)[0] != ord("["):
        return len(msgspec.json.decode(raw, type=list[msgspec.Raw] | dict[str, msgspec.Raw] | None) or ())
    data = memoryview(raw)[1:-1]
    count = 0
    while len(data) > _TASK_PAGE:
        cut, n = _task_prefix(bytes(data[:_TASK_PAGE]), validated=True)
        if not n:
            # Few very large values can be decoded directly. Every additional
            # task requires at least one comma, even before excluding strings.
            if not count and next(islice(re.finditer(rb",", data), 4096, None), None) is None:
                return len(_task_page(raw))
            return count + _task_tail(data)
        count += n
        data = data[cut:]
    tail = bytes(data)
    if b'"' not in tail and b"[" not in tail:
        return count + tail.count(b",") + bool(tail.strip())
    return count + len(_task_page(b"[" + tail + b"]"))


def _task_tail(data: memoryview) -> int:
    # Irregular or oversized tasks. The outer decoder already validated
    # this array. Count commas outside strings and nested JSON values.
    start, depth, quoted, total = 0, 0, 0, 1
    while start < len(data):
        page = bytes(data[start : start + _TASK_PAGE])
        start += len(page)
        if b"\\" in page:
            # Drop escaped backslashes first. A remaining trailing
            # backslash also escapes the first byte of the next page.
            page = page.replace(b"\\\\", b"").replace(b'\\"', b"")
            start += int(page.endswith(b"\\"))
        if quoted and b'"' not in page:
            continue  # punctuation inside a long string cannot change the count
        marks = page.translate(None, _NON_STRUCTURAL)
        if not marks:
            continue
        chars = np.frombuffer(marks, dtype=np.uint8)
        deltas = np.frombuffer(marks.translate(_DEPTH), dtype=np.int8)
        quotes = np.bitwise_xor.accumulate(chars == ord('"'), dtype=np.uint8)
        outside = quotes == quoted
        quoted ^= int(quotes[-1])
        levels = depth + np.cumsum(deltas * outside, dtype=np.int32)
        total += int(np.count_nonzero((chars == ord(",")) & outside & (levels == 0)))
        depth = int(levels[-1])
    return total


class _Source(msgspec.Struct):
    name: str | None = None
    env: _Env | None = None
    select: _Select | None = None
    group_size: int | None = None

    def taskset(self):
        return self.env and self.env.taskset

    def taskset_id(self):
        taskset = self.taskset()
        return taskset and taskset.id

    def episodes(self, extra: int = 0) -> int | None:
        count = self.select and self.select.limit
        if count is None:
            taskset = self.taskset()
            if not taskset:
                return None
            count = _task_count(taskset.tasks) + extra
            if not count:
                return None
        return count * (self.group_size or 1)


class _Split(msgspec.Struct):
    source: list[_Source] | None = None

    def names(self) -> list[str]:
        return [s.name or "+".join(filter(None, (s.env and s.env.id, s.taskset_id()))) for s in self.source or ()]


class _Config(_Split):
    model: str | _Named | None = None
    data: _Named | None = None
    max_steps: int | None = None
    num_rollouts: int | None = None
    select: _Select | None = None
    env: _Env | None = None
    train: _Split | None = None
    eval: _Split | None = None


def _eval_header(path: Path, stamp: tuple) -> dict | None:
    # The header uses only task counts. Replace complete, validated
    # prefixes with one placeholder per page, retaining the final comma
    # and untouched tail to catch malformed or incomplete arrays.
    out = bytearray()
    page = b""
    skipped = {}
    array_start = None
    with path.open("rb") as source:
        while True:
            if len(page) < _TASK_PAGE:
                page += source.read(_TASK_PAGE - len(page))
            if len(page) < _TASK_PAGE:
                out.extend(page)
                break
            if array_start is not None:
                end, n = _task_prefix(page)
                if not n and len(page) == _TASK_PAGE and b"]" not in page:
                    page += source.read(3 * _TASK_PAGE)
                    end, n = _task_prefix(page)
                if n:
                    skipped[array_start] = skipped.get(array_start, 0) + n - 1
                    out.extend(b"0,")
                    page = page[end:]
                    continue
            if not skipped and len(out) >= 2 * _TASK_PAGE:
                source.seek(0)
                out = source.read()
                break
            marker = _TASKS.search(page) if b'"tasks"' in page else None
            end = marker.end() if marker else len(page) - min(64, _TASK_PAGE // 2)
            out.extend(page[:end])
            array_start = len(out) - 1 if marker else None
            page = page[end:]
        if version(path, os.fstat(source.fileno())) != stamp or version(path) != stamp:
            return None
    if not skipped:
        return header(out)

    # Attribute skipped tasks to the exact array selected by the
    # decoder, including repeated keys and unrelated nested fields.
    cfg = msgspec.json.decode(out, type=_Config)
    data = np.frombuffer(out, dtype=np.uint8)
    extra = {}
    for i, env in enumerate(cfg.source or ()):
        taskset = env.taskset()
        if taskset and memoryview(taskset.tasks)[0] == ord("["):
            tasks = np.frombuffer(taskset.tasks, dtype=np.uint8)
            start = borrowed_offset(data, tasks)
            if start is None:
                return header(path.read_bytes())
            extra[i] = skipped.get(start, 0)
    return _summary(cfg, extra)


def header(raw: bytes | bytearray) -> dict:
    """Decode only the fields on the run card, including legacy single-env evals."""
    cfg = msgspec.json.decode(raw, type=_Config)
    if re.fullmatch(rb"\s*\{\s*\}\s*", raw):
        return {}  # an empty orchestrator config falls back to the trainer
    return _summary(cfg, {})


def _summary(cfg: _Config, extra: dict[int, int]) -> dict:
    totals = {}
    if cfg.source:
        env = "+".join(s.taskset_id() or "?" for s in cfg.source)
        counts = [s.episodes(extra.get(i, 0)) for i, s in enumerate(cfg.source)]
        total = None if None in counts else sum(counts) or None
        totals = {s.name or s.taskset_id() or "?": n for s, n in zip(cfg.source, counts, strict=True)}
    else:
        env = cfg.env and cfg.env.taskset and cfg.env.taskset.id
        total = ((cfg.select and cfg.select.limit) or 0) * (cfg.num_rollouts or 0) or None
    return {
        "model": cfg.model.name if isinstance(cfg.model, _Named) else cfg.model,
        "dataset": cfg.data and cfg.data.name,
        "max_steps": cfg.max_steps,
        "env": env,
        "eval_totals": totals,
        "total_episodes": total,
        "train_envs": cfg.train.names() if cfg.train else [],
        "eval_envs": cfg.eval.names() if cfg.eval else [],
    }


class _Trainer(msgspec.Struct):
    loss: dict | None = None


def loss(raw: bytes) -> dict:
    config = msgspec.json.decode(raw, type=_Trainer).loss
    if config and config.get("type") == "ipo":
        return {"eps": config.get("eps")}
    return {}
