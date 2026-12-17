"""Local dashboard for prime-rl runs: logs, metrics, rollout traces, and reports.

This package is fully AI-generated and maintained by agents - it is not meant to be read or edited by humans. Change it by asking an agent, and verify through the browser smoke tests.

Reads everything from run output directories (the file monitor's metrics and trace
streams, logs/attempt_N) — no wandb or network required. Usage:

    uv run dashboard [output_dir ...] [--port 7788] [--host 127.0.0.1]

Multiple output directories can be tracked at once.
"""

import argparse
import asyncio
import errno
import hashlib
import heapq
import math
import os
import sqlite3
import stat
import struct
import sys
import tempfile
import threading
import time
import weakref
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from functools import lru_cache
from itertools import repeat
from pathlib import Path
from typing import Annotated

import msgspec
import numpy as np
import pyzstd

from prime_rl.configs.base import default_output_dir
from prime_rl.dashboard import citations, metadata
from prime_rl.dashboard import configs as config_docs
from prime_rl.dashboard.branches import BranchPaths
from prime_rl.dashboard.cache import ROW_PROBE, finish_line, index_cache
from prime_rl.dashboard.discovery import Catalog, Discovery, directory_map, resolved_directory, run_reference
from prime_rl.dashboard.episodes import Filter, IndexChanged, Source, episode_index, recent_page
from prime_rl.dashboard.episodes import etag as episode_etag
from prime_rl.dashboard.live import LivePageFull, live_table, live_transcript, live_viewer, view_snapshot
from prime_rl.dashboard.logs import MAX_LOG_CHUNK, PAGE_BYTES, LogCursor, LogFiles, LogPageFull, log_listing
from prime_rl.dashboard.metadata import read_json
from prime_rl.dashboard.metrics import MAX_SERIES, MetricIndex, catalog_tag, finish_metric, metric_index
from prime_rl.dashboard.projection import (
    FramedRecord,
    RecordView,
    cached_projection,
    projection,
    record_key,
    record_tag,
    snapshot,
    snippet,
)
from prime_rl.dashboard.rendering import INLINE_TOKENS, TEXT_PAGE, Branch, decoder_mode
from prime_rl.dashboard.series import summary_index
from prime_rl.dashboard.signals import (
    PAGE_TOKENS,
    SIGNAL_FIELDS,
    BinaryValues,
    LocatedSignals,
    SignalIndex,
    packed_update,
)
from prime_rl.dashboard.signals import float_values as _float_values
from prime_rl.dashboard.transcript import read_transcript, transcript_progress
from prime_rl.entrypoints.dashboard import DAEMON_FILE, DIRS_FILE, STATE_DIR, register_dirs, registry_lock
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_path, open_chunk
from prime_rl.monitors.file.traces.live import live_path
from prime_rl.monitors.file.traces.update import STREAM_FIELDS, fold_trace_updates
from prime_rl.utils.pathing import get_eval_plan_path, get_file_monitor_dir, get_platform_run_path
from prime_rl.utils.process import set_proc_title

try:
    import uvicorn
    from anyio import from_thread
    from fastapi import FastAPI, Header, HTTPException, Query, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from starlette.datastructures import Headers, MutableHeaders
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from prime_rl.dashboard.assets import mount_assets
    from prime_rl.dashboard.compression import Compression, encoding
except ModuleNotFoundError as error:  # the dashboard ships as an extra
    raise SystemExit("the dashboard needs the 'dashboard' extra - install with `uv sync --extra dashboard`") from error

STATIC_DIR = Path(__file__).parent / "static"
MASTER_LOGS = {"trainer.log", "orchestrator.log", "inference.log", "eval.log"}

# A direct link can speculatively fetch its first page before the picker
# identifies a new owner of that public name. Record the actual directory
# used by the worker thread and echo only its opaque reference.
_prefetch: ContextVar[list[str] | None] = ContextVar("prefetch", default=None)


MAX_POST_BYTES = 8 << 20


class _DashboardHTTP:
    """Bound JSON input before FastAPI buffers it and tag speculative reads with their source."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        sources: list[str] | None = [] if (b"x-prime-prefetch", b"1") in scope.get("headers", ()) else None

        async def respond(message: Message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Cross-Origin-Resource-Policy"] = "same-origin"
                headers.setdefault("Cache-Control", "no-store")
                if sources:
                    headers["X-Prime-Run"] = sources[0] if len(set(sources)) == 1 else "changed"
                    headers.append("Vary", "X-Prime-Prefetch")
            await send(message)

        post = scope["method"] == "POST"
        if post and Headers(scope=scope).get("sec-fetch-site") == "cross-site":
            return await Response(status_code=403)(scope, receive, respond)
        remaining = MAX_POST_BYTES

        async def bounded() -> Message:
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "dashboard request too large")
            return message

        token = _prefetch.set(sources)
        try:
            await self.app(scope, bounded if post else receive, respond)
        finally:
            _prefetch.reset(token)


app = FastAPI()
app.add_middleware(Compression)
app.add_middleware(_DashboardHTTP)
output_dirs: list[Path] = [default_output_dir()]

# run id -> run dir, rebuilt on every /api/runs poll; ids are the run name,
# qualified with the output dir's basename when two dirs hold the same name
_run_registry: dict[str, Path] = {}

_tokenizer_lock = threading.Lock()
_decode_lock = threading.Lock()


@lru_cache(maxsize=1)
def _registered_dirs(stamp: tuple) -> list[Path]:
    return [Path(d) for d in msgspec.json.decode(DIRS_FILE.read_bytes(), type=list[str])]


def registered_dirs() -> list[Path]:
    """Notice atomic replacement even if dirs.json has the same timestamp."""
    try:
        return _registered_dirs(metadata.version(DIRS_FILE))
    except (OSError, ValueError):
        return []


isolated = False


def _directory_info(path: Path) -> os.stat_result | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info if stat.S_ISDIR(info.st_mode) else None


def _directory_id(path: Path) -> tuple[int, int] | None:
    info = _directory_info(path)
    return (info.st_dev, info.st_ino) if info else None


def tracked_dirs() -> list[Path]:
    """One dashboard per user serves everything: the dirs it was started with
    plus every dir any launcher (or other dashboard start) has registered.
    --isolated opts out: only the CLI dirs, no registry."""
    dirs = list(output_dirs)
    if isolated:
        return dirs
    known = set(dirs)
    others = [d for d in registered_dirs() if d not in known]
    if not others:
        return dirs
    # Distinct directories cannot resolve to the same path. Only walk
    # ancestors for possible aliases, retaining distinct bind mounts.
    ids = directory_map(dirs + others, _directory_id)
    initial = len(dirs)
    identities = {}
    for path, identity in zip(dirs, ids[:initial], strict=True):
        identities.setdefault(identity, []).append(path)
    resolved = {}
    for path, identity in zip(others, ids[initial:], strict=True):
        if identity is None:
            continue
        if identity in identities:
            if identity not in resolved:
                resolved[identity] = {resolved_directory(d) for d in identities[identity]}
            if resolved_directory(path) in resolved[identity]:
                continue
        dirs.append(path)
    return dirs


def _directory_label() -> str:
    return ", ".join(map(str, directory_map(output_dirs, resolved_directory)))


_discovery = Discovery()
_discovery_lock = threading.Lock()


def _catalog(*, cold: bool = False, lookup: str | None = None, terminal: bool = False) -> Catalog:
    global _run_registry
    requested = time.monotonic_ns()
    with _discovery_lock:
        # Coalesce queued refreshes only when a completed scan began
        # after this request. A public lookup may already be resolved.
        catalog = _discovery.catalog
        if (cold and _discovery.scanned) or _discovery.scan_started > requested or lookup in _run_registry:
            return catalog
        # The terminal can reuse browser refreshes during its three-second
        # polling interval. Browser requests keep their existing freshness.
        if terminal and _discovery.scanned and time.monotonic() - _discovery.scan_finished < 3:
            return catalog
        started = time.monotonic_ns()
        catalog = _discovery.scan(list(dict.fromkeys(tracked_dirs())))
        _discovery.scan_started = started
        _discovery.scan_finished = time.monotonic()
        _run_registry = catalog.paths
        return catalog


def scan_runs() -> dict[str, Path]:
    return _catalog().paths


def get_run_dir(run: str) -> Path:
    private = len(run) == 33 and run.startswith(".") and ":" not in run
    if private:
        # Hidden basenames are skipped and every qualified name contains
        # a colon. Only the current catalog may resolve a private handle.
        # A non-interactive server can restart while a browser is already open.
        catalog = _discovery.catalog if _discovery.scanned else _catalog(cold=True)
        name = catalog.references.get(run)
        path = catalog.paths[name] if name is not None else None
    else:
        path = _run_registry.get(run) or _catalog(lookup=run).paths.get(run)
    if path is None or (info := _directory_info(path)) is None or (private and run_reference(path, info) != run):
        raise HTTPException(404, "run is no longer available" if private else f"run {run} not found")
    if not private and (sources := _prefetch.get()) is not None:
        sources.append(run_reference(path, info))
    return path


def safe_child(base: Path, rel: str, *, suffix: str | None = None) -> Path:
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()) or (suffix and path.suffix != suffix) or not path.is_file():
        raise HTTPException(404, f"{rel} not found")
    return path


def _attempts(parent: Path) -> list[int]:
    try:
        with os.scandir(parent) as entries:
            return sorted(
                int(name[8:])
                for entry in entries
                if (name := entry.name).startswith("attempt_") and name[8:].isdecimal() and entry.is_dir()
            )
    except OSError:
        return []


def _linked_attempt(parent: Path) -> int | None:
    try:
        target = Path(os.readlink(parent / "latest")).name
    except OSError:
        return None  # legacy run or a copy without preserved symlinks
    if target.startswith("attempt_") and target[8:].isdecimal():
        return int(target[8:])
    return None


def _attempt_number(parent: Path, attempt: str, attempts: list[int]) -> int | None:
    if attempt != "latest":
        if not attempt.isdecimal() or len(attempt) > 20:
            raise HTTPException(400, "invalid attempt")
        return int(attempt)
    if not attempts:
        return None
    linked = _linked_attempt(parent)
    return linked if linked is not None and linked in attempts else attempts[-1]


def config_attempt_numbers(run_dir: Path) -> list[int]:
    return _attempts(run_dir / "configs")


@lru_cache(maxsize=128)
def _copied_attempt(configs: Path, stamp: tuple) -> tuple[Path, int | None] | None:
    # A copied tree can lack 'latest'. Cache only its newest attempt.
    # A linked attempt can change without touching the parent directory,
    # so keep scanning when the numbered attempts include symlinks.
    latest = None
    with os.scandir(configs) as entries:
        for entry in entries:
            if not (name := entry.name).startswith("attempt_") or not name[8:].isdecimal():
                continue
            if entry.is_symlink():
                return None
            if entry.is_dir():
                number = int(name[8:])
                if latest is None or number > latest:
                    latest = number
    return (configs / f"attempt_{latest}", latest) if latest is not None else (configs, None)


def config_attempt_dir(
    run_dir: Path, attempt: str = "latest", attempts: list[int] | None = None
) -> tuple[Path, int | None]:
    """Return one config attempt root, with a fallback for legacy run layouts."""
    configs = run_dir / "configs"
    if attempts is None:
        # Header and metric reads need only one attempt. Keep resolving
        # even absolute 'latest' links by number within this run.
        selected = _linked_attempt(configs) if attempt == "latest" else None
        if attempt.isdecimal() and len(attempt) <= 20:
            selected = int(attempt)
        if selected is not None:
            target = configs / f"attempt_{selected}"
            if _directory_info(target):
                return target, selected
        if selected is None and attempt == "latest":
            try:
                copied = _copied_attempt(configs, metadata.version(configs))
            except OSError:
                return configs, None
            if copied is not None:
                return copied
        attempts = config_attempt_numbers(run_dir)
    if not attempts:
        return configs, None
    n = _attempt_number(configs, attempt, attempts)
    return configs / f"attempt_{n}", n


def _resolved(configs: Path) -> Path:
    resolved = configs / "resolved"
    return resolved if resolved.is_dir() else configs


def resolved_config_dir(run_dir: Path, attempt: str = "latest") -> Path:
    return _resolved(config_attempt_dir(run_dir, attempt)[0])


def _run_header(configs: Path, *, kind_only: bool = False) -> tuple[str, dict]:
    # Pretraining uses the same trainer as SFT. An early catalog request
    # needs only the type. The picker may already be reading a large config.
    for stem, kind in (
        ("sft", "sft"),
        ("pretrain", "sft"),
        ("orchestrator", "rl"),
        ("trainer", "rl"),
        ("eval", "eval"),
    ):
        path = configs / f"{stem}.json"
        info = _optional_stat(path)
        if not info or not stat.S_ISREG(info.st_mode):
            continue
        if kind_only:
            return kind, {}
        header = metadata.project(path, metadata.header, info=info)
        if stem == "orchestrator" and not header:
            header = metadata.project(configs / "trainer.json", metadata.header)
        return kind, header
    return "other", {}


def attempt_numbers(run_dir: Path) -> list[int]:
    return _attempts(run_dir / "logs")


def metrics_file(run_dir: Path) -> Path:
    """The run's metric stream, as the file monitor dumps it."""
    return get_file_monitor_dir(run_dir) / "metrics.jsonl"


def latest_step(run_dir: Path) -> int | None:
    path = traces_file(run_dir)
    if path is None or not get_annotations_dir(run_dir).is_dir():
        return None
    with browse_index(run_dir, path) as table:
        return table.latest_step()


class _MetricStart(msgspec.Struct):
    time: int | float | None = None


@lru_cache(maxsize=128)
def _first_metric_time(path: Path, version: tuple) -> float | None:
    with path.open("rb") as f:
        try:
            raw = f.readline(ROW_PROBE)
            if len(raw) == ROW_PROBE and not raw.endswith(b"\n"):
                raw = finish_metric(f, raw, os.fstat(f.fileno()).st_size, allow_tail=True)
            first = msgspec.json.decode(raw, type=_MetricStart)
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            return None
    return first.time if type(first.time) in (int, float) else None


@index_cache(maxsize=128)
def _metric_lock(path: Path):
    # The picker and a direct catalog request can arrive together.
    # Coalesce even a cold LRU miss without serializing unrelated runs.
    return threading.Lock()


def _optional_stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError as error:
        # Match Path.is_file/is_dir for a missing path or a broken link.
        if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP):
            raise
        return None


def _directory_mtime(path: Path) -> float | None:
    info = _optional_stat(path)
    return info.st_mtime if info and stat.S_ISDIR(info.st_mode) else None


def metric_start(metrics: Path, run_type: str, resolved: Path, info: os.stat_result | None = None) -> float | None:
    """An eval may publish its first metric only at the end of the epoch."""
    if run_type == "eval" and (created := _directory_mtime(resolved)) is not None:
        return created
    info = info or _optional_stat(metrics)
    if info and stat.S_ISREG(info.st_mode):
        try:
            with _metric_lock(metrics):
                value = _first_metric_time(metrics, metadata.version(metrics, info))
        except FileNotFoundError:
            value = None  # rotated between stat and open
        if value is not None:
            return value
    return _directory_mtime(resolved)


def run_meta(run_dir: Path, *, progress: bool = True, compact: bool = False) -> dict:
    configs = run_dir / "configs"
    resolved = resolved_config_dir(run_dir)
    run_type, config = _run_header(resolved)

    def envs(split: str) -> list[str]:
        names = {p.stem for p in (resolved / "envs" / split).glob("*.json")}
        names.update(config.get(f"{split}_envs", ()))
        return sorted(name for name in names if name)

    metrics_path = metrics_file(run_dir)
    metrics_info = _optional_stat(metrics_path)
    started = (
        metric_start(metrics_path, run_type, resolved, metrics_info) if metrics_info else _directory_mtime(resolved)
    )
    updated = metrics_info.st_mtime if metrics_info and stat.S_ISREG(metrics_info.st_mode) else None
    # Liveness reads every artifact the processes touch: an eval ships its metrics at
    # epoch end and its first episode can take minutes, but its log ticks every few
    # seconds. The launch itself is the start until a metrics row says otherwise.
    stream = traces_file(run_dir)
    touched = []
    for path in (run_dir / "logs" / "latest").glob("*.log"):
        try:
            touched.append(path.stat().st_mtime)
        except FileNotFoundError:
            continue  # rotated away between the listing and the stat
    stream_info = _optional_stat(stream) if stream is not None else None
    if stream_info:
        touched.append(stream_info.st_mtime)
    if touched:
        updated = max(touched + ([updated] if updated is not None else []))
    # An eval has no step horizon; it is complete when its file monitor finalized, which
    # only a clean exit does: the stream's live chunk is sealed and nothing plain is left.
    finished = (
        run_type == "eval"
        and stream is not None
        and stream_info is not None
        and stat.S_ISDIR(stream_info.st_mode)
        and not any(stream.glob("*.jsonl"))
    )
    plan_path = get_eval_plan_path(run_dir)
    # The browser only consumes names and the total over each env's epochs.
    plan = (
        {"eval_expected": metadata.project(plan_path, metadata.plan_totals)}
        if compact
        else {"eval_plan": read_json(plan_path)}
    )
    platform_path = get_platform_run_path(run_dir)
    platform = read_json(platform_path) if platform_path.is_file() else None
    info = run_dir.stat()
    created = _directory_mtime(configs)
    status = (
        {"last_step": latest_step(run_dir) if stream_info else None}
        if progress
        else {"has_traces": stream_info is not None}
    )
    return {
        "name": run_dir.name,
        "type": run_type,
        **({"run_ref": run_reference(run_dir, info)} if compact and not progress else {}),
        "finished": finished,
        **plan,
        "platform": platform,
        "model": config.get("model"),
        "dataset": config.get("dataset"),
        "env": config.get("env"),
        "total_episodes": config.get("total_episodes"),
        "eval_totals": config.get("eval_totals", {}),
        "max_steps": config.get("max_steps"),
        "train_envs": envs("train"),
        "eval_envs": envs("eval"),
        "has_metrics": metrics_info is not None,
        **status,
        "started": started,
        "updated": updated,
        "created": created if created is not None else info.st_mtime,
        "mtime": info.st_mtime,
    }


_INSTANCE = os.urandom(16).hex()


@app.exception_handler(IndexChanged)
async def _index_changed(_request: Request, _error: IndexChanged) -> Response:
    return JSONResponse({"detail": "episode index changed"}, status_code=409)


@app.get("/api/health", include_in_schema=False)
async def dashboard_health() -> Response:
    # Launchers must be able to find this daemon even while all the file
    # readers are busy, without scanning every registered run.
    return Response(status_code=204, headers={"X-Prime-Dashboard": _INSTANCE, "Cache-Control": "no-store"})


@app.get("/api/runs")
def list_runs(selected: str | None = None) -> dict:
    """The picker needs names and one run's header. The full listing remains
    available to API clients that need all runs' progress."""
    catalog = _catalog()
    registry = catalog.paths
    runs = [{"name": name, "mtime": catalog.modified[name]} for name in catalog.names]
    if selected is None:
        runs = [dict(run_meta(registry[r["name"]]), name=r["name"]) for r in runs]
    elif runs:
        current = next((r for r in runs if r["name"] == selected), runs[0])
        name = current["name"]
        current.update(run_meta(registry[name], progress=False), name=name)
    return {"output_dir": _directory_label(), "runs": runs}


@app.get("/api/picker")
def picker(selected: str = "", version: str = "", config: bool = False, ref: str = "") -> Response:
    """The UI consumes only ordered names and the selected header.

    Keep /api/runs available, including modification times and progress,
    for other clients. A live poll needs no names if their order is stable.
    """
    return _picker(selected, version, config, ref)


@app.post("/api/picker")
def comparison_picker(peers: list[str], selected: str = "", version: str = "", ref: str = "") -> Response:
    return _picker(selected, version, False, ref, peers)


def _picker(selected: str, version: str, config: bool, ref: str, peers: list[str] | None = None) -> Response:
    catalog = _catalog()
    data = {"output_dir": _directory_label(), "version": catalog.version}
    if peers:
        data["peers"] = {key: catalog.references[key] for key in peers if key in catalog.references}
    if catalog.version != version:
        data["names"] = catalog.names
    if ref:
        if ref not in catalog.references:
            data["missing"] = True
            return Response(msgspec.json.encode(data), media_type="application/json")
        selected = catalog.references[ref]
    if catalog.names:
        name = selected if selected in catalog.paths else catalog.names[0]
        current = dict(run_meta(catalog.paths[name], progress=False, compact=True), name=name)
        if ref and current["run_ref"] != ref:
            data["missing"] = True
            return Response(msgspec.json.encode(data), media_type="application/json")
        data["current"] = current
        if config:
            data["config"] = _manifest(catalog.paths[name], "latest", True)
    return Response(msgspec.json.encode(data), media_type="application/json")


@app.get("/api/runs/{run}")
def get_run(run: str, progress: bool = True, compact: bool = False) -> dict:
    return run_meta(get_run_dir(run), progress=progress, compact=compact)


# ---------------------------------------------------------------------------- logs


def log_component(parts: tuple[str, ...]) -> tuple[str, str]:
    """Map a path relative to the attempt dir to (component, label)."""
    stem = parts[-1].removesuffix(".log") or ".log"
    if len(parts) == 1:
        return {
            "trainer.log": ("trainer", "trainer"),
            "orchestrator.log": ("orch", "orchestrator"),
            "inference.log": ("infer", "inference"),
            "eval.log": ("eval", "eval"),
        }.get(parts[0], ("other", parts[0]))
    if parts[0] == "trainer":
        if parts[1] == "torchrun":  # trainer/torchrun/<rdzv>/attempt_0/<rank>/std{out,err}.log
            return "trainer", f"rank{parts[-2]}/{stem}"
        return "trainer", stem
    if parts[0] == "inference":
        return "infer", stem
    if parts[0] == "envs" and len(parts) == 3:  # envs/<split>/<env>.log
        return f"env:{stem}", f"{stem} ({parts[1]})"
    return "other", os.path.join(*parts[:-1], stem)


@app.get("/api/runs/{run}/logfiles", response_model=None)
def list_logfiles(run: str, attempt: str = "latest", initial: bool = False, pack: bool = False) -> dict | Response:
    run_dir = get_run_dir(run)
    attempts = attempt_numbers(run_dir)
    attempt_num = _attempt_number(run_dir / "logs", attempt, attempts) or 0
    attempt_dir = Path("logs") / f"attempt_{attempt_num}"
    files = []
    # Include unscoped env logs from runs created before attempt-scoped eval logging.
    for scope in (attempt_dir, Path("logs/envs")):
        for parts, size in log_listing(run_dir, scope):
            if scope == attempt_dir:
                component, label = log_component(parts)
            else:
                stem = Path(parts[-1]).stem
                component, label = f"env:{stem}", f"{stem} (eval)"
            files.append(
                {
                    "id": os.path.join(scope, *parts),
                    "component": component,
                    "label": label,
                    "size": size,
                    "master": scope == attempt_dir and len(parts) == 1 and parts[0] in MASTER_LOGS,
                }
            )
    listing = {"attempt": attempt_num, "attempts": attempts, "files": files}
    # Packed log chunks bypass HTTP compression. Keep very large rank
    # catalogs separate so they still receive normal metadata compression.
    if not initial or len(files) > 512:
        return listing
    # Match the default panes and preserve their tie order. The client
    # verifies the IDs before using the page (component overrides opt out).
    fixed = ("trainer", "orch", "infer", "eval")
    selected = {}
    envs = []
    for file in files:
        comp = file["component"]
        if comp.startswith("env:"):
            envs.append(file["id"])
        elif comp in fixed and (file["master"] or comp not in selected):
            selected[comp] = file["id"]
    ids = ([selected[c] for c in fixed if c in selected] + envs)[:256]
    return _log_page(run_dir, [LogCursor(id) for id in ids], False, pack, {"listing": listing, "ids": ids})


@app.post("/api/runs/{run}/logs")
def read_logs(run: str, cursors: list[LogCursor], older: bool = False, pack: bool = False) -> Response:
    """One metadata line then contiguous raw chunks, with unchanged files omitted."""
    return _log_page(get_run_dir(run), cursors, older, pack)


def _log_page(run_dir: Path, cursors: list[LogCursor], older: bool, pack: bool, extra: dict | None = None) -> Response:
    files = LogFiles(run_dir)
    chunks, data = [], []
    used = 0
    count = 0
    headers = {}
    for i, cursor in enumerate(cursors[:256]):
        try:
            chunk = files.read(cursor, older, PAGE_BYTES - used)
        except LogPageFull:
            break
        except (OSError, ValueError, RuntimeError):
            # One worker disappearing during rotation mustn't block the rest.
            chunk = None
        if chunk is not None:
            header, body = chunk
            if used + len(body) > PAGE_BYTES:
                break
            used += len(body)
            # Compress complete, independently readable blocks once. Clients
            # that support streaming inflate can keep them packed in memory.
            if pack and len(body) >= 32768 and not header["left"] and body.endswith(b"\n"):
                packed = zlib.compress(body, level=1)
                if len(packed) < len(body):
                    body = packed
                    header["packed"] = len(packed)
                    headers["Content-Encoding"] = "identity"
            chunks.append({"index": i, **header})
            data.append(body)
        count += 1
    index = msgspec.json.encode({"count": count, "chunks": chunks, **(extra or {})})
    return Response(b"".join([index, b"\n", *data]), media_type="application/octet-stream", headers=headers)


@app.get("/api/runs/{run}/log")
def read_log(run: str, file: str, start: int | None = None, end: int | None = None, tail: int | None = None) -> dict:
    path = safe_child(get_run_dir(run), file)
    size = path.stat().st_size
    if tail is not None:
        start = max(0, size - max(0, tail))
    start = max(0, min(start or 0, size))
    with path.open("rb") as f:
        f.seek(start)
        stop = size if end is None else min(end, size)
        data = f.read(max(0, min(MAX_LOG_CHUNK, stop - start)))
    if tail is not None and start > 0:  # snap the head to a line boundary
        cut = data.find(b"\n")
        if cut != -1:
            start += cut + 1
            data = data[cut + 1 :]
    chunk_end = start + len(data)
    if end is None and chunk_end == size:
        # Read to EOF: drop a partially-written trailing line so follow-mode gets whole lines.
        last_nl = data.rfind(b"\n")
        if last_nl != -1 and last_nl + 1 < len(data):
            data = data[: last_nl + 1]
            chunk_end = start + len(data)
    return {"text": data.decode("utf-8", errors="replace"), "start": start, "end": chunk_end}


# ------------------------------------------------------------------------- configs


def _manifest(run_dir: Path, attempt: str, preview: bool) -> dict:
    attempts = config_attempt_numbers(run_dir)
    parent, number = config_attempt_dir(run_dir, attempt, attempts)
    base = _resolved(parent)
    files = sorted((p.name for p in parent.glob("*.toml") if p.is_file()), key=config_docs.rank)
    content = {}
    if preview:
        # Keep the first paint to one bounded request, including both
        # formats on ordinary launches. Fetch large documents on demand.
        for name in [*files[:1], "command.txt"]:
            try:
                path = safe_child(parent, name)
                if (data := config_docs.text_preview(path)) is not None:
                    content[name] = data.decode()
            except (OSError, ValueError, HTTPException):
                continue
        resolved = config_docs.resolved(base, inline=True)
        if resolved and resolved != b"{}":
            content["resolved"] = resolved.decode()
        if resolved != b"{}":
            files.append("resolved")
    elif next(config_docs.sources(base), None) is not None:
        files.append("resolved")
    if (parent / "command.txt").is_file():
        files.append("command.txt")
    result = {"attempt": number, "attempts": attempts, "files": files}
    if preview:
        result["content"] = content
    return result


@app.get("/api/runs/{run}/configs")
def list_configs(run: str, attempt: str = "latest", preview: bool = False) -> dict:
    """Each launch TOML and the resolved JSON tree. The browser can
    request small artifacts together with this listing."""
    return _manifest(get_run_dir(run), attempt, preview)


def _config_file(run_dir: Path, file: str, attempt: str) -> Path:
    configs_dir, _ = config_attempt_dir(run_dir, attempt)
    return safe_child(configs_dir, file, suffix=".txt" if file == "command.txt" else ".toml")


@app.get("/api/runs/{run}/config")
def read_config(run: str, file: str, attempt: str = "latest") -> dict:
    run_dir = get_run_dir(run)
    if file == "resolved":
        content = (config_docs.resolved(resolved_config_dir(run_dir, attempt)) or b"{}").decode()
    else:
        content = _config_file(run_dir, file, attempt).read_text(encoding="utf-8")
    return {"file": file, "content": content}


@app.get("/api/runs/{run}/config/content")
def config_content(run: str, file: str, attempt: str = "latest") -> Response:
    """Serve documents without another enclosing JSON string."""
    run_dir = get_run_dir(run)
    if file == "resolved":
        base = resolved_config_dir(run_dir, attempt)
        data = config_docs.resolved(base, inline=True)
        if data is None:
            return _DocumentStream(config_docs.resolved_blocks(base), "text/plain")
    else:
        path = _config_file(run_dir, file, attempt)
        data = config_docs.text_preview(path)
        if data is None:
            return _DocumentStream(config_docs.text_blocks(path), "text/plain")
    return Response(data, media_type="text/plain")


class _DocumentStream(StreamingResponse):
    def __init__(self, parts, media_type: str):
        first = next(parts, b"")  # Open and read before committing the status code.
        reading = threading.Lock()
        stopped = threading.Event()

        def stop():
            # Cancelling the task does not interrupt a thread already in
            # next(). Let that reader close the generator when it returns.
            stopped.set()
            if reading.acquire(blocking=False):
                try:
                    parts.close()
                finally:
                    reading.release()

        def chunks():
            yield first
            while True:
                with reading:
                    chunk = next(parts, None)
                if stopped.is_set():
                    stop()
                    return
                if chunk is None:
                    return
                yield chunk

        self._stop = stop
        super().__init__(chunks(), media_type=media_type)

    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            self._stop()


# ------------------------------------------------------------------------- reports


def report_title(path: Path) -> str | None:
    """`title:` from the frontmatter block, scanning only the first bytes of the file."""
    try:
        with path.open("r", errors="replace") as f:
            head = f.read(4096)
    except OSError:
        return None
    if not head.startswith("---"):
        return None
    for line in head.splitlines()[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        if key.strip() == "title":
            return value.strip().strip("\"'") or None
    return None


@lru_cache(maxsize=2048)
def _report_title(path: Path, stamp: tuple[int, ...]) -> str | None:
    return report_title(path)


def _small_report(path: Path, size: int) -> str | None:
    # Another process may have replaced or extended this report since stat.
    with path.open("r", errors="replace") as source:
        if os.fstat(source.fileno()).st_size != size:
            return None
        text = source.read(size + 1)
    return text if len(text) <= size else None


def _reports(run_dir: Path, version: str | None, selected: str, previous: str = "") -> dict:
    """A poll still notices in-place edits without reopening all the files."""
    directory = run_dir / "reports"
    rows = []
    digest = hashlib.blake2s(digest_size=12)
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith(".md"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                tag = hashlib.blake2s(repr((entry.name, stamp)).encode(), digest_size=12).digest()
                digest.update(tag)
                rows.append((entry.name, st.st_mtime, stamp, tag))
    except FileNotFoundError:
        pass
    current = digest.hexdigest()
    if version == current:
        return {"version": current}
    # Replacing just the selected file's tag must recover the client's
    # exact listing digest, including the directory order used to break
    # ties. Any other change falls back to a complete listing.
    single = False
    if version and selected and len(previous) == 24 and all(c in "0123456789abcdef" for c in previous):
        old_tag = bytes.fromhex(previous)
        prior = hashlib.blake2s(digest_size=12)
        for name, _, _, tag in rows:
            prior.update(old_tag if name == selected else tag)
        single = prior.hexdigest() == version
    rows.sort(key=lambda r: r[1], reverse=True)
    if single:
        index = next(i for i, row in enumerate(rows) if row[0] == selected)
        rows = [rows[index]]
    reports = []
    for name, mtime, stamp, tag in rows:
        row = {"file": name, "title": _report_title(directory / name, stamp), "mtime": mtime, "size": stamp[2]}
        if version is not None:
            row["version"] = tag.hex()
        reports.append(row)
    data = {"updated": reports[0], "index": index} if single else {"reports": reports}
    if version is not None:
        data["version"] = current
        if (not version or single) and reports:
            # Initial loads and single edits can display a small report in one round trip.
            first = next((row for row in reports if row["file"] == selected), reports[0])
            if first["size"] <= 128 * 1024:
                try:
                    path = safe_child(directory, first["file"], suffix=".md")
                    if (text := _small_report(path, first["size"])) is not None:
                        data["preview"] = {"file": first["file"], "text": text}
                except (OSError, HTTPException):
                    pass
    return data


@app.get("/api/runs/{run}/reports")
def list_reports(run: str, version: str | None = None, selected: str = "", previous: str = "") -> dict:
    """Markdown reports under <run>/reports/, newest first."""
    return _reports(get_run_dir(run), version, selected, previous)


class _ReportStream(_DocumentStream):
    """Keep the ordinary JSON envelope without materializing its largest string twice."""

    def __init__(self, path: Path, file: str):
        super().__init__(self._encode(path, file), "application/json")

    @staticmethod
    def _encode(path: Path, file: str):
        with path.open("r", errors="replace") as source:
            stat = os.fstat(source.fileno())
            prefix = b'{"file":' + msgspec.json.encode(file) + b',"text":"'
            # TextIO handles UTF-8 and universal newlines across boundaries.
            # Each chunk is a complete JSON string. Retain just its contents.
            while text := source.read(256 << 10):
                yield prefix + msgspec.json.encode(text)[1:-1]
                prefix = b""
            yield prefix + b'",' + msgspec.json.encode({"mtime": stat.st_mtime, "size": stat.st_size})[1:]


@app.get("/api/runs/{run}/report", response_model=dict)
def read_report(run: str, file: str, plain: bool = False) -> dict | Response:
    path = safe_child(get_run_dir(run) / "reports", file, suffix=".md")
    # The report reader already has the file metadata from discovery.
    # Send just the text, preserving universal newlines across chunks.
    if plain:
        return _DocumentStream(config_docs.text_blocks(path), "text/plain")
    stat = path.stat()
    if stat.st_size < 1 << 20 and (text := _small_report(path, stat.st_size)) is not None:
        return {"file": file, "text": text, "mtime": stat.st_mtime, "size": stat.st_size}
    return _ReportStream(path, file)


@app.post("/api/runs/{run}/citations")
def check_citations(run: str, quotes: list[citations.Quote]) -> Response:
    """Check a batch without transferring the episodes to the browser.

    Return a contiguous prefix. Give slow readers a chance to cancel
    between scans, including repeated citations of the same large record.
    A null verdict asks the browser to use its full formatting rules.
    """
    if not 1 <= len(quotes) <= 128:
        raise HTTPException(400, "expected 1-128 citations")
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    keys = {q.episode for q in quotes}
    table = episode_index(run_dir, STATE_DIR / "episodes-v3")
    locations = table.preview_citations(get_index_path(path), keys) if not table.sources and path.is_dir() else None
    if locations is None:
        with browse_index(run_dir, path) as table:
            locations = table.locate_episodes(keys)
    # The reader lock must not cover any transcript I/O.
    until = time.monotonic() + 0.25
    results = []
    current = None
    evidence = None
    annotated = get_annotations_dir(run_dir).is_dir()
    for batch in citations.batches(quotes):
        if results and time.monotonic() >= until:
            break
        q = batch[0]
        hits = locations[q.episode]
        if len(hits) != 1:
            reason = "is not unique" if hits else "not found"
            results.extend([citations.failure(f"episode {q.episode} {reason}")] * len(batch))
            continue
        if current != q.episode:
            current = q.episode
            evidence = None
            line, at = hits[0]
            try:
                with _episode_stream(path, line, at) as stream:
                    evidence = citations.Evidence(path, line, stream, annotated)
            except (ValueError, OSError, HTTPException):
                # A torn record should not prevent other citations from
                # resolving. The single-episode endpoint reports the error.
                pass
        try:
            results.extend(evidence.verify_many(batch) if evidence is not None else [None] * len(batch))
        except msgspec.DecodeError:
            results.extend([None] * len(batch))
    return Response(msgspec.json.encode(results), media_type="application/json")


# ------------------------------------------------------------------------- metrics


MAX_METRICS_CHUNK = 16 * 1024 * 1024
"""Per-response cap on /metrics: huge runs stream in chunks the client loops over,
so the first charts paint long before a 100MB metrics.jsonl finishes loading."""


@app.get("/api/runs/{run}/metrics")
def read_metrics(run: str, offset: int = 0) -> dict:
    path = metrics_file(get_run_dir(run))
    if not path.is_file():
        return {"rows": [], "offset": 0, "size": 0}
    size = path.stat().st_size
    if offset > size:  # file was truncated/replaced
        offset = 0
    rows = []
    with path.open("rb") as f:
        f.seek(offset)
        # Keep the first response small for quick initial chart rendering.
        chunk_size = 4 * 1024 * 1024 if offset == 0 else MAX_METRICS_CHUNK
        data = f.read(chunk_size)
        if data and b"\n" not in data:  # a single line larger than the chunk
            data = finish_line(f, data, size - offset)
    consumed = data.rfind(b"\n") + 1  # leave a partially-written last line for the next poll
    for line in data[:consumed].splitlines():
        try:
            rows.append(msgspec.json.decode(line))
        except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            continue
    return {"rows": rows, "offset": offset + consumed, "size": size}


# Overlap the next cold index block with a browser round trip. Allow a
# single read across all runs and no queue of work after a tab closes.
_metric_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metric-index")
_metric_slot = threading.BoundedSemaphore()


def _prefetch_metrics(index: MetricIndex, run_type: str, start: float | None, generation: str, after: int):
    try:
        index.catalog(run_type, start, generation, after, prefetch=True)
    except (OSError, sqlite3.Error, msgspec.DecodeError):
        pass  # The foreground poll retries this block and reports errors.
    finally:
        _metric_slot.release()


def _prefix_metric_names(columns: list) -> None:
    # Compare adjacent slots in small batches. The axis array has at
    # least two bytes per slot. Skip giant and unusually narrow catalogs.
    raw = columns[0]
    if not (64 << 10 <= len(raw) <= 2 << 20 and len(columns[2]) <= 65537):
        return
    keys = msgspec.json.decode(raw)
    cuts = []
    for offset in range(0, len(keys), 1024):
        chunk = keys[offset : offset + 1024]
        try:
            buf = np.asarray(chunk, dtype="S96").view(np.uint8).reshape(-1, 96)
        except UnicodeEncodeError:
            return
        cuts.append(0)
        # An identical slice returns zero from argmax, a literal key.
        cuts.extend((buf[1:] != buf[:-1]).argmax(axis=1).tolist())
    # The padding byte must not appear within any name. ASCII bytes
    # and JavaScript code units are interchangeable on this path.
    if sum(cuts) < len(raw) // 3 or any("\0" in k for k in keys):
        return
    for i, n in enumerate(cuts):
        if n:
            keys[i] = keys[i][n:]
    columns[0] = keys
    columns.append(cuts)


@app.get("/api/runs/{run}/metrics/catalog")
def metric_catalog(
    run: str,
    generation: str | None = None,
    after: int = 0,
    ahead: bool = False,
    if_none_match: Annotated[str | None, Header()] = None,
    compact: bool = False,
    overview: bool = False,
    compare: bool = False,
    prefixes: bool = False,
    visible: str | None = None,
) -> Response:
    """The initial Overview request can race discovery. For an eval,
    return the first episode series page instead of a row catalog.
    """
    run_dir = get_run_dir(run)
    resolved = resolved_config_dir(run_dir)
    run_type, _ = _run_header(resolved, kind_only=True)
    if overview and run_type == "eval" and generation is None and after == 0:
        return episode_series(run, progressive=True, overview=True)
    binding = None
    if compare:
        # Pin subsequent comparison pages before reading any series.
        try:
            binding = {"run_ref": run_reference(run_dir, run_dir.stat())}
        except OSError as error:
            raise HTTPException(404, "run is no longer available") from error
    path = metrics_file(run_dir)
    info = _optional_stat(path)
    if not info or not stat.S_ISREG(info.st_mode):
        return Response(msgspec.json.encode({"missing": True, **(binding or {})}), media_type="application/json")
    start = metric_start(path, run_type, resolved, info)
    try:
        index = metric_index(path, STATE_DIR / "metrics-v5")
        data = index.catalog(
            run_type,
            start,
            generation,
            after,
            if_none_match=None if compare else if_none_match,
            encoded=True,
            compact=compact and generation is None and after == 0,
        )
    except (OSError, sqlite3.Error, msgspec.DecodeError) as error:
        raise HTTPException(503, "metrics cache unavailable") from error
    headers = {}
    if binding:
        # The metric ETag does not identify a directory.
        headers = {"Cache-Control": "no-store"}
        data = {**data, **binding}
    elif generation is None and after == 0 and (not data or data["complete"]):
        headers = {"Cache-Control": "private, no-cache", "Vary": "Accept-Encoding"}
        if not data:
            assert if_none_match
            return Response(status_code=304, headers={**headers, "ETag": if_none_match})
        headers["ETag"] = catalog_tag(data["generation"], data["offset"], data["size"])
    if ahead and not data["complete"] and _metric_slot.acquire(blocking=False):
        try:
            _metric_worker.submit(_prefetch_metrics, index, run_type, start, data["generation"], data["offset"])
        except RuntimeError:  # Shutting down.
            _metric_slot.release()
    # Bundle a short inference update with a backfill catalog. Large or
    # interrupted ranges continue through the normal paged series endpoint.
    if (
        visible
        and len(visible) <= MAX_SERIES * 11
        and generation
        and data.get("generation") == generation
        and 0 < after < data["offset"]
        and "infer" in (data.get("producers") or ())
    ):
        try:
            slots = [int(s) for s in visible.split(",")]
            if len(slots) <= MAX_SERIES and all(0 <= s < 2**32 for s in slots):
                batch = index.read(generation, after, data["offset"], slots, preview=True, delta=True)
                if batch and batch[1] == data["offset"]:
                    prefix = msgspec.json.encode(data)
                    headers["X-Metrics-Preview"] = str(len(batch[0]))
                    return Response(prefix + batch[0], media_type="application/octet-stream", headers=headers)
        except (ValueError, OSError, sqlite3.Error, msgspec.DecodeError):
            pass  # The catalog remains usable even if the preview fails.
    if prefixes and "columns" in data:
        _prefix_metric_names(data["columns"])
    if ahead and compact and generation is None and after == 0:
        data["snapshot"] = True
    return Response(msgspec.json.encode(data), headers=headers, media_type="application/json")


def _metric_pages(
    index: MetricIndex, generation: str, end: int, slots: list[int], frame: tuple[memoryview, int], pages: int = 6
):
    """Stream a bounded group of delta-encoded pages without holding a read transaction.

    Each page has its own byte count and resume cursor. Stop on rotation,
    before another slow read or at the requested page limit.
    A zero header ends this response even if more history is available.
    """
    deadline = time.monotonic() + 0.4
    for number in range(pages):
        raw, cursor = frame
        del frame
        yield struct.pack("<IQ", len(raw), cursor)
        if raw:
            yield raw
        del raw
        if cursor >= end or number + 1 == pages or time.monotonic() >= deadline:
            break
        frame = index.read(generation, cursor, end, slots, delta=True)
        if frame is None:
            break
    yield bytes(12)


@app.get("/api/runs/{run}/metrics/series")
def metric_snapshot(
    run: str, generation: str, end: int, slots: Annotated[str, Query(max_length=MAX_SERIES * 11)]
) -> Response:
    """A short-lived, immutable browser snapshot of a complete column range."""
    try:
        selected = [int(slot) for slot in slots.split(",")]
    except ValueError as error:
        raise HTTPException(400, "invalid metric selection") from error
    result = metric_series(run, generation, 0, end, selected, delta=True)
    # A generation changes on every reset. Appending cannot change the
    # indexed prefix at this cursor. Never cache partial or large pages.
    if result.headers["X-Metrics-Offset"] == str(end) and len(result.body) <= 64 << 10:
        result.headers["Cache-Control"] = "private, max-age=60, immutable"
    else:
        result.headers["Cache-Control"] = "no-store"
    return result


@app.post("/api/runs/{run}/metrics/series")
def metric_series(
    run: str,
    generation: str,
    after: int,
    end: int,
    slots: list[int],
    delta: bool = False,
    stream: bool = False,
    pages: int = 6,
) -> Response:
    if not 1 <= pages <= 18:
        raise HTTPException(400, "invalid metric page limit")
    if not 0 <= after <= end or len(slots) > MAX_SERIES or any(not 0 <= slot < 2**32 for slot in slots):
        raise HTTPException(400, "invalid metric range or selection")
    path = metrics_file(get_run_dir(run))
    index = metric_index(path, STATE_DIR / "metrics-v5")
    # Reuse cached differences on the first page just as on later pages.
    batch = index.read(generation, after, end, slots, delta=delta)
    if batch is None:
        raise HTTPException(409, "metrics changed; refresh the catalog")
    data, cursor = batch
    if stream and delta and cursor < end:
        return StreamingResponse(
            _metric_pages(index, generation, end, slots, batch, pages),
            headers={"X-Metrics-Pages": "1", "X-Metrics-Encoding": "delta32"},
            media_type="application/octet-stream",
        )
    # Compressed Content-Length omits the decoded size the browser reads.
    headers = {"X-Metrics-Offset": str(cursor), "X-Metrics-Bytes": str(len(data))}
    if delta and len(data) >= 4096:
        headers["X-Metrics-Encoding"] = "delta32"
    elif delta and data:
        # Short, single responses have historically been sent verbatim.
        # Undo the four interleaved differences, including a final header
        # that may leave two of the lanes one word shorter.
        words = np.frombuffer(data, dtype="<u4")
        for lane in range(4):
            part = words[lane::4]
            np.cumsum(part, dtype=np.uint32, out=part)
    return Response(data, headers=headers, media_type="application/octet-stream")


# ------------------------------------------------------------------------ rollouts


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return -1


def traces_file(run_dir: Path) -> Path | None:
    """The run's episode stream: the chunk directory the file monitor writes, browsed
    through its index, or a bare ``traces.jsonl`` at the run root."""
    stream = get_trace_stream(run_dir)
    if _file_size(get_index_path(stream)) > 0:
        return stream
    bare = run_dir / "traces.jsonl"
    info = _optional_stat(bare)
    if info and stat.S_ISREG(info.st_mode) and info.st_size > 0:
        return bare
    return None


def require_stream(run_dir: Path) -> Path:
    path = traces_file(run_dir)
    if path is None:
        raise HTTPException(404, "no traces for this run")
    return path


def rollout_steps(run_dir: Path) -> list[dict]:
    """The steps a cohort can be addressed by, and the kinds of work each one holds.

    Only a cohort ties to a step — the orchestrator step whose batch shipped it, or
    for eval the policy version it measured — so the steps come from the annotations.
    The stream itself is not addressed by step."""
    by_step: dict[int, set[str]] = {}
    for kind, step in effective_steps(run_dir):
        by_step.setdefault(step, set()).add(kind)
    return [{"step": step, "kinds": sorted(kinds)} for step, kinds in sorted(by_step.items())]


def traces_path(run: str, step: int, kind: str, subset: str) -> Path:
    """The run's episode stream. ``step``/``kind``/``subset`` never select a file —
    every episode is on disk exactly once — they select the read-time filter."""
    if kind not in ("train", "eval") or subset not in ("all", "effective"):
        raise HTTPException(400, "kind must be train|eval, subset all|effective")
    return require_stream(get_run_dir(run))


def timeline_status(trace: dict) -> str:
    if not trace.get("is_completed"):
        return "running"
    if trace.get("is_timeout"):
        return "timeout"
    if not trace.get("ok") and (trace.get("errors") or trace.get("stop_condition") == "error"):
        return "failed"
    return "completed"


def annotation_streams(run_dir: Path) -> list[Path]:
    """The annotation streams, one chunk directory per producer, each indexed beside it."""
    directory = get_annotations_dir(run_dir)
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_dir())


def stream_sources(run_dir: Path, path: Path | None) -> tuple[Source, ...]:
    if path is None:
        # A producer can publish annotations before the first episode. Reserve
        # its empty stream so producer locations still have stable numbers.
        stream = get_trace_stream(run_dir)
        files = [Source(get_index_path(stream), 0, 0, 0, 0, 0, stream)]
    else:
        index = get_index_path(path)
        files = [Source.capture(index, path) if index.is_file() else Source.capture(path)]
    for stream in annotation_streams(run_dir):
        try:
            files.append(Source.capture(get_index_path(stream), stream))
        except FileNotFoundError:
            continue  # producer has not published its first index row yet
    return tuple(files)


@contextmanager
def browse_index(run_dir: Path, path: Path | None):
    """Fold each append once, even when several endpoints open the run together."""
    table = episode_index(run_dir, STATE_DIR / "episodes-v3")
    with table.lock, table.share_citations():
        sources = stream_sources(run_dir, path)
        bare = (
            summary_index(path, STATE_DIR / "summaries-v3").open(sources[0], records_only=True)
            if sources[0].stream is None
            else nullcontext()
        )
        with bare as records, table.open(sources, records):
            yield table


def trace_annotations(run_dir: Path, trace_id: str) -> list[tuple[Path, dict]]:
    if not trace_id or not get_annotations_dir(run_dir).is_dir():
        return []
    with browse_index(run_dir, traces_file(run_dir)) as table:
        return table.annotations(trace_id)


class _AnnotationFiles:
    """Track only chunks used by one signal snapshot, including absent files."""

    def __init__(self):
        self.files: dict[Path, Source | None] = {}
        self.pending = False

    @staticmethod
    def _stamp(path: Path) -> Source | None:
        try:
            try:
                return Source.capture(path)
            except FileNotFoundError:
                return Source.capture(path.with_name(path.name + ".zst"))
        except OSError:
            return None

    def watch(self, path: Path):
        if path not in self.files:
            self.files[path] = self._stamp(path)

    def incomplete(self):
        self.pending = True

    def current(self, *, allow_append=False):
        for path, stamp in self.files.items():
            now = self._stamp(path)
            if now == stamp:
                continue
            if allow_append and (stamp is None or now and now[:3] == stamp[:3] and now.size > stamp.size):
                continue
            return False
        return True

    def version(self, base: str):
        if not self.files:
            return base
        if self.pending:
            # A producer may republish its index pointing at another chunk.
            for stream in {path.parent for path in self.files}:
                self.watch(get_index_path(stream))
        return base + "." + hashlib.blake2s(repr(sorted(self.files.items())).encode(), digest_size=12).hexdigest()


def _position(value) -> bool:
    return type(value) is int and 0 <= value <= sys.maxsize


def _binary_values(stream, ref, packed, files):
    if not all(_position(ref.get(key)) for key in ("bin", "offset", "count")):
        return None
    nbytes = ref["count"] * np.dtype(np.float32).itemsize
    if files:
        files.watch(chunk_path(stream, ref["bin"], ".bin"))
    try:
        with open_chunk(stream, ref["bin"], ".bin") as f:
            if ref["offset"] > f.seek(0, os.SEEK_END) - nbytes:
                return None
            if packed:
                return BinaryValues(
                    stream, ref["bin"], ref["offset"], ref["count"], files.incomplete if files else None
                )
            f.seek(ref["offset"])
            data = f.read(nbytes)
    except (OSError, EOFError, pyzstd.SeekableFormatError, pyzstd.ZstdError):
        return None
    if len(data) < nbytes:
        return None
    return _float_values(np.frombuffer(data, dtype=np.float32))


def resolve_stream_refs(
    stream: Path, update: dict, *, packed: bool = False, files: _AnnotationFiles | None = None
) -> None:
    """Resolve binary streams independently. A missing chunk need not hide sibling fields."""
    for branch in update.get("branches") or []:
        for field in STREAM_FIELDS:
            ref = branch.get(field)
            if not isinstance(ref, dict):
                continue
            branch[field] = _binary_values(stream, ref, packed, files)
            if branch[field] is None:
                if files:
                    files.incomplete()
                # An unreadable explicit assignment must not turn the trace's
                # scalar summary into credit for other nodes or branches.
                info = update.get("info") or {}
                if field == "advantages" and isinstance(info.get("advantage"), (int, float)):
                    info["advantage_branches"] = []


def trace_updates(run_dir: Path, trace_id: str, *, packed: bool = False) -> list[dict]:
    """Every update recorded against one trace, read by seeking to each record."""
    return _updates_at(trace_annotations(run_dir, trace_id), packed=packed, trace_id=trace_id)


@contextmanager
def _episode_updates(run_dir, path, trace_ids, *, packed=False, files=None, preview=None):
    """Release the cohort transaction before reading annotation bodies or token arrays."""
    if preview is None and not get_annotations_dir(run_dir).is_dir():
        yield lambda tid: []
        return
    files = files or _AnnotationFiles()
    with tempfile.SpooledTemporaryFile(max_size=1 << 20) as spool:
        if preview is None:
            with browse_index(run_dir, path) as table:
                rows, current = table.annotation_reader(trace_ids, spool)

        def load(tid):
            try:
                refs = preview.get(tid, []) if preview is not None else rows(tid)
            except OSError as error:
                raise HTTPException(409, "annotation index changed") from error
            return _updates_at(refs, packed=packed, trace_id=tid, files=files)

        yield load
        if (preview is None and not current()) or not files.current(allow_append=True):
            raise HTTPException(409, "annotations changed")


class _SignalColumn(msgspec.Struct, array_like=True, gc=False):
    # Cache the native validator for ordinary numeric lists. Outsize
    # integers need a separate check before conversion to binary64.
    values: list[Annotated[int, msgspec.Meta(ge=-(1 << 63), le=(1 << 63) - 1)] | float | bool | None]


def _signal_column(values) -> bool:
    if not isinstance(values, list):
        return isinstance(values, np.ndarray)
    try:
        if len(values) <= 4096:
            msgspec.convert((values,), type=_SignalColumn)
        else:
            # Bound the temporary pointer arrays on long legacy streams.
            for start in range(0, len(values), 4096):
                msgspec.convert((values[start : start + 4096],), type=_SignalColumn)
    except msgspec.ValidationError:
        # Older inputs can include numeric strings and large JSON integers.
        try:
            return all(v is None or math.isfinite(float(v)) for v in values)
        except (TypeError, OverflowError, ValueError):
            return False
    return True


def _clean_update(update: dict) -> bool:
    """Keep healthy fields of a malformed update. Never broaden a bad credit assignment."""
    valid = True
    info = update.get("info")
    if info is not None and not isinstance(info, dict):
        update["info"] = info = {}
        valid = False
    if info:
        if info.get("ship") is not None and not isinstance(info["ship"], dict):
            del info["ship"]
            valid = False
        if isinstance(info.get("advantage"), int) and not _signal_column([info["advantage"]]):
            del info["advantage"]
            valid = False
        credited = info.get("advantage_branches")
        if credited is not None and (not isinstance(credited, list) or not all(isinstance(i, int) for i in credited)):
            info["advantage_branches"] = (
                [i for i in credited if isinstance(i, int)] if isinstance(credited, list) else []
            )
            valid = False
    branches = update.get("branches")
    if branches is None:
        return valid
    bad_credit = not isinstance(branches, list)
    if bad_credit:
        branches = []
    kept = []
    for branch in branches:
        if not isinstance(branch, dict) or not isinstance(branch.get("index", -1), int):
            valid = False
            bad_credit |= not isinstance(branch, dict) or "advantages" in branch or "token_advantages" in branch
            continue
        for name in (*STREAM_FIELDS, "token_advantages"):
            value = branch.get(name)
            if value is None or (name != "token_advantages" and isinstance(value, dict)):
                continue  # binary ref checked by resolve_stream_refs
            if not _signal_column(value):
                valid = False
                bad_credit |= name in ("advantages", "token_advantages")
                del branch[name]
        kept.append(branch)
    if bad_credit and info and isinstance(info.get("advantage"), (int, float)):
        info["advantage_branches"] = []
    update["branches"] = kept
    return valid and not bad_credit


def _annotation_line(stream):
    # BufferedReader.readline joins a list of chunks with a second full-size
    # bytes allocation. Grow one contiguous buffer for giant legacy streams.
    size = 256 << 10
    first = stream.readline(size)
    if len(first) < size or first.endswith(b"\n"):
        return first
    line = bytearray(first)
    while part := stream.readline(size):
        line.extend(part)
        if part.endswith(b"\n"):
            break
    return line


def _updates_at(
    rows: list[tuple[Path, dict]], *, packed: bool, trace_id: str | None = None, files: _AnnotationFiles | None = None
) -> list[dict]:
    updates = []
    decode = packed_update if packed else msgspec.json.decode
    for stream, row in rows:
        chunk, offset = row.get("chunk", 0), row.get("offset", 0)
        if not _position(chunk) or not _position(offset):
            continue
        try:
            if files:
                files.watch(chunk_path(stream, chunk))
            with open_chunk(stream, chunk) as f:
                f.seek(offset)
                update = decode(_annotation_line(f))
            # A stale seek into a rotated producer can still decode as valid JSON.
            expected = trace_id or row.get("trace_id")
            if not isinstance(update, dict) or (expected and update.get("trace_id") != expected):
                if files:
                    files.incomplete()
                continue
            if not _clean_update(update) and files:
                files.incomplete()
            resolve_stream_refs(stream, update, packed=packed, files=files)
            updates.append(update)
        except (
            OSError,
            EOFError,
            msgspec.DecodeError,
            UnicodeDecodeError,
            RecursionError,
            pyzstd.SeekableFormatError,
            pyzstd.ZstdError,
        ):
            if files:
                files.incomplete()
    return updates


def ipo_eps(run_dir: Path) -> float:
    """The run's IPO threshold: how far a token's probability may move before the
    loss drops it. It is what the stable-mask overlay colours against."""
    eps = metadata.project(resolved_config_dir(run_dir) / "trainer.json", metadata.loss).get("eps")
    return eps if isinstance(eps, (int, float)) else 0.1


def token_usage(usage: dict) -> tuple[int | None, int | None, int | None]:
    prompt_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    if "cached_input_tokens" in usage:
        return prompt_tokens, usage.get("cached_input_tokens"), output_tokens
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    input_tokens = (
        max(0, prompt_tokens - cached_tokens) if prompt_tokens is not None and cached_tokens else prompt_tokens
    )
    return input_tokens, cached_tokens, output_tokens


def _call_list(value):
    return value if isinstance(value, (list, tuple)) else ()


def _activity_index(trace: dict) -> dict:
    """Resolve each call, usage record and message snippet once per trace."""
    nodes = trace.get("nodes") or []
    by_node = {}
    for call_index, call in enumerate(_call_list(trace.get("calls"))):
        if not isinstance(call, dict):
            continue
        node_index = call.get("node")
        if node_index is None:
            node = {}
        elif isinstance(node_index, int) and 0 <= node_index < len(nodes):
            node = nodes[node_index]
        else:
            continue
        call_time = call.get("time") or {}
        started = call_time.get("start")
        ended = call_time.get("end")
        usage = call.get("usage") or {}
        input_tokens, cached_tokens, output_tokens = token_usage(usage)
        text = snippet(node.get("message") or {})
        mask = node.get("mask")
        by_node.setdefault(node_index, []).append(
            {
                "kind": "model_call",
                "label": "",
                "track": "activity",
                "call_index": call_index,
                "node_index": node_index,
                "shared": False,
                "started_at": started,
                "ended_at": ended,
                "status": "completed" if ended is not None or trace.get("is_completed") else "running",
                "snippet": text,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "cost": usage.get("cost"),
                "trainable": any(mask) if isinstance(mask, list) and mask else None,
            }
        )
    return by_node


def _activities(by_node: dict, nodes, shared=(), *, reuse=False) -> list[dict]:
    # Turn labels use original call order. Only after labeling do we
    # arrange by timestamp, preserving the order of ties.
    # Each unshared physical call belongs to just one lane. Shared
    # branches and semantic contexts need independent labels.
    spans = [span if reuse else span.copy() for node in nodes for span in by_node.get(node, ())]
    spans.sort(key=lambda span: span["call_index"])
    for i, span in enumerate(spans, 1):
        span["label"] = f"turn {i}"
        span["shared"] = span["node_index"] in shared
    spans.sort(key=lambda span: span["started_at"] if span["started_at"] is not None else float("inf"))
    return spans


def lifecycle_spans(trace: dict) -> list[dict]:
    timing = trace.get("timing") or {}
    spans = []
    for kind, label in (
        ("boot", "boot"),
        ("setup", "setup"),
        ("agent", "agent"),
        ("finalize", "finalize"),
        ("scoring", "scoring"),
    ):
        span = timing.get(kind) or {}
        if not span.get("start"):
            continue
        spans.append(
            {
                "kind": kind,
                "label": label,
                "track": "lifecycle",
                "started_at": span["start"],
                "ended_at": span.get("end") or None,
                "status": "completed" if span.get("end") or trace.get("is_completed") else "running",
            }
        )
    return spans


def new_input_tokens(activities: list[dict]) -> int | None:
    """Fed-in tokens of one call chain, counted once: each call's prompt beyond the
    previous call's final sequence, clamped at zero (verifiers' `min_new_input_tokens`)."""
    total = None
    previous = 0
    for span in sorted(activities, key=lambda span: span["call_index"]):
        if span.get("input_tokens") is None:
            continue
        prompt = span["input_tokens"] + (span.get("cached_tokens") or 0)
        total = (total or 0) + max(0, prompt - previous)
        previous = prompt + (span.get("output_tokens") or 0)
    return total


def timeline_lane(
    trace: dict,
    trace_index: int,
    *,
    label: str,
    depth: int,
    branch: bool,
    lifecycle: list[dict],
    activities: list[dict],
    started_at: float | None = None,
) -> dict:
    spans = lifecycle + activities
    starts = [span["started_at"] for span in spans if span.get("started_at") is not None]
    ends = [span["ended_at"] for span in spans if span.get("ended_at") is not None]
    started = started_at if started_at is not None else min(starts or ends, default=None)
    terminal = next(
        (span["status"] for span in lifecycle if span["status"] in {"cancelled", "failed", "timeout"}),
        None,
    )
    status = (
        (
            terminal
            or ("completed" if all(span["status"] == "completed" for span in lifecycle + activities) else "running")
        )
        if branch
        else timeline_status(trace)
    )
    ended = max(ends, default=None) if status != "running" else None
    agent = trace.get("agent") or {}
    config = agent.get("config") or {}
    client = config.get("client") or {}

    def total(field: str) -> int | float | None:
        values = [span[field] for span in activities if isinstance(span.get(field), (int, float))]
        return sum(values) if values else None

    output_tokens = total("output_tokens")
    if branch:
        input_tokens = new_input_tokens(activities)
    else:
        # the trace counts input on shared branch prefixes once; its call list
        # interleaves branches, so the lane's spans cannot reproduce that
        input_tokens = trace.get("num_input_tokens")
        output_tokens = trace.get("num_output_tokens", output_tokens)
    total_tokens = input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
    context_lengths = [
        (span.get("input_tokens") or 0) + (span.get("cached_tokens") or 0)
        for span in activities
        if span.get("input_tokens") is not None
    ]
    return {
        "trace_index": trace_index,
        "label": label,
        "model": config.get("model") or client.get("renderer_model_name") or "",
        "depth": depth,
        "started_at": started,
        "ended_at": ended,
        "status": status,
        "outcome": status if branch else (trace.get("stop_condition") or status),
        "reward": trace.get("reward") if trace.get("rewards") else None,
        "usage": {
            "model_calls": len(activities),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latest_context_tokens": context_lengths[-1] if context_lengths else None,
            "max_context_tokens": max(context_lengths, default=None),
            "total_tokens": total_tokens,
            "cost": total("cost") if branch else (trace.get("usage") or {}).get("cost"),
        },
        "spans": spans,
    }


def trace_semantic_edges(trace: dict, trace_index: int) -> list[dict]:
    """Resolve persisted ``MessageNode.semantic_parents`` into timeline edges."""
    nodes = trace.get("nodes") or []
    call_order = {
        node_index: call_index
        for call_index, call in enumerate(_call_list(trace.get("calls")))
        if isinstance(call, dict) and isinstance((node_index := call.get("node")), int) and 0 <= node_index < len(nodes)
    }
    call_nodes = set(call_order)
    edges = []
    for target_node, node in enumerate(nodes):
        if target_node not in call_nodes:
            continue
        for link in node.get("semantic_parents") or []:
            source_node = link.get("node")
            edge_type = link.get("type")
            if source_node not in call_nodes or not isinstance(edge_type, str):
                continue
            edges.append(
                {
                    "trace_index": trace_index,
                    "source_node": source_node,
                    "target_node": target_node,
                    "type": edge_type,
                }
            )
    if not edges:
        return []

    incoming = {edge["target_node"] for edge in edges}
    sources = {}
    for target_node in sorted(call_nodes - incoming, key=call_order.get):
        source_node = physical_continuation_source(nodes, call_nodes, target_node, sources)
        if source_node is None or call_order[source_node] >= call_order[target_node]:
            continue
        edges.append(
            {
                "trace_index": trace_index,
                "source_node": source_node,
                "target_node": target_node,
                "type": "continuation",
                "inferred": True,
            }
        )
    return edges


def physical_continuation_source(
    nodes: list[dict],
    call_nodes: set[int],
    target_node: int,
    sources: dict[int, tuple[int, set[str]] | None] | None = None,
) -> int | None:
    """Recover a missing continuation only from a completed tool round-trip."""
    cursor = nodes[target_node].get("parent")
    if not isinstance(cursor, int) or cursor in call_nodes:
        return None
    if sources is None:
        sources = {}
    between = []
    while isinstance(cursor, int) and 0 <= cursor < len(nodes):
        if cursor in sources:
            break
        if cursor in call_nodes:
            message = nodes[cursor].get("message") or {}
            ids = {
                call["id"]
                for call in _call_list(message.get("tool_calls"))
                if isinstance(call, dict) and isinstance(call.get("id"), str)
            }
            sources[cursor] = (cursor, ids) if ids else None
            break
        # Mark the walk before following a parent. Cycles and broken
        # chains remain unresolved for every child sharing this prefix.
        sources[cursor] = None
        between.append(cursor)
        cursor = nodes[cursor].get("parent")
    else:
        return None

    source = sources[cursor]
    if source is None:
        return None
    # Validate from the issuing call outward. A mismatch on one fork must
    # not invalidate the earlier tools shared by its siblings.
    for i in reversed(between):
        message = nodes[i].get("message") or {}
        if message.get("role") != "tool" or message.get("tool_call_id") not in source[1]:
            return None
        sources[i] = source
    return source[0] if source[0] != target_node else None


def semantic_context_lanes(
    trace: dict,
    trace_index: int,
    role: str,
    edges: list[dict],
    by_node: dict,
) -> list[dict]:
    """Project continuation components as execution-context timeline lanes.

    ``continuation`` keeps calls in one context. ``subagent_call`` creates a child
    agent, ``compaction_attempt`` creates a summary leaf beside its source context,
    and ``compaction`` starts a new context for the same agent. Other edge labels
    remain visible but do not invent session semantics.
    """
    nodes = trace.get("nodes") or []
    call_nodes = {
        node_index
        for call in _call_list(trace.get("calls"))
        if isinstance(call, dict) and isinstance((node_index := call.get("node")), int) and 0 <= node_index < len(nodes)
    }
    if not call_nodes or not edges:
        return []

    representatives = {node_index: node_index for node_index in call_nodes}

    def find(node_index: int) -> int:
        while representatives[node_index] != node_index:
            representatives[node_index] = representatives[representatives[node_index]]
            node_index = representatives[node_index]
        return node_index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            representatives[right_root] = left_root

    for edge in edges:
        if edge["type"] == "continuation":
            union(edge["source_node"], edge["target_node"])

    components: dict[int, set[int]] = {}
    for node_index in call_nodes:
        components.setdefault(find(node_index), set()).add(node_index)
    component_for = {
        node_index: component for component, node_indexes in components.items() for node_index in node_indexes
    }

    component_activities = {
        component: _activities(by_node, node_indexes) for component, node_indexes in components.items()
    }

    def component_start(component: int) -> float:
        activities = component_activities[component]
        starts = [span["started_at"] for span in activities if span["started_at"] is not None]
        timestamps = [
            nodes[node_index].get("timestamp")
            for node_index in components[component]
            if nodes[node_index].get("timestamp") is not None
        ]
        return min(starts or timestamps, default=float("inf"))

    starts = {component: component_start(component) for component in components}
    ordered_components = sorted(components, key=lambda component: (starts[component], component))
    cross_edges = [edge for edge in edges if component_for[edge["source_node"]] != component_for[edge["target_node"]]]
    # subagent_failed (child -> parent) marks its source; subagent_cancel (parent -> child) its target.
    context_outcome = {}
    for edge in cross_edges:
        if edge["type"] == "subagent_failed":
            context_outcome[component_for[edge["source_node"]]] = "failed"
        elif edge["type"] == "subagent_cancel":
            context_outcome[component_for[edge["target_node"]]] = "cancelled"
    created_components = {
        component_for[edge["target_node"]]
        for edge in cross_edges
        if edge["type"] in {"subagent_call", "compaction_attempt", "compaction"}
    }
    root_components = [component for component in ordered_components if component not in created_components]

    # component -> (agent label, depth, context index)
    identities: dict[int, tuple[str, int, int]] = {}
    unlinked_components = set()
    if root_components:
        identities[root_components[0]] = (role, 0, 0)
        for index, component in enumerate(root_components[1:], start=1):
            identities[component] = (f"unlinked {index}", 0, 0)
            unlinked_components.add(component)

    # Preserve the original repeated left-to-right scan, including its
    # choice among multiple parents. An edge becomes eligible at its
    # source's turn, or on the next pass if its position has already
    # gone by. Each creation edge enters the queue at most once.
    children = {}
    for position, edge in enumerate(cross_edges):
        if edge["type"] in {"subagent_call", "compaction_attempt", "compaction"}:
            children.setdefault(component_for[edge["source_node"]], []).append(position)
    ready = [(0, i) for root in root_components for i in children.get(root, ())]
    heapq.heapify(ready)
    subagent_number = 0
    while ready:
        turn, position = heapq.heappop(ready)
        edge = cross_edges[position]
        target = component_for[edge["target_node"]]
        if target in identities:
            continue
        agent_label, depth, context_index = identities[component_for[edge["source_node"]]]
        if edge["type"] == "subagent_call":
            subagent_number += 1
            identities[target] = (f"subagent {subagent_number}", depth + 1, 0)
        else:
            identities[target] = (agent_label, depth, context_index + (edge["type"] == "compaction"))
        for i in children.get(target, ()):
            heapq.heappush(ready, (turn + (i <= position), i))

    unlinked_index = len(unlinked_components)
    for component in ordered_components:
        if component not in identities:
            unlinked_index += 1
            identities[component] = (f"unlinked {unlinked_index}", 0, 0)
            unlinked_components.add(component)

    lanes = []
    accepted_attempt_nodes = {edge["source_node"] for edge in cross_edges if edge["type"] == "compaction"}
    attempt_by_component = {
        component_for[edge["target_node"]]: {
            "source_node": edge["source_node"],
            "target_node": edge["target_node"],
            "accepted": edge["target_node"] in accepted_attempt_nodes,
        }
        for edge in cross_edges
        if edge["type"] == "compaction_attempt"
    }
    for component in ordered_components:
        agent_label, depth, context_index = identities[component]
        activities = component_activities[component]
        start = starts[component]
        end = max(
            [span["ended_at"] for span in activities if span.get("ended_at") is not None]
            + [
                nodes[node_index].get("timestamp")
                for node_index in components[component]
                if nodes[node_index].get("timestamp") is not None
            ],
            default=None,
        )
        completed = bool(trace.get("is_completed"))
        # A cancelled/failed context is done even if the trace as a whole is not.
        outcome = context_outcome.get(component)
        status = outcome or ("completed" if completed else "running")
        ended_at = end if (outcome is not None or completed) else None
        label = f"{agent_label} · context {context_index}"
        lifecycle = (
            [
                {
                    "kind": "agent",
                    "label": label,
                    "track": "lifecycle",
                    "started_at": start,
                    "ended_at": ended_at,
                    "status": status,
                }
            ]
            if start != float("inf")
            else []
        )
        lane = timeline_lane(
            trace,
            trace_index,
            label=label,
            depth=depth + 1,
            branch=True,
            lifecycle=lifecycle,
            activities=activities,
        )
        lane["context"] = {
            "agent": agent_label,
            "index": context_index,
        }
        if outcome is not None:
            lane["context"]["outcome"] = outcome
        if component in unlinked_components:
            lane["context"]["unlinked"] = True
        if component in attempt_by_component:
            lane["compaction_attempt"] = attempt_by_component[component]
        lanes.append(lane)
    return lanes


def project_episode_timeline(episode: dict, *, compact: bool = False) -> dict:
    trees = {}
    lane_groups = []
    semantic_lane_groups = []
    semantic_edges = []
    for trace_index, trace in enumerate(episode.get("traces") or []):
        nodes = trace.get("nodes") or []
        by_node = _activity_index(trace)
        branch_paths = BranchPaths(node.get("parent") for node in nodes)
        shared = branch_paths.shared()
        role = (trace.get("agent") or {}).get("name") or "agent"
        parent = timeline_lane(
            trace,
            trace_index,
            label=role,
            depth=0,
            branch=False,
            lifecycle=lifecycle_spans(trace),
            activities=_activities(by_node, (None,), reuse=True),
            started_at=(trace.get("timing") or {}).get("start"),
        )
        # Physical lanes share activity spans. The browser needs all lane
        # bounds for the axis, but only the mounted lanes need full paths.
        deferred = compact and bool(shared)
        if deferred:
            calls = []
            for i, spans in by_node.items():
                if i is not None:
                    for span in spans:
                        span["shared"] = i in shared
                        calls.append(span)
            trees[trace_index] = {"parents": branch_paths.parents, "calls": calls}
        branches = []
        completed = bool(trace.get("is_completed"))
        for frame in branch_paths.timeline(nodes, by_node, shared, completed):
            label = f"branch {frame.index}"
            lifecycle = []
            if frame.start is not None:
                lifecycle.append(
                    {
                        "kind": "agent",
                        "label": label,
                        "track": "lifecycle",
                        "started_at": frame.start,
                        "ended_at": frame.end,
                        "status": frame.status,
                        "node_index": frame.leaf,
                    }
                )
            if deferred:
                lane = {
                    "trace_index": trace_index,
                    "label": label,
                    "model": parent["model"],
                    "depth": 1,
                    "started_at": frame.start if frame.start is not None else frame.first_end,
                    "ended_at": frame.end,
                    "status": frame.status,
                    "outcome": frame.status,
                    "reward": parent["reward"],
                    "spans": lifecycle,
                    "leaf": frame.leaf,
                }
            else:
                lane = timeline_lane(
                    trace,
                    trace_index,
                    label=label,
                    depth=1,
                    branch=True,
                    lifecycle=lifecycle,
                    activities=_activities(by_node, branch_paths.path(frame.index), shared, reuse=not shared)
                    if by_node
                    else [],
                )
            branches.append(lane)
        lane_groups.append((parent, branches))
        trace_edges = trace_semantic_edges(trace, trace_index)
        semantic_lanes = semantic_context_lanes(trace, trace_index, role, trace_edges, by_node)
        if semantic_lanes:
            semantic_lane_groups.append((parent, semantic_lanes))
            semantic_edges.extend(trace_edges)
    lane_groups.sort(key=lambda group: group[0]["started_at"] if group[0]["started_at"] is not None else float("inf"))
    lanes = [lane for parent, children in lane_groups for lane in (parent, *children)]
    semantic_lane_groups.sort(
        key=lambda group: group[0]["started_at"] if group[0]["started_at"] is not None else float("inf")
    )
    semantic_lanes = [lane for parent, children in semantic_lane_groups for lane in (parent, *children)]
    return {
        "lanes": lanes,
        "semantic_lanes": semantic_lanes,
        "semantic_edges": semantic_edges,
        **({"trees": trees} if trees else {}),
    }


NICE_BINS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400]


def nice_bin(ideal: float) -> int:
    """The smallest round interval at least this wide, so bars land on seconds,
    minutes or hours a reader recognises rather than 93.4s."""
    return next((step for step in NICE_BINS if step >= ideal), NICE_BINS[-1])


@app.get("/api/runs/{run}/episodes")
def list_stream_episodes(
    run: str,
    step: int | None = None,
    kind: str | None = None,
    env: str | None = None,
    episode: str | None = None,
    trace: str | None = None,
    ok: bool | None = None,
    sort: str = "arrival",
    order: str = "desc",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=128, ge=1, le=512),
    start: float | None = None,
    end: float | None = None,
    etag: str | None = None,
    upto: int | None = Query(default=None, ge=0),
    preview: bool = False,
    preview_trace: str | None = None,
) -> dict:
    """One page of the stream. The client scrolls by asking for the next offset, so a
    run of any length costs the same to browse.

    A live stream grows at its head, which would shift every offset under a reader
    mid-scroll. ``upto`` pins the page to the stream as it stood at that many lines -
    the length the first page reported - so later pages address a list that no longer
    moves, whatever the sort."""
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    query = Filter(step, kind, env, ok, episode, trace, start, end)
    if (
        preview
        and sort == "arrival"
        and order == "desc"
        and not offset
        and upto is None
        and query == Filter()
        and not episode_index(run_dir, STATE_DIR / "episodes-v3").sources
    ):
        # The table does not display the cohort step. Offer the raw tail
        # while the full index, filters and histogram are being prepared.
        if path.is_dir():
            rows = recent_page(get_index_path(path), limit)
        else:
            rows = summary_index(path, STATE_DIR / "summaries-v3").recent(Source.capture(path), limit, preview_trace)
        if rows:
            return {"preview": True, "episodes": rows}
    with browse_index(run_dir, path) as table:
        current_etag = episode_etag(table.sources)
        if etag is not None and etag == current_etag and offset == 0:
            return {"unchanged": True, "etag": current_etag}
        page, total = table.page(query, upto, sort, order == "desc", offset, limit)
        linked = {}
        # A bookmark outside this page otherwise costs a separate round
        # trip, even though the snapshot already has a trace index.
        if (
            preview_trace
            and not offset
            and upto is None
            and len(preview_trace) <= 1024
            and not any(preview_trace in (row.get("trace_ids") or ()) for row in page)
        ):
            line = table.linked_line(preview_trace)
            if line is not None:
                linked["linked"] = {"trace": preview_trace, "line": line}
        return {
            **linked,
            "etag": current_etag,
            "lines": table.state.count,
            "total": total,
            "offset": offset,
            "envs": sorted(table.state.envs),
            "kinds": [k for k in ("train", "eval") if k in table.state.kinds],
            "episodes": page,
        }


@app.get("/api/runs/{run}/episodes/histogram")
def episode_histogram(
    run: str,
    step: int | None = None,
    kind: str | None = None,
    env: str | None = None,
    ok: bool | None = None,
    bars: int = Query(default=80, ge=8, le=500),
) -> dict:
    """Episodes finishing per time bin, over the same filters as the table — the
    stream's shape, and the thing you click to narrow it to a moment. The range fits
    the episodes and the bin is the roundest interval that keeps the bar count sane,
    so a run of any length reads the same."""
    run_dir = get_run_dir(run)
    path = traces_file(run_dir)
    if path is None:
        return _histogram(np.empty(0), bars)
    with browse_index(run_dir, path) as table:
        query = Filter(step, kind, env, ok)
        key = (query, bars)
        if key not in table.histograms:
            table.histograms[key] = _stream_histogram(table, query, bars)
            if len(table.histograms) > 8:
                table.histograms.popitem(last=False)
        table.histograms.move_to_end(key)
        return table.histograms[key]


def _stream_histogram(table, query: Filter, bars: int) -> dict:
    key = query, bars
    n = table.state.count
    prior = table.last_histogram
    result = None
    if prior and prior[0] == key and 0 < n - prior[1] <= 4096:
        _, start, low, high, old = prior
        tail = table.arrivals(query, start)
        if not tail.size:
            result = old
        else:
            low, high = min(low, float(tail.min())), max(high, float(tail.max()))
            # With the same width, ordinary timestamps still use the same
            # whole-second boundaries. A new earlier minimum can shift the origin.
            if 0 <= low and high < 2**53:
                added = _histogram(tail, bars, (low, high))
                if added["bin"] == old["bin"]:
                    for stamp, count in old["bins"]:
                        added["bins"][(stamp - added["start"]) // added["bin"]][1] += count
                    added["total"] += old["total"]
                    result = added
    if result is None:
        arrivals = table.arrivals(query)
        if not arrivals.size or query.step is not None:
            return _histogram(arrivals, bars)
        low, high = float(arrivals.min()), float(arrivals.max())
        result = _histogram(arrivals, bars, (low, high))
    table.last_histogram = key, n, low, high, result
    return result


def _histogram(arrivals: np.ndarray, bars: int, bounds: tuple[float, float] | None = None) -> dict:
    if not arrivals.size:
        return {"bins": [], "bin": 60, "start": None, "end": None, "total": 0}
    low, high = bounds or (float(arrivals.min()), float(arrivals.max()))
    width = nice_bin(max(high - low, 1e-9) / bars)
    # A bin boundary must remain distinguishable in the browser's floats.
    unit = max(1, int(math.ulp(max(abs(low), abs(high)))))
    width = ((width + unit - 1) // unit) * unit
    first, last = math.floor(low), math.floor(high)
    span = last // width - first // width
    # Keep the ordinary daily bins, coarsening only beyond the largest
    # supported chart. Multiplying by ceil(span / bars) leaves at most
    # bars + 1 bins even if a timestamp is in a different unit.
    if span > 500:
        width *= (span + bars - 1) // bars
    # The leftmost bar must have a finite start so clicking it can
    # compute its upper bound even for a malformed extreme timestamp.
    start = max(first // width * width, -int(sys.float_info.max))
    edges = range(start, last + 1, width)
    if arrivals.size >= 4096 and np.all(arrivals[1:] >= arrivals[:-1]):
        # Search ordered streams directly without a temporary integer per row.
        cuts = np.searchsorted(arrivals, np.asarray(edges[1:], dtype=np.float64))
        counts = np.diff(np.concatenate(([0], cuts, [arrivals.size])))
    else:
        if 0 <= low and high < 2**53:
            # Whole-second boundaries make truncation exact for Unix timestamps.
            slots = arrivals.astype(np.int64)
            slots -= edges.start
            slots //= width
        else:
            slots = np.searchsorted(np.asarray(edges[1:], dtype=np.float64), arrivals, side="right")
        counts = np.bincount(slots, minlength=len(edges))
    return {
        "bins": [[t, int(count)] for t, count in zip(edges, counts)],
        "bin": width,
        "start": edges.start,
        "end": edges[-1] + width,
        "total": int(arrivals.size),
    }


@app.get("/api/runs/{run}/rollouts", response_model=dict)
def list_rollouts(run: str, latest: bool = False, compact: bool = False, etag: str | None = None) -> dict | Response:
    run_dir = get_run_dir(run)
    if latest:
        return {"last_step": latest_step(run_dir)}
    if compact:
        path = traces_file(run_dir)
        if path is None or not get_annotations_dir(run_dir).is_dir():
            return {"ranges": []}
        with browse_index(run_dir, path) as table:
            version = episode_etag(table.sources)
            if etag == version:
                return {"unchanged": True}
            rows = table.step_ranges()
        return Response(msgspec.json.encode({"etag": version, "ranges": rows}), media_type="application/json")
    return {"steps": rollout_steps(run_dir)}


def stream_etag(run_dir: Path, path: Path) -> str:
    return episode_etag(stream_sources(run_dir, path))


def effective_steps(run_dir: Path) -> set[tuple[str, int]]:
    """The (kind, step) pairs an effective cohort can be addressed by."""
    path = traces_file(run_dir)
    if path is None or not get_annotations_dir(run_dir).is_dir():
        return set()
    with browse_index(run_dir, path) as table:
        return table.steps()


@lru_cache(maxsize=2)
def _load_tokenizer(model: str):
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_pretrained(model)
    except Exception:
        return None


def get_tokenizer(model: str):
    # Concurrent cold pages can otherwise each load a separate tokenizer.
    with _tokenizer_lock:
        return _load_tokenizer(model)


@lru_cache(maxsize=65536)
def _piece(key: tuple[int, weakref.ReferenceType], token_id: int) -> str:
    return key[1]().decode([token_id], skip_special_tokens=False)


def decode_pieces(model: str, ids: list[int]) -> list[str | None] | None:
    # Hold one tokenizer for the page. Cache misses need no loader lock,
    # and old pieces cannot keep an evicted tokenizer alive.
    tokenizer = get_tokenizer(model)
    if tokenizer is None:
        return None
    try:
        # Even distinct tokenizers with value equality need separate pieces.
        key = id(tokenizer), weakref.ref(tokenizer)
        hash(key)
    except TypeError:
        return [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in ids]
    if len(ids) >= 64 and ids[0] == ids[-1] and ids.count(ids[0]) == len(ids):
        return [_piece(key, ids[0])] * len(ids)
    return list(map(_piece, repeat(key), ids))


def trace_node_paths(trace: dict) -> list[list[int]]:
    """Root-to-leaf node indexes in the same order as the trace viewer."""
    nodes = trace.get("nodes") or []
    has_child = {node.get("parent") for node in nodes if isinstance(node, dict) and isinstance(node.get("parent"), int)}
    paths = []
    for leaf in (index for index in range(len(nodes)) if index not in has_child):
        path = []
        seen = set()
        index = leaf
        while isinstance(index, int) and 0 <= index < len(nodes) and index not in seen:
            seen.add(index)
            path.append(index)
            parent = nodes[index].get("parent") if isinstance(nodes[index], dict) else None
            index = parent if isinstance(parent, int) else None
        paths.append(list(reversed(path)))
    return paths


def rendered_token_text(trace: dict, model: str | None) -> dict:
    """Decode recorded post-renderer IDs as full branch sequences."""
    nodes = trace.get("nodes") or []
    paths = trace_node_paths(trace)
    if not any(isinstance(node, dict) and node.get("token_ids") for node in nodes):
        return {"status": "missing_token_ids", "model": model, "paths": []}
    if not model:
        return {"status": "missing_model", "model": None, "paths": []}
    tokenizer = get_tokenizer(model)
    if tokenizer is None:
        return {"status": "tokenizer_unavailable", "model": model, "paths": []}

    def decode_path(path: list[int]) -> dict:
        ids = [token_id for index in path for token_id in (nodes[index].get("token_ids") or [])]
        try:
            text = tokenizer.decode(ids, skip_special_tokens=False)
        except Exception:
            text = None
        return {"nodes": path, "token_count": len(ids), "text": text}

    rendered_paths = [decode_path(path) for path in paths]
    all_nodes = list(range(len(nodes)))
    all_nodes_rendered = decode_path(all_nodes)
    status = "ok" if all(path["text"] is not None for path in rendered_paths + [all_nodes_rendered]) else "decode_error"
    return {
        "status": status,
        "model": model,
        "paths": rendered_paths,
        "all_nodes": all_nodes_rendered,
    }


@app.get("/api/runs/{run}/live", response_model=dict)
def live_traces(
    run: str, etag: str | None = None, progressive: bool = False, cursor: str | None = None
) -> dict | Response:
    """The run's in-flight traces, folded from the env worker pools' streamed deltas
    (``monitors/file/traces/live/<trace_id>.jsonl``): one row per live trace with its
    phase, turns, tokens, cost, elapsed time and last message. A trace whose file is
    gone has finished and sits in the stream. ``etag`` is the fingerprint the client
    last saw: an unchanged live set answers a poll with ``{unchanged}``. Supply an
    empty cursor and then echo the returned cursor to receive only changed rows,
    keyed by slot, plus the ordered slots when membership or ordering changes."""
    data = live_table(get_run_dir(run), STATE_DIR / "live-v1").read(etag, progressive=progressive, cursor=cursor)
    if cursor is None:
        return data
    return Response(msgspec.json.encode(data), media_type="application/json")


@app.get("/api/runs/{run}/live/{trace_id}", response_model=dict)
def live_trace(
    run: str,
    trace_id: str,
    etag: str | None = None,
    compact: bool = False,
    updates: bool = False,
    paged: bool = False,
    request: Request = None,
) -> dict | Response:
    """One in-flight trace assembled from its deltas, shaped like a stream record (an
    episode with this one trace) so the trace viewer renders it as it grows. ``etag``
    identifies the client's snapshot: nothing appended means ``{unchanged}``.
    Compact viewers can opt into validated append-only changes on refresh."""
    path = live_path(get_run_dir(run), trace_id)
    try:
        stat = path.stat()  # limit the fold to this snapshot
    except FileNotFoundError:
        raise HTTPException(404, "live trace not found - its episode finished or never streamed")
    version = (
        f"{stat.st_dev}-{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}-{stat.st_ctime_ns}"
        if compact
        else str(stat.st_size)
    )
    if etag == version:
        return {"unchanged": True}
    if compact and updates:
        with _watch_reader(request, run, trace_id):
            viewer = live_viewer(path)
            if paged and not etag and stat.st_size >= 256 << 10:
                zstd = request is not None and encoding(request.headers) == "zstd"
                if result := viewer.open_page(path, stat, version, zstd=zstd):
                    body, packed = result
                    headers = {"Content-Encoding": "zstd", "Vary": "Accept-Encoding"} if packed else None
                    return Response(body, media_type="application/json", headers=headers)
            else:
                view = viewer.read(path, stat, version, etag, paged=paged)
                if view is not None:
                    return Response(msgspec.json.encode(view), media_type="application/json")
    else:
        folded = live_transcript(path, compact).read(path, stat, compact)
        if folded is not None:
            return view_snapshot(*folded, version)
    raise HTTPException(404, "live trace not found - its episode finished or never streamed")


@app.post("/api/runs/{run}/live/{trace_id}/messages")
def live_messages(run: str, trace_id: str, version: str, indices: list[int]) -> Response:
    """Return message bodies from a previously opened live snapshot."""
    if len(indices) > 128:
        raise HTTPException(400, "too many messages")
    path = live_path(get_run_dir(run), trace_id)
    try:
        body = live_viewer(path).message_page(path, version, indices)
    except LivePageFull:
        raise HTTPException(413, "request fewer live messages") from None
    if body is None:
        raise HTTPException(409, "live snapshot expired")
    if isinstance(body, bytes):
        return Response(body, media_type="application/json")
    return _DocumentStream(body, "application/json")


@app.get("/api/runs/{run}/episodes/series")
def episode_series(
    run: str,
    kind: str | None = None,
    etag: str | None = None,
    after: int = 0,
    progressive: bool = False,
    generation: str | None = None,
    overview: bool = False,
) -> Response:
    """Eval distributions in arrival order. Progressive requests can display a
    prefix while the remaining chunks are indexed. The generation distinguishes
    an append from a rewritten stream, even when the replacement has more rows.
    """
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    sources = stream_sources(run_dir, path)
    current = episode_etag(sources)
    if etag == current:
        data = msgspec.json.encode({"unchanged": True, "etag": current})
    else:
        budget = (0.35 if after else 0.075) if progressive else None
        with summary_index(path, STATE_DIR / "summaries-v3").open(sources[0], budget) as table:
            data = table.response(kind, after, current, progressive, generation, overview)
    return Response(data, media_type="application/json")


@app.post("/api/runs/{run}/episodes/columns")
def episode_columns(run: str, generation: str, after: int, end: int, fields: list[str]) -> Response:
    if not 1 <= len(fields) <= 32 or not 0 <= after <= end:
        raise HTTPException(400, "invalid episode column selection")
    path = require_stream(get_run_dir(run))
    data = summary_index(path, STATE_DIR / "summaries-v3").columns(generation, set(fields), after, end)
    if data is None:
        raise HTTPException(409, "episode summaries changed")
    return Response(data, media_type="application/json")


@contextmanager
def _episode_stream(path: Path, line: int, at: tuple[int, int] | None):
    """One episode. A written index says which chunk and byte offset it sits at, so
    reading it never touches the rest of the stream; a bare file is scanned for its
    line offsets instead."""
    if at is None:
        index = summary_index(path, STATE_DIR / "summaries-v3")
        if recent := index.open_recent(line):
            with recent:
                yield recent
            return
        with index.open(Source.capture(path), records_only=True) as table:
            if not 1 <= line <= table.state.count:
                raise HTTPException(404, "episode line out of range")
            offset, _ = table.at(line - 1)
        f = path.open("rb")
    else:
        if any(type(value) is not int or not 0 <= value <= sys.maxsize for value in at):
            raise HTTPException(422, "invalid episode index location")
        chunk, offset = at
        f = open_chunk(path, chunk)
    with f:
        f.seek(offset)
        yield f


def read_episode_at(
    path: Path,
    line: int,
    at: tuple[int, int] | None = None,
    *,
    compact: bool = False,
    timeline: bool = False,
    paged: bool = False,
    annotated: bool = False,
    view: RecordView = "full",
) -> dict:
    try:
        with _episode_stream(path, line, at) as stream:
            if paged or timeline:
                return projection(path, line, stream, annotated).record(timeline, view=view)
            if compact:
                return read_transcript(stream)
            return msgspec.json.decode(stream.readline())
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        # A record torn by a crash, or the stream's last line caught mid-append.
        raise HTTPException(422, f"episode {line} is unparseable") from error


def episode_at(run_dir: Path, line: int) -> tuple[int, int] | None:
    """Where the written index puts an episode: ``(chunk, offset)``. None only when the
    stream has no index; an index that exists is authoritative for what lines there are."""
    path = require_stream(run_dir)
    if not get_index_path(path).is_file():
        return None
    with browse_index(run_dir, path) as table:
        if not 1 <= line <= table.state.count:
            raise HTTPException(404, "episode line out of range")
        return table.location(line - 1)


def _recent_location(run_dir: Path, path: Path, line: int) -> tuple[int, int] | None:
    """Resolve a just-previewed row independently of the full cohort build.

    Re-read the writer's own complete index rows. Never accept a byte
    offset from the browser or trust a seek into a partial final record.
    """
    if line < 1 or not path.is_dir():
        return None
    table = episode_index(run_dir, STATE_DIR / "episodes-v3")
    if table.sources:
        return None
    # A linked episode may be far outside the recent tail. Reuse its
    # location only while both the index and opened projection still match.
    try:
        if at := table.cited_at(get_index_path(path), line):
            return at
        if at := table.bookmarked_at(line):
            with _episode_stream(path, line, at) as stream:
                if cached_projection(record_key(path, line, stream), stream):
                    return at
    except OSError:
        return None
    for row in recent_page(get_index_path(path), 512):
        if type(row.get("line")) is int and row["line"] == line:
            return row.get("chunk", 0), row.get("offset") or 0
    return None


def _can_preview(run_dir: Path, path: Path, line: int) -> tuple[bool, tuple[int, int] | None]:
    """A bare preview has no chunk location. Its offset belongs to the summary reader."""
    if path.is_dir():
        at = _recent_location(run_dir, path, line)
        return at is not None, at
    if not episode_index(run_dir, STATE_DIR / "episodes-v3").sources:
        location = summary_index(path, STATE_DIR / "summaries-v3").recent_location(line)
        if location and Source.capture(path) == location[0] and traces_file(run_dir) == path:
            return True, None
    return False, None


_DISCONNECT_POLL = 0.075
_manifest_readers: dict[tuple[str, int | str], int] = {}
_manifest_lock = threading.Lock()


@contextmanager
def _watch_reader(request, run, line):
    # Poll only between input blocks on a slow GET. The request worker
    # never consumes the HTTP stream concurrently with the response.
    if request is None:
        yield
        return
    key = run, line
    with _manifest_lock:
        _manifest_readers[key] = _manifest_readers.get(key, 0) + 1
    after = time.monotonic() + _DISCONNECT_POLL

    def check():
        nonlocal after
        if time.monotonic() < after:
            return
        after = time.monotonic() + _DISCONNECT_POLL
        with suppress(RuntimeError):  # direct callers outside an ASGI request
            if from_thread.run(request.is_disconnected):
                # A second tab may be waiting for this same projection.
                with _manifest_lock:
                    if _manifest_readers[key] == 1:
                        raise HTTPException(499, "viewer disconnected")

    token = transcript_progress.set(check)
    try:
        yield
    finally:
        transcript_progress.reset(token)
        with _manifest_lock:
            _manifest_readers[key] -= 1
            if not _manifest_readers[key]:
                del _manifest_readers[key]


@app.get("/api/runs/{run}/trace-preview", response_model=None)
def trace_preview(run: str, trace: str, request: Request = None, framed: bool = False) -> Response | dict:
    """Resolve a bookmark outside the first page without waiting on cohort ingestion."""
    root = get_run_dir(run)
    if not trace or "\0" in trace:
        return {}
    try:
        if os.path.basename(trace) == trace and len(os.fsencode(trace)) < 250 and live_path(root, trace).is_file():
            return {"live": True}
        stream = require_stream(root)
        table = episode_index(root, STATE_DIR / "episodes-v3")
        if table.sources:
            return {}
        row = None
        if stream.is_dir():
            source = Source.capture(get_index_path(stream))
            if source.size < 256 << 10:
                return {}
            row = table.bookmark(source, trace)
            if not row or not row.current(trace, source):
                return {}
            line = row.line
        else:
            source = Source.capture(stream)
            line = summary_index(stream, STATE_DIR / "summaries-v3").linked_line(source, trace)
            if line is None:
                return {}
        annotated = get_annotations_dir(root).is_dir()
        with _watch_reader(request, run, line):
            record = read_episode_at(
                stream,
                line,
                row.at if row else None,
                compact=True,
                paged=True,
                annotated=annotated,
                view=_manifest_view(request, framed),
            )
        if not any(t.get("id") == trace for t in record.get("traces") or []):
            return {}
        if row:
            if not row.current(trace) or record.get("id") != row.id:
                return {}
            table.remember_bookmark(trace, row)
        elif Source.capture(stream) != source or traces_file(root) != stream:
            return {}
        if annotated:
            record["pendingInfo"] = True
        # Keep the compressed frame locations on this request's manifest.
        episode = record.copy()
        record.clear()
        record.update(line=line, episode=episode)
        return _manifest_response(record)
    except (OSError, OverflowError, ValueError, HTTPException):
        return {}


@app.get("/api/runs/{run}/episodes/{line}")
def episode_response(
    run: str,
    line: int,
    tokens: bool = False,
    rendered: bool = False,
    compact: bool = False,
    paged: bool = False,
    preview: bool = False,
    request: Request = None,
    framed: bool = False,
) -> Response:
    view = _manifest_view(request, framed) if compact and paged and not (tokens or rendered) else "encoded"
    with _watch_reader(request, run, line):
        record = get_episode(run, line, tokens, rendered, compact, paged, preview, view=view)
    response = _manifest_response(record)
    # Let the tab revalidate one bounded document. A projection can outlive
    # its annotations, so hash the finished response on every request.
    if request is not None and framed and view != "encoded" and not isinstance(response, StreamingResponse):
        body = response.body
        size = record.decoded_size if isinstance(record, FramedRecord) else len(body)
        if size <= 5 << 20 and len(body) <= 1 << 20:
            tag = f'W/"episode-{hashlib.sha256(body).hexdigest()}"'
            if request.headers.get("if-none-match") == tag:
                response = Response(status_code=304)
            response.headers["ETag"] = tag
            response.headers["Vary"] = "Accept-Encoding"
    return response


def _manifest_view(request: Request | None, framed: bool) -> RecordView:
    if request is None:
        return "encoded"
    # Concatenated frames are opt-in. Some external decoders read
    # only the first frame even when advertising Zstandard support.
    return "zstd" if framed and encoding(request.headers) == "zstd" else "stream"


def _manifest_response(record: dict) -> Response:
    if isinstance(record, FramedRecord):
        headers = {"Content-Encoding": "zstd", "Vary": "Accept-Encoding"} if record.packed else {}
        if record.packed and sum(size for _, size in record.frames) <= 1 << 20:
            return Response(b"".join(record.parts()), media_type="application/json", headers=headers)
        response = _DocumentStream(record.chunks(), "application/json")
        response.headers.update(headers)
        return response
    return Response(msgspec.json.encode(record), media_type="application/json")


@app.get("/api/runs/{run}/episodes/{line}/info")
def episode_info(run: str, line: int) -> Response:
    """Finish a preview without another download of the transcript."""
    record = get_episode(run, line, compact=True, paged=True, view="wire_info")
    return Response(msgspec.json.encode(record), media_type="application/json")


def get_episode(
    run: str,
    line: int,
    tokens: bool = False,
    rendered: bool = False,
    compact: bool = False,
    paged: bool = False,
    preview: bool = False,
    *,
    view: RecordView = "full",
) -> dict:
    """One episode by line. Plain transcript views need only the indexed annotation scalars."""
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    compact = compact and not (tokens or rendered)
    annotated = compact and get_annotations_dir(run_dir).is_dir()
    preview, at = _can_preview(run_dir, path, line) if preview and compact and paged else (False, None)
    rec = read_episode_at(
        path,
        line,
        at or episode_at(run_dir, line),
        compact=compact,
        paged=compact and paged,
        annotated=annotated,
        view=view,
    )
    if compact:
        if preview and annotated:
            rec["pendingInfo"] = True
        elif annotated:
            with browse_index(run_dir, path) as table:
                for trace in rec.get("traces") or []:
                    rows = table.annotations(trace["id"]) if trace.get("id") else []
                    if rows:
                        # No branch arrays are needed for info-only updates.
                        copy = {"info": trace.get("info") or {}}
                        info = [{"info": row["info"]} for _, row in rows if row.get("info")]
                        if info:
                            fold_trace_updates(copy, info)
                            trace["info"] = copy["info"]
        return rec
    # only the opened episode's streams are read, by seeking to each of its records
    traces = rec.get("traces") or []
    eps = None
    with _episode_updates(run_dir, path, (trace.get("id") or "" for trace in traces)) as load:
        for trace in traces:
            updates = load(trace.get("id") or "")
            if not updates:
                continue
            stamped = fold_trace_updates(trace, updates)
            del updates
            if stamped:
                if eps is None:
                    eps = ipo_eps(run_dir)
                ship_step = ((trace.get("info") or {}).get("ship") or {}).get("step")
                trace["train_annotations"] = {"step": ship_step, "nodes": stamped, "eps": eps}
    if not tokens and not rendered:
        return rec
    fallback_model = _run_header(resolved_config_dir(run_dir))[1].get("model")
    for trace in rec.get("traces") or []:
        client = ((trace.get("agent") or {}).get("config") or {}).get("client") or {}
        model = client.get("renderer_model_name") or fallback_model
        if tokens and model:
            for node in trace.get("nodes") or []:
                if node.get("token_ids"):
                    node["token_strs"] = decode_pieces(model, node["token_ids"])
        if rendered:
            trace["rendered_tokens"] = rendered_token_text(trace, model)
    return rec


@app.post("/api/runs/{run}/episodes/{line}/messages")
def episode_messages(
    run: str, line: int, trace: int, version: str, indices: list[int], request: Request = None, framed: bool = False
) -> Response:
    """The message bodies for visible entries of a finished transcript."""
    if len(indices) > 128:
        raise HTTPException(400, "too many messages")
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    item = snapshot(path, line, version)
    if item is None:
        with _episode_stream(path, line, episode_at(run_dir, line)) as stream:
            try:
                item = projection(path, line, stream)
            except (msgspec.DecodeError, UnicodeDecodeError) as error:
                raise HTTPException(422, f"episode {line} is unparseable") from error
        if item.tag != version:
            raise HTTPException(409, "episode changed")
    try:
        data = item.message_page(trace, indices, packed=_manifest_view(request, framed) == "zstd")
    except IndexError:
        raise HTTPException(400, "invalid message indices") from None
    if isinstance(data, FramedRecord):
        return _manifest_response(data)
    if isinstance(data, bytes):
        return Response(data, media_type="application/json")
    return _DocumentStream(data, "application/json")


# Only the selected episode needs overlay data. A menu and its visible
# pages share a snapshot even when another episode lands in the meantime.
_signals: dict[tuple[Path, int, str], SignalIndex | LocatedSignals] = {}
_signal_build = threading.Lock()
_signal_lock = threading.Lock()


def _cached_signals(run_dir: Path, line: int, version: str) -> SignalIndex | LocatedSignals | None:
    key = run_dir, line, version
    with _signal_lock:
        index = _signals.pop(key, None)
        if index is not None:
            _signals[key] = index
        return index


def _current_signals(run_dir, line, version):
    index = _cached_signals(run_dir, line, version)
    return index if index is not None and index.annotation_files.current() else None


def _read_signals(run_dir, path, line, at, stream, prior, files, preview=None):
    def load_updates(ids):
        return _episode_updates(run_dir, path, ids, packed=True, files=files, preview=preview)

    model = _run_header(resolved_config_dir(run_dir))[1].get("model")
    locations = prior.locations if prior is not None else None
    if not locations:
        return SignalIndex(stream, load_updates, ipo_eps(run_dir), model, batched=True)

    # The token cache needs only the checkpoint and locations, not the
    # entire projection and its message spool.
    original = prior.source

    @contextmanager
    def source():
        try:
            with _episode_stream(path, line, at) as current:
                if not original.matches(record_key(path, line, current), current):
                    raise HTTPException(409, "episode changed")
                yield current
        except (
            EOFError,
            FileNotFoundError,
            msgspec.DecodeError,
            UnicodeDecodeError,
            pyzstd.SeekableFormatError,
            pyzstd.ZstdError,
        ) as error:
            raise HTTPException(409, "episode changed") from error

    index = LocatedSignals(locations, source, model, prior.boundaries)
    eps = None
    with load_updates(t.trace for t in locations) as load:
        for i, location in enumerate(locations):
            updates = load(location.trace)
            if updates:
                if location.sampling is None:
                    # The first producer appeared after the projection was built.
                    del updates, index
                    return SignalIndex(stream, load_updates, ipo_eps(run_dir), model, batched=True)
                if eps is None:
                    eps = ipo_eps(run_dir)
                index.annotate(i, updates, eps)
            del updates
    return index


def _signal_result(data: dict | list, packed: bool) -> Response:
    arrays = []

    def encode(values):
        if not isinstance(values, np.ndarray):
            raise NotImplementedError
        if not packed:
            return values.tolist()
        arrays.append(values)
        return len(values)

    body = msgspec.json.encode(data, enc_hook=encode)
    if not arrays:
        return Response(body, media_type="application/json")

    def chunks():
        # Align the JSON metadata to the next binary64 boundary including
        # its line break, then stream each array in metadata order.
        yield body + b" " * (-(len(body) + 1) % 8) + b"\n"
        for values in arrays:
            data = memoryview(values.astype("<f8", copy=False)).cast("B")
            for start in range(0, len(data), 256 << 10):
                yield data[start : start + (256 << 10)]

    return _DocumentStream(chunks(), "application/x-prime-rl-signals")


@app.get("/api/runs/{run}/episodes/{line}/signals")
def signal_coverage(
    run: str, line: int, menu: bool = False, packed: bool = False, previous: str | None = None
) -> Response:
    """Coverage and trace-wide scales for the token signal menu."""
    run_dir = get_run_dir(run)
    if previous:
        index = _cached_signals(run_dir, line, previous.partition(".")[0])
        if (
            index is not None
            and index.version == previous
            and index.annotation_files.pending
            and index.annotation_files.current()
        ):
            return Response(b'{"unchanged":true}', media_type="application/json")
    path = require_stream(run_dir)
    preview, at = _can_preview(run_dir, path, line)
    if preview:
        if response := _signal_response(run_dir, path, line, at, menu, preview=True, packed=packed, previous=previous):
            return response
    return _signal_response(run_dir, path, line, episode_at(run_dir, line), menu, packed=packed, previous=previous)


_SHORT_TOKEN_PARTS = 512


def _signal_response(run_dir, path, line, at, menu, preview=False, *, packed=False, previous=None):
    with _episode_stream(path, line, at) as stream:
        key = record_key(path, line, stream)
        prior = cached_projection(key, stream)
        # The selected record and its annotation sources determine these
        # values. Later episodes must not reset a tab after cache eviction.
        annotations = stream_sources(run_dir, path)[1:]
        record = prior.tag if prior else record_tag(key)
        if previous and not previous.partition(".")[0].endswith(record):
            raise HTTPException(409, "episode changed")
        version = episode_etag(annotations) + record
        index = _current_signals(run_dir, line, version)
        if index is None:
            refs = None
            if preview and annotations:
                # Probe before acquiring the shared signal build lock.
                table = episode_index(run_dir, STATE_DIR / "episodes-v3")
                refs = table.preview_updates(annotations, prior.signal_traces) if prior else None
                if (
                    refs is None
                    or stream_sources(run_dir, path)[1:] != annotations
                    or _can_preview(run_dir, path, line) != (True, at)
                ):
                    return None
            # Avoid concurrent multi-million-token builds. Previously published
            # pages stay readable throughout the build.
            with _signal_build:
                index = _current_signals(run_dir, line, version)
                if index is None:
                    files = _AnnotationFiles()
                    try:
                        index = _read_signals(run_dir, path, line, at, stream, prior, files, refs)
                    except (msgspec.DecodeError, UnicodeDecodeError) as error:
                        raise HTTPException(422, f"episode {line} is unparseable") from error
                    index.annotation_files = files
                    index.version = files.version(version)
                    with _signal_lock:
                        _signals[run_dir, line, version] = index
                        if len(_signals) > 3:
                            del _signals[next(iter(_signals))]
    if previous == index.version:
        return Response(b'{"unchanged":true}', media_type="application/json")
    return _signal_result(
        {
            "version": index.version,
            **({"pending": True} if index.annotation_files.pending else {}),
            "traces": index.traces if menu else [index.complete(i) for i in range(len(index.traces))],
            "pageSize": PAGE_TOKENS,
            **({"shortParts": _SHORT_TOKEN_PARTS} if menu else {}),
        },
        packed,
    )


def _token_snapshot(run: str, line: int, version: str, trace: int) -> SignalIndex | LocatedSignals:
    index = _cached_signals(get_run_dir(run), line, version.partition(".")[0])
    if index is None or getattr(index, "version", version.partition(".")[0]) != version:
        raise HTTPException(409, "token snapshot expired")
    if not 0 <= trace < len(index.traces):
        raise HTTPException(400, "trace out of bounds")
    return index


@app.post("/api/runs/{run}/episodes/{line}/tokens")
def token_nodes(
    run: str,
    line: int,
    version: str,
    trace: int,
    signal: str,
    parts: list[tuple[int, int]],
    normalize: bool = False,
    packed: bool = False,
    short: bool = False,
) -> Response:
    """A page of token IDs, pieces and just the requested overlay."""
    index = _token_snapshot(run, line, version, trace)
    if signal not in SIGNAL_FIELDS or len(parts) > (_SHORT_TOKEN_PARTS if short else 64):
        raise HTTPException(400, "invalid token request")
    if short:
        # Group short nodes only when they fit into one ordinary token page.
        remaining = PAGE_TOKENS
        for i, part in parts:
            if part or not 0 <= i < len(index.traces[trace]["flags"]):
                raise HTTPException(400, "invalid short token request")
            count = index.token_count(trace, i)
            if not 0 < count <= remaining:
                raise HTTPException(400, "invalid short token request")
            remaining -= count
        budget = 1 << 20
    model = index.models[trace]
    # A backwards seek can decode the same compressed frame again.
    # Visit sources in order, preserving requested order and duplicates.
    order = sorted(range(len(parts)), key=parts.__getitem__)
    ordered = [parts[i] for i in order]
    page: list = [None] * len(parts)
    try:
        for i, node in zip(order, index.pages(trace, ordered, signal), strict=True):
            if model and node.get("token_ids"):
                node["token_strs"] = decode_pieces(model, node["token_ids"])
            # Large batches should not retain every Python number until
            # encoding. The first node may still need the normalization data.
            if short or (i and len(parts) > 8 and len(node.get("token_ids") or ()) >= 512):
                raw = msgspec.json.encode(node)
                if short:
                    # Short ID lists can still carry oversized or malformed masks.
                    budget -= len(raw)
                    if budget < 0:
                        raise HTTPException(413, "retry with smaller token batches")
                if i:
                    node = msgspec.Raw(raw)
            page[i] = node
    except IndexError:
        raise HTTPException(400, "node out of bounds") from None
    if normalize and signal == "mismatch_kl" and page:
        page[0]["deltas"] = index.complete(trace)["deltas"]
    return _signal_result(page, packed)


@app.post("/api/runs/{run}/episodes/{line}/rendered")
def rendered_branch(
    run: str,
    line: int,
    version: str,
    trace: int,
    path: list[int],
    ids: bool = False,
    paged: bool = False,
    part: int = 0,
    download: bool = False,
) -> Response:
    """Decode one path. A large view asks for individual pages, while the
    clipboard can still read a continuous string without a giant JSON object.
    """
    index = _token_snapshot(run, line, version, trace)
    if len(set(path)) != len(path) or any(not 0 <= i < len(index.traces[trace]["flags"]) for i in path):
        raise HTTPException(400, "invalid token path")
    model = index.models[trace]
    result = {"model": model}
    branch = Branch(index, trace, path)
    if ids and download:
        return _DocumentStream(branch.download(), "text/plain")
    if ids:
        # The clipboard takes a string. Avoid a second full list of integers
        # and a main-thread JSON.stringify of the complete branch.
        parts = (msgspec.json.encode(chunk)[1:-1] for chunk in index.ids(trace, path) if chunk)
        result["ids"] = "[" + b",".join(parts).decode() + "]"
    elif not index.has_ids[trace]:
        result["status"] = "missing_token_ids"
    elif not model:
        result["status"] = "missing_model"
    elif (tokenizer := get_tokenizer(model)) is None:
        result["status"] = "tokenizer_unavailable"
    elif (download or paged and len(branch) > INLINE_TOKENS) and (mode := decoder_mode(tokenizer)):
        if download:
            return _DocumentStream(branch.download(tokenizer, mode), "text/plain")
        if not 0 <= part * TEXT_PAGE < len(branch):
            raise HTTPException(400, "text page out of bounds")
        try:
            result.update(
                status="ok",
                pages=(len(branch) + TEXT_PAGE - 1) // TEXT_PAGE,
                pageSize=TEXT_PAGE,
                text=branch.page(tokenizer, mode, part),
            )
        except HTTPException:
            raise
        except Exception:
            result["status"] = "decode_error"
    else:
        with _decode_lock:
            try:
                tokens = array("I")
                for chunk in index.ids(trace, path):
                    tokens.extend(chunk)
                result["text"] = tokenizer.decode(tokens, skip_special_tokens=False)
                if download:
                    return Response(result["text"], media_type="text/plain")
                result["status"] = "ok"
            except HTTPException:
                raise
            except Exception:
                result["status"] = "decode_error"
    if download:
        raise HTTPException(422, result["status"])
    return Response(msgspec.json.encode(result), media_type="application/json")


# --------------------------------------------------------------------- view command
#
# The agent-facing control plane: a local agent that already knows the on-disk
# address of what it wants shown POSTs that address here, and every connected
# browser tab navigates there. One-way fan-out over SSE — no WebSocket dependency,
# and the browser's EventSource reconnects on its own. The dashboard stays a
# filesystem reader: commands carry addresses and short highlight anchors, never
# report or episode payloads.

VIEW_TABS = {"metrics", "config", "traces", "logs", "report"}
VIEW_KEYS = {"run", "tab", "step", "kind", "subset", "episode", "line", "trace", "branch", "report", "highlight"}
HIGHLIGHT_KEYS = {"node", "quote", "prefix", "suffix", "reason", "field"}

_view_command: dict | None = None
_view_seq = 0
_view_session = os.urandom(8).hex()
_view_clients: set["asyncio.Queue"] = set()
_view_url = ""  # actual serve url, stamped by main() for the 409 body
MAX_VIEW_QUEUE = 32


def normalize_view_int(obj: dict, key: str, minimum: int) -> int | None:
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise HTTPException(400, f"{key} must be an integer")
    try:
        normalized = int(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(400, f"{key} must be an integer") from None
    if isinstance(value, float) and not value.is_integer():
        raise HTTPException(400, f"{key} must be an integer")
    if normalized < minimum:
        raise HTTPException(400, f"{key} must be >= {minimum}")
    obj[key] = normalized
    return normalized


def validate_view_command(cmd: dict) -> dict:
    """Check the command against the filesystem so the agent cannot point at nothing.
    Returns the command with an episode id resolved to its line number."""
    unknown = set(cmd) - VIEW_KEYS
    if unknown:
        raise HTTPException(400, f"unknown fields: {sorted(unknown)} (known: {sorted(VIEW_KEYS)})")
    run = cmd.get("run")
    if not isinstance(run, str) or not run:
        raise HTTPException(400, "run must be a non-empty string")
    if run.startswith(".") and ":" not in run:
        raise HTTPException(404, f"run {run} not found")
    run_dir = get_run_dir(run)
    tab = cmd.get("tab")
    if tab is not None and (not isinstance(tab, str) or tab not in VIEW_TABS):
        raise HTTPException(400, f"tab must be one of {sorted(VIEW_TABS)}")
    report = cmd.get("report")
    if report is not None:
        if not isinstance(report, str) or not report:
            raise HTTPException(400, "report must be a non-empty string")
        name = report if report.endswith(".md") else f"{report}.md"
        safe_child(run_dir / "reports", name, suffix=".md")
        cmd["report"] = name

    step = normalize_view_int(cmd, "step", 0)
    line = normalize_view_int(cmd, "line", 0)
    trace_index = normalize_view_int(cmd, "trace", 0)
    branch_index = normalize_view_int(cmd, "branch", -1)
    episode = cmd.get("episode")
    if episode is not None and (not isinstance(episode, str) or not episode):
        raise HTTPException(400, "episode must be a non-empty string")

    kind, subset = cmd.get("kind"), cmd.get("subset")
    address = (step, kind, subset)
    if any(value is not None for value in address) and not all(value is not None for value in address):
        raise HTTPException(400, "trace addressing needs step, kind, and subset together")
    path = traces_path(run, step, kind, subset) if all(value is not None for value in address) else None

    needs_episode = episode is not None or line is not None
    if needs_episode and path is None:
        raise HTTPException(400, "episode addressing needs step, kind, and subset")
    if any(value is not None for value in (trace_index, branch_index)) or cmd.get("highlight") is not None:
        if not needs_episode:
            raise HTTPException(400, "trace, branch, and highlight need an episode or line")

    if episode is not None:
        with browse_index(run_dir, path) as table:
            matches = table.locate_episodes({episode})[episode]
        if not matches:
            raise HTTPException(404, f"episode id {episode!r} not found in {kind}/{subset} at step {step}")
        if len(matches) > 1:
            raise HTTPException(409, f"episode id {episode!r} is not unique in {kind}/{subset} at step {step}")
        line, at = matches[0]
        cmd["line"] = line
    elif line is not None:
        at = episode_at(run_dir, line)
    node_count = branches = 0
    if line is not None:
        # Validate against the same snapshot the receiving tabs will use.
        bounds = read_episode_at(
            path, line, at, compact=True, paged=True, annotated=get_annotations_dir(run_dir).is_dir(), view="bounds"
        )["bounds"]
        if trace_index is not None or branch_index is not None or cmd.get("highlight") is not None:
            trace_index = trace_index or 0
            if not 0 <= trace_index < len(bounds):
                raise HTTPException(404, f"trace {trace_index} not found in episode")
            node_count, branches = bounds[trace_index]
    if branch_index is not None and branch_index != -1 and not 0 <= branch_index < branches:
        raise HTTPException(404, f"branch {branch_index} not found in trace {trace_index}")

    highlight = cmd.get("highlight")
    if highlight is not None:
        if not isinstance(highlight, list) or not all(isinstance(h, dict) for h in highlight):
            raise HTTPException(400, "highlight must be a list of objects")
        if len(highlight) > 50:
            raise HTTPException(400, "highlight may contain at most 50 entries")
        for h in highlight:
            unknown = set(h) - HIGHLIGHT_KEYS
            if unknown:
                raise HTTPException(
                    400, f"unknown highlight fields: {sorted(unknown)} (known: {sorted(HIGHLIGHT_KEYS)})"
                )
            node = normalize_view_int(h, "node", 0)
            if node is None or node >= node_count:
                raise HTTPException(404, f"highlight node {node} not found in trace {trace_index}")
            quote = h.get("quote")
            if not isinstance(quote, str) or not quote.strip():
                raise HTTPException(400, "highlight quote must be a non-empty string")
            for key in ("prefix", "suffix", "reason"):
                if key in h and not isinstance(h[key], str):
                    raise HTTPException(400, f"highlight {key} must be a string")
            if h.get("field") not in (None, "content", "reasoning"):
                raise HTTPException(400, "highlight field must be content|reasoning")
    return cmd


def _view_event(cmd: dict) -> str:
    # Sequence numbers restart with the process. A reconnecting tab must
    # distinguish a new server from a replay on the current connection.
    return f"id: {_view_session}\ndata: {msgspec.json.encode(cmd).decode()}\n\n"


@app.post("/api/view")
async def post_view(cmd: dict) -> dict:
    global _view_command, _view_seq
    # validation walks the filesystem (and may summarize a traces file on first
    # touch) — keep it off the event loop so open SSE streams never stall
    cmd = await asyncio.to_thread(validate_view_command, cmd)
    _view_seq += 1
    cmd["seq"] = _view_seq
    cmd["ts"] = time.time()
    _view_command = cmd
    for queue in _view_clients:
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(cmd)
    if not _view_clients:
        # stored for late-joining tabs, but the agent must not pretend it pointed
        # at something a human saw
        raise HTTPException(
            409, {"error": "no dashboard tab is connected", "url": _view_url, "stored": True, "seq": _view_seq}
        )
    return {"ok": True, "seq": _view_seq, "clients": len(_view_clients), "line": cmd.get("line")}


@app.get("/api/view/events")
async def view_events() -> "StreamingResponse":
    queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_VIEW_QUEUE)

    async def stream():
        _view_clients.add(queue)
        try:
            yield "retry: 2000\n\n"
            if _view_command is not None:
                # catch-up for a late tab: flagged so the client can decide whether
                # a stored command is still worth replaying
                yield _view_event({**_view_command, "replay": True})
            while True:
                try:
                    yield _view_event(await asyncio.wait_for(queue.get(), timeout=15))
                except asyncio.TimeoutError:
                    yield ": ping\n\n"  # flushes dead connections out of the client count
        finally:
            _view_clients.discard(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
    )


def _timeline_snapshot(run: str, line: int, compact: bool):
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    at = (_recent_location(run_dir, path, line) if compact else None) or episode_at(run_dir, line)
    try:
        with _episode_stream(path, line, at) as stream:
            return projection(path, line, stream, get_annotations_dir(run_dir).is_dir())
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        raise HTTPException(422, f"episode {line} is unparseable") from error


@app.get("/api/runs/{run}/episodes/{line}/timeline")
def timeline_response(run: str, line: int, compact: bool = False, request: Request = None) -> Response:
    if not compact:
        return Response(msgspec.json.encode(get_episode_timeline(run, line)), media_type="application/json")
    zstd = request is not None and encoding(request.headers) == "zstd"
    body, packed = _timeline_snapshot(run, line, True).compact_timeline(project_episode_timeline, zstd=zstd)
    headers = {"Content-Encoding": "zstd", "Vary": "Accept-Encoding"} if packed else None
    return Response(body, media_type="application/json", headers=headers)


def get_episode_timeline(run: str, line: int, compact: bool = False) -> dict:
    return project_episode_timeline(_timeline_snapshot(run, line, compact).record(timeline=True), compact=compact)


# -------------------------------------------------------------------------- static

mount_assets(app, STATIC_DIR)


def render_status(url: str, *, catalog: Catalog | None = None, height: int | None = None):
    """Format only the visible prefix while live. Keep full output on exit."""
    from rich.text import Text

    text = Text()
    text.append("\n  prime-rl dashboard", style="bold white")
    text.append(" · ", style="dim")
    text.append(url + "\n", style="underline #B6FF3C")
    remaining = height + 1 if height is not None else None
    for base, names in (catalog or _catalog()).by_base.items():
        text.append(f"\n  {resolved_directory(base)}/\n", style="dim")
        visible = names or ["(no runs yet)"]
        if remaining is not None and len(visible) > remaining:
            text.append("".join(f"  ├── {name}\n" for name in visible[:remaining]), style="dim")
            break
        text.append("".join(f"  ├── {name}\n" for name in visible[:-1]) + f"  └── {visible[-1]}\n", style="dim")
        if remaining is not None:
            remaining -= len(visible)
            if remaining <= 0:
                break
    return text


def free_port(host: str, start: int) -> int:
    """The first free port at or above `start`, so several dashboards on one node
    (e.g. a cluster head node) never collide."""
    import socket

    for port in range(start, start + 100):
        with socket.socket() as sock:
            # match uvicorn's own listener: without SO_REUSEADDR a just-killed
            # dashboard's TIME_WAIT sockets push restarts onto the next port
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise SystemExit(f"no free port in [{start}, {start + 100})")


def claim_daemon(url: str) -> bool:
    """Record this process as THE dashboard daemon (pid + actual url, port
    spillover included) so launchers can find it instead of starting another."""
    with registry_lock():
        existing = read_json(DAEMON_FILE)
        pid = existing.get("pid") if isinstance(existing, dict) else None
        if type(pid) is int and pid > 0 and pid != os.getpid():
            try:
                os.kill(pid, 0)
                print(f"another dashboard daemon is already running at {existing.get('url')}", file=sys.stderr)
                return False
            except (OSError, OverflowError):
                pass  # stale file from a dead daemon
        tmp = DAEMON_FILE.with_suffix(".tmp")
        record = {"pid": os.getpid(), "url": url, "started": time.time(), "instance": _INSTANCE}
        tmp.write_bytes(msgspec.json.encode(record))
        tmp.replace(DAEMON_FILE)
        return True


def release_daemon() -> None:
    with registry_lock():
        existing = read_json(DAEMON_FILE)
        if isinstance(existing, dict) and existing.get("pid") == os.getpid() and existing.get("instance") == _INSTANCE:
            DAEMON_FILE.unlink(missing_ok=True)


def main() -> None:
    global output_dirs, isolated, _view_url
    parser = argparse.ArgumentParser(description="prime-rl run dashboard")
    parser.add_argument("output_dirs", nargs="*", default=[default_output_dir()], type=Path, metavar="output_dir")
    parser.add_argument("--port", type=int, default=7788)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="serve only the given dirs: don't join the per-user registry, don't remember "
        "these dirs, and don't claim discovery (launchers will ignore this instance)",
    )
    args = parser.parse_args()
    isolated = args.isolated
    present = directory_map(args.output_dirs, Path.is_dir)
    output_dirs = [d for d, ok in zip(args.output_dirs, present, strict=True) if ok]
    for missing in set(args.output_dirs) - set(output_dirs):
        print(f"warning: output dir {missing} does not exist", file=sys.stderr)
    interactive = sys.stdout.isatty()
    resolved = [] if isolated and interactive else directory_map(output_dirs, resolved_directory)
    if not isolated:
        # this instance's dirs join the per-user registry, and it serves the union -
        # one dashboard per host per user covers every run
        register_dirs(resolved, resolved=True)
    if not output_dirs and not tracked_dirs():
        raise SystemExit("no existing output dir given" + ("" if isolated else " (and none registered)"))
    set_proc_title("Dashboard")
    port = free_port(args.host, args.port)
    if port != args.port:
        print(f"port {args.port} is taken - serving on {port}", file=sys.stderr)
    args.port = port
    url = f"http://localhost:{args.port}"
    _view_url = url
    # first non-isolated instance owns discovery; extras and --isolated still serve
    claimed = False if isolated else claim_daemon(url)
    live = None
    stop = threading.Event()
    if interactive:
        # live console: re-scan every few seconds so new runs show up as tracked
        from rich.console import Console
        from rich.live import Live

        console = Console()
        # Start serving immediately, including while a slow mount is read.
        shown = _discovery.catalog
        size = console.size
        live = Live(render_status(url, catalog=shown, height=size.height), console=console, auto_refresh=False)
        live.start(refresh=True)

        def watch() -> None:
            nonlocal shown, size
            # Let an immediate picker request take the first scan. On an
            # early exit, start it immediately for the final listing.
            stop.wait(0.1)
            while True:
                snapshot = _catalog(terminal=True)
                if stop.is_set():
                    return
                current_size = console.size
                if snapshot is not shown or current_size != size:
                    shown, size = snapshot, current_size
                    body = render_status(url, catalog=shown, height=size.height)
                    if stop.is_set():
                        return
                    live.update(body, refresh=True)
                if stop.wait(1):
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    else:
        dirs = ", ".join(map(str, resolved))
        print(f"\n  prime-rl dashboard · {dirs}\n  {url}\n", flush=True)
    try:
        # short graceful-shutdown window: a Ctrl-C must not hang on the browser's
        # open keep-alive connections
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)
    finally:
        # always unwind the Live display - it hides the terminal cursor, and an
        # interrupt that skips its exit path would leave the shell cursorless
        stop.set()
        if live is not None:
            try:
                # Do not block shutdown on a stalled first directory read.
                watcher.join(timeout=0.5)
                live.update(render_status(url, catalog=_discovery.catalog))
            finally:
                live.stop()
        if claimed:
            release_daemon()


if __name__ == "__main__":
    main()
