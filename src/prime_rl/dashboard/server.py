"""Local dashboard for prime-rl runs: logs, metrics, rollout traces, and reports.

This package is fully AI-generated and maintained by agents - it is not meant to be read or edited by humans. Change it by asking an agent, and verify through the browser smoke tests.

Reads everything from run output directories (the file monitor's metrics and trace
streams, logs/attempt_N) — no wandb or network required. Usage:

    uv run dashboard [output_dir ...] [--port 7788] [--host 127.0.0.1]

Multiple output directories can be tracked at once.
"""

import argparse
import asyncio
import hashlib
import math
import os
import sys
import tempfile
import threading
import time
from array import array
from collections import OrderedDict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import TypedDict

import msgspec
import numpy as np

from prime_rl.configs.base import default_output_dir
from prime_rl.entrypoints.dashboard import DAEMON_FILE, DIRS_FILE, STATE_DIR, register_dirs, registry_lock
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_path, open_chunk
from prime_rl.monitors.file.traces.index import summarize_episode
from prime_rl.monitors.file.traces.live import LiveFolds, live_etag, live_path, live_rows, stage, trace_row
from prime_rl.monitors.file.traces.update import STREAM_FIELDS, branch_node_paths, fold_trace_updates
from prime_rl.utils.pathing import get_eval_plan_path, get_file_monitor_dir, get_platform_run_path
from prime_rl.utils.process import set_proc_title

try:
    import uvicorn
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.responses import FileResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
except ModuleNotFoundError as error:  # the dashboard ships as an extra
    raise SystemExit("the dashboard needs the 'dashboard' extra - install with `uv sync --extra dashboard`") from error

STATIC_DIR = Path(__file__).parent / "static"
MASTER_LOGS = {"trainer.log", "orchestrator.log", "engine.log", "eval.log", "online-eval.log"}
MAX_LOG_CHUNK = 2_000_000

app = FastAPI()
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=1)
output_dirs: list[Path] = [default_output_dir()]

# run id -> run dir, rebuilt on every /api/runs poll; ids are the run name,
# qualified with the output dir's basename when two dirs hold the same name
_run_registry: dict[str, Path] = {}

_lock = threading.Lock()
MAX_CACHED_FILES = 64
"""Per-cache LRU bound: paging through thousands of steps must not grow the
server without limit (each entry holds one traces file's offsets/summaries)."""


def _lru_get(cache: OrderedDict, key):
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _lru_put(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > MAX_CACHED_FILES:
        cache.popitem(last=False)


# Append-only file caches keyed by absolute path: line-start offsets and per-episode summaries.
_offsets_cache: OrderedDict[Path, tuple[int, bytes, list[int]]] = OrderedDict()
_summaries_cache: OrderedDict[Path, tuple[int, list[dict]]] = OrderedDict()
_series_keys: dict[tuple[Path, str | None], tuple[int, set[str]]] = {}
"""Per stream and kind filter: how many summaries were scanned for series keys, and the keys."""
_browse_lock = threading.Lock()
_index_cache: OrderedDict[Path, tuple[int, bytes, list]] = OrderedDict()
_rows_cache: OrderedDict[Path, tuple] = OrderedDict()  # key, rows, entered, by_trace, consumed, last row
_tokenizer_cache: dict[str, object] = {}
_piece_cache: dict[tuple[str, int], str] = {}
_json_cache: dict[Path, tuple[tuple[int, float], dict]] = {}


def is_run_dir(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith("."):
        return False
    return any((path / marker).exists() for marker in ("configs", "logs", "monitors", "traces.jsonl"))


_dirs_file_state: tuple[float, list[Path]] = (0.0, [])


def registered_dirs() -> list[Path]:
    """Output dirs registered in dirs.json (by launchers and by every dashboard's
    own CLI dirs), re-read when the file changes so a run in a new output dir
    appears on the one live dashboard without a restart."""
    global _dirs_file_state
    try:
        mtime = DIRS_FILE.stat().st_mtime
    except OSError:
        return []
    if mtime != _dirs_file_state[0]:
        try:
            dirs = [Path(d) for d in msgspec.json.decode(DIRS_FILE.read_bytes())]
        except (OSError, ValueError):
            dirs = []
        _dirs_file_state = (mtime, dirs)
    return _dirs_file_state[1]


isolated = False


def tracked_dirs() -> list[Path]:
    """One dashboard per user serves everything: the dirs it was started with
    plus every dir any launcher (or other dashboard start) has registered.
    --isolated opts out: only the CLI dirs, no registry."""
    dirs = list(output_dirs)
    if isolated:
        return dirs
    known = {d.resolve() for d in dirs}
    dirs.extend(d for d in registered_dirs() if d.resolve() not in known and d.is_dir())
    return dirs


def scan_runs() -> dict[str, Path]:
    global _run_registry
    by_name: dict[str, list[Path]] = {}
    for base in tracked_dirs():
        if not base.is_dir():
            continue
        for run_dir in sorted(base.iterdir()):
            if is_run_dir(run_dir):
                by_name.setdefault(run_dir.name, []).append(run_dir)
    registry: dict[str, Path] = {}
    for name, dirs in by_name.items():
        if len(dirs) == 1:
            registry[name] = dirs[0]
        else:
            for run_dir in dirs:
                registry[f"{run_dir.parent.name}:{name}"] = run_dir  # ":" survives a URL path segment, "/" does not
    _run_registry = registry
    return registry


def get_run_dir(run: str) -> Path:
    run_dir = _run_registry.get(run) or scan_runs().get(run)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(404, f"run {run} not found")
    return run_dir


def safe_child(base: Path, rel: str, *, suffix: str | None = None) -> Path:
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()) or (suffix and path.suffix != suffix) or not path.is_file():
        raise HTTPException(404, f"{rel} not found")
    return path


def read_json(path: Path) -> dict:
    """Config reads are cached by (size, mtime) — they sit on every /api/runs poll."""
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (stat.st_size, stat.st_mtime)
    with _lock:
        cached = _json_cache.get(path)
        if cached and cached[0] == key:
            return cached[1]
    try:
        data = msgspec.json.decode(path.read_bytes())
    except (OSError, ValueError):
        data = {}
    with _lock:
        _json_cache[path] = (key, data)
    return data


def numbered_dirs(parent: Path, prefix: str) -> list[tuple[int, Path]]:
    return sorted(
        (int(p.name.removeprefix(prefix)), p)
        for p in parent.glob(f"{prefix}*")
        if p.name.removeprefix(prefix).isdigit()
    )


def model_name(config: dict) -> str | None:
    """`model` is a string on eval configs, a {name} object on rl/sft ones."""
    model = config.get("model")
    return model if isinstance(model, str) else (model or {}).get("name")


def config_attempt_numbers(run_dir: Path) -> list[int]:
    return [n for n, _ in numbered_dirs(run_dir / "configs", "attempt_")]


def config_attempt_dir(run_dir: Path, attempt: str = "latest") -> tuple[Path, int | None]:
    """Return one config attempt root, with a fallback for legacy run layouts."""
    configs = run_dir / "configs"
    attempts = config_attempt_numbers(run_dir)
    if not attempts:
        return configs, None
    if attempt == "latest":
        latest = (configs / "latest").resolve()
        attempt_num = int(latest.name.removeprefix("attempt_")) if latest.is_dir() else attempts[-1]
    else:
        attempt_num = int(attempt)
    return configs / f"attempt_{attempt_num}", attempt_num


def resolved_config_dir(run_dir: Path, attempt: str = "latest") -> Path:
    """Return resolved JSON dumps for one attempt or a legacy run."""
    configs, _ = config_attempt_dir(run_dir, attempt)
    resolved = configs / "resolved"
    return resolved if resolved.is_dir() else configs


def main_config(run_dir: Path) -> tuple[str, dict]:
    configs = resolved_config_dir(run_dir)
    # Pretraining uses the same trainer as SFT, so the dashboard shows its runs as SFT runs.
    for name in ("sft.json", "pretrain.json"):
        if (configs / name).exists():
            return "sft", read_json(configs / name)
    if (configs / "orchestrator.json").exists() or (configs / "trainer.json").exists():
        return "rl", read_json(configs / "orchestrator.json") or read_json(configs / "trainer.json")
    if (configs / "eval.json").exists():
        return "eval", read_json(configs / "eval.json")
    return "other", {}


def attempt_numbers(run_dir: Path) -> list[int]:
    return [n for n, _ in numbered_dirs(run_dir / "logs", "attempt_")]


def metrics_file(run_dir: Path) -> Path:
    """The run's metric stream, as the file monitor dumps it."""
    return get_file_monitor_dir(run_dir) / "metrics.jsonl"


def step_numbers(run_dir: Path) -> list[int]:
    """The steps a cohort shipped at — what a run's progress is measured in."""
    return sorted({step for _, step in effective_steps(run_dir)})


def eval_env(config: dict) -> str | None:
    """The taskset(s) of an eval run: the ``[[source]]`` list, else a single ``[env]``."""
    sources = config.get("source") or []
    if sources:
        return "+".join(((s.get("env") or {}).get("taskset") or {}).get("id") or "?" for s in sources)
    return ((config.get("env") or {}).get("taskset") or {}).get("id")


def source_total_episodes(source: dict) -> int | None:
    """What one ``[[source]]`` will produce, from its config alone: without a
    ``select.limit`` the count is unknown up front unless the source names its tasks."""
    taskset = (source.get("env") or {}).get("taskset") or {}
    limit = (source.get("select") or {}).get("limit")
    tasks = taskset.get("tasks")
    if limit is None and not tasks:
        return None
    return (limit if limit is not None else len(tasks)) * (source.get("group_size") or 1)


def eval_totals(config: dict) -> dict[str, int | None]:
    """Expected episodes per eval env (a source's name, else its taskset id)."""
    return {
        s.get("name") or ((s.get("env") or {}).get("taskset") or {}).get("id") or "?": source_total_episodes(s)
        for s in config.get("source") or []
    }


def eval_total_episodes(config: dict) -> int | None:
    sources = config.get("source") or []
    if sources:
        totals = [source_total_episodes(s) for s in sources]
        return None if any(t is None for t in totals) else sum(totals) or None
    return ((config.get("select") or {}).get("limit") or 0) * (config.get("num_rollouts") or 0) or None


def run_meta(run_dir: Path, progress: bool = True) -> dict:
    configs = run_dir / "configs"
    run_type, config = main_config(run_dir)
    resolved = resolved_config_dir(run_dir)

    def envs(split: str) -> list[str]:
        sources = (config.get(split) or {}).get("source") or []
        names = {p.stem for p in (resolved / "envs" / split).glob("*.json")}
        for source in sources:
            env = source.get("env") or {}
            env_id = "+".join(filter(None, (env.get("id"), (env.get("taskset") or {}).get("id"))))
            names.add(source.get("name") or env_id)
        return sorted(name for name in names if name)

    steps = step_numbers(run_dir) if progress else []
    metrics_path = metrics_file(run_dir)
    started = updated = None
    if metrics_path.is_file():
        updated = metrics_path.stat().st_mtime
        # read fresh every time: a relaunch replaces the file, and a cached
        # first-row time from the previous run makes the duration absurd
        with metrics_path.open("rb") as f:
            try:
                started = msgspec.json.decode(f.readline(), type=dict).get("time")
            except msgspec.DecodeError:
                started = None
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
    if stream is not None:
        touched.append(stream.stat().st_mtime)
    if touched:
        updated = max(touched + ([updated] if updated is not None else []))
    # An eval writes its only metrics row at the end of the epoch, so its start is the
    # launch, not that row; a training run's first row follows its launch closely.
    if (started is None or run_type == "eval") and resolved.is_dir():
        started = resolved.stat().st_mtime
    # An eval has no step horizon; it is complete when its file monitor finalized, which
    # only a clean exit does: the stream's live chunk is sealed and nothing plain is left.
    finished = run_type == "eval" and stream is not None and stream.is_dir() and not any(stream.glob("*.jsonl"))
    plan_path = get_eval_plan_path(run_dir)
    eval_plan = msgspec.json.decode(plan_path.read_bytes()) if plan_path.is_file() else {}
    platform_path = get_platform_run_path(run_dir)
    platform = msgspec.json.decode(platform_path.read_bytes()) if platform_path.is_file() else None
    return {
        "name": run_dir.name,
        "type": run_type,
        "finished": finished,
        "eval_plan": eval_plan,
        "platform": platform,
        "model": model_name(config),
        "dataset": (config.get("data") or {}).get("name"),
        "env": eval_env(config),
        "total_episodes": eval_total_episodes(config),
        "eval_totals": eval_totals(config),
        "max_steps": config.get("max_steps"),
        "train_envs": envs("train"),
        "eval_envs": envs("eval"),
        "has_metrics": metrics_path.exists(),
        "last_step": max(steps, default=None),
        "started": started,
        "updated": updated,
        "created": configs.stat().st_mtime if configs.is_dir() else run_dir.stat().st_mtime,
        "mtime": run_dir.stat().st_mtime,
    }


@app.get("/api/runs")
def list_runs(selected: str | None = None) -> dict:
    runs = []
    for run_id, run_dir in scan_runs().items():
        meta = run_meta(run_dir, selected is None or run_id == selected)
        meta["name"] = run_id
        runs.append(meta)
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return {"output_dir": ", ".join(str(d.resolve()) for d in output_dirs), "runs": runs}


@app.get("/api/runs/{run}")
def get_run(run: str) -> dict:
    return run_meta(get_run_dir(run))


# ---------------------------------------------------------------------------- logs


def log_component(rel: Path) -> tuple[str, str]:
    """Map a path relative to the attempt dir to (component, label)."""
    parts = rel.parts
    if len(parts) == 1:
        if rel.stem.startswith("engine"):  # engine.log, or engine-<role>.log under P/D
            return "infer", rel.stem
        return {
            "trainer.log": ("trainer", "trainer"),
            "orchestrator.log": ("orch", "orchestrator"),
            "router.log": ("infer", "router"),
            "eval.log": ("eval", "eval"),
            "online-eval.log": ("eval", "online-eval"),
        }.get(parts[0], ("other", parts[0]))
    if parts[0] == "trainer":
        if parts[1] == "torchrun":  # trainer/torchrun/<rdzv>/attempt_0/<rank>/std{out,err}.log
            return "trainer", f"rank{parts[-2]}/{rel.stem}"
        return "trainer", rel.stem
    if parts[0].startswith("engine"):  # engine/node_<rank>.log
        return "infer", f"{parts[0]}/{rel.stem}"
    if parts[0] == "envs" and len(parts) == 3:  # envs/<split>/<env>.log
        return f"env:{rel.stem}", f"{rel.stem} ({parts[1]})"
    return "other", str(rel.with_suffix(""))


@app.get("/api/runs/{run}/logfiles")
def list_logfiles(run: str, attempt: str = "latest") -> dict:
    run_dir = get_run_dir(run)
    attempts = attempt_numbers(run_dir)
    if attempt == "latest":
        latest = (run_dir / "logs" / "latest").resolve()
        attempt_num = (
            int(latest.name.removeprefix("attempt_")) if latest.is_dir() else (attempts[-1] if attempts else 0)
        )
    else:
        attempt_num = int(attempt)
    attempt_dir = run_dir / "logs" / f"attempt_{attempt_num}"
    files = []

    def add(path: Path, component: str, label: str) -> None:
        real = path.resolve()  # multi-node masters are symlinks to node_0 logs
        if not real.is_file():
            return
        files.append(
            {
                "id": str(path.relative_to(run_dir)),
                "component": component,
                "label": label,
                "size": real.stat().st_size,
                "master": path.name in MASTER_LOGS and path.parent == attempt_dir,
            }
        )

    if attempt_dir.is_dir():
        for path in sorted(attempt_dir.rglob("*.log")):
            component, label = log_component(path.relative_to(attempt_dir))
            add(path, component, label)
    # Include unscoped env logs from runs created before attempt-scoped eval logging.
    for path in sorted((run_dir / "logs" / "envs").rglob("*.log")):
        add(path, f"env:{path.stem}", f"{path.stem} (eval)")
    return {"attempt": attempt_num, "attempts": attempts, "files": files}


@app.get("/api/runs/{run}/log")
def read_log(run: str, file: str, start: int | None = None, end: int | None = None, tail: int | None = None) -> dict:
    path = safe_child(get_run_dir(run), file)
    size = path.stat().st_size
    if tail is not None:
        start = max(0, size - tail)
    start = min(start or 0, size)
    with path.open("rb") as f:
        f.seek(start)
        data = f.read(min(MAX_LOG_CHUNK, (end if end is not None else size) - start))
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

CONFIG_ORDER = ["rl", "sft", "eval", "orchestrator", "trainer", "inference"]


def config_rank(name: str) -> tuple[int, str]:
    stem = name.split("/")[0].removesuffix(".toml")
    return (CONFIG_ORDER.index(stem) if stem in CONFIG_ORDER else len(CONFIG_ORDER), name)


@app.get("/api/runs/{run}/configs")
def list_configs(run: str, attempt: str = "latest") -> dict:
    """Two views of a run's config: each launch TOML (verbatim, as the run was
    started) and one "resolved" document concatenating every resolved JSON dump."""
    run_dir = get_run_dir(run)
    configs_dir, attempt_num = config_attempt_dir(run_dir, attempt)
    files = sorted((p.name for p in configs_dir.glob("*.toml")), key=config_rank) if configs_dir.is_dir() else []
    if any(resolved_config_dir(run_dir, attempt).rglob("*.json")):
        files.append("resolved")
    if (configs_dir / "command.txt").is_file():
        files.append("command.txt")
    return {"attempt": attempt_num, "attempts": config_attempt_numbers(run_dir), "files": files}


@app.get("/api/runs/{run}/config")
def read_config(run: str, file: str, attempt: str = "latest") -> dict:
    run_dir = get_run_dir(run)
    if file == "resolved":
        base = resolved_config_dir(run_dir, attempt)
        names = sorted((str(p.relative_to(base).with_suffix("")) for p in base.rglob("*.json")), key=config_rank)
        doc = {name: read_json(base / f"{name}.json") for name in names}
        return {"file": file, "content": msgspec.json.encode(doc).decode()}
    configs_dir, _ = config_attempt_dir(run_dir, attempt)
    path = safe_child(configs_dir, file, suffix=".txt" if file == "command.txt" else ".toml")
    return {"file": file, "content": path.read_text()}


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


@app.get("/api/runs/{run}/reports")
def list_reports(run: str) -> dict:
    """Markdown reports under <run>/reports/, newest first."""
    reports_dir = get_run_dir(run) / "reports"
    rows = []
    for path in reports_dir.glob("*.md") if reports_dir.is_dir() else []:
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append({"file": path.name, "title": report_title(path), "mtime": stat.st_mtime, "size": stat.st_size})
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return {"reports": rows}


@app.get("/api/runs/{run}/report")
def read_report(run: str, file: str) -> dict:
    path = safe_child(get_run_dir(run) / "reports", file, suffix=".md")
    stat = path.stat()
    return {"file": file, "text": path.read_text(errors="replace"), "mtime": stat.st_mtime, "size": stat.st_size}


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
            data += f.readline()
    consumed = data.rfind(b"\n") + 1  # leave a partially-written last line for the next poll
    for line in data[:consumed].splitlines():
        try:
            rows.append(msgspec.json.decode(line))
        except msgspec.DecodeError:
            continue
    return {"rows": rows, "offset": offset + consumed, "size": size}


@lru_cache(maxsize=8)
class MetricColumns:
    """Transpose batches into a temporary file. Each block starts with per-series offsets."""

    version = None
    _tr = tuple(
        "perf optim loss entropy system mismatch_kl kl_ent_ratio is_masked masked_ unmasked_ max_vio routing_ ref_kl val".split()
    )

    def __init__(self, path):
        self.lock = threading.Lock()

    def reset(self, run_dir):
        self.file, self.blocks, self.ids, self.keys = tempfile.TemporaryFile(buffering=0), [], {}, []
        self.meta = run_meta(run_dir, progress=False)
        self.zero, self.step, self.offset = self.meta["started"], None, 0
        self.version, self.decode, self.order = os.urandom(12).hex(), None, ()

    def producer(self, row):
        if isinstance(p := row.get("producer"), str):
            return p
        if self.meta["type"] == "sft":
            return "trainer"
        for k in row:
            if k.startswith(self._tr) or k.startswith(("train/", "batch/", "staleness/", "curriculum/", "eval/")):
                return "trainer" if k.startswith(self._tr) else "orchestrator"
        return "orchestrator" if any(k.startswith("progress/") for k in row) else "trainer"

    def add(self, f, size):
        widths, xs, slots, values, latest = [], array("d"), array("I"), array("d"), None
        first, stop = len(self.keys), self.offset
        f.seek(stop)
        limit = min(self.offset + (8 << 20 if self.offset >= 1 << 20 else 512 << 10), size)
        while stop < limit and (raw := f.readline(size - stop)).endswith(b"\n"):
            stop += len(raw)
            if self.decode and len(raw) > 128 << 10:
                t0 = time.thread_time()
                try:
                    s = msgspec.structs.astuple(self.decode(raw))
                    xs.append(max(0, s[1] - self.zero))
                    widths.append(len(self.order))
                    slots.extend(self.order)
                    values.fromlist(list(s[2:-1]))
                    continue
                except msgspec.DecodeError:
                    pass
                finally:
                    if time.thread_time() - t0 > len(raw) / 100_000_000:
                        self.decode = None
            try:
                row = msgspec.json.decode(raw, type=dict)
                if any(type(v) is int and abs(v) > sys.float_info.max for v in row.values()):
                    continue
            except (ValueError, RecursionError):
                continue
            step, win = row.get("step"), row.get("rollout/window")
            t = row.get("time") if row.get("time") is not None else row.get("_timestamp")
            if step is None and type(win) not in (float, int) and type(t) in (float, int):
                self.zero = float(t) if self.zero is None else self.zero
                x, producer, axis = max(0, float(t) - self.zero), "infer", 1
            elif type(step) in (float, int):
                self.step = step if self.step is None else max(step, self.step)
                x, axis = (win, 2) if type(win) in (float, int) else (step, 0)
                producer = self.producer(row)
            else:
                continue
            before = len(slots)
            for key, v in row.items():
                if type(v) not in (int, float) or key in ("step", "time", "producer", "_timestamp", "rollout/window"):
                    continue
                slot = self.ids.setdefault((producer, key), len(self.keys))
                if slot == len(self.keys):
                    self.keys.append([slot, key, producer, axis])
                elif axis & ~self.keys[slot][3]:
                    self.keys[slot][3] |= axis
                    first = min(first, slot)
                slots.append(slot)
                values.append(v)
            xs.append(x)
            widths.append(len(slots) - before)
            if axis == 1 and len(raw) > 128 << 10:
                latest = row
        known = {k: i for i, k, _, axis in self.keys if axis & 1} if latest else {}
        if stop > 1 << 20 and len(known) != len(self.order) and 1024 < len(known) <= 8192:
            names = {k: known[k] for k in latest if k in known} | known
            self.order = array("I", names.values())
            fs = [("step", type(None)), ("time", float)]
            fs += [(f"m{i}", float, msgspec.field(name=k, default=math.nan)) for k, i in names.items()]
            try:
                st = msgspec.defstruct("Sample", [*fs, ("producer", object, None)], forbid_unknown_fields=True)
                self.decode = msgspec.json.Decoder(st).decode
            except ValueError:
                self.decode = None
        if slots:
            ids = np.asarray(slots)
            ids[np.isnan(values)] = len(self.keys)
            order = (ids.astype(np.uint16) if len(self.keys) < 65536 else ids).argsort(kind="stable")
            ends = np.bincount(ids + 1)[: len(self.keys) + 1].cumsum(dtype=np.uint32)
            xy = np.column_stack((np.repeat(xs, widths)[order[: ends[-1]]], np.asarray(values)[order[: ends[-1]]]))
            pos = self.file.tell()
            self.file.writelines((ends, xy))
            self.blocks.append((stop, pos, len(ends), np.packbits(ends[1:] != ends[:-1], bitorder="little").tobytes()))
        self.offset = stop
        return first

    def read(self, slot, start, limit):
        pairs = array("d")
        for stop, pos, width, occ in self.blocks:
            if stop <= start or slot + 1 >= width or not (occ[slot // 8] & (1 << (slot % 8))):
                continue
            left, right = memoryview(os.pread(self.file.fileno(), 8, pos + slot * 4)).cast("I")
            pairs.frombytes(os.pread(self.file.fileno(), (right - left) * 16, pos + width * 4 + left * 16))
            if len(pairs) >= limit:
                return stop, pairs.tolist()
        return self.offset, pairs.tolist()


@app.post("/api/runs/{run}/columns")
def metric_columns(run: str, offset: int, version: str, cursors: dict[int, int]):
    path = metrics_file(root := get_run_dir(run))
    if not path.is_file():
        return {"version": "", "offset": 0, "columns": [], "pages": {}}
    if len(cursors) > 128 or any(not (0 <= s < 2**31 and 0 <= v < 2**63) for s, v in cursors.items()):
        raise HTTPException(400, "invalid metric cursors")
    index = MetricColumns(path)
    with index.lock, path.open("rb", buffering=2 << 20) as f:
        fd, stat, old = f.fileno(), os.fstat(f.fileno()), getattr(index, "stat", None)
        mark = os.pread(fd, min(64, old.st_size), max(0, old.st_size - 64)) if old else b""
        rewrote = old and (stat.st_size <= old.st_size and stat.st_ctime_ns != old.st_ctime_ns or mark != index.mark)
        if not index.version or not old or not os.path.samestat(old, stat) or rewrote:
            index.reset(root)
        index.stat, index.mark = stat, os.pread(fd, min(64, stat.st_size), max(0, stat.st_size - 64))
        n = 6 if index.offset >= 1 << 20 else 1
        cur = not index.offset or (index.version == version and offset == index.offset)
        first = min(index.add(f, stat.st_size) for _ in range(n)) if cur else 0
        pages, rem = {}, 200_000
        for slot, start in cursors.items() if version == index.version else ():
            pages[slot] = index.read(slot, start, rem)
            rem -= len(pages[slot][1])
            if rem <= 0:
                break
        res = dict(version=index.version, offset=index.offset, size=stat.st_size, step=index.step, pages=pages)
        res["columns"] = index.keys[first:]
        return Response(msgspec.json.encode(res), media_type="application/json")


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
    if bare.is_file() and bare.stat().st_size > 0:
        return bare
    return None


def stream_version(path: Path) -> int:
    """What a stream's readers key their caches on. Both shapes are append-only, so
    a size is a version: the index for a chunked stream, the file itself for a bare one."""
    return _file_size(get_index_path(path)) if path.is_dir() else _file_size(path)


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


def line_offsets(path: Path) -> list[int]:
    size = path.stat().st_size
    with _lock:
        cached_size, checkpoint, offsets = _lru_get(_offsets_cache, path) or (0, b"", [])
        if cached_size > size or (cached_size and file_checkpoint(path, cached_size) != checkpoint):
            # The bytes immediately before the old EOF changed: this is a rewrite,
            # not an append. Invalidate offsets and their derived summaries together.
            cached_size, checkpoint, offsets = 0, b"", []
            _summaries_cache.pop(path, None)
            _sidecar_written.pop(path, None)
        if cached_size == size:
            return offsets
    # re-scan from the last recorded line (it may have been partial) into a local
    # list, then merge under the lock: the shared list only ever grows by strictly
    # increasing appends, so concurrent readers' indices stay valid and concurrent
    # growers can't double-append the same line start
    scan_from = offsets[-1] if offsets else 0
    found = []
    with path.open("rb") as f:
        f.seek(scan_from)
        pos = scan_from
        for line in f:
            if line.strip():
                found.append(pos)
            pos += len(line)
        scanned_size = f.tell()
    with _lock:
        cached_size, checkpoint, current = _lru_get(_offsets_cache, path) or (0, b"", offsets)
        current_matches = not cached_size or file_checkpoint(path, cached_size) == checkpoint
        if cached_size > scanned_size and current_matches:
            return current  # a concurrent reader already scanned farther
        if not current_matches:
            cached_size, current = 0, []
            _summaries_cache.pop(path, None)
            _sidecar_written.pop(path, None)
        for offset in found:
            if not current or offset > current[-1]:
                current.append(offset)
        cached_size = max(scanned_size, cached_size)
        _lru_put(_offsets_cache, path, (cached_size, file_checkpoint(path, cached_size), current))
    return current


def episode_summaries(path: Path) -> list[dict]:
    """Every episode's full summary, nested reward/metric/timing maps included. Parsed
    from the records themselves, resuming from the last one summarised, and persisted
    so a revisit skips the parse."""
    if path.is_dir():
        return chunked_summaries(path)
    offsets = line_offsets(path)
    with _lock:
        cached_count, summaries = _lru_get(_summaries_cache, path) or (0, [])
        if cached_count > len(offsets):
            cached_count, summaries = 0, []
    if cached_count == 0:
        loaded = load_sidecar(path)
        if loaded is not None:
            cached_count, summaries = len(loaded), loaded
            cached_count = min(cached_count, len(offsets))
    if cached_count == len(offsets):
        with _lock:
            _lru_put(_summaries_cache, path, (cached_count, summaries))
        return summaries[:cached_count] if len(summaries) != cached_count else summaries
    summaries = list(summaries[:cached_count])
    with path.open("rb") as f:
        f.seek(offsets[cached_count])
        for line_no in range(cached_count, len(offsets)):
            raw = f.readline()
            try:
                summaries.append(summarize_episode(line_no + 1, msgspec.json.decode(raw)))
            except msgspec.DecodeError:
                summaries.append({"line": line_no + 1, "id": None, "error": "unparseable"})
    with _lock:
        _lru_put(_summaries_cache, path, (len(offsets), summaries))
    write_sidecar(path, summaries)
    return summaries


def chunked_summaries(stream: Path) -> list[dict]:
    """The summaries of a chunked stream: its index says where each record sits, so the
    walk opens each chunk once and seeks record to record."""
    index = get_index_path(stream)
    rows = index_rows(index) or []
    with _lock:
        cached_count, summaries = _lru_get(_summaries_cache, stream) or (0, [])
        if cached_count > len(rows):
            cached_count, summaries = 0, []
    if cached_count == 0:
        loaded = load_sidecar(index)
        if loaded is not None:
            summaries = loaded[: len(rows)]
            cached_count = len(summaries)
    if cached_count == len(rows):
        with _lock:
            _lru_put(_summaries_cache, stream, (cached_count, summaries))
        return summaries
    summaries = list(summaries[:cached_count])
    for chunk, chunk_rows in groupby(rows[cached_count:], key=lambda row: row.get("chunk", 0)):
        with open_chunk(stream, chunk) as f:
            for row in chunk_rows:
                f.seek(row.get("offset", 0))
                try:
                    summaries.append(summarize_episode(row["line"], msgspec.json.decode(f.readline())))
                except msgspec.DecodeError:
                    summaries.append({"line": row["line"], "id": None, "error": "unparseable"})
    with _lock:
        _lru_put(_summaries_cache, stream, (len(rows), summaries))
    write_sidecar(index, summaries)
    return summaries


# ------------------------------------------------------- summary sidecars
# Parsing a step's traces file for the table can mean reading gigabytes; the
# result is persisted outside the run dir (the dashboard never writes there),
# so a revisit — or a dashboard restart — skips the parse entirely.
SIDECAR_DIR = STATE_DIR
SIDECAR_FORMAT = 4
SIDECAR_WRITE_INTERVAL_S = 20.0
_sidecar_written: dict[Path, tuple[float, int]] = {}  # path -> (last write time, count)


def sidecar_path(path: Path) -> Path:
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:24]
    return SIDECAR_DIR / f"{digest}.json"


def file_checkpoint(path: Path, end: int) -> bytes:
    """Bytes immediately before a previously observed EOF.

    Appends preserve this window; rewrites and truncate-then-regrow resumes do
    not. Checking 64 bytes stays constant-time even for multi-gigabyte traces.
    """
    with path.open("rb") as f:
        start = max(0, end - 64)
        f.seek(start)
        return f.read(end - start)


def load_sidecar(path: Path) -> list[dict] | None:
    data = read_json(sidecar_path(path))
    try:
        if (
            data.get("format") != SIDECAR_FORMAT
            or data.get("path") != str(path.resolve())
            or path.stat().st_size < data["size"]
            or data.get("checkpoint") != file_checkpoint(path, data["size"]).hex()
        ):
            return None
        return data["summaries"]
    except (KeyError, OSError):
        return None


def write_sidecar(path: Path, summaries: list[dict]) -> None:
    now = time.monotonic()
    last_time, last_count = _sidecar_written.get(path, (0.0, -1))
    if len(summaries) == last_count or now - last_time < SIDECAR_WRITE_INTERVAL_S:
        return
    _sidecar_written[path] = (now, len(summaries))
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
    size = path.stat().st_size
    payload = {
        "format": SIDECAR_FORMAT,
        "path": str(path.resolve()),
        "size": size,
        "checkpoint": file_checkpoint(path, size).hex(),
        "summaries": summaries,
    }
    target = sidecar_path(path)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(msgspec.json.encode(payload))
    tmp.replace(target)


def traces_path(run: str, step: int, kind: str, subset: str) -> Path:
    """The run's episode stream. ``step``/``kind``/``subset`` never select a file —
    every episode is on disk exactly once — they select the read-time filter."""
    if kind not in ("train", "eval") or subset not in ("all", "effective"):
        raise HTTPException(400, "kind must be train|eval, subset all|effective")
    return require_stream(get_run_dir(run))


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return "" if content is None else str(content)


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


def annotation_rows(run_dir, trace_id):
    for stream in annotation_streams(run_dir):
        path = get_index_path(stream)
        for key, _, pos in index_rows(path, annotations=True) or ():
            if key == trace_id:
                with path.open("rb") as f:
                    f.seek(pos)
                    yield stream, msgspec.json.decode(f.readline())


def resolve_stream_refs(stream: Path, update: dict) -> None:
    """An update's stream refs, decoded from the ``.bin`` chunks beside its line into
    float lists with NaN as None. A ref past the end of a truncated chunk reads as no
    value: fold_trace_updates skips a None stream, while a ref dict left in place
    would slice it and raise."""
    for branch in update.get("branches") or []:
        for field in STREAM_FIELDS:
            ref = branch.get(field)
            if not isinstance(ref, dict):
                continue
            nbytes = ref["count"] * np.dtype(np.float32).itemsize
            with open_chunk(stream, ref["bin"], ".bin") as f:
                f.seek(ref["offset"])
                data = f.read(nbytes)
            if len(data) < nbytes:
                branch[field] = None
                continue
            values = np.frombuffer(data, dtype=np.float32)
            keys = np.unique(bits := values.view(np.uint32))
            src = keys.view(np.float32) if len(keys) * 4 < len(bits) else values
            dec = [float(str(v)) if math.isfinite(v) else None for v in src]
            branch[field] = np.array(dec, object)[keys.searchsorted(bits)].tolist() if src is not values else dec


def trace_updates(run_dir: Path, trace_id: str) -> list[dict]:
    """Every update recorded against one trace, read by seeking to each record."""
    updates = []
    for stream, row in annotation_rows(run_dir, trace_id):
        chunk, offset = row.get("chunk", 0), row.get("offset", 0)
        try:
            with open_chunk(stream, chunk) as f:
                f.seek(offset)
                update = msgspec.json.decode(f.readline())
            resolve_stream_refs(stream, update)
            updates.append(update)
        except (OSError, msgspec.DecodeError):
            continue
    return updates


def ipo_eps(run_dir: Path) -> float:
    """The run's IPO threshold: how far a token's probability may move before the
    loss drops it. It is what the stable-mask overlay colours against."""
    loss = read_json(resolved_config_dir(run_dir) / "trainer.json").get("loss") or {}
    eps = loss.get("eps") if loss.get("type") == "ipo" else None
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


def activity_spans(
    trace: dict,
    node_indexes: set[int],
    *,
    include_unlinked: bool = False,
    shared_node_indexes: set[int] | None = None,
) -> list[dict]:
    nodes = trace.get("nodes") or []
    spans = []
    for call_index, call in enumerate(trace.get("calls") or []):
        node_index = call.get("node")
        if node_index is None:
            if not include_unlinked:
                continue
            node = {}
        elif node_index not in node_indexes:
            continue
        else:
            node = nodes[node_index]
        call_time = call.get("time") or {}
        started = call_time.get("start")
        ended = call_time.get("end")
        usage = call.get("usage") or {}
        input_tokens, cached_tokens, output_tokens = token_usage(usage)
        text = " ".join(message_text(node.get("message") or {}).split())
        mask = node.get("mask")
        if isinstance(mask, msgspec.Raw):
            mask = msgspec.json.decode(mask)
        spans.append(
            {
                "kind": "model_call",
                "label": f"turn {len(spans) + 1}",
                "track": "activity",
                "call_index": call_index,
                "node_index": node_index,
                "shared": node_index in shared_node_indexes if shared_node_indexes is not None else False,
                "started_at": started,
                "ended_at": ended,
                "status": "completed" if ended is not None or trace.get("is_completed") else "running",
                "snippet": text[:240],
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "cost": usage.get("cost"),
                "trainable": any(mask) if isinstance(mask, list) and mask else None,
            }
        )
    return sorted(spans, key=lambda span: span["started_at"] if span["started_at"] is not None else float("inf"))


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
        for call_index, call in enumerate(trace.get("calls") or [])
        if isinstance((node_index := call.get("node")), int) and 0 <= node_index < len(nodes)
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
    for target_node in sorted(call_nodes - incoming, key=call_order.get):
        source_node = physical_continuation_source(nodes, call_nodes, target_node)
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


def physical_continuation_source(nodes: list[dict], call_nodes: set[int], target_node: int) -> int | None:
    """Recover a missing continuation only from a completed tool round-trip."""
    between = []
    visited = {target_node}
    cursor = nodes[target_node].get("parent")
    while isinstance(cursor, int) and 0 <= cursor < len(nodes) and cursor not in visited:
        if cursor in call_nodes:
            source_node = cursor
            break
        visited.add(cursor)
        between.append(cursor)
        cursor = nodes[cursor].get("parent")
    else:
        return None

    source_message = nodes[source_node].get("message") or {}
    tool_call_ids = {
        tool_call.get("id")
        for tool_call in source_message.get("tool_calls") or []
        if isinstance(tool_call, dict) and isinstance(tool_call.get("id"), str)
    }
    if not tool_call_ids or not between:
        return None
    for node_index in between:
        message = nodes[node_index].get("message") or {}
        if message.get("role") != "tool" or message.get("tool_call_id") not in tool_call_ids:
            return None
    return source_node


def semantic_context_lanes(
    trace: dict,
    trace_index: int,
    role: str,
    edges: list[dict],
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
        for call in trace.get("calls") or []
        if isinstance((node_index := call.get("node")), int) and 0 <= node_index < len(nodes)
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
        component: activity_spans(trace, node_indexes) for component, node_indexes in components.items()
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

    ordered_components = sorted(components, key=lambda component: (component_start(component), component))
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

    subagent_number = 0
    changed = True
    while changed:
        changed = False
        for edge in cross_edges:
            source = component_for[edge["source_node"]]
            target = component_for[edge["target_node"]]
            if source not in identities or target in identities:
                continue
            agent_label, depth, context_index = identities[source]
            if edge["type"] == "subagent_call":
                subagent_number += 1
                identities[target] = (f"subagent {subagent_number}", depth + 1, 0)
            elif edge["type"] == "compaction_attempt":
                identities[target] = (agent_label, depth, context_index)
            elif edge["type"] == "compaction":
                identities[target] = (agent_label, depth, context_index + 1)
            else:
                continue
            changed = True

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
        start = component_start(component)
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


def project_episode_timeline(episode: dict) -> dict:
    lane_groups = []
    semantic_lane_groups = []
    semantic_edges = []
    for trace_index, trace in enumerate(episode.get("traces") or []):
        nodes = trace.get("nodes") or []
        branch_paths = branch_node_paths(nodes)
        node_branch_counts: dict[int, int] = {}
        for path in branch_paths:
            for node_index in path:
                node_branch_counts[node_index] = node_branch_counts.get(node_index, 0) + 1
        role = (trace.get("agent") or {}).get("name") or "agent"
        parent = timeline_lane(
            trace,
            trace_index,
            label=role,
            depth=0,
            branch=False,
            lifecycle=lifecycle_spans(trace),
            activities=activity_spans(trace, set(), include_unlinked=True),
            started_at=(trace.get("timing") or {}).get("start"),
        )
        branches = []
        for branch_index, path in enumerate(branch_paths):
            node_indexes = set(path)
            shared_node_indexes = {node_index for node_index in path if node_branch_counts.get(node_index, 0) > 1}
            unique_node_indexes = node_indexes - shared_node_indexes
            activities = activity_spans(
                trace,
                node_indexes,
                shared_node_indexes=shared_node_indexes,
            )
            path_timestamps = [
                nodes[node_index].get("timestamp")
                for node_index in path
                if nodes[node_index].get("timestamp") is not None
            ]
            unique_timestamps = [
                nodes[node_index].get("timestamp")
                for node_index in unique_node_indexes
                if nodes[node_index].get("timestamp") is not None
            ]
            activity_starts = [span["started_at"] for span in activities if span["started_at"] is not None]
            unique_activity_starts = [
                span["started_at"] for span in activities if not span["shared"] and span["started_at"] is not None
            ]
            branch_start = min(activity_starts or path_timestamps, default=None)
            sort_start = min(
                unique_activity_starts or unique_timestamps or activity_starts or path_timestamps, default=None
            )
            branch_end = max(
                [span["ended_at"] for span in activities if span.get("ended_at") is not None] + path_timestamps,
                default=None,
            )
            branch_completed = bool(trace.get("is_completed"))
            label = f"branch {branch_index}"
            branch_lifecycle = (
                [
                    {
                        "kind": "agent",
                        "label": label,
                        "track": "lifecycle",
                        "started_at": branch_start,
                        "ended_at": branch_end if branch_completed else None,
                        "status": "completed" if branch_completed else "running",
                        "node_index": path[-1],
                    }
                ]
                if branch_start is not None
                else []
            )
            branches.append(
                (
                    sort_start,
                    branch_index,
                    timeline_lane(
                        trace,
                        trace_index,
                        label=label,
                        depth=1,
                        branch=True,
                        lifecycle=branch_lifecycle,
                        activities=activities,
                    ),
                )
            )
        branches.sort(key=lambda item: (item[0] if item[0] is not None else float("inf"), item[1]))
        lane_groups.append((parent, [lane for _, _, lane in branches]))
        trace_edges = trace_semantic_edges(trace, trace_index)
        semantic_lanes = semantic_context_lanes(trace, trace_index, role, trace_edges)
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
    }


NICE_BINS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400]


def nice_bin(ideal: float) -> float:
    """The smallest round interval at least this wide, so bars land on seconds,
    minutes or hours a reader recognises rather than 93.4s."""
    return next((step for step in NICE_BINS if step >= ideal), NICE_BINS[-1])


SORT_KEYS = {"arrival", "duration", "reward", "output_tokens", "turns", "group"}


def stream_index_file(run_dir: Path) -> Path:
    """Where the stream's index would sit — beside the stream, named for it. A stream
    written by a producer that indexes nothing simply has no file there."""
    stream = traces_file(run_dir)
    return get_index_path(stream) if stream else get_index_path(get_trace_stream(run_dir))


_BR_F = [(k, object, None) for k in sorted(SORT_KEYS | {"id", "line", "kind", "env", "ok", "position", "step"})]
_BR_F += [("chunk", int, 0), ("offset", int, 0), ("trace_ids", tuple, ())]
_BR_NS = {"get": lambda r, k, d=None: getattr(r, k, d), "__getitem__": object.__getattribute__}
_BR_NS["__setitem__"] = msgspec.Struct.__setattr__
BrowseRow = msgspec.defstruct("BrowseRow", _BR_F, namespace=_BR_NS, gc=False)


def index_rows(path: Path, annotations=False):
    """The rows of an index the file monitor wrote, read incrementally: an index is
    append-only, so only the bytes past the last read are parsed. ``None`` when there
    is no index, which is the reader's cue to derive what it needs itself."""
    if not path.is_file():
        return None
    size = path.stat().st_size
    with _lock:
        cached = _lru_get(_index_cache, path)
    # A resume rewrites/truncates the index (dropped errored rows, then re-grows it),
    # so the bytes before the old EOF change: reusing the cache append-only would splice
    # stale rows in. Detect it via file_checkpoint, exactly like line_offsets().
    if cached and (cached[0] > size or (cached[0] and file_checkpoint(path, cached[0]) != cached[1])):
        cached = None
    if cached and cached[0] == size:
        return cached[2]
    rows, read_from = (list(cached[2]), cached[0]) if cached else ([], 0)
    with path.open("rb") as f:
        f.seek(read_from)
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # a torn tail line: the writer is mid-append
            try:
                if annotations:
                    u = msgspec.json.decode(raw)
                    info = u.get("info") or {}
                    step = (info.get("ship") or {}).get("step") if info.get("effective") else None
                    rows.append((u.get("trace_id"), step, read_from))
                else:
                    row = msgspec.json.decode(raw, type=BrowseRow)
                    row.position = read_from
                    rows.append(row)
            except msgspec.DecodeError:
                break
            read_from += len(raw)
    with _lock:
        _lru_put(_index_cache, path, (read_from, file_checkpoint(path, read_from), rows))
    return rows


def written_index(run_dir: Path) -> list[dict] | None:
    """The stream's own index, when the stream's producer wrote one."""
    return index_rows(stream_index_file(run_dir))


def episode_rows(run_dir: Path) -> list[dict]:
    with _browse_lock:
        return cohort_rows(run_dir)


def cohort_rows(run_dir: Path) -> list[dict]:
    """The run's episode index: one row per episode of the stream, in arrival order,
    carrying the cohort step its annotations give it.

    Everything here is append-only, so the work tracks the growth rather than the run:
    new episodes are entered as they arrive, and a new ship-time update stamps only the
    episodes that own its trace. A browse request pays for what changed since the last
    one, however long the run gets."""
    path = traces_file(run_dir)
    if path is None:
        return []
    files = annotation_streams(run_dir)
    key = (stream_version(path), *(stream_version(f) for f in files))
    with _lock:
        cached = _lru_get(_rows_cache, run_dir)
    if cached and cached[0] == key:
        return cached[1]
    rows = written_index(run_dir)
    if rows is None:
        rows = episode_summaries(path)
    # Resume only over the very rows stamped last time: a shorter list is a rewrite,
    # and a list rebuilt from disk holds new dicts the trace map would no longer reach.
    entered = cached[2] if cached else 0
    resume = bool(cached) and len(rows) >= entered and (entered == 0 or rows[entered - 1] is cached[5])
    by_trace, consumed = (cached[3], dict(cached[4])) if resume else ({}, {})
    if not resume:
        entered = 0
    for row in rows[entered:]:
        row["step"] = None
        for trace_id in row.get("trace_ids") or []:
            by_trace.setdefault(trace_id, []).append(row)
    for data in files:
        updates = index_rows(get_index_path(data), annotations=True) or []
        for trace_id, step, _ in updates[consumed.get(data, 0) :]:
            if not isinstance(step, int):
                continue
            for row in by_trace.get(trace_id, ()):
                row["step"] = step if row["step"] is None else min(row["step"], step)
        consumed[data] = len(updates)
    with _lock:
        _lru_put(_rows_cache, run_dir, (key, rows, len(rows), by_trace, consumed, rows[-1] if rows else None))
    return rows


def row_filter(
    *,
    step: int | None = None,
    kind: str | None = None,
    env: str | None = None,
    episode: str | None = None,
    trace: str | None = None,
    ok: bool | None = None,
    start: float | None = None,
    end: float | None = None,
):
    """A predicate over index rows. A step selects the cohort shipped at it — for
    train work the orchestrator step, for eval the policy version — which is the only
    sense in which an episode belongs to a step."""

    def keep(row: dict) -> bool:
        if step is not None and row.get("step") != step:
            return False
        if kind and row.get("kind") != kind:
            return False
        if env and row.get("env") != env:
            return False
        if episode is not None and row.get("id") != episode:
            return False
        if trace is not None and trace not in row.get("trace_ids", []):
            return False
        if ok is not None and bool(row.get("ok")) != ok:
            return False
        arrival = row.get("arrival") or 0
        return not ((start is not None and arrival < start) or (end is not None and arrival >= end))

    return keep


def filter_rows(rows: list[dict], **narrow) -> list[dict]:
    keep = row_filter(**narrow)
    return [row for row in rows if keep(row)]


@lru_cache(maxsize=16)
def index_facets(run_dir: Path, etag: str) -> tuple[list[str], list[str]]:
    """The envs and kinds the stream holds, for the filter controls."""
    rows = episode_rows(run_dir)
    envs = {row["env"] for row in rows if row.get("env")}
    kinds = {row.get("kind") for row in rows}
    return sorted(envs), [kind for kind in ("train", "eval") if kind in kinds]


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
) -> dict:
    """One page of the stream. The client scrolls by asking for the next offset, so a
    run of any length costs the same to browse.

    A live stream grows at its head, which would shift every offset under a reader
    mid-scroll. ``upto`` pins the page to the stream as it stood at that many lines -
    the length the first page reported - so later pages address a list that no longer
    moves, whatever the sort."""
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    current_etag = stream_etag(run_dir, path)
    if etag is not None and etag == current_etag and offset == 0:
        return {"unchanged": True, "etag": current_etag}
    rows = episode_rows(run_dir)
    lines = len(rows)
    if upto is not None:
        rows = rows[:upto]
    envs, kinds = index_facets(run_dir, current_etag)
    keep = row_filter(step=step, kind=kind, env=env, episode=episode, trace=trace, ok=ok, start=start, end=end)
    if sort == "arrival" and all(v in (None, "") for v in (step, kind, env, episode, trace, ok, start, end)):
        page = rows[-1 - offset : -1 - offset - limit : -1] if order == "desc" else rows[offset : offset + limit]
        total = len(rows)
    elif sort == "arrival":
        # the index is already in arrival order: walk it from the right end and stop
        # once the page is full, so the common view costs a page rather than a run
        ordered = reversed(rows) if order == "desc" else rows
        page, total = [], 0
        for row in ordered:
            if not keep(row):
                continue
            if offset <= total < offset + limit:
                page.append(row)
            total += 1
    else:
        matching = [row for row in rows if keep(row)]
        blank = "" if sort == "group" else 0
        if sort in SORT_KEYS:
            matching.sort(key=lambda row: (row.get(sort) is None, row.get(sort) or blank), reverse=order == "desc")
        page, total = matching[offset : offset + limit], len(matching)
    if page and isinstance(page[0], BrowseRow):
        with stream_index_file(run_dir).open("rb") as f:
            for i, r in enumerate(page):
                f.seek(r.position)
                page[i] = dict(msgspec.json.decode(f.readline()), step=r.step)
    return {
        "etag": current_etag,
        "lines": lines,
        "total": total,
        "offset": offset,
        "envs": envs,
        "kinds": kinds,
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
    return _histogram(run_dir, stream_etag(run_dir, path) if path else None, step, kind, env, ok, bars)


@lru_cache(maxsize=16)
def _histogram(run_dir, version, step, kind, env, ok, bars):
    rows = filter_rows(episode_rows(run_dir), step=step, kind=kind, env=env, ok=ok)
    arrivals = sorted(row["arrival"] for row in rows if isinstance(row.get("arrival"), (int, float)))
    if not arrivals:
        return {"bins": [], "bin": 60, "start": None, "end": None, "total": 0}
    bin = nice_bin(max(arrivals[-1] - arrivals[0], 1e-9) / bars)
    # square the edges to bin boundaries so the bars carry round timestamps
    start = math.floor(arrivals[0] / bin) * bin
    end = math.floor(arrivals[-1] / bin) * bin + bin
    counts: dict[int, int] = {}
    for arrival in arrivals:
        index = int((arrival - start) // bin)
        counts[index] = counts.get(index, 0) + 1
    span = max(1, int(round((end - start) / bin)))
    return {
        "bins": [[start + index * bin, counts.get(index, 0)] for index in range(span)],
        "bin": bin,
        "start": start,
        "end": end,
        "total": sum(counts.values()),
    }


@app.get("/api/runs/{run}/rollouts")
def list_rollouts(run: str) -> dict:
    return {"steps": rollout_steps(get_run_dir(run))}


def stream_etag(run_dir: Path, path: Path) -> str:
    """What a listing depends on: the stream, and the annotations that give its rows
    their cohort and credit. Both are append-only, so their sizes are the version."""
    return f"{stream_version(path)}-{sum(stream_version(f) for f in annotation_streams(run_dir))}"


def effective_steps(run_dir: Path) -> set[tuple[str, int]]:
    """The (kind, step) pairs an effective cohort can be addressed by."""
    return {(row["kind"], row["step"]) for row in episode_rows(run_dir) if row.get("step") is not None}


def get_tokenizer(model: str):
    with _lock:
        if model in _tokenizer_cache:
            return _tokenizer_cache[model]
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_pretrained(model)
    except Exception:
        tokenizer = None
    with _lock:
        _tokenizer_cache[model] = tokenizer
    return tokenizer


def decode_pieces(model: str, ids: list[int]) -> list[str] | None:
    tokenizer = get_tokenizer(model)
    if tokenizer is None:
        return None
    pieces = []
    for token_id in ids:
        piece = _piece_cache.get((model, token_id))
        if piece is None:
            piece = tokenizer.decode([token_id], skip_special_tokens=False)
            _piece_cache[(model, token_id)] = piece
        pieces.append(piece)
    return pieces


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


def _view(name, keys, **fields):
    return TypedDict(name, dict.fromkeys(keys.split(), object) | fields, total=False)


_cmn = "id task errors ok num_input_tokens num_output_tokens num_total_tokens num_turns usage stop_condition"
_node = _view("Node", "message timestamp parent sampled semantic_parents", token_ids=msgspec.Raw, mask=msgspec.Raw)
_tk = f"{_cmn} agent calls info is_completed is_timeout is_truncated metrics num_branches pending"
_trace = _view("Tr", f"{_tk} rendered_tokens reward rewards timing tools train_annotations", nodes=list[_node])
_episode = _view("Ep", f"{_cmn} group num_errors is_timeout timeout env kind", traces=list[_trace])


def _count_tokens(node):
    node.pop("mask", None)
    ids = bytes(node.pop("token_ids", b"[]"))
    node["token_count"] = ids.count(b",") + 1 if ids != b"null" and ids[1:-1].strip() else 0


class LiveView(msgspec.Struct):
    delta_type = _view("Delta", "trace dispatch discard open set pending calls links", nodes=list[_node])
    detail: bool = False
    traces: dict = {}

    def apply(self, delta):
        key = delta["trace"]
        if delta.get("discard"):
            return self.traces.pop(key, None)
        if "open" in delta:
            self.traces[key] = dict(delta["open"], nodes=[], calls=[], pending=[])
        t = self.traces[key]
        t.update(delta.get("set") or {}, pending=delta.get("pending", t["pending"]))
        if self.detail:
            for i, links in (delta.get("links") or {}).items():
                t["nodes"][int(i)]["semantic_parents"].extend(links)
            for node in delta.get("nodes", []):
                node["semantic_parents"] = node.get("semantic_parents") or []
                _count_tokens(node)
                t["nodes"].append(node)
            t["calls"].extend(delta.get("calls", []))
        elif last := trace_row(delta)["last"]:
            t["nodes"] = [{"message": {"role": "assistant", "content": last}}]


_live_folds = LiveFolds(LiveView)


@app.get("/api/runs/{run}/live")
def live_traces(run: str, etag: str | None = None) -> dict:
    """The run's in-flight traces, folded from the env worker pools' streamed deltas
    (``monitors/file/traces/live/<trace_id>.jsonl``): one row per live trace with its
    phase, turns, tokens, cost, elapsed time and last message. A trace whose file is
    gone has finished and sits in the stream. ``etag`` is the fingerprint the client
    last saw: an unchanged live set answers a poll with ``{unchanged}``."""
    run_dir = get_run_dir(run)
    current = live_etag(run_dir)
    if etag is not None and etag == current:
        return {"unchanged": True}
    return {"time": time.time(), "etag": current, "rows": live_rows(run_dir, _live_folds)}


@app.get("/api/runs/{run}/live/{trace_id}")
def live_trace(run: str, trace_id: str, etag: str | None = None, compact: bool = False) -> dict:
    """One in-flight trace assembled from its deltas, shaped like a stream record (an
    episode with this one trace) so the trace viewer renders it as it grows. ``etag``
    is the file size the client last folded: nothing appended means ``{unchanged}``."""
    path = live_path(get_run_dir(run), trace_id)
    try:
        size = path.stat().st_size  # before the read: a delta landing in between shows up next poll
    except FileNotFoundError:
        raise HTTPException(404, "live trace not found - its episode finished or never streamed")
    if etag is not None and etag == str(size):
        return {"unchanged": True}
    folded = LiveFolds((lambda: LiveView(True)) if compact else None).read(path)
    if folded is None:
        raise HTTPException(404, "live trace not found - its episode finished or never streamed")
    dispatch, trace = folded
    return {
        "id": None,
        "etag": str(size),
        "kind": dispatch.get("kind"),
        "env": {"name": dispatch.get("env")},
        "group": {"id": dispatch.get("group")},
        "live": {**dispatch, "stage": stage(trace)},
        "traces": [trace],
    }


@app.get("/api/runs/{run}/episodes/series")
def episode_series(run: str, kind: str | None = None, etag: str | None = None, after: int = 0) -> dict:
    """Per-episode series over the stream (x = arrival order): reward, shape, and the
    nested rewards/metrics/timing keys — the metrics view for eval runs. `after` returns
    only episodes past that index, so a growing stream ships increments, not the world."""
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    current_etag = stream_etag(run_dir, path)
    if etag is not None and etag == current_etag:
        return {"unchanged": True, "etag": current_etag}
    summaries = [s for s in episode_summaries(path) if not kind or s.get("kind") == kind]
    # the key set only grows: rescan the summaries past the ones already scanned
    with _lock:
        scanned, keys = _series_keys.get((path, kind)) or (0, set())
        if scanned > len(summaries):
            scanned, keys = 0, set()
    for s in summaries[scanned:]:
        keys.update(
            k
            for k in (
                "env",
                "group",
                "line",
                "ok",
                "num_errors",
                "truncated",
                "timeout",
                "stop_condition",
                "duration",
                "reward",
                "advantage",
                "cost",
                "turns",
                "branches",
                "input_tokens",
                "output_tokens",
            )
            if s.get(k) is not None
        )
        for group in ("rewards", "metrics", "timing"):
            keys.update(f"{group}/{name}" for name in s.get(group) or {})
    with _lock:
        _series_keys[(path, kind)] = (len(summaries), keys)

    def value(s: dict, key: str):
        group, _, name = key.partition("/")
        return (s.get(group) or {}).get(name) if name else s.get(key)

    tail = summaries[max(0, after) :]
    series = {key: [value(s, key) for s in tail] for key in sorted(keys)}
    return {"etag": current_etag, "count": len(summaries), "after": max(0, after), "series": series}


def read_episode_at(path: Path, line: int, at: tuple[int, int] | None = None, *, fields=dict) -> dict:
    """One episode. A written index says which chunk and byte offset it sits at, so
    reading it never touches the rest of the stream; a bare file is scanned for its
    line offsets instead."""
    if at is None:
        offsets = line_offsets(path)
        if not 1 <= line <= len(offsets):
            raise HTTPException(404, "episode line out of range")
        f, offset = path.open("rb"), offsets[line - 1]
    else:
        chunk, offset = at
        f = open_chunk(path, chunk)
    with f:
        f.seek(offset)
        try:
            return msgspec.json.decode(f.readline(), type=fields)
        except msgspec.DecodeError as error:
            # a record torn by a crash, or the stream's last line caught mid-append
            raise HTTPException(422, f"episode {line} is unparseable") from error


def episode_at(run_dir: Path, line: int) -> tuple[int, int] | None:
    """Where the written index puts an episode: ``(chunk, offset)``. None only when the
    stream has no index; an index that exists is authoritative for what lines there are."""
    rows = written_index(run_dir)
    if rows is None:
        return None
    if not 1 <= line <= len(rows):
        raise HTTPException(404, "episode line out of range")
    row = rows[line - 1]
    return row.get("chunk", 0), row.get("offset", 0)


@app.get("/api/runs/{run}/episodes/{line}/transcript")
def get_transcript(run: str, line: int, previous: str = "") -> Response:
    root = get_run_dir(run)
    path, at = require_stream(root), episode_at(root, line)
    src = chunk_path(path, at[0]) if at else path
    st = (src if src.exists() else src.with_suffix(".jsonl.zst")).stat()
    anns = [p.stat() for s in annotation_streams(root) if (p := get_index_path(s)).exists()]
    akey = [(a.st_ino, a.st_size, a.st_mtime_ns, a.st_ctime_ns) for a in anns]
    ver = hashlib.sha256(repr((path, line, at, st.st_ino, st.st_mtime_ns, st.st_size, akey)).encode()).hexdigest()
    if previous == ver:
        return Response(b"null", media_type="application/json")
    ep = read_episode_at(path, line, at, fields=_episode)
    for trace in ep.get("traces", []):
        for node in trace.get("nodes", []):
            _count_tokens(node)
        trace["info"] = trace.get("info") or {}
        fold_trace_updates(trace, [row for _, row in annotation_rows(root, trace.get("id"))])
    body = msgspec.json.encode(dict(ep, _compact=ver))
    return Response(body, media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/runs/{run}/episodes/{line}")
def get_episode(
    run: str,
    line: int,
    tokens: bool = False,
    rendered: bool = False,
) -> dict:
    """One episode, by its line in the stream, with every annotation folded on."""
    run_dir = get_run_dir(run)
    path = require_stream(run_dir)
    rec = read_episode_at(path, line, episode_at(run_dir, line))
    # only the opened episode's streams are read, by seeking to each of its records
    for trace in rec.get("traces") or []:
        updates = trace_updates(run_dir, trace.get("id") or "")
        if not updates:
            continue
        stamped = fold_trace_updates(trace, updates)
        if stamped:
            ship_step = ((trace.get("info") or {}).get("ship") or {}).get("step")
            trace["train_annotations"] = {"step": ship_step, "nodes": stamped, "eps": ipo_eps(run_dir)}
    if not tokens and not rendered:
        return rec
    fallback_model = model_name(main_config(run_dir)[1])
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
    except (TypeError, ValueError):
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
    run_dir = get_run_dir(run)
    tab = cmd.get("tab")
    if tab is not None and tab not in VIEW_TABS:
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

    rec = None
    if episode is not None:
        matches = [row["line"] for row in episode_rows(get_run_dir(run)) if row.get("id") == episode]
        if not matches:
            raise HTTPException(404, f"episode id {episode!r} not found in {kind}/{subset} at step {step}")
        if len(matches) > 1:
            raise HTTPException(409, f"episode id {episode!r} is not unique in {kind}/{subset} at step {step}")
        line = cmd["line"] = matches[0]
    if line is not None:
        rec = read_episode_at(path, line)

    selected_trace = None
    if rec is not None and (trace_index is not None or branch_index is not None or cmd.get("highlight") is not None):
        traces = rec.get("traces") or []
        trace_index = trace_index or 0
        if not 0 <= trace_index < len(traces):
            raise HTTPException(404, f"trace {trace_index} not found in episode")
        selected_trace = traces[trace_index]
    if branch_index is not None:
        nodes = selected_trace.get("nodes") or []
        parents = {node.get("parent") for node in nodes if "parent" in node}
        branches = [i for i in range(len(nodes)) if i not in parents]
        if branch_index != -1 and not 0 <= branch_index < len(branches):
            raise HTTPException(404, f"branch {branch_index} not found in trace {trace_index}")

    highlight = cmd.get("highlight")
    if highlight is not None:
        if not isinstance(highlight, list) or not all(isinstance(h, dict) for h in highlight):
            raise HTTPException(400, "highlight must be a list of objects")
        if len(highlight) > 50:
            raise HTTPException(400, "highlight may contain at most 50 entries")
        nodes = selected_trace.get("nodes") or []
        for h in highlight:
            unknown = set(h) - HIGHLIGHT_KEYS
            if unknown:
                raise HTTPException(
                    400, f"unknown highlight fields: {sorted(unknown)} (known: {sorted(HIGHLIGHT_KEYS)})"
                )
            node = normalize_view_int(h, "node", 0)
            if node is None or node >= len(nodes):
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
    return f"data: {msgspec.json.encode(cmd).decode()}\n\n"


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


@app.get("/api/runs/{run}/episodes/{line}/timeline")
def get_episode_timeline(run: str, line: int) -> dict:
    run_dir = get_run_dir(run)
    ep = read_episode_at(require_stream(run_dir), line, episode_at(run_dir, line), fields=_episode)
    return project_episode_timeline(ep)


# -------------------------------------------------------------------------- static

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def revalidate_static(request, call_next):
    """The page and its assets change with the checkout the daemon runs; a reload must
    revalidate them (an ETag answers 304 when unchanged) instead of trusting a heuristic
    freshness from ``Last-Modified``."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def render_status(url: str):
    """The startup console: the URL plus each tracked dir with its discovered runs."""
    from rich.text import Text

    text = Text()
    text.append("\n  prime-rl dashboard", style="bold white")
    text.append(" · ", style="dim")
    text.append(url + "\n", style="underline #B6FF3C")
    runs = scan_runs()
    for base in tracked_dirs():
        text.append(f"\n  {base.resolve()}/\n", style="dim")
        names = sorted(name for name, run_dir in runs.items() if run_dir.parent == base) or ["(no runs yet)"]
        for i, name in enumerate(names):
            connector = "└── " if i == len(names) - 1 else "├── "
            text.append(f"  {connector}{name}\n", style="dim")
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
        if existing.get("pid") and existing.get("pid") != os.getpid():
            try:
                os.kill(existing["pid"], 0)
                print(f"another dashboard daemon is already running at {existing.get('url')}", file=sys.stderr)
                return False
            except OSError:
                pass  # stale file from a dead daemon
        tmp = DAEMON_FILE.with_suffix(".tmp")
        tmp.write_bytes(msgspec.json.encode({"pid": os.getpid(), "url": url, "started": time.time()}))
        tmp.replace(DAEMON_FILE)
        return True


def release_daemon() -> None:
    with registry_lock():
        if read_json(DAEMON_FILE).get("pid") == os.getpid():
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
    output_dirs = [d for d in args.output_dirs if d.is_dir()]
    for missing in set(args.output_dirs) - set(output_dirs):
        print(f"warning: output dir {missing} does not exist", file=sys.stderr)
    if not isolated:
        # this instance's dirs join the per-user registry, and it serves the union -
        # one dashboard per host per user covers every run
        register_dirs(output_dirs)
    if not tracked_dirs():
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
    if sys.stdout.isatty():
        # live console: re-scan every few seconds so new runs show up as tracked
        from rich.console import Console
        from rich.live import Live

        live = Live(render_status(url), console=Console(), refresh_per_second=1)
        live.start()

        def watch() -> None:
            while not stop.wait(3):
                live.update(render_status(url))

        threading.Thread(target=watch, daemon=True).start()
    else:
        dirs = ", ".join(str(d.resolve()) for d in output_dirs)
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
            live.stop()
        if claimed:
            release_daemon()


if __name__ == "__main__":
    main()
