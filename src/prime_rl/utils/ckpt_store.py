"""Remote checkpoint store layout, single-pass listing, atomic file writes, and unified step resolution.

Layout under a remote checkpoint root::

    step_<N>/config.json, tokenizer...          model files
    step_<N>/trainer/.metadata                  trainer commit marker (uploaded last)
    step_<N>/trainer/weights.metadata           Stage 1 weights-ready marker (transient)
    step_<N>/trainer/.metadata.uploading        Stage 2 streaming index (transient)
    step_<N>/orchestrator/progress.pt           orchestrator commit marker (uploaded last)
    step_<N>/orchestrator/rollouts/...          orchestrator rollout checkpoint payloads
    rollout_snapshots.json                      orchestrator snapshot ledger
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import obstore
from obstore.exceptions import BaseError, NotFoundError
from obstore.store import ObjectStore

from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_all_ckpt_steps, get_step_path

TRAINER_METADATA_FILE = ".metadata"
WEIGHTS_METADATA_FILE = "weights.metadata"
UPLOADING_METADATA_FILE = ".metadata.uploading"
ORCHESTRATOR_PROGRESS_FILE = "progress.pt"
SNAPSHOTS_FILE = "rollout_snapshots.json"

TRAINER_STEP_KEY = re.compile(r"step_(\d+)/trainer/")
ORCHESTRATOR_STEP_KEY = re.compile(r"step_(\d+)/orchestrator/")


@dataclass(frozen=True)
class RemoteSteps:
    """Single-pass summary of trainer and orchestrator steps present in a remote store."""

    trainer_all: frozenset[int] = frozenset()
    trainer_committed: frozenset[int] = frozenset()
    orchestrator_all: frozenset[int] = frozenset()
    orchestrator_committed: frozenset[int] = frozenset()
    orchestrator_versions: dict[int, str] = field(default_factory=dict)


def trainer_metadata_key(step: int) -> str:
    return f"step_{step}/trainer/{TRAINER_METADATA_FILE}"


def weights_metadata_key(step: int) -> str:
    return f"step_{step}/trainer/{WEIGHTS_METADATA_FILE}"


def uploading_metadata_key(step: int) -> str:
    return f"step_{step}/trainer/{UPLOADING_METADATA_FILE}"


def orchestrator_progress_key(step: int) -> str:
    return f"step_{step}/orchestrator/{ORCHESTRATOR_PROGRESS_FILE}"


def remote_resume_cache_dir(ckpt_dir: Path, resume_url: str) -> Path:
    """Dedicated local cache root for pulling an external ``resume.dir`` URL without mixing it with this run's steps."""
    url_hash = hashlib.sha256(resume_url.rstrip("/").encode()).hexdigest()[:12]
    return ckpt_dir / "resumed_from" / url_hash


def local_trainer_steps(ckpt_dir: Path) -> set[int]:
    """Steps on local disk whose ``trainer/.metadata`` exists."""
    return {
        step
        for step in get_all_ckpt_steps(ckpt_dir)
        if (get_step_path(ckpt_dir, step) / "trainer" / TRAINER_METADATA_FILE).exists()
    }


def local_orchestrator_steps(ckpt_dir: Path) -> set[int]:
    """Steps on local disk whose ``orchestrator/progress.pt`` exists."""
    return {
        step
        for step in get_all_ckpt_steps(ckpt_dir)
        if (get_step_path(ckpt_dir, step) / "orchestrator" / ORCHESTRATOR_PROGRESS_FILE).exists()
    }


def _meta_version(meta: dict) -> str:
    e_tag = meta.get("e_tag")
    if e_tag:
        return f"etag:{e_tag}"
    last_modified = meta.get("last_modified")
    if last_modified is not None:
        return f"mtime:{last_modified}"
    return f"size:{meta.get('size', '')}"


def list_remote_steps(remote: ObjectStore) -> RemoteSteps:
    """List the remote store once and summarize all trainer and orchestrator steps."""
    trainer_all: set[int] = set()
    trainer_committed: set[int] = set()
    orch_all: set[int] = set()
    orch_committed: set[int] = set()
    orch_versions: dict[int, str] = {}

    for meta in obstore.list(remote).collect():
        key = meta["path"]
        if match := TRAINER_STEP_KEY.match(key):
            step = int(match.group(1))
            trainer_all.add(step)
            if key == trainer_metadata_key(step):
                trainer_committed.add(step)
        elif match := ORCHESTRATOR_STEP_KEY.match(key):
            step = int(match.group(1))
            orch_all.add(step)
            if key == orchestrator_progress_key(step):
                orch_committed.add(step)
                orch_versions[step] = _meta_version(meta)

    return RemoteSteps(
        trainer_all=frozenset(trainer_all),
        trainer_committed=frozenset(trainer_committed),
        orchestrator_all=frozenset(orch_all),
        orchestrator_committed=frozenset(orch_committed),
        orchestrator_versions=orch_versions,
    )


def resolve_latest_step(
    ckpt_dir: Path,
    remote_steps: RemoteSteps | None = None,
    *,
    require_orchestrator: bool = False,
    remote_dir: str | None = None,
) -> int | None:
    """Resolve the latest resumable step across local disk and ``remote_steps``.

    When ``require_orchestrator`` is True (RL runs), only steps with both a committed trainer checkpoint and a
    committed orchestrator checkpoint are eligible, and a remote containing committed trainer steps newer than the
    resolved RL step fails fast rather than restarting from scratch and overwriting them.
    """
    rs = remote_steps or RemoteSteps()
    trainer_steps = local_trainer_steps(ckpt_dir) | rs.trainer_committed
    if not require_orchestrator:
        return max(trainer_steps, default=None)

    orch_steps = local_orchestrator_steps(ckpt_dir) | rs.orchestrator_committed
    step = max(trainer_steps & orch_steps, default=None)
    latest_remote_trainer = max(rs.trainer_committed, default=None)
    if latest_remote_trainer is not None and (step is None or latest_remote_trainer > step):
        remote_label = f" ({remote_dir})" if remote_dir else ""
        raise ValueError(
            f"The checkpoint remote{remote_label} has committed trainer step {latest_remote_trainer}, which is newer "
            f"than the latest step with a matching orchestrator checkpoint ({step}). Restore the orchestrator "
            "checkpoint, or pass '--resume.step <N>' to resume from an explicit step."
        )
    return step


def atomic_partial_path(target: Path) -> Path:
    """Unique sibling partial path for atomic replacement of ``target``."""
    return target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.partial")


def write_bytes_atomic(target: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``target`` via a sibling partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = atomic_partial_path(target)
    try:
        partial.write_bytes(data)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def prune_empty_parents(path: Path, *, stop_at: Path) -> None:
    """Remove empty directories from ``path`` upward until ``stop_at`` (exclusive)."""
    stop = stop_at.resolve()
    current = path
    while current.exists() and current.resolve() != stop:
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def remove_remote_trainer_step(remote: ObjectStore, step: int) -> None:
    """Remove only non-orchestrator keys for ``step`` (markers first), preserving ``step_<N>/orchestrator/``."""
    try:
        prefix = f"step_{step}/"
        orch_prefix = f"{prefix}orchestrator/"
        keys = [
            meta["path"]
            for meta in obstore.list(remote, prefix=prefix).collect()
            if not meta["path"].startswith(orch_prefix)
        ]
        if not keys:
            return
        markers = [
            key
            for key in (trainer_metadata_key(step), weights_metadata_key(step), uploading_metadata_key(step))
            if key in keys
        ]
        if markers:
            obstore.delete(remote, markers)
        remaining = [key for key in keys if key not in markers]
        if remaining:
            obstore.delete(remote, remaining)
    except BaseError as error:
        get_logger().warning(f"Failed to remove trainer step {step} from the remote: {error}, skipping cleanup")


def remove_remote_orchestrator_step(remote: ObjectStore, step: int) -> None:
    """Remove ``step_<N>/orchestrator/`` keys from ``remote`` (``progress.pt`` first)."""
    prefix = f"step_{step}/orchestrator/"
    keys = [meta["path"] for meta in obstore.list(remote, prefix=prefix).collect()]
    if not keys:
        return
    progress_key = orchestrator_progress_key(step)
    if progress_key in keys:
        obstore.delete(remote, progress_key)
    remaining = [key for key in keys if key != progress_key]
    if remaining:
        obstore.delete(remote, remaining)


def remove_stale_remote_orchestrator_step(remote: ObjectStore, step: int, expected_version: str) -> None:
    """Remove ``step_<N>/orchestrator/`` only if its ``progress.pt`` still matches ``expected_version`` from startup.

    Prevents a rewind (``--resume.step``) from leaving a new trainer checkpoint paired with an old timeline's
    orchestrator checkpoint while never deleting a newly uploaded orchestrator checkpoint from the current run.
    """
    try:
        meta = obstore.head(remote, orchestrator_progress_key(step))
    except (FileNotFoundError, NotFoundError):
        return
    except BaseError as error:
        get_logger().warning(f"Failed to inspect remote orchestrator step {step}: {error}, skipping cleanup")
        return
    if _meta_version(meta) != expected_version:
        return
    try:
        remove_remote_orchestrator_step(remote, step)
    except BaseError as error:
        get_logger().warning(f"Failed to remove stale remote orchestrator step {step}: {error}, skipping cleanup")


def remove_remote_step(remote: ObjectStore, step: int) -> None:
    """Remove every key for ``step`` from ``remote`` (commit and transient markers first)."""
    try:
        keys = [meta["path"] for meta in obstore.list(remote, prefix=f"step_{step}/").collect()]
        markers = [
            key
            for key in (
                trainer_metadata_key(step),
                weights_metadata_key(step),
                uploading_metadata_key(step),
                orchestrator_progress_key(step),
            )
            if key in keys
        ]
        if markers:
            obstore.delete(remote, markers)
        remaining = [key for key in keys if key not in markers]
        if remaining:
            obstore.delete(remote, remaining)
    except BaseError as error:
        get_logger().warning(f"Failed to remove step {step} from the remote: {error}, skipping cleanup")
