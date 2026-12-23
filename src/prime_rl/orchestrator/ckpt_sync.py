"""Mirrors RL orchestrator checkpoints (``step_<N>/orchestrator/``) to an object store.

``step_<N>/orchestrator/progress.pt`` is always uploaded last and downloaded last (via atomic rename),
so a partial upload or pull never reads as a complete orchestrator checkpoint.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import shutil
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import obstore
from obstore.exceptions import NotFoundError
from obstore.store import ObjectStore

from prime_rl.utils.ckpt_store import (
    ORCHESTRATOR_PROGRESS_FILE,
    SNAPSHOTS_FILE,
    atomic_partial_path,
    list_remote_steps,
    orchestrator_progress_key,
    remove_remote_orchestrator_step,
    write_bytes_atomic,
)
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_step_path

UPLOAD_CONCURRENCY = 32
DOWNLOAD_CONCURRENCY = 16


class MissingOrchestratorCommit(FileNotFoundError):
    """The object listing for a step lacks its orchestrator commit marker."""


def _collect_orchestrator_files(ckpt_dir: Path, step: int) -> tuple[list[tuple[str, Path]], tuple[str, Path]]:
    orch_dir = get_step_path(ckpt_dir, step) / "orchestrator"
    progress_file = orch_dir / ORCHESTRATOR_PROGRESS_FILE
    if not progress_file.exists():
        raise FileNotFoundError(f"Orchestrator checkpoint not found at {progress_file}")
    prefix = f"step_{step}/orchestrator/"
    other_files = sorted(
        (
            (prefix + file.relative_to(orch_dir).as_posix(), file)
            for file in orch_dir.rglob("*")
            if file.is_file()
            and file != progress_file
            and not file.name.startswith(".")
            and not file.name.endswith((".tmp", ".partial"))
        ),
        key=lambda item: item[0],
    )
    return other_files, (orchestrator_progress_key(step), progress_file)


def upload_snapshots_ledger(remote: ObjectStore, ckpt_dir: Path) -> None:
    snapshots = ckpt_dir / SNAPSHOTS_FILE
    if snapshots.is_file():
        obstore.put(remote, SNAPSHOTS_FILE, snapshots)


async def upload_snapshots_ledger_async(remote: ObjectStore, ckpt_dir: Path) -> None:
    snapshots = ckpt_dir / SNAPSHOTS_FILE
    if snapshots.is_file():
        await obstore.put_async(remote, SNAPSHOTS_FILE, snapshots)


def pull_snapshots_ledger(remote: ObjectStore, snapshots_dest: Path) -> bool:
    if snapshots_dest.exists():
        return False
    try:
        data = bytes(obstore.get(remote, SNAPSHOTS_FILE).bytes())
    except (FileNotFoundError, NotFoundError):
        return False
    write_bytes_atomic(snapshots_dest, data)
    return True


def upload_orchestrator_step(remote: ObjectStore, ckpt_dir: Path, step: int) -> None:
    """Synchronously upload ``step_<N>/orchestrator/`` with ``progress.pt`` last."""
    start_time = time.perf_counter()
    other_files, (progress_key, progress_file) = _collect_orchestrator_files(ckpt_dir, step)
    remove_remote_orchestrator_step(remote, step)
    for key, file in other_files:
        obstore.put(remote, key, file)
    obstore.put(remote, progress_key, progress_file)
    upload_snapshots_ledger(remote, ckpt_dir)
    get_logger().info(f"Uploaded orchestrator step {step} to the remote in {time.perf_counter() - start_time:.1f}s")


async def upload_orchestrator_step_async(remote: ObjectStore, ckpt_dir: Path, step: int) -> None:
    """Asynchronously upload ``step_<N>/orchestrator/`` with ``progress.pt`` last."""
    start_time = time.perf_counter()
    other_files, (progress_key, progress_file) = _collect_orchestrator_files(ckpt_dir, step)
    await asyncio.to_thread(remove_remote_orchestrator_step, remote, step)
    sem = asyncio.Semaphore(UPLOAD_CONCURRENCY)

    async def put_one(key: str, file: Path) -> None:
        async with sem:
            await obstore.put_async(remote, key, file)

    if other_files:
        await asyncio.gather(*(put_one(key, file) for key, file in other_files))
    await obstore.put_async(remote, progress_key, progress_file)
    await upload_snapshots_ledger_async(remote, ckpt_dir)
    get_logger().info(f"Uploaded orchestrator step {step} to the remote in {time.perf_counter() - start_time:.1f}s")


async def _stream_download(remote: ObjectStore, key: str, target: Path) -> None:
    """Stream an object chunk-by-chunk into a sibling partial file and atomically replace ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = atomic_partial_path(target)
    try:
        resp = await obstore.get_async(remote, key)
        with open(partial, "wb") as fh:
            async for chunk in resp:
                fh.write(chunk)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _run_coro(coro: Coroutine[Any, Any, None]) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()


def pull_orchestrator_step(
    remote: ObjectStore,
    step: int,
    dest_orch_dir: Path,
    *,
    snapshots_dest: Path | None = None,
) -> None:
    """Download ``step_<N>/orchestrator/`` from ``remote`` into ``dest_orch_dir`` via concurrent streaming writes,
    committing ``progress.pt`` last."""
    prefix = f"step_{step}/orchestrator/"
    progress_key = orchestrator_progress_key(step)
    objects = sorted(obstore.list(remote, prefix=prefix).collect(), key=lambda meta: meta["path"])
    keys = [meta["path"] for meta in objects]
    if progress_key not in keys:
        raise MissingOrchestratorCommit(f"Committed orchestrator checkpoint not found in remote for step {step}")

    start_time = time.perf_counter()
    dest_orch_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_orch_dir.resolve()
    # Drop any leftover incomplete rollouts from a prior aborted attempt before downloading.
    shutil.rmtree(dest_orch_dir / "rollouts", ignore_errors=True)

    targets: list[tuple[str, Path]] = []
    for key in keys:
        if key == progress_key:
            continue
        rel = key.removeprefix(prefix)
        if not rel or rel.startswith("/") or any(seg == ".." for seg in rel.split("/")):
            raise ValueError(f"Invalid remote orchestrator key {key!r}")
        target = (dest_orch_dir / rel).resolve()
        if not target.is_relative_to(dest_root):
            raise ValueError(f"Remote orchestrator key {key!r} escapes {dest_orch_dir}")
        targets.append((key, target))

    async def download_all() -> None:
        sem = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)

        async def get_one(key: str, target: Path) -> None:
            async with sem:
                await _stream_download(remote, key, target)

        if targets:
            await asyncio.gather(*(get_one(key, target) for key, target in targets))
        await _stream_download(remote, progress_key, dest_orch_dir / ORCHESTRATOR_PROGRESS_FILE)

    _run_coro(download_all())

    if snapshots_dest is not None:
        pull_snapshots_ledger(remote, snapshots_dest)

    get_logger().info(f"Pulled orchestrator step {step} from the remote in {time.perf_counter() - start_time:.1f}s")


def remove_uncommitted_orchestrator_steps(remote: ObjectStore) -> None:
    """Remove orchestrator prefixes a crash left without ``progress.pt``."""
    rs = list_remote_steps(remote)
    for step in rs.orchestrator_all - rs.orchestrator_committed:
        remove_remote_orchestrator_step(remote, step)


class OrchestratorRemoteSync:
    """Non-blocking ordered upload queue for orchestrator checkpoints and snapshot ledger updates.

    Keeps object-store I/O off the orchestrator's event loop and weight-broadcast barrier while still letting pause
    and clean shutdown await ``flush()`` to guarantee durability.
    """

    def __init__(self, remote: ObjectStore, ckpt_dir: Path) -> None:
        self.remote = remote
        self.ckpt_dir = ckpt_dir
        self._queue: asyncio.Queue[tuple[str, int | None]] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._error: BaseException | None = None

    def _ensure_worker(self) -> asyncio.Queue[tuple[str, int | None]]:
        if self._error is not None:
            err, self._error = self._error, None
            raise err
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="orchestrator-ckpt-sync")
        return self._queue

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            kind, step = await self._queue.get()
            try:
                if kind == "step":
                    assert step is not None
                    await upload_orchestrator_step_async(self.remote, self.ckpt_dir, step)
                elif kind == "snapshots":
                    await upload_snapshots_ledger_async(self.remote, self.ckpt_dir)
                elif kind == "clear":
                    assert step is not None
                    await asyncio.to_thread(remove_remote_orchestrator_step, self.remote, step)
            except BaseException as err:
                self._error = err
                get_logger().error(f"Orchestrator remote checkpoint op ({kind}, step={step}) failed: {err!r}")
            finally:
                self._queue.task_done()

    def enqueue_step(self, step: int) -> None:
        """Queue ``step`` for background upload (falls back to synchronous upload if no event loop is running)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            upload_orchestrator_step(self.remote, self.ckpt_dir, step)
            return
        self._ensure_worker().put_nowait(("step", step))

    def enqueue_snapshots(self) -> None:
        """Queue a snapshot ledger upload in the background."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            upload_snapshots_ledger(self.remote, self.ckpt_dir)
            return
        self._ensure_worker().put_nowait(("snapshots", None))

    def enqueue_clear(self, step: int) -> None:
        """Queue deleting a stale remote orchestrator step before this run overwrites it."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            remove_remote_orchestrator_step(self.remote, step)
            return
        self._ensure_worker().put_nowait(("clear", step))

    async def flush(self) -> None:
        """Wait for all queued uploads to finish and raise if any upload failed."""
        if self._queue is not None:
            await self._queue.join()
        if self._error is not None:
            err, self._error = self._error, None
            raise err

    async def close(self) -> None:
        """Flush queued uploads and stop the background worker task."""
        try:
            await self.flush()
        finally:
            if self._worker is not None and not self._worker.done():
                self._worker.cancel()
                try:
                    await self._worker
                except asyncio.CancelledError:
                    pass
            self._worker = None
