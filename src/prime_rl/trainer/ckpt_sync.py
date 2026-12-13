"""Mirrors trainer checkpoints to an object store from a process of its own, one per node, so no trainer rank uploads,
downloads or coordinates transfers. The trainer's local rank 0 drives it over stdin, one command per line, and reads
its answers from stdout. It runs the commands in order:

``upload <step>`` uploads the files this node's ranks wrote for a step on disk. Node 0 also uploads the step's model
files (config.json, tokenizer) and, once every node's files are in the remote, ``.metadata`` last.
``pull <step>`` downloads this node's share of a step's files, without ``.metadata``, and answers ``pulled <step>``.
``commit <step>`` (node 0, once every node has pulled) downloads ``.metadata`` and answers ``committed <step>``.
``delete-remote <step>`` removes a step from the remote, ``.metadata`` first.
``delete-local <step>`` removes a step from the disk. Queued after the step's upload, it never removes a step from
disk before it is in the remote.
``flush`` finishes the queued commands and answers ``flushed``.
``exit`` finishes the queued commands and exits.

The trainer decides what to delete (``CheckpointManager.maybe_clean``); this process only executes it. A step is in
the remote exactly when its ``.metadata`` is. EOF before ``exit`` means the trainer died: the process exits at once,
mid-transfer, so it never commits a step while a restarted trainer's sync removes uncommitted ones. Failed uploads
defer retention until the next successful upload. Flush and exit require the latest upload to have succeeded."""

import argparse
import asyncio
import contextlib
import json
import os
import queue
import re
import sys
import threading
import time
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import TextIO

import obstore
from obstore.exceptions import BaseError, GenericError
from obstore.store import ObjectStore, from_url

from prime_rl.utils.ckpt_store import (
    TRAINER_METADATA_FILE as METADATA_FILE,
)
from prime_rl.utils.ckpt_store import (
    atomic_partial_path,
    download_model_files,
    list_remote_steps,
    remove_remote_step,
    remove_remote_trainer_step,
    trainer_metadata_key,
    uploading_metadata_key,
    weights_metadata_key,
    write_bytes_atomic,
)
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import get_step_path, marker_exists, try_rmtree

MODEL_FQN_PREFIX = "app.model."
PROGRESS_FILE = ".sync_progress.json"
PROGRESS_WRITE_INTERVAL_SECONDS = 2.0
PROGRESS_MAX_AGE_SECONDS = 60.0
# R2 needs equal-size multipart parts. 64 MB parts with this many in flight reach the link rate
TRANSFER_PART_BYTES = 64 << 20
UPLOAD_PARTS_PER_FILE = 32
UPLOAD_FILES_IN_FLIGHT = 4
UPLOAD_FAILED_FILE = ".upload_failed"
DOWNLOAD_PARTS_IN_FLIGHT = 256
# Other nodes' uploads are only visible in the remote, so node 0 lists the step until they are in
UPLOADS_POLL_SECONDS = 1
UPLOADS_LOG_SECONDS = 60
UPLOAD_STALL_SECONDS = 15 * 60
SHARD_RANK = re.compile(r"__(\d+)_(\d+)\.distcp")


def pull_model_files(remote_url: str, step: int, dest_step_dir: Path) -> bool:
    """Download the ``ModelFiles`` of ``step_<step>/`` under ``remote_url`` (no ``trainer/`` or ``orchestrator/``)
    unless already on disk. Returns whether ``config.json`` is on disk."""
    if marker_exists(dest_step_dir / "config.json"):
        return True
    return download_model_files(from_url(remote_url), f"step_{step}", dest_step_dir)


class SyncProgressReporter:
    """Atomically writes active transfer progress for node 0 so the control API can report live speed and ETA."""

    def __init__(self, ckpt_dir: Path, step: int, direction: str, bytes_total: int, *, enabled: bool) -> None:
        self.path = ckpt_dir / PROGRESS_FILE
        self.step = step
        self.direction = direction
        self.bytes_total = max(0, bytes_total)
        self.enabled = enabled
        self.started_at = time.monotonic()
        self.last_written = 0.0
        self.bytes_transferred = 0

    def update(self, bytes_transferred: int, *, force: bool = False) -> None:
        if not self.enabled:
            return
        self.bytes_transferred = max(
            self.bytes_transferred, min(bytes_transferred, self.bytes_total or bytes_transferred)
        )
        now = time.monotonic()
        if not force and now - self.last_written < PROGRESS_WRITE_INTERVAL_SECONDS:
            return
        self.last_written = now
        elapsed = now - self.started_at
        rate = int(self.bytes_transferred / elapsed) if elapsed > 0 and self.bytes_transferred > 0 else 0
        remaining = max(0, self.bytes_total - self.bytes_transferred)
        eta = int(remaining / rate) if rate > 0 and self.bytes_total > 0 else None
        payload = {
            "step": self.step,
            "direction": self.direction,
            "bytes_transferred": self.bytes_transferred,
            "bytes_total": self.bytes_total,
            "rate_bytes_per_sec": rate,
            "eta_seconds": eta,
            "updated_at": time.time(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".json.tmp")
        partial.write_text(json.dumps(payload))
        partial.replace(self.path)

    @contextlib.asynccontextmanager
    async def heartbeat(self) -> AsyncIterator[None]:
        """Refresh ``.sync_progress.json`` while a long transfer runs so large shards never expire it."""
        if not self.enabled:
            yield
            return

        async def beat() -> None:
            while True:
                await asyncio.sleep(PROGRESS_WRITE_INTERVAL_SECONDS)
                self.update(self.bytes_transferred, force=True)

        task = asyncio.create_task(beat())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def clear(self) -> None:
        if self.enabled:
            self.path.unlink(missing_ok=True)


_ProgressReporter = SyncProgressReporter


def read_sync_progress(ckpt_dir: Path, *, max_age_seconds: float = PROGRESS_MAX_AGE_SECONDS) -> dict | None:
    """Read live transfer progress written by node 0's sync process, or None when idle or stale."""
    path = ckpt_dir / PROGRESS_FILE
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    updated_at = data.get("updated_at")
    if not isinstance(updated_at, (int, float)) or time.time() - updated_at > max_age_seconds:
        return None
    return data


class CheckpointSync:
    def __init__(
        self,
        remote: ObjectStore,
        ckpt_dir: Path,
        node_rank: int,
        num_nodes: int,
        ranks_per_node: int,
        *,
        progress_dir: Path | None = None,
    ):
        self.remote = remote
        self.ckpt_dir = ckpt_dir
        self.progress_dir = progress_dir or ckpt_dir
        self.node_rank = node_rank
        self.num_nodes = num_nodes
        self.ranks = range(node_rank * ranks_per_node, (node_rank + 1) * ranks_per_node)
        self.world = range(num_nodes * ranks_per_node)
        self.active_uploading_key: str | None = None
        self.logger = get_logger()

    def commit(self, step: int) -> str:
        """Download ``.metadata`` after every node pulled its share, so a cut-off pull never reads as complete."""
        path = self._get_path(step)
        write_bytes_atomic(path / METADATA_FILE, bytes(obstore.get(self.remote, trainer_metadata_key(step)).bytes()))
        return f"committed {step}"

    def delete_local(self, step: int) -> None:
        try_rmtree(get_step_path(self.ckpt_dir, step))

    def delete_remote(self, step: int) -> None:
        remove_remote_step(self.remote, step)

    def pull(self, step: int) -> str:
        """Download this node's share of a step (every ``num_nodes``-th file, as concurrent byte ranges): the trainer
        checkpoint and the model files next to it."""
        prefix = f"step_{step}/"
        orch_prefix = f"{prefix}orchestrator/"
        transient_keys = {
            trainer_metadata_key(step),
            weights_metadata_key(step),
            uploading_metadata_key(step),
        }
        objects = sorted(
            (
                meta
                for meta in obstore.list(self.remote, prefix=prefix).collect()
                if meta["path"] not in transient_keys and not meta["path"].startswith(orch_prefix)
            ),
            key=lambda meta: meta["path"],
        )
        start_time = time.perf_counter()
        total_bytes = sum(meta["size"] for meta in objects)
        reporter = _ProgressReporter(self.progress_dir, step, "download", total_bytes, enabled=self.node_rank == 0)
        reporter.update(0, force=True)
        try:
            asyncio.run(self._get(objects[self.node_rank :: self.num_nodes], reporter=reporter))
        finally:
            reporter.clear()
        self.logger.info(f"Pulled step {step} from the remote in {time.perf_counter() - start_time:.1f}s")
        return f"pulled {step}"

    def remove_uncommitted(self) -> None:
        """Remove trainer files a crash left without ``.metadata`` while never touching orchestrator keys."""
        rs = list_remote_steps(self.remote)
        for step in rs.trainer_all - rs.trainer_committed:
            remove_remote_trainer_step(self.remote, step)

    def upload(self, step: int) -> None:
        """Upload model weight shards first (layer order) so inference can deploy early, then optimizer/dataloader
        files and commit ``.metadata`` last."""
        path = self._get_path(step)
        start_time = time.perf_counter()
        weight_files, other_files = _split_rank_files(path, self.ranks)
        if self.node_rank != 0:
            if weight_files:
                asyncio.run(self._put(weight_files))
            if other_files:
                asyncio.run(self._put(other_files))
            return

        model_files = [file for file in path.parent.iterdir() if file.is_file()]
        extra_files = [*model_files, *path.glob("mapping.json")]
        world_weight_files, world_other_files = _split_rank_files(path, self.world)
        metadata_file = path / METADATA_FILE
        failure = path / UPLOAD_FAILED_FILE
        failure.unlink(missing_ok=True)
        rank_files = [*weight_files, *other_files]
        world_files = [*world_weight_files, *world_other_files]
        total_bytes = _upload_total_bytes(rank_files, world_files, extra_files, metadata_file, self.num_nodes)
        reporter = _ProgressReporter(self.progress_dir, step, "upload", total_bytes, enabled=True)
        reporter.update(0, force=True)
        uploading_key = uploading_metadata_key(step)
        weights_key = weights_metadata_key(step)
        wrote_uploading = False
        wrote_weights = False
        try:
            # Stage 2: publish model files + mapping.json + speculative index first so streaming readers can boot.
            asyncio.run(self._put(extra_files, reporter=reporter))
            extra_bytes = sum(f.stat().st_size for f in extra_files if f.exists())
            if world_weight_files:
                obstore.put(self.remote, uploading_key, metadata_file)
                self.active_uploading_key = uploading_key
                wrote_uploading = True
            if weight_files:
                asyncio.run(self._put(weight_files, reporter=reporter, scale=self.num_nodes, base=extra_bytes))
            if world_weight_files:
                self._wait_for_uploads(step, world_weight_files, reporter=reporter, prior_bytes=extra_bytes)
                # Stage 1: commit weights.metadata as soon as every node's model weight shards are in the remote.
                obstore.put(self.remote, weights_key, metadata_file)
                wrote_weights = True
                if wrote_uploading:
                    _delete_best_effort(self.remote, [uploading_key])
                    self.active_uploading_key = None
                    wrote_uploading = False
            weight_and_extra_bytes = extra_bytes + _world_files_bytes(weight_files, world_weight_files, self.num_nodes)
            if other_files:
                asyncio.run(
                    self._put(other_files, reporter=reporter, scale=self.num_nodes, base=weight_and_extra_bytes)
                )
            if world_other_files:
                self._wait_for_uploads(step, world_other_files, reporter=reporter, prior_bytes=weight_and_extra_bytes)
            asyncio.run(self._put([metadata_file], reporter=reporter))
            # Clean up transient Stage 1/2 markers only after .metadata is committed.
            cleanup = [
                key for key, present in ((uploading_key, wrote_uploading), (weights_key, wrote_weights)) if present
            ]
            if cleanup:
                _delete_best_effort(self.remote, cleanup)
                self.active_uploading_key = None
                wrote_uploading = False
        except BaseException:
            if wrote_uploading:
                _delete_best_effort(self.remote, [uploading_key])
                self.active_uploading_key = None
            _record_upload_failure(failure)
            raise
        finally:
            self.active_uploading_key = None
            reporter.clear()
        self.logger.info(f"Uploaded step {step} to the remote in {time.perf_counter() - start_time:.1f}s")

    async def _get(self, objects: list[dict], *, reporter: _ProgressReporter | None = None) -> None:
        in_flight = asyncio.Semaphore(DOWNLOAD_PARTS_IN_FLIGHT)
        local_bytes = 0

        async def get_part(key: str, start: int, end: int, fd: int) -> None:
            nonlocal local_bytes
            async with in_flight:
                part = await obstore.get_range_async(self.remote, key, start=start, end=end)
            os.pwrite(fd, memoryview(part), start)
            if reporter is not None:
                local_bytes += end - start
                reporter.update(local_bytes * self.num_nodes)

        async def get_object(meta: dict) -> None:
            file = self.ckpt_dir / meta["path"]
            file.parent.mkdir(parents=True, exist_ok=True)
            partial = atomic_partial_path(file)
            fd = os.open(partial, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            try:
                size = meta["size"]
                await asyncio.gather(
                    *[
                        get_part(meta["path"], start, min(start + TRANSFER_PART_BYTES, size), fd)
                        for start in range(0, size, TRANSFER_PART_BYTES)
                    ]
                )
            except BaseException:
                os.close(fd)
                partial.unlink(missing_ok=True)
                raise
            else:
                os.close(fd)
                partial.replace(file)

        async with reporter.heartbeat() if reporter is not None else contextlib.nullcontext():
            await asyncio.gather(*[get_object(meta) for meta in objects])

    def _get_path(self, step: int) -> Path:
        return get_step_path(self.ckpt_dir, step) / "trainer"

    def _get_key(self, file: Path) -> str:
        return file.relative_to(self.ckpt_dir).as_posix()

    async def _put(
        self,
        files: list[Path],
        *,
        reporter: _ProgressReporter | None = None,
        scale: int = 1,
        base: int | None = None,
    ) -> None:
        start_bytes = base if base is not None else (reporter.bytes_transferred if reporter is not None else 0)
        done = 0
        # Bound concurrent files so earlier layer shards land first while multipart uploads still saturate the NIC.
        in_flight = asyncio.Semaphore(UPLOAD_FILES_IN_FLIGHT)

        async def put_one(file: Path) -> None:
            nonlocal done
            async with in_flight:
                await self._put_file(file)
            if reporter is not None:
                done += file.stat().st_size
                reporter.update(start_bytes + done * scale)

        async with reporter.heartbeat() if reporter is not None else contextlib.nullcontext():
            await asyncio.gather(*[put_one(file) for file in files])

    async def _put_file(self, file: Path) -> None:
        key = self._get_key(file)
        for attempt in range(2):
            try:
                await obstore.put_async(
                    self.remote, key, file, chunk_size=TRANSFER_PART_BYTES, max_concurrency=UPLOAD_PARTS_PER_FILE
                )
            except (GenericError, TimeoutError) as error:
                if attempt:
                    raise
                self.logger.warning(f"Retrying checkpoint file {key} after {type(error).__name__}")
            else:
                return

    def _wait_for_uploads(
        self,
        step: int,
        files: list[Path],
        *,
        reporter: _ProgressReporter | None = None,
        prior_bytes: int = 0,
    ) -> None:
        """Wait until every rank's files are in the remote: the other nodes upload theirs."""
        expected = {self._get_key(file) for file in files}
        start_time = last_log_time = last_progress = time.perf_counter()
        remaining = expected
        while True:
            listed = obstore.list(self.remote, prefix=f"step_{step}/").collect()
            if reporter is not None:
                # Sum only expected wave keys so early optimizer shards or orchestrator files never inflate progress.
                wave_bytes = sum(meta["size"] for meta in listed if meta["path"] in expected)
                reporter.update(prior_bytes + wave_bytes)
            missing = expected - {meta["path"] for meta in listed}
            if not missing:
                return
            if missing < remaining:
                last_progress = time.perf_counter()
                remaining = missing
            if time.perf_counter() - last_progress >= UPLOAD_STALL_SECONDS:
                raise TimeoutError(f"Step {step} stalled waiting for {len(missing)} peer files, e.g. {min(missing)}")
            if time.perf_counter() - last_log_time >= UPLOADS_LOG_SECONDS:
                last_log_time = time.perf_counter()
                self.logger.warning(
                    f"Step {step} waits {last_log_time - start_time:.0f}s for {len(missing)} files from other nodes,"
                    f" e.g. {sorted(missing)[0]}"
                )
            time.sleep(UPLOADS_POLL_SECONDS)


def get_remote_steps(remote: ObjectStore) -> tuple[set[int], set[int]]:
    """Every trainer step in the remote, and the committed ones: those whose ``trainer/.metadata`` was uploaded.
    Keys outside ``step_<N>/trainer/`` (including orchestrator-only keys) are ignored."""
    rs = list_remote_steps(remote)
    return set(rs.trainer_all), set(rs.trainer_committed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("remote_dir")
    parser.add_argument("ckpt_dir", type=Path)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--num-nodes", type=int, required=True)
    parser.add_argument("--ranks-per-node", type=int, required=True)
    args = parser.parse_args()
    # Answers keep stdout to themselves: anything else written to it, logs included, goes to stderr
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    setup_logger(tag="ckpt-sync")
    sync = CheckpointSync(
        remote=_checkpoint_store(args.remote_dir),
        ckpt_dir=args.ckpt_dir,
        node_rank=args.node_rank,
        num_nodes=args.num_nodes,
        ranks_per_node=args.ranks_per_node,
    )
    commands: queue.Queue[str] = queue.Queue()
    threading.Thread(target=_read_commands, args=(commands, sync), daemon=True).start()

    if args.node_rank == 0:
        sync.remove_uncommitted()
    _run_commands(sync, commands, answers)


def _run_commands(sync: CheckpointSync, commands: queue.Queue[str], answers: TextIO) -> None:
    handlers = {
        "commit": sync.commit,
        "delete-local": sync.delete_local,
        "delete-remote": sync.delete_remote,
        "pull": sync.pull,
    }
    failed_step = None
    deferred: list[tuple[str, int]] = []
    while (line := commands.get()) != "exit":
        if line == "flush":
            print("flushed" if failed_step is None else f"upload failed {failed_step}", file=answers, flush=True)
            continue
        command, payload = line.split(" ", 1)
        step = int(payload)
        if command == "upload":
            try:
                sync.upload(step)
            except (BaseError, OSError) as error:
                failed_step = step
                sync.logger.error(f"Checkpoint {step} upload failed: {error}")
                continue
            failed_step = None
            for operation, old_step in deferred:
                handlers[operation](old_step)
            deferred.clear()
            continue
        if failed_step is not None and command in ("delete-local", "delete-remote"):
            deferred.append((command, step))
            continue
        answer = handlers[command](step)
        if answer is not None:
            print(answer, file=answers, flush=True)
    if failed_step is not None:
        raise RuntimeError(f"Final checkpoint {failed_step} upload failed")


def _checkpoint_store(url: str) -> ObjectStore:
    # Allow slow multipart requests to finish while keeping retries within the signed request lifetime.
    return from_url(
        url,
        client_options={"timeout": "60s"},
        retry_config={"retry_timeout": timedelta(minutes=4)},
    )


def _record_upload_failure(path: Path) -> None:
    try:
        path.touch()
    except OSError as error:
        get_logger().warning(f"Could not record checkpoint upload failure at {path}: {error}")


def _world_files_bytes(rank_files: list[Path], world_files: list[Path], num_nodes: int) -> int:
    """Total bytes across ``world_files``. On shared storage every world file exists on node 0; on
    node-local storage only node 0's ``rank_files`` exist, so scale them by ``num_nodes`` to match
    ``_put(..., scale=num_nodes)``."""
    if all(file.exists() for file in world_files):
        return sum(file.stat().st_size for file in world_files)
    return sum(file.stat().st_size for file in rank_files if file.exists()) * num_nodes


def _upload_total_bytes(
    rank_files: list[Path],
    world_files: list[Path],
    extra_files: list[Path],
    metadata_file: Path,
    num_nodes: int,
) -> int:
    world_bytes = _world_files_bytes(rank_files, world_files, num_nodes)
    extra_bytes = sum(file.stat().st_size for file in [*extra_files, metadata_file] if file.exists())
    return world_bytes + extra_bytes


def _delete_best_effort(remote: ObjectStore, keys: list[str]) -> None:
    try:
        obstore.delete(remote, keys)
    except BaseError as error:
        get_logger().warning(f"Failed to clean up transient metadata keys {keys}: {error}")


def _shard_sort_key(relative_path: str) -> tuple[int, int, str]:
    """Order shards by file index first (matching layer order across ranks), then rank."""
    if match := SHARD_RANK.fullmatch(relative_path):
        return (int(match.group(2)), int(match.group(1)), relative_path)
    return (0, 0, relative_path)


def _split_rank_files(path: Path, ranks: range) -> tuple[list[Path], list[Path]]:
    """Split ``ranks``'s files into (model_weight_shards, optimizer_and_dataloader_files), ordered by shard index
    so early decoder layers upload first."""
    from prime_rl.trainer.dcp_safety import SafeFileSystemReader

    storage = SafeFileSystemReader(path).read_metadata().storage_data
    model_shards: set[str] = set()
    all_shards: set[str] = set()
    for index, info in storage.items():
        all_shards.add(info.relative_path)
        if index.fqn.startswith(MODEL_FQN_PREFIX):
            model_shards.add(info.relative_path)

    def belongs(shard: str) -> bool:
        match = SHARD_RANK.fullmatch(shard)
        if match is None:
            raise ValueError(f"Unexpected DCP shard filename: {shard!r}")
        return int(match.group(1)) in ranks

    weight_files = [path / shard for shard in sorted(model_shards, key=_shard_sort_key) if belongs(shard)]
    other_shards = [path / shard for shard in sorted(all_shards - model_shards, key=_shard_sort_key) if belongs(shard)]
    dataloader_files = [file for rank in ranks if (file := path / "dataloader" / f"rank_{rank}.pt").exists()]
    return weight_files, [*other_shards, *dataloader_files]


def _read_commands(commands: queue.Queue[str], sync: CheckpointSync | None = None) -> None:
    """Queue the trainer's commands. Stdin closing before ``exit`` means the trainer died, so exit at once."""
    for line in sys.stdin:
        commands.put(line.strip())
        if line.strip() == "exit":
            return
    if sync is not None and sync.active_uploading_key is not None:
        _delete_best_effort(sync.remote, [sync.active_uploading_key])
    get_logger().error("The trainer exited without closing the checkpoint sync, stopping it")
    os._exit(1)


if __name__ == "__main__":
    main()
