import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse
from obstore.store import ObjectStore

from prime_rl.control.controller import Controller
from prime_rl.control.progress import COUNTER_INTERVAL, Progress
from prime_rl.control.types import (
    Action,
    ActionNotFoundError,
    ActionRequest,
    CheckpointList,
    CheckpointStatus,
    ConfigSnapshot,
    ControlConflictError,
    InvalidActionError,
    InvalidConfigError,
    StepActionRequest,
    TransferProgress,
)
from prime_rl.trainer.ckpt_sync import get_remote_steps, read_sync_progress
from prime_rl.utils.pathing import get_all_ckpt_steps, get_step_path

PROGRESS_HEARTBEAT_SECONDS = 5


def create_app(
    controller: Controller,
    ckpt_dir: Path | None = None,
    *,
    remote: ObjectStore | None = None,
    remote_dir: str | None = None,
) -> FastAPI:
    """``ckpt_dir`` is the trainer's checkpoint dir; without one, ``GET /v1/checkpoints`` answers 404.
    When ``remote`` is set, a step counts as complete once its ``.metadata`` is committed in the remote."""
    app = FastAPI(title="prime-rl control")

    @app.get("/v1/actions/{action_id}")
    async def get_action(action_id: str) -> Action:
        try:
            return controller.get(action_id)
        except ActionNotFoundError as error:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error

    @app.post("/v1/actions", status_code=status.HTTP_202_ACCEPTED)
    async def submit_action(request: ActionRequest) -> Action:
        try:
            if isinstance(request, StepActionRequest):
                return controller.submit(request.type, request.step)
            return controller.submit_config(request)
        except ControlConflictError as error:
            raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
        except InvalidConfigError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, error.detail) from error
        except InvalidActionError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error

    @app.get("/v1/config")
    async def get_config() -> ConfigSnapshot:
        try:
            return controller.get_config()
        except InvalidActionError as error:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error

    @app.get("/v1/checkpoints")
    async def get_checkpoints() -> CheckpointList:
        if ckpt_dir is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "This component has no checkpoints")
        if remote is not None:
            remote_steps, committed = await asyncio.to_thread(get_remote_steps, remote)
            progress = read_sync_progress(ckpt_dir)
            progress_step = progress["step"] if progress is not None else None
            steps = sorted(
                {step for step in get_all_ckpt_steps(ckpt_dir) if (get_step_path(ckpt_dir, step) / "trainer").exists()}
                | remote_steps
                | ({progress_step} if isinstance(progress_step, int) else set())
            )
            return CheckpointList(
                checkpoints=[
                    _remote_checkpoint_status(ckpt_dir, step, committed, progress, remote_dir) for step in steps
                ]
            )
        # A step that keep_last deletes mid-scan is reported incomplete rather than failing the request.
        return CheckpointList(
            checkpoints=[
                CheckpointStatus(
                    step=step,
                    complete=(complete := (get_step_path(ckpt_dir, step) / "trainer" / ".metadata").exists()),
                    phase="on_disk" if complete else "saving",
                )
                for step in get_all_ckpt_steps(ckpt_dir)
                if (get_step_path(ckpt_dir, step) / "trainer").exists()
            ]
        )

    @app.get("/v1/progress")
    async def progress() -> StreamingResponse:
        return StreamingResponse(_progress_frames(controller.progress, ckpt_dir), media_type="application/x-ndjson")

    return app


async def _progress_frames(progress: Progress, ckpt_dir: Path | None = None) -> AsyncIterator[bytes]:
    loop = asyncio.get_running_loop()
    snapshot = transfer = previous = None
    deadline = loop.time()
    while True:
        snapshot = await progress.next_snapshot(snapshot, deadline=deadline)
        if ckpt_dir is None:
            deadline = loop.time() + PROGRESS_HEARTBEAT_SECONDS
        elif loop.time() >= deadline:
            transfer = await asyncio.to_thread(read_sync_progress, ckpt_dir)
            deadline = loop.time() + COUNTER_INTERVAL

        sample = {**snapshot, "transfer": transfer} if transfer is not None else snapshot
        if sample == previous:
            yield b"\n"
            continue
        yield json.dumps(sample, separators=(",", ":")).encode() + b"\n"
        previous = sample


def _remote_checkpoint_status(
    ckpt_dir: Path,
    step: int,
    committed: set[int],
    progress: dict | None,
    remote_dir: str | None,
) -> CheckpointStatus:
    is_committed = step in committed
    url = f"{remote_dir.rstrip('/')}/step_{step}/" if is_committed and remote_dir else None
    direction = progress.get("direction") if progress is not None and progress.get("step") == step else None
    if direction == "download" or (direction == "upload" and not is_committed):
        return CheckpointStatus(
            step=step,
            complete=is_committed,
            phase="downloading" if direction == "download" else "uploading",
            storage_url=url,
            transfer=TransferProgress(
                direction=direction,
                bytes_transferred=int(progress.get("bytes_transferred", 0)),
                bytes_total=int(progress.get("bytes_total", 0)),
                rate_bytes_per_sec=int(progress.get("rate_bytes_per_sec", 0)),
                eta_seconds=progress.get("eta_seconds"),
            ),
        )
    if is_committed:
        return CheckpointStatus(step=step, complete=True, phase="ready", storage_url=url)
    if (get_step_path(ckpt_dir, step) / "trainer" / ".metadata").exists():
        return CheckpointStatus(step=step, complete=False, phase="uploading")
    return CheckpointStatus(step=step, complete=False, phase="saving")
