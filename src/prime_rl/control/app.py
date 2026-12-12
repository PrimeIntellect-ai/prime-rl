import asyncio
import hashlib
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, status
from obstore.store import ObjectStore

from prime_rl.control.controller import Controller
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
    submissions: dict[str, tuple[bytes, str]] = {}

    @app.get("/v1/actions/{action_id}")
    async def get_action(action_id: str) -> Action:
        try:
            return controller.get(action_id)
        except ActionNotFoundError as error:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error

    @app.post("/v1/actions", status_code=status.HTTP_202_ACCEPTED)
    async def submit_action(
        request: ActionRequest, idempotency_key: str | None = Header(default=None, min_length=1, max_length=128)
    ) -> Action:
        # A supervisor can restart between the component accepting a POST and persisting its receipt.
        if idempotency_key:
            digest = hashlib.sha256(request.model_dump_json().encode()).digest()
            if previous := submissions.get(idempotency_key):
                if previous[0] != digest:
                    raise HTTPException(status.HTTP_409_CONFLICT, "Idempotency-Key reused with a different action")
                return controller.get(previous[1])
        try:
            if isinstance(request, StepActionRequest):
                action = controller.submit(request.type, request.step)
            else:
                action = controller.submit_config(request)
            if idempotency_key:
                submissions[idempotency_key] = digest, action.id
            return action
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

    return app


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
