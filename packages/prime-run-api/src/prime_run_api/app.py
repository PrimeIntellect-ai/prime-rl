import asyncio
import contextlib
import hmac
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from obstore.exceptions import BaseError
from pydantic import BaseModel

from .actions import ActionConflict, enqueue
from .progress import Progress
from .supervisor import TERMINAL, Supervisor

Key = Annotated[str, Header(alias="Idempotency-Key", pattern=r"^[a-zA-Z0-9:_.-]{1,128}$")]


class Lifecycle(BaseModel):
    state: Literal["running", "completed", "failed"]
    trainer_done: bool = False


def create_app(supervisor: Supervisor, admin_token: str) -> FastAPI:
    if len(admin_token) < 32:
        raise ValueError("Run API requires a per-run admin token of at least 32 characters")
    state = supervisor.state
    reporter_token = hmac.digest(admin_token.encode(), b"progress", "sha256").hex().encode()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            worker = asyncio.create_task(supervisor.observe(client))
            try:
                yield
            finally:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
                state.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def admin(request: Request) -> None:
        if not hmac.compare_digest(request.headers.get("X-Prime-Admin-Token", "").encode(), admin_token.encode()):
            raise HTTPException(401, "Invalid admin token")

    async def reader(request: Request) -> float | None:
        if "X-Prime-Admin-Token" in request.headers:
            await admin(request)
            return None
        try:
            claims = jwt.decode(
                request.headers.get("Authorization", "").removeprefix("Bearer "),
                admin_token,
                audience="prime-run-api",
                algorithms=["HS256"],
                options={"require": ["exp", "sub", "scope"]},
            )
        except jwt.InvalidTokenError as exc:
            raise HTTPException(401, "Invalid run token") from exc
        if claims["sub"] != state.data["run_id"] or claims["scope"] != "read":
            raise HTTPException(403, "Invalid run scope")
        return float(claims["exp"])

    async def submit(key: str, payload: dict) -> dict:
        try:
            action = enqueue(state, key, payload)
        except ActionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        supervisor.wake.set()
        return action

    @app.post("/v1/progress")
    async def progress(request: Request, event: Progress) -> Response:
        token = request.headers.get("X-Prime-Admin-Token", "").encode()
        if not hmac.compare_digest(token, reporter_token):
            raise HTTPException(401, "Invalid progress token")
        if state.data["state"] not in TERMINAL and event.apply(state) and event.stage == "uploaded":
            supervisor.refresh_store()
        return Response(status_code=204)

    @app.get("/healthz")
    async def health() -> Response:
        return Response(status_code=204)

    @app.get("/v1/status", dependencies=[Depends(reader)])
    async def status(request: Request, since_revision: int = 0) -> Response:
        etag = f'"{state.revision}"'
        headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
        if since_revision == state.revision or request.headers.get("If-None-Match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(state.body, media_type="application/json", headers=headers)

    @app.get("/v1/events")
    async def events(
        expires: Annotated[float | None, Depends(reader)],
        last_event_id: Annotated[int | None, Header(ge=0)] = None,
        since_revision: Annotated[int, Query(ge=0)] = 0,
    ) -> StreamingResponse:
        async def stream() -> AsyncIterator[bytes]:
            async for frame in state.events(last_event_id or since_revision):
                if expires is not None and time.time() >= expires:
                    return
                yield frame

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        )

    @app.get("/v1/checkpoints", dependencies=[Depends(reader)])
    async def checkpoints() -> dict:
        return {"revision": state.revision, "checkpoints": state.data["checkpoints"]}

    @app.put("/v1/lifecycle", dependencies=[Depends(admin)])
    async def lifecycle(update: Lifecycle) -> Response:
        try:
            await supervisor.reconcile(update.state, update.trainer_done)
        except (BaseError, OSError, TimeoutError) as exc:
            raise HTTPException(503, "Checkpoint store unavailable") from exc
        return Response(state.body, media_type="application/json")

    @app.post("/v1/pause", dependencies=[Depends(admin)], status_code=202)
    async def pause(key: Key) -> dict:
        return await submit(key, {"type": "pause"})

    @app.post("/v1/checkpoint", dependencies=[Depends(admin)], status_code=202)
    async def checkpoint(key: Key) -> dict:
        return await submit(key, {"type": "checkpoint"})

    @app.patch("/v1/config", dependencies=[Depends(admin)], status_code=202)
    async def config(key: Key, config: dict) -> dict:
        if "orchestrator" not in supervisor.targets:
            raise HTTPException(409, "This run has no orchestrator")
        return await submit(key, {"type": "update_config", "config": config})

    @app.get("/v1/actions/{key}", dependencies=[Depends(admin)])
    async def action(key: str) -> dict:
        item = state.action(key)
        if not item:
            raise HTTPException(404, "Unknown action")
        return item[1]

    return app
