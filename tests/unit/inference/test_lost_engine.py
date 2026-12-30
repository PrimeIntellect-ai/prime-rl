import asyncio
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException

from prime_rl.inference.lost_engine import LostEngineMiddleware


async def request_status(app: FastAPI, *, errored: bool, stop: bool = False) -> int:
    """The status of a request to ``app``, whose server stops meanwhile if ``stop``."""
    asked = asyncio.Event()

    @app.middleware("http")
    async def mark_asked(request, call_next):
        asked.set()
        return await call_next(request)

    app.add_middleware(LostEngineMiddleware)
    app.state.engine_client = SimpleNamespace(errored=errored)
    server = uvicorn.Server(uvicorn.Config(app, port=0, timeout_graceful_shutdown=1))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=20) as client:
        requesting = asyncio.create_task(client.post("/pause"))
        await asked.wait()
        server.should_exit = stop
        response = await requesting
    server.should_exit = True
    await serving
    return response.status_code


@pytest.mark.parametrize(("errored", "expected"), [(True, 502), (False, 500)])
def test_only_a_dead_engine_turns_an_error_into_gone(errored, expected):
    app = FastAPI()

    @app.post("/pause")
    async def pause():
        raise HTTPException(500)

    assert asyncio.run(request_status(app, errored=errored)) == expected


def test_a_request_left_open_by_a_stopping_server_is_answered_as_gone():
    app = FastAPI()

    @app.post("/pause")
    async def pause():
        await asyncio.Event().wait()

    assert asyncio.run(request_status(app, errored=False, stop=True)) == 502
