import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from prime_rl.configs.components.engine import EngineConfig
from prime_rl.inference.vllm import server


@pytest.fixture
def client(monkeypatch):
    """Build a client of the prime-rl routes of a server with the given ``server`` config, on a stubbed engine."""
    monkeypatch.delenv("PRIME_RL_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("PRIME_RL_ADMIN_TOKEN_SHA256", raising=False)
    monkeypatch.setattr(server, "init_app_state", AsyncMock())
    # Startup would freeze the test process's objects.
    monkeypatch.setattr(server, "gc", SimpleNamespace(collect=int, freeze=int, set_threshold=lambda *args: None))

    def build(**config) -> TestClient:
        app = FastAPI()
        app.include_router(server.router)
        app.include_router(server.admin_router)
        app.state.engine_client = AsyncMock()
        args = EngineConfig(server=config).to_namespace()
        asyncio.run(server.custom_init_app_state(app.state.engine_client, app.state, args, ()))
        return TestClient(app)

    return build


def test_a_server_without_an_admin_token_serves_no_admin_route(client):
    api = client()
    for route in server.admin_router.routes:
        (method,) = route.methods
        response = api.request(method, route.path.format(target="model"), headers={"X-Prime-Admin-Token": "guess"})
        assert response.status_code == 401, route.path
    assert api.app.state.engine_client.mock_calls == []
    assert api.get("/liveness").status_code == 200


def test_admin_routes_open_with_the_token_or_an_explicit_opt_out(client, monkeypatch):
    assert client(allow_unauthenticated_admin=True).post("/pause").status_code == 200
    monkeypatch.setenv("PRIME_RL_ADMIN_TOKEN", "secret")
    # The opt-out does not open a server that has a token.
    api = client(allow_unauthenticated_admin=True)
    assert api.post("/pause").status_code == 401
    assert api.post("/pause", headers={"X-Prime-Admin-Token": "secret"}).status_code == 200
