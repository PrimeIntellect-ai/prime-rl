import asyncio
import json
import time

import httpx
import jwt
import pytest
from prime_run_api.actions import ActionConflict, advance, enqueue
from prime_run_api.app import create_app
from prime_run_api.checkpoints import merge_checkpoints, record_object
from prime_run_api.state import RunState
from prime_run_api.supervisor import Supervisor

TOKEN = "t" * 48
ADMIN = {"X-Prime-Admin-Token": TOKEN}
READY = {"step": 25, "phase": "ready", "complete": True, "storage_url": "s3://bucket/run/step_25/", "size_bytes": 100}
PARTIAL = {
    "step": 25,
    "phase": "uploading",
    "complete": False,
    "transfer": {"direction": "upload", "bytes_transferred": 97, "bytes_total": 100},
}


class Store:
    def __init__(self):
        self.rows = {}
        self.calls = 0

    async def list(self):
        self.calls += 1
        return self.rows


@pytest.fixture
def state(tmp_path):
    state = RunState(tmp_path / "control.db", "run")
    state.update(state="running")
    yield state
    state.close()


def test_action_replay_after_restart(tmp_path):
    path = tmp_path / "control.db"
    first = RunState(path, "run")
    first.update(state="running")
    action = enqueue(first, "request1", {"type": "pause"})
    before = first.revision
    first.close()
    with pytest.raises(ValueError, match="different run"):
        RunState(path, "other")
    second = RunState(path, "run")
    assert second.revision > before
    assert enqueue(second, "request1", {"type": "pause"}) == action
    with pytest.raises(ActionConflict):
        enqueue(second, "request1", {"type": "checkpoint"})
    second.close()


async def test_checkpoint_marker_survives_trainer_exit(state):
    store = Store()
    supervisor = Supervisor(state, store, {})
    state.update(checkpoints=[READY | {"step": 20}, PARTIAL])
    store.rows = {25: READY}
    await supervisor.reconcile("running", True)
    assert state.data["checkpoints"] == [READY]
    assert state.data["state"] == "running"


async def test_dropped_trainer_during_transfer(state):
    store = Store()
    store.rows = {25: READY}
    supervisor = Supervisor(state, store, {"trainer": "http://trainer"})
    state.update(checkpoints=[PARTIAL])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
        await supervisor._tick(client)
    assert state.data["checkpoints"] == [READY]


async def test_http_authorization_and_revision(state):
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Supervisor(state, Store(), {}), TOKEN)), base_url="http://run"
    )
    assert (await client.get("/v1/status")).status_code == 401
    claims = {"aud": "prime-run-api", "scope": "read", "exp": int(time.time()) + 60, "sub": "run"}
    auth = {"Authorization": "Bearer " + jwt.encode(claims, TOKEN)}
    response = await client.get("/v1/status", headers=auth)
    assert response.json()["run_id"] == "run"
    assert (
        await client.get("/v1/status", headers=auth | {"If-None-Match": response.headers["etag"]})
    ).status_code == 304
    assert (await client.post("/v1/pause", headers=auth | {"Idempotency-Key": "key"})).status_code == 401
    other = {"Authorization": "Bearer " + jwt.encode(claims | {"sub": "other"}, TOKEN)}
    assert (await client.get("/v1/status", headers=other)).status_code == 403
    assert (await client.post("/v1/pause", headers=ADMIN | {"Idempotency-Key": "key"})).status_code == 202
    await client.aclose()


def test_only_trainer_commit_marker_counts():
    rows = {}
    for name in ("trainer/.metadata.uploading", "trainer/weights.metadata", "orchestrator/progress.pt", "trainer/a"):
        record_object(rows, "step_25/" + name, 30, "s3://bucket/run")
    assert merge_checkpoints(rows, [], True) == [
        {"step": 25, "complete": False, "phase": "failed", "size_bytes": 30, "transfer": None}
    ]
    record_object(rows, "step_25/trainer/.metadata", 70, "s3://bucket/run")
    assert merge_checkpoints(rows, [PARTIAL], False) == [READY]


async def test_pause_requires_both_components_and_durable_checkpoint(state):
    calls = []

    def accept(request):
        calls.append((request.url.host, json.loads(request.content)))
        return httpx.Response(202, json={"id": request.url.host, "state": "committed", "step": 25})

    targets = {"trainer": "http://trainer", "orchestrator": "http://orchestrator"}
    enqueue(state, "pause-1", {"type": "pause"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(accept)) as client:
        for _ in range(3):
            await advance(state, client, targets)
        assert state.data["state"] == "pausing"
        state.update(checkpoints=[READY])
        await advance(state, client, targets)
        assert state.data["state"] == "paused"
    assert calls == [("trainer", {"type": "pause"}), ("orchestrator", {"type": "pause", "step": 25})]


async def test_slow_consumers_skip_old_revisions(state):
    stream = state.events(state.revision)
    task = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    assert not task.done()
    state.update(checkpoints=[PARTIAL])
    assert await task == state.frame
    writes = state.db.total_changes
    for n in range(98, 101):
        state.update(checkpoints=[PARTIAL | {"transfer": {"bytes_transferred": n}}])
    assert state.db.total_changes == writes
    assert await anext(stream) == state.frame
    await stream.aclose()


async def test_reporter_cannot_confirm_upload_or_control_lifecycle(state):
    import hmac

    store = Store()
    supervisor = Supervisor(state, store, {})
    app = create_app(supervisor, TOKEN)
    reporter = {"X-Prime-Admin-Token": hmac.digest(TOKEN.encode(), b"progress", "sha256").hex()}
    event = {
        "component": "uploader",
        "stage": "uploading",
        "step": 25,
        "timestamp": time.time(),
        "current": 100,
        "total": 100,
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/v1/progress", headers=ADMIN, json=event)).status_code == 401
        assert (await client.put("/v1/lifecycle", headers=reporter, json={"state": "completed"})).status_code == 401
        assert (await client.post("/v1/progress", headers=reporter, json=event)).status_code == 204
        revision = state.revision
        await client.post("/v1/progress", headers=reporter, json=event | {"current": 97})
        assert state.revision == revision
        assert state.data["checkpoints"][0]["complete"] is False
        store.rows = {25: READY}
        await supervisor.reconcile("running", True)
        assert state.data["checkpoints"] == [READY]


async def test_model_download_reaches_stream_before_trainer_start(state):
    import hmac

    api = create_app(Supervisor(state, Store(), {}), TOKEN)
    reporter = {"X-Prime-Admin-Token": hmac.digest(TOKEN.encode(), b"progress", "sha256").hex()}
    event = {
        "component": "downloader",
        "stage": "model_download",
        "timestamp": time.time(),
        "current": 650,
        "total": 1000,
        "rate": 30,
    }
    stream = state.events(state.revision)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        response = await client.post("/v1/progress", headers=reporter, json=event)
        assert response.status_code == 204
        frame = await asyncio.wait_for(anext(stream), 1)
    assert json.loads(frame.split(b"data: ")[1])["activity"] == {"downloader:model_download:": event}
    await stream.aclose()
