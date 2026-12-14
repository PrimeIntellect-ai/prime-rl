import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prime_rl.configs.base import dump_resolved_config
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.control.app import _progress_frames, create_app
from prime_rl.control.controller import Controller, validate_update
from prime_rl.control.server import require_admin_token
from prime_rl.utils.admin_token import admin_token_digest


@pytest.fixture
def run():
    """A stand-in orchestrator: the controller reads and replaces its config."""
    run = SimpleNamespace(config=OrchestratorConfig(batch_size=64), revision=0)
    run.controller = Controller(
        requires_step=True,
        read_config=lambda: (run.revision, run.config),
        check_config=lambda raw: validate_update(run.config, raw),
    )
    run.client = TestClient(create_app(run.controller))
    return run


def update_request(config: OrchestratorConfig, **values) -> dict:
    return {"type": "update_config", "config": dump_resolved_config(config) | values}


@pytest.mark.parametrize("action_type", ["pause", "checkpoint"])
def test_step_action_request(run, action_type):
    response = run.client.post("/v1/actions", json={"type": action_type, "step": 3})

    assert response.status_code == 202, response.text
    assert {key: response.json()[key] for key in ("type", "state", "step")} == {
        "type": action_type,
        "state": "pending",
        "step": 3,
    }


def test_update_config_applied(run):
    response = run.client.post("/v1/actions", json=update_request(run.config, batch_size=128))
    assert response.status_code == 202
    action_id = response.json()["id"]

    def apply(config, changes):
        run.config, run.revision = config, run.revision + 1

    run.controller.apply_update(5, apply)

    assert run.client.get(f"/v1/actions/{action_id}").json()["state"] == "applied"
    snapshot = run.client.get("/v1/config").json()
    assert snapshot["revision"] == 1
    assert snapshot["config"]["batch_size"] == 128


@pytest.mark.parametrize(
    ("values", "frozen", "invalid"),
    [
        ({"seq_len": 4096}, ["seq_len"], False),
        ({"dispatch_per_minute": 60}, ["dispatch_per_minute"], False),
        ({"batch_size": 0}, [], True),
    ],
    ids=["frozen", "frozen_not_applied_live", "invalid"],
)
def test_update_config_rejected(run, values, frozen, invalid):
    response = run.client.post("/v1/actions", json=update_request(run.config, **values))

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["frozen"] == frozen
    assert bool(detail["errors"]) == invalid


def test_update_config_conflicts_with_queued_update(run):
    run.client.post("/v1/actions", json=update_request(run.config, max_staleness=2))

    response = run.client.post("/v1/actions", json=update_request(run.config, batch_size=128))

    assert response.status_code == 409


def test_checkpoints(tmp_path):
    (tmp_path / "step_10" / "trainer").mkdir(parents=True)
    (tmp_path / "step_10" / "trainer" / ".metadata").touch()
    (tmp_path / "step_2" / "trainer").mkdir(parents=True)
    (tmp_path / "weights").mkdir()
    client = TestClient(create_app(Controller(requires_step=False), ckpt_dir=tmp_path))

    assert client.get("/v1/checkpoints").json() == {
        "checkpoints": [
            {"step": 2, "complete": False, "phase": "saving", "storage_url": None, "transfer": None},
            {"step": 10, "complete": True, "phase": "on_disk", "storage_url": None, "transfer": None},
        ]
    }
    assert TestClient(create_app(Controller(requires_step=False))).get("/v1/checkpoints").status_code == 404


def test_checkpoints_with_remote(tmp_path):
    import json
    import time

    import obstore
    from obstore.store import LocalStore

    from prime_rl.trainer.ckpt_sync import PROGRESS_FILE

    local = tmp_path / "local"
    remote_dir = tmp_path / "remote"
    local.mkdir()
    remote_dir.mkdir()
    remote = LocalStore(remote_dir)

    # Step 5: pruned from disk, committed in remote.
    obstore.put(remote, "step_5/trainer/.metadata", b"ok")
    # Step 10: on disk with local .metadata, actively uploading with live progress.
    (local / "step_10" / "trainer").mkdir(parents=True)
    (local / "step_10" / "trainer" / ".metadata").touch()
    obstore.put(remote, "step_10/trainer/__0_0.distcp", b"partial")
    (local / PROGRESS_FILE).write_text(
        json.dumps(
            {
                "step": 10,
                "direction": "upload",
                "bytes_transferred": 500,
                "bytes_total": 1000,
                "rate_bytes_per_sec": 250,
                "eta_seconds": 2,
                "updated_at": time.time(),
            }
        )
    )

    client = TestClient(
        create_app(
            Controller(requires_step=False),
            ckpt_dir=local,
            remote=remote,
            remote_dir="s3://bucket/vol1/runs/r1/checkpoints",
        )
    )

    assert client.get("/v1/checkpoints").json() == {
        "checkpoints": [
            {
                "step": 5,
                "complete": True,
                "phase": "ready",
                "storage_url": "s3://bucket/vol1/runs/r1/checkpoints/step_5/",
                "transfer": None,
            },
            {
                "step": 10,
                "complete": False,
                "phase": "uploading",
                "storage_url": None,
                "transfer": {
                    "direction": "upload",
                    "bytes_transferred": 500,
                    "bytes_total": 1000,
                    "rate_bytes_per_sec": 250,
                    "eta_seconds": 2,
                },
            },
        ]
    }


def test_checkpoints_with_remote_downloading_and_upload_commit_race(tmp_path):
    import json
    import time

    import obstore
    from obstore.store import LocalStore

    from prime_rl.trainer.ckpt_sync import PROGRESS_FILE

    local = tmp_path / "local"
    remote_dir = tmp_path / "remote"
    local.mkdir()
    remote_dir.mkdir()
    remote = LocalStore(remote_dir)

    # Step 5 is already committed in remote and is being pulled on resume.
    obstore.put(remote, "step_5/trainer/.metadata", b"ok")
    (local / PROGRESS_FILE).write_text(
        json.dumps(
            {
                "step": 5,
                "direction": "download",
                "bytes_transferred": 400,
                "bytes_total": 1000,
                "rate_bytes_per_sec": 200,
                "eta_seconds": 3,
                "updated_at": time.time(),
            }
        )
    )

    client = TestClient(
        create_app(
            Controller(requires_step=False),
            ckpt_dir=local,
            remote=remote,
            remote_dir="s3://bucket/vol1/runs/r1/checkpoints",
        )
    )

    assert client.get("/v1/checkpoints").json() == {
        "checkpoints": [
            {
                "step": 5,
                "complete": True,
                "phase": "downloading",
                "storage_url": "s3://bucket/vol1/runs/r1/checkpoints/step_5/",
                "transfer": {
                    "direction": "download",
                    "bytes_transferred": 400,
                    "bytes_total": 1000,
                    "rate_bytes_per_sec": 200,
                    "eta_seconds": 3,
                },
            }
        ]
    }

    # If .metadata is already committed while an upload progress file has not been cleared yet, report ready.
    (local / PROGRESS_FILE).write_text(
        json.dumps(
            {
                "step": 5,
                "direction": "upload",
                "bytes_transferred": 1000,
                "bytes_total": 1000,
                "rate_bytes_per_sec": 500,
                "eta_seconds": 0,
                "updated_at": time.time(),
            }
        )
    )
    assert client.get("/v1/checkpoints").json() == {
        "checkpoints": [
            {
                "step": 5,
                "complete": True,
                "phase": "ready",
                "storage_url": "s3://bucket/vol1/runs/r1/checkpoints/step_5/",
                "transfer": None,
            }
        ]
    }

    # Stale download progress expires and falls back to ready without transfer.
    (local / PROGRESS_FILE).write_text(
        json.dumps(
            {
                "step": 5,
                "direction": "download",
                "bytes_transferred": 400,
                "bytes_total": 1000,
                "rate_bytes_per_sec": 200,
                "eta_seconds": 3,
                "updated_at": time.time() - 120,
            }
        )
    )
    assert client.get("/v1/checkpoints").json() == {
        "checkpoints": [
            {
                "step": 5,
                "complete": True,
                "phase": "ready",
                "storage_url": "s3://bucket/vol1/runs/r1/checkpoints/step_5/",
                "transfer": None,
            }
        ]
    }


@pytest.mark.parametrize("rel_path", ["src/prime_rl/trainer/rl/train.py", "src/prime_rl/trainer/train.py"])
def test_trainer_starts_control_server_before_prefetch(rel_path):
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[3] / rel_path).read_text()
    tree = ast.parse(source)
    train_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train")

    calls: dict[tuple[str, str], int] = {}
    for node in ast.walk(train_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        ):
            key = (node.func.value.id, node.func.attr)
            calls[key] = min(calls.get(key, node.lineno), node.lineno)

    assert calls[("control_server", "start")] < calls[("ckpt_manager", "prefetch")]
    assert calls[("control_server", "start")] < calls[("ckpt_manager", "load")]


@pytest.mark.parametrize("variable", ["PRIME_RL_ADMIN_TOKEN", "PRIME_RL_ADMIN_TOKEN_SHA256"])
def test_control_api_requires_the_admin_token(run, monkeypatch, variable):
    monkeypatch.setenv(variable, "secret" if variable == "PRIME_RL_ADMIN_TOKEN" else admin_token_digest("secret"))
    app = create_app(run.controller)
    require_admin_token(app, "PRIME_RL_ADMIN_TOKEN")
    client = TestClient(app)

    for headers in ({}, {"X-Prime-Admin-Token": "wrong"}, {"Authorization": "Bearer secret"}):
        assert client.get("/v1/config", headers=headers).status_code == 401
        assert client.get("/v1/progress", headers=headers).status_code == 401
        assert client.post("/v1/actions", headers=headers, json={"type": "pause"}).status_code == 401
    assert client.get("/v1/config", headers={"X-Prime-Admin-Token": "secret"}).status_code == 200


def test_progress_replays_latest_batch_and_eval_counts(run):
    progress = run.controller.progress
    progress.report("collecting", step=1, batch=(0, 128))
    progress.report(
        "collecting",
        step=1,
        batch=(2, 128),
        evaluations=[("bench", 0, 108, 500)],
        inflight_train=3,
        inflight_eval=195,
    )

    async def read_first():
        async with aclosing(_progress_frames(progress)) as stream:
            return json.loads(await anext(stream))

    expected = {
        "phase": "collecting",
        "step": 1,
        "train": {"current": 2, "total": 128, "inflight": 3},
        "evalInflight": 195,
        "evaluations": [{"name": "bench", "step": 0, "current": 108, "total": 500}],
    }
    assert asyncio.run(read_first()) == expected
    assert asyncio.run(read_first()) == expected


def test_progress_clears_finished_transfer(run, monkeypatch, tmp_path):
    monkeypatch.setattr("prime_rl.control.app.COUNTER_INTERVAL", 0)
    progress = run.controller.progress
    progress.report("training", step=11)
    transfer = {"step": 10, "direction": "upload", "bytes_transferred": 80, "bytes_total": 100}
    samples = iter([transfer, transfer, None])
    monkeypatch.setattr("prime_rl.control.app.read_sync_progress", lambda path: next(samples))

    async def read_frames():
        async with aclosing(_progress_frames(progress, tmp_path)) as stream:
            return [await anext(stream) for _ in range(3)]

    first, keepalive, finished = asyncio.run(read_frames())
    assert first.endswith(b"\n")
    assert json.loads(first) == {"phase": "training", "step": 11, "transfer": transfer}
    assert keepalive == b"\n"
    assert json.loads(finished) == {"phase": "training", "step": 11}


def test_progress_wakes_subscribers_across_threads(run):
    progress = run.controller.progress

    async def read_frames():
        async with aclosing(_progress_frames(progress)) as first, aclosing(_progress_frames(progress)) as second:
            await anext(first)
            await anext(second)
            async with asyncio.timeout(1):
                pending = asyncio.gather(anext(first), anext(second))
                await asyncio.to_thread(progress.report, "training", step=2)
                return await pending

    assert [json.loads(frame) for frame in asyncio.run(read_frames())] == [{"phase": "training", "step": 2}] * 2


def test_slow_progress_reader_gets_latest_step(run):
    progress = run.controller.progress

    async def read_frames():
        async with aclosing(_progress_frames(progress)) as stream:
            await anext(stream)
            for step in range(100):
                progress.report("training", step=step)
            return await anext(stream)

    assert json.loads(asyncio.run(read_frames())) == {"phase": "training", "step": 99}


def test_phase_changes_reuse_transfer_sample(run, monkeypatch, tmp_path):
    from unittest.mock import Mock

    read = Mock(return_value={"step": 10, "bytes_transferred": 80})
    monkeypatch.setattr("prime_rl.control.app.read_sync_progress", read)
    monkeypatch.setattr("prime_rl.control.app.COUNTER_INTERVAL", 3600)
    progress = run.controller.progress

    async def read_frames():
        async with aclosing(_progress_frames(progress, tmp_path)) as stream:
            await anext(stream)
            progress.report("training", step=11)
            return json.loads(await anext(stream))

    assert asyncio.run(read_frames()) == {"phase": "training", "step": 11, "transfer": read.return_value}
    read.assert_called_once_with(tmp_path)


def test_disconnect_removes_progress_waiter(run):
    progress = run.controller.progress

    async def disconnect():
        async with aclosing(_progress_frames(progress)) as stream:
            await anext(stream)
            pending = asyncio.create_task(anext(stream))
            asyncio.get_running_loop().call_soon(pending.cancel)
            with pytest.raises(asyncio.CancelledError):
                await pending

    asyncio.run(disconnect())
    # A disconnected viewer must never be notified on its closed event loop.
    progress.report("training", step=1)
