import asyncio
import inspect
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from prime_rl.configs.blocks.client import PolicyClientConfig
from prime_rl.inference.dynamo import (
    DynamoAdminPlane,
    DynamoDiscoveryPending,
    parse_dynamo_workers,
)
from prime_rl.orchestrator.clients import AdminPlane, setup_admin_plane

MODEL = "Qwen/Qwen3-0.6B"


def dynamo_config() -> dict:
    return {"discovery_url": "http://worker:8001"}


def worker(
    instance_id: int,
    *,
    admin_base_url: str | None = None,
    model: str = MODEL,
    world_size: int = 1,
) -> dict:
    return {
        "instance_id": instance_id,
        "admin_base_url": admin_base_url or f"http://worker:{8200 + instance_id}",
        "world_size": world_size,
        "model": model,
    }


def snapshot(*workers: dict) -> dict:
    return {"protocol_version": 1, "workers": list(workers)}


def parsed(*workers: dict):
    return parse_dynamo_workers(snapshot(*workers), MODEL, expected_admin_host="worker")


def unbound_admin() -> DynamoAdminPlane:
    config = PolicyClientConfig(
        base_url="http://worker:8000/v1",
        skip_model_check=True,
        wait_for_ready_timeout=2,
        dynamo=dynamo_config(),
    )
    return DynamoAdminPlane(config, MODEL, poll_interval=0)


def admin_for(*workers: dict) -> DynamoAdminPlane:
    admin = unbound_admin()
    admin._workers = parsed(*workers)
    admin.clients = [AsyncMock() for _ in workers]
    return admin


def test_parse_dynamo_workers_filters_model_and_checks_admin_host():
    [discovered_worker] = parse_dynamo_workers(
        snapshot(
            worker(3),
            worker(1, model="other"),
        ),
        MODEL,
        expected_admin_host="worker",
    )

    assert discovered_worker.admin_base_url == "http://worker:8203"

    with pytest.raises(ValueError, match="does not match discovery host"):
        parse_dynamo_workers(
            snapshot(worker(1, admin_base_url="http://other-worker:8201")),
            MODEL,
            expected_admin_host="worker",
        )


def test_parse_dynamo_workers_orders_workers_by_instance_id():
    workers = parse_dynamo_workers(snapshot(worker(2), worker(1, world_size=4)), MODEL, expected_admin_host="worker")

    assert [(discovered.instance_id, discovered.world_size) for discovered in workers] == [(1, 4), (2, 1)]
    with pytest.raises(ValueError, match="duplicate worker instance ids"):
        parse_dynamo_workers(
            snapshot(worker(1), worker(1, admin_base_url="http://worker:8300")), MODEL, expected_admin_host="worker"
        )


@pytest.mark.parametrize(
    ("worker_update", "error", "match"),
    [
        ({"admin_base_url": None}, DynamoDiscoveryPending, "admin_base_url"),
        ({"world_size": 0}, ValueError, "positive world_size"),
    ],
)
def test_parse_dynamo_workers_validates_required_metadata(worker_update, error, match):
    payload = {**worker(1), **worker_update}
    with pytest.raises(error, match=match):
        parse_dynamo_workers(snapshot(payload), MODEL, expected_admin_host="worker")


def test_dynamo_admin_plane_factory_pins_two_identical_snapshots():
    discovered_worker = parsed(worker(1))
    discover = AsyncMock(side_effect=[discovered_worker, discovered_worker])
    admin = setup_admin_plane(
        PolicyClientConfig(
            base_url="http://worker:8000/v1",
            skip_model_check=True,
            wait_for_ready_timeout=2,
            dynamo=dynamo_config(),
        ),
        MODEL,
    )
    assert isinstance(admin, DynamoAdminPlane)
    assert admin._discovery_url == "http://worker:8001"
    admin._poll_interval = 0

    with (
        patch.object(admin, "_discover", discover),
        patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()),
        patch("prime_rl.inference.dynamo.maybe_check_has_model", new=AsyncMock()),
    ):
        asyncio.run(admin.wait_for_ready(MODEL))

    assert discover.await_count == 2
    assert str(admin.clients[0].base_url) == "http://worker:8201"
    asyncio.run(admin.aclose())


@pytest.mark.parametrize(("api_key", "authorization"), [("secret", "Bearer secret"), ("EMPTY", None)])
def test_dynamo_worker_client_propagates_admin_headers(monkeypatch, api_key, authorization):
    monkeypatch.setenv("DYNAMO_HEADER", "from-env")
    monkeypatch.setenv("DYNAMO_API_KEY", api_key)
    config = PolicyClientConfig(
        base_url="http://worker:8000/v1",
        headers={"X-Static": "static"},
        headers_from_env={"X-Environment": "DYNAMO_HEADER"},
        api_key_var="DYNAMO_API_KEY",
        dynamo=dynamo_config(),
    )
    admin = DynamoAdminPlane(config, MODEL)
    client = admin._make_worker_client(parsed(worker(1))[0])

    assert client.headers["X-Static"] == "static"
    assert client.headers["X-Environment"] == "from-env"
    assert client.headers.get("Authorization") == authorization

    asyncio.run(client.aclose())
    asyncio.run(admin.aclose())


def test_dynamo_admin_plane_derives_discovery_url_from_client_port():
    admin = setup_admin_plane(
        PolicyClientConfig(
            base_url="http://worker:8000/v1",
            dynamo={"enabled": True},
        ),
        MODEL,
    )

    assert isinstance(admin, DynamoAdminPlane)
    assert admin._discovery_url == "http://worker:8001"
    asyncio.run(admin.aclose())


def test_dynamo_admin_plane_can_be_disabled():
    admin = setup_admin_plane(
        PolicyClientConfig(
            base_url="http://worker:8000/v1",
            dynamo={"enabled": False},
        ),
        MODEL,
    )

    assert type(admin) is AdminPlane
    asyncio.run(admin.aclose())


def test_dynamo_discovery_url_derivation_requires_an_explicit_port():
    with pytest.raises(ValueError, match="Set dynamo.discovery_url"):
        setup_admin_plane(
            PolicyClientConfig(
                base_url="http://worker/v1",
                dynamo={"enabled": True},
            ),
            MODEL,
        )


def test_dynamo_admin_plane_rejects_confirmed_topology_drift():
    admin_url = "http://worker:8200"
    changed = parsed(worker(2, admin_base_url=admin_url))
    admin = admin_for(worker(1, admin_base_url=admin_url))

    with (
        patch.object(admin, "_discover", new=AsyncMock(side_effect=[changed, changed])),
        pytest.raises(RuntimeError, match="topology changed"),
    ):
        asyncio.run(admin.ensure_topology_current())

    asyncio.run(admin.aclose())


def test_dynamo_nccl_lifecycle_initializes_and_updates_weights(tmp_path):
    admin = admin_for(worker(3))

    with (
        patch.object(admin, "ensure_topology_current", new=AsyncMock()),
        patch.object(admin, "_collective_rpc", new=AsyncMock()) as collective_rpc,
        patch("prime_rl.inference.dynamo._admin_post", new=AsyncMock()) as post,
    ):
        with pytest.raises(ValueError, match="exactly one inference rank"):
            asyncio.run(admin.initialize_nccl(host="trainer", port=29501, timeout=10, inference_world_size=2))
        collective_rpc.assert_not_awaited()
        assert admin._nccl_initialization_state == "uninitialized"

        with pytest.raises(RuntimeError, match="ready NCCL initialization"):
            asyncio.run(admin.update_weights(tmp_path / "step_1", transport="nccl", step=1))

        asyncio.run(admin.initialize_nccl(host="trainer", port=29501, timeout=10, inference_world_size=1))
        asyncio.run(admin.update_weights(tmp_path / "step_1", transport="nccl", step=1))

    assert collective_rpc.await_args_list[0].kwargs["args"] == ["trainer", 29501, 0, 1, 10, "default"]
    assert collective_rpc.await_args_list[1].kwargs["args"] == [(tmp_path / "step_1").as_posix()]
    assert [call.args[1] for call in post.await_args_list] == ["/pause", "/resume"]
    assert admin._nccl_initialization_state == "ready"
    asyncio.run(admin.aclose())


def test_dynamo_delegates_non_nccl_weight_updates(tmp_path):
    admin = admin_for(worker(1))

    with (
        patch.object(admin, "ensure_topology_current", new=AsyncMock()) as ensure_topology,
        patch.object(AdminPlane, "update_weights", new=AsyncMock()) as update_weights,
    ):
        asyncio.run(admin.update_weights(tmp_path, transport="filesystem", step=1))

    ensure_topology.assert_awaited_once_with()
    update_weights.assert_awaited_once_with(tmp_path, transport="filesystem", step=1, on_paused=None)
    asyncio.run(admin.aclose())


def test_dynamo_nccl_initialization_failure_is_terminal():
    admin = admin_for(worker(1))

    with (
        patch.object(admin, "ensure_topology_current", new=AsyncMock()),
        patch.object(admin, "_collective_rpc", new=AsyncMock(side_effect=ValueError("unexpected"))),
        pytest.raises(RuntimeError, match="must restart"),
    ):
        asyncio.run(admin.initialize_nccl(host="trainer", port=29501, timeout=10, inference_world_size=1))

    assert admin._nccl_initialization_state == "terminal"
    asyncio.run(admin.aclose())


def test_dynamo_nccl_update_failure_stays_paused_and_terminal(tmp_path):
    admin = admin_for(worker(1))
    admin._nccl_initialization_state = "ready"

    with (
        patch.object(admin, "ensure_topology_current", new=AsyncMock()),
        patch("prime_rl.inference.dynamo._admin_post", new=AsyncMock()) as post,
        patch.object(admin, "_collective_rpc", new=AsyncMock(side_effect=RuntimeError("failed"))),
        pytest.raises(RuntimeError, match="engines remain paused"),
    ):
        asyncio.run(admin.update_weights(tmp_path / "step_1", transport="nccl", step=1))

    assert [call.args[1] for call in post.await_args_list] == ["/pause"]
    assert admin._nccl_initialization_state == "terminal"
    asyncio.run(admin.aclose())


def test_dynamo_nccl_rejects_multiple_workers():
    admin = admin_for(worker(1), worker(2))

    with (
        patch.object(admin, "_collective_rpc", new=AsyncMock()) as collective_rpc,
        pytest.raises(ValueError, match="exactly one inference worker"),
    ):
        asyncio.run(admin.initialize_nccl(host="trainer", port=29501, timeout=10, inference_world_size=1))

    collective_rpc.assert_not_awaited()
    assert admin._nccl_initialization_state == "uninitialized"
    asyncio.run(admin.aclose())


class FakeEngine:
    """Admin client of one Dynamo worker; records its admin calls into a shared log.

    Like the ModelExpress worker extension, it keeps its client across repeated ``init_broadcaster`` calls of the same
    session and cannot install a version without one."""

    def __init__(self, url: str, log: list, world_size: int = 1, fail_install: bool = False):
        self.base_url = httpx.URL(url)
        self.log = log
        self.world_size = world_size
        self.fail_install = fail_install
        self.closed = False
        self.client_id: str | None = None
        self.inits = 0

    def restart(self):
        self.client_id = None

    async def post(self, path, *, json=None, **kwargs):
        call = json["method"] if json and "method" in json else path
        self.log.append((self.base_url.port, call, json.get("args") if json else None))
        request = httpx.Request("POST", self.base_url.join(path))
        if call == "init_broadcaster" and self.client_id != json["args"][3]:
            self.client_id = json["args"][3]
            self.inits += 1
        if call == "update_weights_from_modelexpress" and (self.fail_install or self.client_id is None):
            return httpx.Response(500, request=request)
        return httpx.Response(200, request=request, json={"results": [None] * self.world_size})

    async def aclose(self):
        self.closed = True


def modelexpress_admin(log: list, *workers: dict, failing: set[int] = frozenset()):
    """A Dynamo admin plane whose discovery reports ``workers`` until the test changes ``discovered``."""
    admin = unbound_admin()
    discovered = list(workers)
    engines = {
        8200 + raw["instance_id"]: FakeEngine(
            f"http://worker:{8200 + raw['instance_id']}", log, raw["world_size"], raw["instance_id"] in failing
        )
        for raw in workers
    }

    def make_worker_client(dynamo_worker):
        port = httpx.URL(dynamo_worker.admin_base_url).port
        return engines.setdefault(port, FakeEngine(dynamo_worker.admin_base_url, log, dynamo_worker.world_size))

    admin._discover = AsyncMock(side_effect=lambda: parsed(*discovered))
    admin._make_worker_client = make_worker_client
    return admin, discovered, engines


def initialize(admin):
    asyncio.run(admin.initialize_modelexpress("trainer", 8001, 60, staging_buffer_bytes=None, staging_buffers_count=1))


def update(admin, step: int):
    asyncio.run(admin.update_modelexpress_weights(version_uid=f"v{step}", step=step))


def test_dynamo_modelexpress_initializes_every_worker_alike_and_updates_all_of_them():
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    log = []
    admin, _, engines = modelexpress_admin(log, worker(2), worker(1, world_size=2))

    with patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()):
        initialize(admin)
        init_args = {port: args for port, call, args in log if call == "init_broadcaster"}
        log.clear()
        update(admin, 1)

    # Each worker names itself, so every worker gets the same arguments whatever its size.
    session_id = admin._modelexpress.session_id
    assert init_args == {
        8201: ["trainer", 8001, 60, session_id, None, 1],
        8202: ["trainer", 8001, 60, session_id, None, 1],
    }
    inspect.signature(ModelExpressWeightUpdateWorker.init_broadcaster).bind(None, *init_args[8201])
    # Every update re-sends the same initialization, which the engines' running clients absorb. Every worker
    # pauses before any installs, and resumes only after all installed.
    assert [call for _, call, _ in log] == (
        ["init_broadcaster"] * 2 + ["/pause"] * 2 + ["update_weights_from_modelexpress"] * 2 + ["/resume"] * 2
    )
    assert {port: args for port, call, args in log if call == "init_broadcaster"} == init_args
    assert [engine.inits for engine in engines.values()] == [1, 1]
    asyncio.run(admin.aclose())


def test_dynamo_modelexpress_updates_follow_workers_that_join_and_leave():
    log = []
    admin, discovered, engines = modelexpress_admin(log, worker(1), worker(2))

    with patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()):
        initialize(admin)
        discovered[:] = [worker(2), worker(3)]
        log.clear()
        update(admin, 1)

    assert {port for port, call, _ in log if call == "update_weights_from_modelexpress"} == {8202, 8203}
    assert all(port != 8201 for port, _, _ in log)
    assert engines[8201].closed
    assert {port: engine.inits for port, engine in engines.items()} == {8201: 1, 8202: 1, 8203: 1}
    assert [engine.base_url.port for engine in admin.clients] == [8202, 8203]
    asyncio.run(admin.aclose())


def test_dynamo_modelexpress_reinitializes_an_engine_that_restarted_behind_the_same_worker():
    log = []
    admin, _, engines = modelexpress_admin(log, worker(1), worker(2))

    with patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()):
        initialize(admin)
        update(admin, 1)
        engines[8201].restart()
        update(admin, 2)

    assert {port: engine.inits for port, engine in engines.items()} == {8201: 2, 8202: 1}
    assert {port for port, call, args in log if call == "update_weights_from_modelexpress" and args == ["v2"]} == {
        8201,
        8202,
    }
    asyncio.run(admin.aclose())


def test_dynamo_modelexpress_install_failure_keeps_workers_paused():
    log = []
    admin, _, _ = modelexpress_admin(log, worker(1), worker(2), failing={2})

    with patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()):
        initialize(admin)
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(admin.update_modelexpress_weights(version_uid="v1", step=1))

    assert "/resume" not in [call for _, call, _ in log]
    asyncio.run(admin.aclose())


class FakePullingEngine(FakeEngine):
    """A Dynamo worker whose ModelExpress worker extension a puller in the orchestrator drives."""

    def __init__(self, url: str, log: list, world_size: int = 1, fail_install: bool = False):
        super().__init__(url, log, world_size, fail_install)
        self.installed: str | None = None
        self.mesh: str | None = None
        self.label = "default"

    def restart(self):
        super().restart()
        self.installed = self.mesh = None
        self.label = "default"

    async def get(self, path, **kwargs):
        assert path == "/weight_info"
        return httpx.Response(
            200, request=httpx.Request("GET", self.base_url.join(path)), json={"weight_version": self.label}
        )

    async def post(self, path, *, json=None, **kwargs):
        if path == "/update_weight_version":
            self.label = json["new_version"]
        response = await super().post(path, json=json, **kwargs)
        method, args = (json["method"], json["args"]) if json and "method" in json else (None, None)
        results = {
            "modelexpress_can_stage_live": lambda: str(args[0] == self.mesh),
            "modelexpress_stage_status": lambda: "staged",
            "modelexpress_served": lambda: self.installed,
        }
        if method == "modelexpress_apply":
            assert self.client_id is not None, "installs need an initialized client"
            self.installed, self.mesh = args
        if method in results:
            return httpx.Response(200, request=response.request, json={"results": [results[method]()]})
        return response


def test_dynamo_workers_pull_through_pullers_in_the_orchestrator():
    from types import SimpleNamespace

    from modelexpress_rl import WeightVersionState

    from prime_rl.inference.vllm.weight_pull import PullConfig

    log = []
    admin, discovered, engines = modelexpress_admin(log)
    engines.update({port: FakePullingEngine(f"http://worker:{port}", log) for port in (8201, 8202)})
    discovered[:] = [worker(1), worker(2)]
    v0 = SimpleNamespace(
        version_id="uid-0",
        version_number=0,
        created_at_unix_ms=10,
        state=WeightVersionState.READY,
        trainer_mesh_id="mesh",
        trainer_mesh_generation=1,
    )
    control = SimpleNamespace(list_weight_versions=lambda model_name: [v0])
    config = PullConfig(
        host="mx", port=8001, model_name="m@run", staging_buffer_bytes=None, staging_buffers_count=1, timeout=60
    )

    async def until(condition, timeout=10.0):
        async with asyncio.timeout(timeout):
            while not await condition():
                await asyncio.sleep(0.01)

    async def scenario():
        pullers = asyncio.create_task(admin.run_pullers(config, interval=0.01))

        async def all_serve_v0():
            return await admin.served_versions() == [0, 0]

        await until(all_serve_v0)
        # Each worker installed v0 cold, in a pause of its own, with the run's model name
        assert [args[6] for _, call, args in log if call == "init_broadcaster"] == ["m@run", "m@run"]
        assert {engine.installed for engine in engines.values()} == {"uid-0"}
        # Each worker labels the tokens it samples from then on with the step it installed
        assert {engine.label for engine in engines.values()} == {"0"}

        # A worker leaves: its puller goes with it
        discovered[:] = [worker(2)]

        async def one_left():
            return len(admin._pullers) == 1

        await until(one_left)
        assert await admin.served_versions() == [0]

        # The other worker's engine restarts behind the same identity: it installs v0 afresh
        engines[8202].restart()

        async def reinstalled():
            return engines[8202].installed == "uid-0"

        await until(reinstalled)
        assert engines[8202].inits == 2
        pullers.cancel()

    with (
        patch("prime_rl.inference.dynamo.check_health", new=AsyncMock()),
        patch("prime_rl.inference.vllm.weight_pull.ModelExpressControlClient.connect", return_value=control),
    ):
        asyncio.run(scenario())
    asyncio.run(admin.aclose())
