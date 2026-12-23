import json
import socket
import time
from pathlib import Path

import pytest
import yaml

from prime_rl.components import router as router_module
from prime_rl.components.router import llmd_commands, router_command, run_llmd, wire_router
from prime_rl.configs.components.router import LlmdRouterConfig, RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.utils.config import cli
from prime_rl.utils.wiring import Wiring

TEMPLATES = Path(__file__).parents[2] / "src" / "prime_rl" / "templates"


def test_multi_node_launchers_start_the_router_from_its_config():
    """Every multi-node template hands its nodes to the node agent, which runs ``router @ router.json``."""
    for name in ("multi_node_rl.sbatch.j2", "multi_node_sft.sbatch.j2", "inference.sbatch.j2"):
        assert '{% include "_node_agent.sh.j2" %}' in (TEMPLATES / name).read_text()
    assert type(InferenceConfig(slurm={}).components()["router"]).command == ["router"]


def test_llmd_router_runs_epp_and_envoy_from_its_config(tmp_path):
    config = RouterConfig(
        router=LlmdRouterConfig(scorers={"prefix-cache-scorer": 3.0}),
        port=8000,
        worker_urls=["http://localhost:8100", "http://127.0.0.1:8101"],
        prometheus_port=29000,
    )
    epp, envoy = llmd_commands(config, tmp_path)

    endpoints = yaml.safe_load((tmp_path / "endpoints.yaml").read_text())["endpoints"]
    assert [(e["name"], e["address"], e["port"]) for e in endpoints] == [
        ("backend-0", "127.0.0.1", "8100"),
        ("backend-1", "127.0.0.1", "8101"),
    ]
    picker = yaml.safe_load((tmp_path / "epp.yaml").read_text())
    assert picker["plugins"][0]["parameters"]["path"] == str(tmp_path / "endpoints.yaml")
    assert picker["schedulingProfiles"] == [
        {
            "name": "default",
            "plugins": [{"pluginRef": "prefix-cache-scorer", "weight": 3.0}, {"pluginRef": "max-score-picker"}],
        }
    ]
    listener = yaml.safe_load((tmp_path / "envoy.yaml").read_text())["static_resources"]["listeners"][0]
    assert listener["address"]["socket_address"]["port_value"] == 8000
    assert epp[0] == "epp" and epp[epp.index("--metrics-port") + 1] == "29000"
    assert envoy == ["envoy", "-c", str(tmp_path / "envoy.yaml")]


def test_llmd_pd_router_sends_decode_requests_to_the_sidecar(tmp_path):
    inference = InferenceConfig(
        router={"type": "llm-d", "decode_sidecar_port": 8300}, deployment={"type": "disaggregated"}, slurm={}
    )
    config = inference.components()["router"].model_copy(
        update={"prefill_urls": ["http://127.0.0.1:8100"], "decode_urls": ["http://127.0.0.1:8201"]}
    )
    llmd_commands(config, tmp_path)
    endpoints = yaml.safe_load((tmp_path / "endpoints.yaml").read_text())["endpoints"]
    assert [(e["name"], e["port"], e["labels"]["llm-d.ai/role"]) for e in endpoints] == [
        ("prefill-0", "8100", "prefill"),
        ("decode-0", "8301", "decode"),
    ]
    profiles = yaml.safe_load((tmp_path / "epp.yaml").read_text())["schedulingProfiles"]
    assert [profile["name"] for profile in profiles] == ["prefill", "decode"]

    with pytest.raises(ValueError, match="needs decode_port"):
        llmd_commands(config.model_copy(update={"decode_port": None}), tmp_path)


@pytest.mark.parametrize("exiting", [["false"], ["true"]])
def test_llmd_router_fails_when_epp_or_envoy_exits(monkeypatch, tmp_path, exiting):
    monkeypatch.setattr(router_module, "llmd_commands", lambda config, config_dir: [["sleep", "60"], exiting])
    start = time.monotonic()
    assert run_llmd(RouterConfig(router=LlmdRouterConfig(), worker_urls=["http://127.0.0.1:1"])) == 1
    assert time.monotonic() - start < 10


def test_pd_router_retries_turns_on_connection_errors():
    pd = RouterConfig(prefill_urls=["http://p:1"], decode_urls=["http://d:1"])
    command = router_command(pd)
    assert command[command.index("--pd-turn-retries") + 1] == "2"
    pd.router.pd_turn_retries = 0
    command = router_command(pd)
    assert command[command.index("--pd-turn-retries") + 1] == "0"
    # The regular (non-P/D) router does not take the flag.
    assert "--pd-turn-retries" not in router_command(RouterConfig(worker_urls=["http://w:1"]))


@pytest.mark.parametrize("image_token_id", [None, 42])
def test_multi_node_router_takes_only_the_engine_urls_at_start(tmp_path, monkeypatch, image_token_id):
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "inference": {
                "deployment": {
                    "type": "disaggregated",
                    "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 300, "image_token_id": image_token_id},
                },
                "router": {"type": "vllm-router", "policy": "consistent_hash"},
            },
            "slurm": {},
        }
    )
    path = tmp_path / "router.json"
    path.write_text(config.components()["router"].model_dump_json())
    monkeypatch.setattr("sys.argv", ["router", "@", str(path)])
    hosts = {"engine-prefill": ["p"], "engine-decode": ["d"], "router": ["p"]}
    config = wire_router(cli(RouterConfig), Wiring(hosts, "router", 0))
    command = router_command(config)
    prefill_urls = [f"http://p:{8100 + k}" for k in range(8)]
    decode_urls = [f"http://d:{8200 + k}" for k in range(8)]
    assert command[command.index("--prefill") + 1] == prefill_urls[0]

    assert command[command.index("--vllm-pd-disaggregation") :] == [
        "--vllm-pd-disaggregation",
        *[arg for url in prefill_urls for arg in ("--prefill", url)],
        *[arg for url in decode_urls for arg in ("--decode", url)],
        "--pd-turn-retries",
        "2",
        "--pd-bidirectional-kv",
        "--pd-bidirectional-ttl-secs",
        "270",
        *(["--pd-bidirectional-image-token-id", "42"] if image_token_id is not None else []),
    ]
    for flag, value in [("--host", "0.0.0.0"), ("--port", "8000"), ("--policy", "consistent_hash")]:
        assert command[command.index(flag) + 1] == value
    assert command[command.index("--prometheus-port") + 1] == "29000"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_local_inference_runs_its_launch_through_the_node_agent(monkeypatch, tmp_path, exit_code):
    """``uv run inference`` starts the engine and router from its launch files and exits with the run."""
    import contextlib
    import types

    from prime_rl.entrypoints import inference as inference_module

    started = []

    @contextlib.contextmanager
    def local_agent(config_dir):
        started.append(config_dir)
        yield types.SimpleNamespace(wait=lambda: exit_code)

    monkeypatch.setattr(inference_module, "local_agent", local_agent)
    config = InferenceConfig(output_dir=tmp_path)
    if exit_code:
        with pytest.raises(SystemExit) as exc:
            inference_module.inference_local(config)
        assert exc.value.code == exit_code
    else:
        inference_module.inference_local(config)
    launch = json.loads((started[0] / "launch.json").read_text())
    assert set(launch["components"]) == {"engine", "router"}
    assert started[0].resolve().parent.name == "attempt_1"


def test_a_router_binds_every_interface_unless_the_whole_run_is_on_its_machine():
    config = RouterConfig(host="127.0.0.1", worker_urls=["http://127.0.0.1:8100"])
    assert wire_router(config, Wiring()).host == "127.0.0.1"
    assert wire_router(config, Wiring({"router": ["n0"], "orchestrator": ["n1"]}, "router", 0)).host == "0.0.0.0"


def test_the_router_of_an_inference_deployment_gets_its_env_vars():
    config = InferenceConfig(env_vars={"HTTPS_PROXY": "http://proxy"})
    assert config.components()["router"].env_vars == {"HTTPS_PROXY": "http://proxy"}


def test_the_router_waits_for_the_name_of_an_engine_host_to_resolve(monkeypatch):
    lookups = []

    def getaddrinfo(host, port, family):
        lookups.append(host)
        if len(lookups) < 3:
            raise socket.gaierror("Name or service not known")
        return [(family, None, None, "", ("10.0.0.7", 0))]

    monkeypatch.setattr(router_module.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(router_module, "RESOLVE_INTERVAL_S", 0)
    config = RouterConfig(router=LlmdRouterConfig(), worker_urls=["http://engine-0.run:8100"])
    assert [endpoint["address"] for endpoint in router_module.llmd_endpoints(config)] == ["10.0.0.7"]
    assert lookups == ["engine-0.run"] * 3


def test_the_router_fails_when_an_engine_host_never_resolves(monkeypatch):
    def getaddrinfo(host, port, family):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(router_module.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(router_module, "RESOLVE_INTERVAL_S", 0)
    monkeypatch.setattr(router_module, "RESOLVE_TIMEOUT_S", 0)
    config = RouterConfig(router=LlmdRouterConfig(), worker_urls=["http://engine-0.run:8100"])
    with pytest.raises(ValueError, match="Cannot resolve the host of engine URL"):
        router_module.llmd_endpoints(config)


def test_a_run_on_one_machine_dials_the_address_its_servers_bind():
    """A server bound to one interface does not answer on loopback, so a run on one machine dials that address."""
    from prime_rl.components.engine import wire_engine
    from prime_rl.configs.base import Placement
    from prime_rl.configs.blocks.client import PolicyClientConfig
    from prime_rl.configs.blocks.endpoints import EngineEndpoints, InferenceEndpoints
    from prime_rl.configs.components.engine import EngineConfig
    from prime_rl.orchestrator.clients import wire_inference_client

    inference = InferenceEndpoints(
        router_port=8000,
        router_host="10.0.0.5",
        engines=[EngineEndpoints(component="engine", port=8100, host="10.0.0.5")],
    )
    local = Wiring.local({"engine": Placement(), "router": Placement()})
    client, _ = wire_inference_client(PolicyClientConfig(), None, inference, local)
    assert client.base_url == "http://10.0.0.5:8000/v1"
    assert client.admin_base_url == ["http://10.0.0.5:8100/v1"]
    # On several machines, peers dial each node's host, and the engine binds every interface whatever it names.
    remote = Wiring({"engine": ["n0"], "router": ["n1"]}, "engine", 0)
    client, _ = wire_inference_client(PolicyClientConfig(), None, inference, remote)
    assert client.base_url == "http://n1:8000/v1"
    assert client.admin_base_url == ["http://n0:8100/v1"]
    engine = EngineConfig(server={"host": "127.0.0.1"})
    assert wire_engine(engine, remote).server.host == "0.0.0.0"
    assert wire_engine(engine, local).server.host == "127.0.0.1"


def test_verified_image_router_binary(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from prime_rl import inline_router_build as build

    data = b"router fixture"
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(build, "SHA256", digest)
    monkeypatch.setattr(build, "SIZE", len(data))
    monkeypatch.setattr(build, "VOLUME", tmp_path)
    monkeypatch.setattr(build.tempfile, "tempdir", str(tmp_path))
    source = tmp_path / digest / "vllm-router"
    source.parent.mkdir()
    source.write_bytes(data)
    executable = Path(build.stage(tmp_path, []))
    assert executable.read_bytes() == data
    assert executable.stat().st_mode & 0o777 == 0o700
    app = FastAPI()
    build.install_route(app)
    with TestClient(app) as client:
        assert client.get(build.PATH).content == data
        assert client.get(build.PATH + "/other").status_code == 404
        assert client.get(build.PATH + "?path=other").content == data
        monkeypatch.setattr(build, "fetch", lambda engines, timeout: client.get(build.PATH).content)
        assert Path(build.stage(tmp_path / "empty", ["http://worker"])).read_bytes() == data
        source.write_bytes(b"unexpected build")
        with pytest.raises(RuntimeError, match="integrity check"):
            client.get(build.PATH)
    with pytest.raises(RuntimeError, match="integrity check"):
        build.stage(tmp_path, [])
    monkeypatch.setattr(build, "fetch", lambda engines, timeout: b"malformed")
    with pytest.raises(RuntimeError, match="integrity check"):
        build.stage(tmp_path / "empty", ["http://worker"])
