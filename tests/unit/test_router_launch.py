import json
from pathlib import Path

import pytest

from prime_rl.components import router as router_module
from prime_rl.components.router import router_command
from prime_rl.configs.blocks.endpoints import EngineEndpoints, InferenceEndpoints
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.utils.config import cli
from prime_rl.utils.wiring import Wiring

TEMPLATES = Path(__file__).parents[2] / "src" / "prime_rl" / "templates"


def test_the_slurm_template_starts_the_router_from_its_config():
    """The SLURM template hands its nodes to the node agent, which runs ``router @ router.json``."""
    assert '{% include "_node_agent.sh.j2" %}' in (TEMPLATES / "job.sbatch.j2").read_text()
    assert type(InferenceConfig(slurm={}).components()["router"]).command == ["router"]


def test_router_command_runs_the_prl_router(monkeypatch):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RouterConfig(
        engines=[EngineEndpoints(component="engine", port=8100)],
        intra_node_data_parallel_size=4,
        prometheus_port=29000,
    )
    assert router_command(config, Wiring({"engine": ["w0", "w1"], "router": ["w0"]}, "router", 0)) == [
        "/opt/prl-router",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--intra-node-data-parallel-size",
        "4",
        "--prometheus-port",
        "29000",
        "--worker-urls",
        "http://w0:8100",
        "http://w1:8100",
    ]


def test_multi_node_router_takes_only_the_engine_urls_at_start(tmp_path, monkeypatch):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "inference": {"deployment": {"type": "disaggregated"}},
            "slurm": {},
        }
    )
    path = tmp_path / "router.json"
    path.write_text(config.components()["router"].model_dump_json())
    monkeypatch.setattr("sys.argv", ["router", "@", str(path)])
    hosts = {"engine-prefill": ["p"], "engine-decode": ["d"], "router": ["p"]}
    command = router_command(cli(RouterConfig), Wiring(hosts, "router", 0))
    prefill_urls = [f"http://p:{8100 + k}" for k in range(8)]
    decode_urls = [f"http://d:{8200 + k}" for k in range(8)]
    assert command[command.index("--prefill-urls") :] == [
        "--prefill-urls",
        *prefill_urls,
        "--decode-urls",
        *decode_urls,
    ]
    for flag, value in [("--host", "0.0.0.0"), ("--port", "8000")]:
        assert command[command.index(flag) + 1] == value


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


def test_a_router_binds_every_interface_unless_the_whole_run_is_on_its_machine(monkeypatch):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RouterConfig(host="127.0.0.1", engines=[EngineEndpoints(component="engine", port=8100)])
    remote = Wiring({"router": ["n0"], "engine": ["n1"]}, "router", 0)
    for wiring, host in [(Wiring(), "127.0.0.1"), (remote, "0.0.0.0")]:
        command = router_command(config, wiring)
        assert command[command.index("--host") + 1] == host


def test_the_router_of_an_inference_deployment_gets_its_env_vars():
    config = InferenceConfig(env_vars={"HTTPS_PROXY": "http://proxy"})
    assert config.components()["router"].env_vars == {"HTTPS_PROXY": "http://proxy"}


def test_a_run_on_one_machine_dials_the_address_its_servers_bind():
    """A server bound to one interface does not answer on loopback, so a run on one machine dials that address."""
    from prime_rl.components.engine import wire_engine
    from prime_rl.configs.base import Placement
    from prime_rl.configs.blocks.client import VLLMClientConfig
    from prime_rl.configs.components.engine import EngineConfig
    from prime_rl.orchestrator.clients import wire_inference_client

    inference = InferenceEndpoints(router_port=8000, router_host="10.0.0.5")
    local = Wiring.local({"engine": Placement(), "router": Placement()})
    assert wire_inference_client(VLLMClientConfig(), inference, local).base_url == "http://10.0.0.5:8000/v1"
    # On several machines, peers dial each node's host, and the engine binds every interface whatever it names.
    remote = Wiring({"engine": ["n0"], "router": ["n1"]}, "engine", 0)
    assert wire_inference_client(VLLMClientConfig(), inference, remote).base_url == "http://n1:8000/v1"
    engine = EngineConfig(server={"host": "127.0.0.1"})
    assert wire_engine(engine, remote).server.host == "0.0.0.0"
    assert wire_engine(engine, local).server.host == "127.0.0.1"


@pytest.mark.parametrize(("port", "prometheus_port"), [(8000, 29000), (9000, 30000), (50000, None)])
def test_router_metrics_port_follows_the_server_port(port: int, prometheus_port: int | None):
    config = InferenceConfig.model_validate({"server": {"port": port}})
    assert config.components()["router"].prometheus_port == prometheus_port


@pytest.mark.parametrize("gpus", [1, 4])
def test_elastic_router_has_one_address_per_rank(monkeypatch, gpus):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "deployment": {"type": "single_node", "num_train_gpus": gpus, "num_infer_gpus": gpus, "gpus_per_node": 8},
            "inference": {},
            "weight_broadcast": {"type": "modelexpress", "elastic": True},
        }
    )
    components = config.components()
    router = components["router"]
    assert components["trainer"].weight_broadcast.staging_mode == "IN_PLACE"
    assert components["trainer"].model.fusions.shard_fused_on_dim1 is (gpus > 1)
    assert components["engine"].vllm.data_parallel_size_local == gpus
    assert router.admin_token_use().sends == "PRIME_RL_ADMIN_TOKEN"
    command = router_command(router, Wiring({"engine": ["pool"], "router": ["router"]}, "router", 0))
    assert "--elastic" in command
    assert command[command.index("--worker-urls") + 1 :] == [f"http://pool:{8100 + k}" for k in range(gpus)]
