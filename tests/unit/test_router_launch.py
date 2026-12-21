from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from prime_rl.components import router as router_module
from prime_rl.components.router import router_command
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.utils.config import cli

TEMPLATES = Path(__file__).parents[2] / "src" / "prime_rl" / "templates"


def test_multi_node_launchers_start_the_router_from_its_config():
    env = Environment(loader=FileSystemLoader(TEMPLATES), keep_trailing_newline=True)
    script = env.get_template("_launch_router.sh.j2").render()
    assert 'uv run router @ "$CONFIG_DIR/router.json" $worker_args' in script


def test_router_command_runs_the_prl_router(monkeypatch):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RouterConfig(
        worker_urls=["http://w0:8100", "http://w1:8100"], intra_node_data_parallel_size=4, prometheus_port=29000
    )
    assert router_command(config) == [
        "/opt/prl-router",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--intra-node-data-parallel-size",
        "4",
        "--session-ttl-secs",
        "7200",
        "--pd-turn-retries",
        "2",
        "--threads",
        "0",
        "--prometheus-port",
        "29000",
        "--worker-urls",
        "http://w0:8100",
        "http://w1:8100",
    ]


@pytest.mark.parametrize(
    "urls",
    [{}, {"prefill_urls": ["http://p:1"]}, {"worker_urls": ["http://w:1"], "decode_urls": ["http://d:1"]}],
)
def test_router_command_rejects_incomplete_engine_urls(monkeypatch, urls: dict):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    with pytest.raises(ValueError):
        router_command(RouterConfig(**urls))


def test_multi_node_router_takes_only_the_engine_urls_at_start(tmp_path, monkeypatch):
    monkeypatch.setenv(router_module.ROUTER_BIN_VAR, "/opt/prl-router")
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "inference": {"deployment": {"type": "disaggregated"}, "router": {"pd_turn_retries": 0}},
            "slurm": {},
        }
    )
    path = tmp_path / "router.json"
    path.write_text(config.router_config().model_dump_json())
    flags = ["--prefill-urls", "http://p:8100", "http://p:8101", "--decode-urls", "http://d:8200"]
    monkeypatch.setattr("sys.argv", ["router", "@", str(path), *flags])
    command = router_command(cli(RouterConfig))

    assert command[command.index("--prefill-urls") :] == [
        "--prefill-urls",
        "http://p:8100",
        "http://p:8101",
        "--decode-urls",
        "http://d:8200",
    ]
    for flag, value in [("--host", "0.0.0.0"), ("--port", "8000"), ("--pd-turn-retries", "0")]:
        assert command[command.index(flag) + 1] == value


@pytest.mark.parametrize(("router", "exit_code"), [(["false"], 1), (["sleep", "60"], None)])
def test_inference_fails_when_its_router_exits(monkeypatch, tmp_path, router: list[str], exit_code: int | None):
    """``uv run inference`` exits non-zero when its router exits first, and stops the router when it shuts down."""
    import signal
    import subprocess
    import sys
    import threading
    import types

    from prime_rl.entrypoints import inference as inference_module

    stopped = threading.Event()
    router_failed = exit_code is not None

    def server(config):
        if router_failed:
            assert stopped.wait(10)

    previous = signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    monkeypatch.setitem(sys.modules, "prime_rl.inference.vllm.server", types.SimpleNamespace(server=server))
    monkeypatch.setattr(inference_module, "setup_engine_process", lambda config: None)
    started: list[subprocess.Popen] = []
    monkeypatch.setattr(
        inference_module, "start_router", lambda path, token_var: started.append(subprocess.Popen(router)) or started[0]
    )
    try:
        if router_failed:
            with pytest.raises(SystemExit) as exc:
                inference_module.inference_local(InferenceConfig(output_dir=tmp_path))
            assert exc.value.code == exit_code
        else:
            inference_module.inference_local(InferenceConfig(output_dir=tmp_path))
            assert started[0].poll() is not None
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.parametrize(("port", "prometheus_port"), [(8000, 29000), (9000, 30000), (50000, None)])
def test_router_metrics_port_follows_the_server_port(port: int, prometheus_port: int | None):
    config = InferenceConfig.model_validate({"server": {"port": port}})
    assert config.router_config().prometheus_port == prometheus_port
