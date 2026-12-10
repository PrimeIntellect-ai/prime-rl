import time
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, FileSystemLoader

from prime_rl.components import router as router_module
from prime_rl.components.router import llmd_commands, router_command, run_llmd, run_vllm_router
from prime_rl.configs.components.router import LlmdRouterConfig, RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.utils.config import cli

TEMPLATES = Path(__file__).parents[2] / "src" / "prime_rl" / "templates"


def test_multi_node_launchers_start_the_router_from_its_config():
    env = Environment(loader=FileSystemLoader(TEMPLATES), keep_trailing_newline=True)
    script = env.get_template("_launch_router.sh.j2").render()
    assert 'uv run router @ "$CONFIG_DIR/router.json" $worker_args' in script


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
    config = inference.router_config().model_copy(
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


def test_multi_node_router_takes_only_the_engine_urls_at_start(tmp_path, monkeypatch):
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "inference": {
                "deployment": {
                    "type": "disaggregated",
                    "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 300},
                },
                "router": {"type": "vllm-router", "policy": "consistent_hash"},
            },
            "slurm": {},
        }
    )
    path = tmp_path / "router.json"
    path.write_text(config.router_config().model_dump_json())
    flags = ["--prefill-urls", "http://p:8100", "http://p:8101", "--decode-urls", "http://d:8200"]
    monkeypatch.setattr("sys.argv", ["router", "@", str(path), *flags])
    command = router_command(cli(RouterConfig))

    assert command[command.index("--vllm-pd-disaggregation") :] == [
        "--vllm-pd-disaggregation",
        "--prefill",
        "http://p:8100",
        "--prefill",
        "http://p:8101",
        "--decode",
        "http://d:8200",
        "--pd-turn-retries",
        "2",
        "--pd-bidirectional-kv",
        "--pd-bidirectional-ttl-secs",
        "270",
    ]
    for flag, value in [("--host", "0.0.0.0"), ("--port", "8000"), ("--policy", "consistent_hash")]:
        assert command[command.index(flag) + 1] == value
    assert command[command.index("--prometheus-port") + 1] == "29000"


@pytest.mark.parametrize(("router", "router_failed"), [(["false"], True), (["sleep", "60"], False)])
def test_inference_fails_when_its_router_exits(monkeypatch, tmp_path, router: list[str], router_failed: bool):
    """``uv run inference`` exits non-zero when its router exits first or when the server returns, and stops the router."""
    import signal
    import subprocess
    import sys
    import threading
    import types

    from prime_rl.entrypoints import inference as inference_module

    stopped = threading.Event()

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
        with pytest.raises(SystemExit) as exc:
            inference_module.inference_local(InferenceConfig(output_dir=tmp_path))
        assert exc.value.code == 1
        assert started[0].poll() is not None
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_vllm_router_exits_143_on_sigterm_and_1_on_clean_exit(monkeypatch):
    import os
    import signal
    import threading

    cfg = RouterConfig(worker_urls=["http://127.0.0.1:1"])

    monkeypatch.setattr(router_module, "router_command", lambda config: ["true"])
    assert run_vllm_router(cfg) == 1

    monkeypatch.setattr(router_module, "router_command", lambda config: ["sleep", "60"])

    def _send_term() -> None:
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=_send_term, daemon=True)
    t.start()
    rc = run_vllm_router(cfg)
    t.join()
    assert rc == 128 + signal.SIGTERM


def test_engine_exits_nonzero_when_server_returns(monkeypatch):
    import sys
    import types

    from prime_rl.components import engine as engine_module
    from prime_rl.configs.components.engine import EngineConfig

    monkeypatch.setattr(engine_module, "setup_engine_process", lambda config: None)
    monkeypatch.setitem(
        sys.modules, "prime_rl.inference.vllm.server", types.SimpleNamespace(server=lambda config: None)
    )
    with pytest.raises(SystemExit) as exc:
        engine_module.engine(EngineConfig())
    assert exc.value.code == 1

    def exit_zero(_config):
        sys.exit(0)

    monkeypatch.setitem(sys.modules, "prime_rl.inference.vllm.server", types.SimpleNamespace(server=exit_zero))
    with pytest.raises(SystemExit) as exc:
        engine_module.engine(EngineConfig())
    assert exc.value.code == 1

    def exit_two(_config):
        sys.exit(2)

    monkeypatch.setitem(sys.modules, "prime_rl.inference.vllm.server", types.SimpleNamespace(server=exit_two))
    with pytest.raises(SystemExit) as exc:
        engine_module.engine(EngineConfig())
    assert exc.value.code == 2
