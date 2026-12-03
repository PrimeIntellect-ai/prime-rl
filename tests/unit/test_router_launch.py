from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from prime_rl.components.router import router_command
from prime_rl.configs.components.router import RouterConfig, VllmRouterConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.utils.config import cli

TEMPLATES = Path(__file__).parents[2] / "src" / "prime_rl" / "templates"


def _render(router: VllmRouterConfig) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), keep_trailing_newline=True)
    return env.get_template("_launch_router.sh.j2").render(router=router)


def test_multi_node_launchers_start_the_router_from_its_config():
    assert 'uv run router @ "$CONFIG_DIR/router.json" $worker_args' in _render(VllmRouterConfig())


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
