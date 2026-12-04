import signal
import sys
import threading
import types
from pathlib import Path

import pytest

import prime_rl.components.engine as engine_module
from prime_rl.components.engine import pd_sidecar_command, rank_servers
from prime_rl.components.router import router_command, with_engine_urls
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.engine.deployment import PDKVTransferConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.inference import write_slurm_script
from prime_rl.utils.config import cli
from prime_rl.utils.pathing import write_component_configs
from prime_rl.utils.wiring import Wiring


def _script(tmp_path: Path, prefill_vllm_overrides: dict) -> str:
    deployment = {"type": "disaggregated", "prefill_vllm_overrides": prefill_vllm_overrides}
    config = InferenceConfig(deployment=deployment, slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "engine.json", tmp_path / "logs", script_path)
    return script_path.read_text()


def test_a_one_node_multi_node_deployment_runs_its_engine_per_rank(tmp_path: Path):
    """``inference.json`` of a multi-node deployment holds only the engine fields, so every node, also the only one,
    runs it per rank with ``engine``."""
    config = InferenceConfig(deployment={"type": "multi_node", "num_nodes": 1}, slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "inference.json", tmp_path / "logs", script_path)
    script = script_path.read_text()
    assert "uv run engine @ $CONFIG_DIR/$ENGINE.json" in script
    assert "uv run inference" not in script


def test_prefill_keeps_breakable_cudagraphs_unless_it_runs_deepep_high_throughput():
    """vLLM cannot capture the DeepEP high-throughput dispatch in a breakable CUDA graph, so prefill turns them off
    for that backend (the default). With another backend it keeps them, and with them its prefill CUDA graphs."""

    def prefill_env(overrides: dict) -> dict[str, str]:
        deployment = {"type": "disaggregated", "prefill_vllm_overrides": overrides}
        return InferenceConfig(deployment=deployment, slurm={}).engine_config(role="prefill").env_vars

    assert prefill_env({})["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
    assert prefill_env({"all2all_backend": "deepep_high_throughput"})["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
    assert "VLLM_USE_BREAKABLE_CUDAGRAPH" not in prefill_env({"all2all_backend": "flashinfer_nvlink_one_sided"})


def test_pd_ranks_take_their_role_settings_from_the_engine_configs(tmp_path: Path):
    """``engine-<role>.json`` holds the role's vLLM settings and env vars. The sbatch script adds only what depends
    on the host, so the two cannot disagree."""
    script = _script(tmp_path, {"max_num_seqs": 7})
    for setting in ("all2all_backend", "cudagraph_mode", "max_num_seqs", "VLLM_USE_BREAKABLE_CUDAGRAPH"):
        assert setting not in script


@pytest.mark.parametrize(
    "deployment",
    [
        {"type": "multi_node", "num_nodes": 2},
        {"type": "disaggregated", "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 480}},
    ],
)
def test_slurm_ranks_serve_the_engine_configs_the_entrypoint_builds(tmp_path: Path, deployment: dict):
    """SLURM ranks run ``engine @ engine[-<role>].json``. Each file must parse back to the engine that
    ``InferenceConfig.engine_config`` builds."""
    config = InferenceConfig(
        deployment=deployment,
        slurm={},
        output_dir=tmp_path,
        kv_cache_offload={"type": "native", "cpu": {"num_bytes": 2**30}},
    )
    write_component_configs(tmp_path, config.components())
    engines = config.engine_configs()
    assert sorted(path.stem for path in tmp_path.glob("engine*.json")) == sorted(engines)
    for name, built in engines.items():
        parsed = cli(EngineConfig, args=["@", (tmp_path / f"{name}.json").as_posix()])
        assert parsed.model_dump() == built.model_dump()
        assert vars(parsed.to_namespace()) == vars(built.to_namespace())


@pytest.mark.parametrize("config_cls", [EngineConfig, InferenceConfig])
def test_unknown_keys_fail(config_cls: type):
    with pytest.raises(ValueError, match="backend_prot"):
        config_cls(backend_prot=8100)


def test_router_entrypoint_builds_pd_and_colocated_commands(tmp_path: Path):
    inference = InferenceConfig(
        vllm={"tensor_parallel_size": 1},
        router={"type": "vllm-router", "policy": "consistent_hash", "request_timeout_secs": 900, "pd_turn_retries": 3},
        deployment={"type": "disaggregated", "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 480}},
        slurm={},
    )
    router_json = tmp_path / "router.json"
    write_component_configs(tmp_path, {"router": inference.components()["router"]})
    parsed = cli(
        RouterConfig,
        args=[
            "@",
            router_json.as_posix(),
            "--prefill-urls",
            "http://p0:8100",
            "http://p1:8100",
            "--decode-urls",
            "http://d0:8200",
        ],
    )
    assert router_command(parsed) == [
        "vllm-router",
        "--policy",
        "consistent_hash",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--request-id-headers",
        "x-session-id",
        "--request-timeout-secs",
        "900",
        "--worker-startup-timeout-secs",
        "4200",
        "--worker-startup-check-interval",
        "1",
        "--prometheus-port",
        "29000",
        "--vllm-pd-disaggregation",
        "--prefill",
        "http://p0:8100",
        "--prefill",
        "http://p1:8100",
        "--decode",
        "http://d0:8200",
        "--pd-turn-retries",
        "3",
        "--pd-bidirectional-kv",
        "--pd-bidirectional-ttl-secs",
        "450",
    ]

    local = InferenceConfig(vllm={"data_parallel_size": 2}).components()["router"]
    cmd = router_command(with_engine_urls(local, Wiring()))
    assert cmd[cmd.index("--intra-node-data-parallel-size") + 1] == "2"
    assert cmd[cmd.index("--worker-urls") + 1 :] == ["http://localhost:8100"]
    assert cmd[cmd.index("--policy") + 1] == "sticky_least_loaded"
    assert cmd[cmd.index("--request-timeout-secs") + 1] == "14400"

    llmd = InferenceConfig(router={"type": "llm-d"}, deployment={"type": "multi_node"}, slurm={})
    assert llmd.components()["router"].router.type == "llm-d"


def test_a_group_spanning_nodes_runs_a_server_per_rank_rooted_on_its_first_node():
    """An expert parallel group over two nodes numbers its servers across them, and every server reaches the
    group's first node. A dense engine runs independent single-rank servers on the same GPU slices."""
    vllm = {"data_parallel_size": 16, "data_parallel_size_local": 8, "enable_expert_parallel": True}
    config = EngineConfig(server_per_rank=True, vllm=vllm)
    wiring = Wiring({"engine": ["node-0", "node-1"]}, "engine", 1)
    servers = rank_servers(config, wiring, list(range(8)))
    assert [server.config.server.port for server in servers] == [config.server.port + k for k in range(8)]
    assert [server.config.vllm.data_parallel_rank for server in servers] == list(range(8, 16))
    assert {server.config.vllm.data_parallel_address for server in servers} == {"node-0"}
    assert {server.config.vllm.data_parallel_size for server in servers} == {16}
    assert [server.env["CUDA_VISIBLE_DEVICES"] for server in servers] == [str(k) for k in range(8)]
    assert not any(server.config.server_per_rank for server in servers)

    dense = EngineConfig(server_per_rank=True, vllm={"data_parallel_size": 8, "data_parallel_size_local": 8})
    for server in rank_servers(dense, Wiring({"engine": ["node-0"]}, "engine", 0), list(range(8))):
        assert (server.config.vllm.data_parallel_size, server.config.vllm.data_parallel_rank) == (1, None)


def test_llmd_decode_engines_start_a_pd_sidecar_on_the_sidecar_port():
    def engines(router: str) -> dict:
        config = InferenceConfig(router={"type": router}, deployment={"type": "disaggregated"}, slurm={})
        return {role: config.engine_config(role=role) for role in ("prefill", "decode")}

    llmd = engines("llm-d")
    assert llmd["prefill"].pd_sidecar is None
    decode = llmd["decode"]
    assert decode.pd_sidecar.port_offset == 100
    cmd = pd_sidecar_command(decode)
    assert cmd[cmd.index("--port") + 1] == "8300"
    assert cmd[cmd.index("--vllm-port") + 1] == "8200"
    assert cmd[cmd.index("--data-parallel-size") + 1] == "1"
    assert all(engine.pd_sidecar is None for engine in engines("vllm-router").values())


def test_pd_sidecar_ports_must_not_overlap_the_decode_ranks():
    with pytest.raises(ValueError, match="decode_sidecar_port"):
        InferenceConfig(
            router={"type": "llm-d", "decode_sidecar_port": 8207}, deployment={"type": "disaggregated"}, slurm={}
        )


@pytest.mark.parametrize("expert_parallel", [False, True])
def test_pd_ranks_form_one_external_lb_group_only_with_expert_parallel(tmp_path: Path, expert_parallel: bool):
    """vLLM rejects external-LB data parallel ranks for a dense model, so P/D ranks join one external-LB group only
    when the user turns on expert parallelism. Otherwise each rank runs as an independent engine."""
    from prime_rl.configs.entrypoints.rl import RLConfig

    vllm = {"enable_expert_parallel": True} if expert_parallel else {}
    inference = InferenceConfig(deployment={"type": "disaggregated"}, vllm=vllm, slurm={}, output_dir=tmp_path)
    rl = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "inference": {"deployment": {"type": "disaggregated"}, "vllm": vllm},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "slurm": {},
            "output_dir": tmp_path,
        }
    )
    for components in (inference.components(), rl.components()):
        for key in ("engine-prefill", "engine-decode"):
            engine = components[key]
            assert engine.vllm.enable_expert_parallel is expert_parallel
            servers = rank_servers(engine, Wiring({key: ["node-0"]}, key, 0), list(range(8)))
            sizes = {server.config.vllm.data_parallel_size for server in servers}
            assert sizes == ({engine.vllm.data_parallel_size} if expert_parallel else {1})
            assert engine.vllm.data_parallel_size > 1


def test_pd_slurm_scripts_leave_the_sidecar_to_the_decode_engine(tmp_path: Path):
    config = InferenceConfig(
        router={"type": "llm-d"}, deployment={"type": "disaggregated"}, slurm={}, output_dir=tmp_path
    )
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "engine.json", tmp_path / "logs", script_path)
    script = script_path.read_text()
    assert "DECODE_SIDECAR_PORT" not in script
    assert "pd-sidecar --" not in script


@pytest.mark.parametrize(("sidecar", "exit_code"), [(["false"], 1), (["sleep", "60"], None)])
def test_engine_fails_when_its_pd_sidecar_exits(monkeypatch, sidecar: list[str], exit_code: int | None):
    """A sidecar that exits stops the engine with a non-zero exit; the engine stops its sidecar when it shuts down."""
    stopped = threading.Event()
    sidecar_failed = exit_code is not None

    def server(config):
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())
        if sidecar_failed:
            assert stopped.wait(10)

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setitem(sys.modules, "prime_rl.inference.vllm.server", types.SimpleNamespace(server=server))
    monkeypatch.setattr(engine_module, "setup_engine_process", lambda config: None)
    monkeypatch.setattr(engine_module, "pd_sidecar_command", lambda config: sidecar)
    config = EngineConfig(pd_sidecar={"port_offset": 100})
    try:
        if sidecar_failed:
            with pytest.raises(SystemExit) as exc:
                engine_module.engine(config)
            assert exc.value.code == exit_code
        else:
            engine_module.engine(config)
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_pd_servers_take_their_own_gpus_and_nixl_ports():
    vllm = {
        "data_parallel_size": 4,
        "data_parallel_size_local": 2,
        "tensor_parallel_size": 2,
        "enable_expert_parallel": True,
    }
    config = EngineConfig(server_per_rank=True, pd_kv_transfer=PDKVTransferConfig(), vllm=vllm)
    wiring = Wiring({"engine-prefill": ["node-0", "node-1"]}, "engine-prefill", 0)
    servers = rank_servers(config, wiring, [0, 1, 2, 3])
    assert [server.env["CUDA_VISIBLE_DEVICES"] for server in servers] == ["0,1", "2,3"]
    assert [server.env["VLLM_NIXL_SIDE_CHANNEL_PORT"] for server in servers] == ["5600", "5601"]
    assert [server.config.vllm.data_parallel_rank for server in servers] == [0, 1]
    # The group's first node reaches itself by its own address.
    assert {server.config.vllm.data_parallel_address for server in servers} == {wiring.own_ip}
