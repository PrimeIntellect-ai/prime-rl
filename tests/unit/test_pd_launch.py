import os
import signal
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

import prime_rl.components.engine as engine_module
from prime_rl.components.engine import pd_sidecar_command, rank_servers
from prime_rl.components.router import router_command, wire_router
from prime_rl.configs.base import dump_launch
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.engine.deployment import PDKVTransferConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.entrypoints.inference import inference, write_slurm_script
from prime_rl.entrypoints.launcher import launch as supervised
from prime_rl.entrypoints.rl import rl
from prime_rl.utils.config import cli
from prime_rl.utils.pathing import write_component_configs
from prime_rl.utils.wiring import Wiring

MULTI_NODE_RL: dict[str, Any] = {
    "deployment": {"type": "multi_node", "num_train_nodes": 2, "num_infer_nodes": 2},
    "inference": {},
    "trainer": {},
    "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
}


def _script(tmp_path: Path, prefill_vllm_overrides: dict) -> str:
    deployment = {"type": "disaggregated", "prefill_vllm_overrides": prefill_vllm_overrides}
    config = InferenceConfig(deployment=deployment, slurm={}, output_dir=tmp_path)
    return write_slurm_script(config).read_text()


def test_a_one_node_multi_node_deployment_runs_its_engine_per_rank(tmp_path: Path):
    """A multi-node deployment runs ``engine @ engine.json`` on every node, also the only one, which serves it
    per rank."""
    config = InferenceConfig(deployment={"type": "multi_node", "num_nodes": 1}, slurm={}, output_dir=tmp_path)
    script = write_slurm_script(config).read_text()
    assert "python -m prime_rl.entrypoints.node_agent" in script
    assert "uv run inference" not in script
    assert type(config.components()["engine"]).command == ["engine"]


@pytest.mark.parametrize(
    ("launch", "config"),
    [
        (inference, lambda: InferenceConfig(deployment={"type": "disaggregated"})),
        (rl, lambda: RLConfig(**MULTI_NODE_RL)),
        (supervised, lambda: SFTConfig(deployment={"type": "multi_node", "num_train_nodes": 2})),
    ],
)
def test_a_deployment_across_nodes_is_only_launched_with_slurm(launch, config):
    with pytest.raises(ValueError, match=r"spans nodes: add \[slurm\]"):
        launch(config())


def test_slurm_does_not_change_where_a_multi_node_run_places_its_components():
    without, with_slurm = (dump_launch(RLConfig(**MULTI_NODE_RL, **extra)) for extra in ({}, {"slurm": {}}))
    assert without["launch.json"] == with_slurm["launch.json"]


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
    assert isinstance(local, RouterConfig)
    cmd = router_command(wire_router(local, Wiring()))
    assert cmd[cmd.index("--intra-node-data-parallel-size") + 1] == "2"
    assert cmd[cmd.index("--worker-urls") + 1 :] == ["http://localhost:8100"]
    assert cmd[cmd.index("--policy") + 1] == "sticky_least_loaded"
    assert cmd[cmd.index("--request-timeout-secs") + 1] == "14400"

    llmd = InferenceConfig(router={"type": "llm-d"}, deployment={"type": "multi_node"}, slurm={})
    llmd_router = llmd.components()["router"]
    assert isinstance(llmd_router, RouterConfig)
    assert llmd_router.router.type == "llm-d"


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
            assert isinstance(engine, EngineConfig)
            assert engine.vllm.enable_expert_parallel is expert_parallel
            servers = rank_servers(engine, Wiring({key: ["node-0"]}, key, 0), list(range(8)))
            sizes = {server.config.vllm.data_parallel_size for server in servers}
            assert sizes == ({engine.vllm.data_parallel_size} if expert_parallel else {1})
            assert isinstance(engine.vllm.data_parallel_size, int) and engine.vllm.data_parallel_size > 1


def test_each_inference_replica_roots_its_expert_group_on_its_own_node(tmp_path: Path):
    """With 2 replicas of 1 node, each node runs an EP-8 group of its own, and the job reserves both nodes."""
    config = InferenceConfig(
        deployment={"type": "multi_node", "num_nodes": 1, "num_replicas": 2},
        vllm={"enable_expert_parallel": True},
        slurm={},
        output_dir=tmp_path,
    )
    hosts = {"engine": ["node-0", "node-1"]}
    engine = config.components()["engine"]
    assert isinstance(engine, EngineConfig)
    servers = rank_servers(engine, Wiring(hosts, "engine", 1), list(range(8)))
    assert [server.config.vllm.data_parallel_rank for server in servers] == list(range(8))
    assert "node-0" not in {server.config.vllm.data_parallel_address for server in servers}
    assert {server.config.vllm.data_parallel_size for server in servers} == {8}
    assert "#SBATCH --nodes=2\n" in write_slurm_script(config).read_text()


def test_an_expert_parallel_inference_engine_roots_its_group_on_the_first_node():
    """On 2 nodes, the second node serves ranks 8-15 of one 16-rank group, rooted on the first node."""
    config = InferenceConfig(
        deployment={"type": "multi_node", "num_nodes": 2}, vllm={"enable_expert_parallel": True}, slurm={}
    )
    hosts = {"engine": ["node-0", "node-1"]}
    engine = config.components()["engine"]
    assert isinstance(engine, EngineConfig)
    servers = rank_servers(engine, Wiring(hosts, "engine", 1), list(range(8)))
    assert [server.config.vllm.data_parallel_rank for server in servers] == list(range(8, 16))
    assert {server.config.vllm.data_parallel_address for server in servers} == {"node-0"}
    assert {server.config.vllm.data_parallel_size for server in servers} == {16}


def test_pd_slurm_scripts_leave_the_sidecar_to_the_decode_engine(tmp_path: Path):
    config = InferenceConfig(
        router={"type": "llm-d"}, deployment={"type": "disaggregated"}, slurm={}, output_dir=tmp_path
    )
    script = write_slurm_script(config).read_text()
    assert "DECODE_SIDECAR_PORT" not in script
    assert "pd-sidecar --" not in script


def slurm_script(entrypoint: str, output_dir: Path) -> str:
    if entrypoint == "inference":
        config = InferenceConfig(deployment={"type": "multi_node", "num_nodes": 2}, slurm={}, output_dir=output_dir)
        return write_slurm_script(config).read_text()
    from prime_rl.configs.entrypoints.rl import RLConfig
    from prime_rl.entrypoints.rl import write_slurm_script as write_rl_slurm_script

    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
            "inference": {},
            "slurm": {},
            "output_dir": output_dir,
        }
    )
    return write_rl_slurm_script(config).read_text()


RL_SOURCES = {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}}
SFT_ONLINE_EVAL = {"source": [{"name": "reverse-text", "env": {"taskset": {"id": "reverse-text"}}}]}


def job_script(entrypoint: str, deployment: dict, output_dir: Path) -> str:
    from prime_rl.entrypoints import launcher, rl

    if entrypoint == "inference":
        return write_slurm_script(InferenceConfig(deployment=deployment, slurm={}, output_dir=output_dir)).read_text()
    if entrypoint == "rl":
        config = RLConfig.model_validate(
            {
                "trainer": {},
                "orchestrator": RL_SOURCES,
                "inference": {},
                "deployment": deployment,
                "slurm": {},
                "output_dir": output_dir,
            }
        )
        return rl.write_slurm_script(config).read_text()
    config = SFTConfig.model_validate(
        {
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": deployment,
            "max_steps": 10,
            "slurm": {},
            "output_dir": output_dir,
        }
    )
    return launcher.write_slurm_script(config).read_text()


@pytest.mark.parametrize(
    ("entrypoint", "deployment", "nodes"),
    [
        ("inference", {"type": "single_node"}, 1),
        ("inference", {"type": "multi_node", "num_nodes": 3}, 3),
        ("inference", {"type": "disaggregated", "num_prefill_replicas": 2}, 3),
        ("rl", {"type": "single_node"}, 1),
        ("rl", {"type": "multi_node", "num_train_nodes": 2, "num_infer_nodes": 3}, 5),
        ("sft", {"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 1}, 1),
        ("sft", {"type": "multi_node", "num_train_nodes": 2, "num_infer_nodes": 2}, 4),
    ],
)
def test_every_entrypoint_writes_one_job_on_the_nodes_of_its_placement(
    tmp_path, monkeypatch, entrypoint, deployment, nodes
):
    """Every entrypoint renders the same template. The job reserves the nodes that the placement uses, so the node
    agents of every node agree with it, and only runs with a Prime run (rl, sft) start a run owner. A run on one
    node stays on localhost and skips the node cleanup, unless it serves clients outside the job (inference)."""
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    script = job_script(entrypoint, deployment, tmp_path)
    assert f"#SBATCH --nodes={nodes}\n" in script
    assert script.count("--node $SLURM_PROCID") == 1
    launch = "exec srun --wait=" if entrypoint == "inference" else "exec python -m prime_rl.entrypoints.run_owner"
    assert f"\n{launch}" in script
    assert ("INFER_URLS=" in script) == (entrypoint == "inference")
    local = nodes == 1 and entrypoint != "inference"
    assert ("--hosts localhost" in script) == local
    assert ("CLEANUP_SH" in script) == (not local)
    script_path = tmp_path / "job.sbatch"
    script_path.write_text(script)
    assert subprocess.run(["bash", "-n", str(script_path)]).returncode == 0


@pytest.mark.parametrize("entrypoint", ["inference", "rl"])
def test_slurm_scripts_pin_their_attempt_and_run_in_the_synced_env(tmp_path: Path, monkeypatch, entrypoint: str):
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    script = slurm_script(entrypoint, tmp_path)
    # Another job of the run may advance configs/latest; this job reads the attempt that its init step allocated.
    assert "configs/latest" not in script
    init = script.index(f"prepare-attempt {entrypoint} @")
    assert script.index("export PRL_ATTEMPT_FILE=") < init < script.index("export CONFIG_DIR=$(cat $PRL_ATTEMPT_FILE)")
    # A node-local env (UV_PROJECT_ENVIRONMENT) exists only after the sync, and runs every process.
    assert "source .venv/bin/activate" not in script
    assert script.index('source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"') > script.index("uv sync")
    if entrypoint == "inference":
        # An agent that dies tells no other: srun ends them once the longest stop grace has passed.
        assert "srun --wait=" in script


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


def test_mooncake_component_config_commands_and_validation(monkeypatch, tmp_path: Path):
    import json
    import socket
    import subprocess
    import sys

    from prime_rl.components.engine import engine
    from prime_rl.components.mooncake import (
        build_mooncake_client_cmd,
        build_mooncake_master_cmd,
        build_standalone_store_config,
        resolve_device_name,
    )
    from prime_rl.configs.base import Placement, dump_components
    from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig
    from prime_rl.configs.components.mooncake import MooncakeMasterConfig
    from prime_rl.configs.entrypoints.rl import RLConfig
    from prime_rl.entrypoints.mooncake import MooncakeMasterEntrypointConfig, resolve_mooncake_master_config
    from prime_rl.utils.process import wait_for_port

    # Disaggregated InferenceConfig and RLConfig emit a strict mooncake component with max(lease_ttl_s).
    pd_inf = InferenceConfig(
        kv_cache_offload={
            "type": "mooncake",
            "cpu": {"num_bytes": 1000},
            "disk": {"path": "/mnt/kv"},
            "lease_ttl_s": 45.5,
            "device_name": "mlx5_0",
        },
        deployment={
            "type": "disaggregated",
            "decode_kv_cache_offload": {
                "type": "mooncake",
                "cpu": {"num_bytes": 0},
                "lease_ttl_s": 60.0,
            },
        },
        slurm={},
    )
    assert pd_inf.components()["mooncake"] == MooncakeMasterConfig(lease_ttl_s=60.0, disk_path=Path("/mnt/kv"))
    assert pd_inf.placement()["mooncake"] == Placement(colocate=["engine-prefill"])
    master_cfg = pd_inf.mooncake_master_config()
    assert master_cfg is not None
    assert build_mooncake_master_cmd(master_cfg) == [
        "mooncake_master",
        "-rpc_port=50051",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        "-http_metadata_server_port=8080",
        "-default_kv_lease_ttl=60000",
        "-enable_offload=true",
        "-root_fs_dir=/mnt/kv",
    ]
    assert build_mooncake_master_cmd(MooncakeMasterConfig(lease_ttl_s=30.0)) == [
        "mooncake_master",
        "-rpc_port=50051",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        "-http_metadata_server_port=8080",
        "-default_kv_lease_ttl=30000",
    ]

    # RLConfig allows type = "mooncake" when slurm=None so Kubernetes compilers (dump_components) succeed.
    k8s_rl = RLConfig(
        output_dir=tmp_path / "k8s-rl",
        trainer={},
        orchestrator={},
        inference={"kv_cache_offload": {"type": "mooncake", "cpu": {"num_bytes": 1000}, "lease_ttl_s": 45.0}},
    )
    assert dump_components(k8s_rl)["mooncake"] == {"env_vars": {}, "lease_ttl_s": 45.0, "disk_path": None}
    assert k8s_rl.placement()["mooncake"] == Placement(colocate=["engine"])

    # Backwards-compatible entrypoints.mooncake wrapper resolves InferenceSection + --role-configs.
    pd_base = tmp_path / "inference-pd-base.json"
    pd_base.write_text(json.dumps({"deployment": {"type": "disaggregated"}}))
    prefill_role = tmp_path / "inference-prefill.json"
    prefill_role.write_text(
        json.dumps({"kv_cache_offload": {"type": "mooncake", "cpu": {"num_bytes": 1000}, "lease_ttl_s": 75.0}})
    )
    decode_role = tmp_path / "inference-decode.json"
    decode_role.write_text(json.dumps({"kv_cache_offload": None}))
    parsed_roles = cli(
        MooncakeMasterEntrypointConfig,
        args=["@", pd_base.as_posix(), "--role-configs", prefill_role.as_posix(), decode_role.as_posix()],
    )
    assert resolve_mooncake_master_config(parsed_roles) == MooncakeMasterConfig(lease_ttl_s=75.0, disk_path=None)

    # Strict EngineConfig JSON (with weight_broadcast, pd_kv_transfer, pd_sidecar) also resolves cleanly.
    from prime_rl.configs.components.engine import EngineConfig as StrictEngineConfig

    strict_prefill_path = tmp_path / "strict-prefill.json"
    strict_prefill_path.write_text(
        StrictEngineConfig(
            kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 512}, "lease_ttl_s": 80.0},
            pd_kv_transfer={},
        ).model_dump_json()
    )
    strict_decode_path = tmp_path / "strict-decode.json"
    strict_decode_path.write_text(
        StrictEngineConfig(
            kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 256}, "lease_ttl_s": 40.0},
            pd_kv_transfer={},
            pd_sidecar={"port_offset": 100},
        ).model_dump_json()
    )
    resolved_strict = resolve_mooncake_master_config(
        cli(
            MooncakeMasterEntrypointConfig,
            args=[
                "@",
                strict_prefill_path.as_posix(),
                "--role-configs",
                strict_prefill_path.as_posix(),
                strict_decode_path.as_posix(),
            ],
        )
    )
    assert resolved_strict == MooncakeMasterConfig(lease_ttl_s=80.0, disk_path=None)

    with pytest.raises(ValueError, match="No Mooncake"):
        resolve_mooncake_master_config(MooncakeMasterEntrypointConfig())

    offload = MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 4096}, disk={"path": "/mnt/kv"}, device_name="mlx5_0")
    assert build_mooncake_client_cmd(offload, local_ip="10.0.0.2", master_host="mc-master") == [
        "mooncake_client",
        "-host=10.0.0.2",
        "-port=50052",
        "-master_server_address=mc-master:50051",
        "-metadata_server=http://mc-master:8080/metadata",
        "-protocol=rdma",
        "-global_segment_size=4096",
        "-device_names=mlx5_0",
        "-enable_offload=true",
    ]
    assert build_standalone_store_config(offload, master_host="mc-master") == {
        "mode": "standalone-store",
        "global_segment_size": 0,
        "local_buffer_size": 4294967296,
        "protocol": "rdma",
        "device_name": "mlx5_0",
        "master_server_address": "mc-master:50051",
        "metadata_server": "http://mc-master:8080/metadata",
        "enable_offload": True,
    }

    # MOONCAKE_DEVICE_NAME env takes precedence over recipe device_name.
    monkeypatch.setenv("MOONCAKE_DEVICE_NAME", "mlx5_2,mlx5_3")
    assert resolve_device_name(offload) == "mlx5_2,mlx5_3"
    monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
    assert resolve_device_name(offload) == "mlx5_0"

    # wait_for_port handles ready, early process exit, and timeout.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        wait_for_port("127.0.0.1", srv.getsockname()[1], timeout=2.0, poll_interval=0.05)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        unused_port = probe.getsockname()[1]

    exited = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"])
    exited.wait(timeout=5)
    with pytest.raises(RuntimeError, match="exited with code 7"):
        wait_for_port("127.0.0.1", unused_port, timeout=5.0, poll_interval=0.05, process=exited, name="client")
    with pytest.raises(TimeoutError, match="Timed out"):
        wait_for_port("127.0.0.1", unused_port, timeout=0.1, poll_interval=0.02)

    # An engine started on its own has no master to join.
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("PRL_HOSTS", raising=False)
    with pytest.raises(RuntimeError, match="MOONCAKE_MASTER_HOST or MOONCAKE_CONFIG_PATH"):
        engine(EngineConfig(kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 1000}}))


def test_mooncake_numa_planning_and_hca_helpers(monkeypatch, tmp_path: Path):
    from prime_rl.components.mooncake import (
        CACHELIB_SLAB_SIZE,
        _discover_active_rdma_devices,
        _filter_nccl_ib_hca,
        _group_devices_by_numa,
        _parse_cpulist,
        _split_segment_bytes,
        plan_mooncake_clients,
    )
    from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig

    devices = [f"mlx5_{i}" for i in range(8)] + ["mlx5_8", "mlx5_bond_0"]
    assert _filter_nccl_ib_hca(devices, "=mlx5_0:1,mlx5_1:1,mlx5_bond_0") == ["mlx5_0", "mlx5_1", "mlx5_bond_0"]
    assert _filter_nccl_ib_hca(devices, "^mlx5_bond_0") == [f"mlx5_{i}" for i in range(9)]
    assert _filter_nccl_ib_hca(devices, "^=mlx5_bond_0,mlx5_8") == [f"mlx5_{i}" for i in range(8)]
    assert _filter_nccl_ib_hca(devices, "mlx5_0,mlx5_1") == ["mlx5_0", "mlx5_1"]

    assert _parse_cpulist("0-2, 5, 7-8") == {0, 1, 2, 5, 7, 8}

    gib4 = 4 * 1024**3
    assert _split_segment_bytes(gib4, 2) == [gib4 // 2, gib4 // 2]
    assert _split_segment_bytes(3 * CACHELIB_SLAB_SIZE, 2) == [2 * CACHELIB_SLAB_SIZE, CACHELIB_SLAB_SIZE]
    assert _split_segment_bytes(CACHELIB_SLAB_SIZE, 2) == [CACHELIB_SLAB_SIZE]

    sysfs_ib = tmp_path / "ib"
    for name, state, numa in [("mlx5_0", "4: ACTIVE", "0"), ("mlx5_4", "4: ACTIVE", "1"), ("mlx5_8", "1: DOWN", "0")]:
        port_dir = sysfs_ib / name / "ports" / "1"
        port_dir.mkdir(parents=True)
        (port_dir / "state").write_text(state)
        dev_dir = sysfs_ib / name / "device"
        dev_dir.mkdir(parents=True)
        (dev_dir / "numa_node").write_text(numa)

    monkeypatch.setenv("NCCL_IB_HCA", "mlx5_0,mlx5_4")
    discovered = _discover_active_rdma_devices(sysfs_ib=sysfs_ib, sysfs_verbs=tmp_path / "missing")
    assert discovered == ["mlx5_0", "mlx5_4"]
    numa_groups = _group_devices_by_numa(discovered, sysfs_ib=sysfs_ib)
    assert numa_groups == {0: ["mlx5_0"], 1: ["mlx5_4"]}

    offload = MooncakeKVCacheOffloadConfig(cpu={"num_bytes": gib4})
    all_8 = [f"mlx5_{i}" for i in range(8)]
    groups_2 = {0: all_8[:4], 1: all_8[4:]}

    plans, store_dev = plan_mooncake_clients(
        offload,
        device_name=",".join(all_8),
        mbind_ok=True,
        discovered_devices=all_8,
        device_numa_groups=groups_2,
        gpu_numa_nodes={0, 1},
    )
    assert plans == [(50052, ",".join(all_8), gib4, None)]
    assert store_dev == ",".join(all_8)

    plans_1gpu, store_dev_1gpu = plan_mooncake_clients(
        offload,
        device_name="",
        mbind_ok=False,
        discovered_devices=all_8,
        device_numa_groups=groups_2,
        gpu_numa_nodes={0},
    )
    assert plans_1gpu == [(50052, "mlx5_0,mlx5_1,mlx5_2,mlx5_3", gib4, 0)]
    assert store_dev_1gpu == ",".join(all_8)

    plans_8gpu, store_dev_8gpu = plan_mooncake_clients(
        offload,
        device_name=",".join(all_8),
        mbind_ok=False,
        discovered_devices=all_8,
        device_numa_groups=groups_2,
        gpu_numa_nodes={0, 1},
    )
    assert plans_8gpu == [
        (50052, "mlx5_0,mlx5_1,mlx5_2,mlx5_3", gib4 // 2, 0),
        (50053, "mlx5_4,mlx5_5,mlx5_6,mlx5_7", gib4 // 2, 1),
    ]
    assert store_dev_8gpu == ",".join(all_8)

    # One client per NUMA node beyond the ports that launch.json lists would leave a client unreachable.
    with pytest.raises(ValueError, match="at most 8 Mooncake clients"):
        plan_mooncake_clients(
            offload,
            device_name="",
            mbind_ok=False,
            discovered_devices=[f"mlx5_{i}" for i in range(9)],
            device_numa_groups={i: [f"mlx5_{i}"] for i in range(9)},
            gpu_numa_nodes=set(range(9)),
        )


def test_slurm_mooncake_master_is_a_launch_service_and_engines_join_it(tmp_path: Path, monkeypatch):
    """A SLURM job starts the Mooncake master from launch.json on the first engine node; each engine joins the store
    itself from PRL_HOSTS, so the job script has no Mooncake step."""
    import json

    from prime_rl.components.mooncake import MooncakeClientConfig, wired_master_host
    from prime_rl.configs.base import LaunchComponent
    from prime_rl.entrypoints.node_agent import node_map

    offload = {"type": "mooncake", "cpu": {"num_bytes": 2**30}}
    for deployment, engine_key in (
        ({"type": "multi_node", "num_nodes": 2}, "engine"),
        ({"type": "disaggregated"}, "engine-prefill"),
    ):
        dep_type = str(deployment["type"])
        config = InferenceConfig(
            deployment=deployment, slurm={}, output_dir=tmp_path / dep_type, kv_cache_offload=offload
        )
        script = write_slurm_script(config).read_text()
        assert "mooncake_client @" not in script and "mooncake @" not in script
        [launch_path] = (tmp_path / dep_type).glob("launcher/bundles/*/resolved/launch.json")
        launch = json.loads(launch_path.read_text())
        master = launch["components"]["mooncake"]
        assert (master["command"], master["kind"], master["colocate"]) == (["mooncake"], "service", [engine_key])
        nodes = node_map(
            {key: LaunchComponent.model_validate(component) for key, component in launch["components"].items()}, 2
        )
        assert nodes["mooncake"] == nodes[engine_key][:1]

    monkeypatch.setenv("PRL_HOSTS", json.dumps({"engine": ["n0", "n1"], "mooncake": ["n0"]}))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_NODE_RANK", "1")
    assert wired_master_host() == "n0"
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"engine": ["n0", "n1"]}))
    assert wired_master_host() is None

    write_component_configs(tmp_path, config.components())
    parsed = cli(
        MooncakeClientConfig,
        args=["@", (tmp_path / "engine-prefill.json").as_posix(), "--master-host", "mc-head", "--local-ip", "10.0.0.2"],
    )
    assert parsed.master_host == "mc-head"
    assert parsed.local_ip == "10.0.0.2"
    assert parsed.kv_cache_offload is not None
    assert parsed.kv_cache_offload.type == "mooncake"


def test_a_wired_engine_joins_the_mooncake_master_of_prl_hosts(monkeypatch):
    import json

    import prime_rl.components.mooncake as mooncake

    joined = []
    monkeypatch.setattr(mooncake, "setup_mooncake_client", lambda offload, **kwargs: joined.append(kwargs) or [])
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.setenv("PRL_HOSTS", json.dumps({"engine": ["n0", "n1"], "mooncake": ["n0"]}))
    monkeypatch.setenv("PRL_COMPONENT", "engine")
    monkeypatch.setenv("PRL_NODE_RANK", "1")
    monkeypatch.setenv("PRL_OWN_IP", "10.0.0.2")
    offload = mooncake.MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 4096})
    with mooncake.mooncake_client_context(offload):
        pass
    assert joined == [{"master_host": "n0", "local_ip": "10.0.0.2"}]

    # A launcher that already joined the node to the store (SLURM) points the engine at its config instead.
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", "/tmp/mooncake.json")
    with mooncake.mooncake_client_context(offload):
        pass
    assert len(joined) == 1


def test_a_local_run_starts_the_mooncake_master_and_its_engine_joins_it(monkeypatch):
    import prime_rl.components.mooncake as mooncake

    config = InferenceConfig(kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 4096}})
    assert "mooncake" in config.components()
    joined = []
    monkeypatch.setattr(mooncake, "setup_mooncake_client", lambda offload, **kwargs: joined.append(kwargs) or [])
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("VLLM_RPC_BASE_PATH", raising=False)
    for name, value in Wiring.local(config.placement()).env("engine").items():
        monkeypatch.setenv(name, value)
    with mooncake.mooncake_client_context(config.engine_configs()["engine"].kv_cache_offload):
        pass
    assert joined == [{"master_host": "localhost", "local_ip": "127.0.0.1"}]
    # A store on another machine must reach this engine's segment: the client picks a routable address.
    monkeypatch.setenv("MOONCAKE_MASTER_HOST", "store.example")
    with mooncake.mooncake_client_context(config.engine_configs()["engine"].kv_cache_offload):
        pass
    assert joined[-1] == {"master_host": "store.example", "local_ip": None}
    # The store's lookup socket goes to a dir of this engine's own, not to a path in /tmp that any run may hold.
    rpc_dir = Path(os.environ["VLLM_RPC_BASE_PATH"])
    assert rpc_dir.is_dir() and rpc_dir.name.startswith("vllm-rpc-")


def test_each_engine_writes_its_store_config_to_a_dir_of_its_own(monkeypatch):
    import json

    import prime_rl.components.mooncake as mooncake

    monkeypatch.setattr(mooncake, "wait_for_port", lambda *args, **kwargs: None)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    offload = mooncake.MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 0})
    paths = []
    for _ in range(2):
        assert mooncake.setup_mooncake_client(offload, master_host="mc-head") == []
        paths.append(Path(os.environ.pop("MOONCAKE_CONFIG_PATH")))
    assert paths[0].parent != paths[1].parent
    assert json.loads(paths[0].read_text())["master_server_address"] == "mc-head:50051"
