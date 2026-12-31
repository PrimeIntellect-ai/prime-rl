"""Node setup that each component does for itself: NICs, shared caches and the Mooncake store."""

import json
import os
import sys
import types
from pathlib import Path

import pytest

import prime_rl.components.engine as engine_module
import prime_rl.components.torchrun as torchrun
from prime_rl.configs.base import LAUNCH_FILE, dump_launch
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.mooncake import MooncakeMasterConfig
from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.inference import write_slurm_script
from prime_rl.utils import rdma, startup
from prime_rl.utils.startup import host_env
from prime_rl.utils.wiring import Wiring

MOONCAKE = {"type": "mooncake", "cpu": {"num_bytes": 1000}}


def _sysfs(root: Path, ports: dict[str, tuple[str, str]]) -> Path:
    """A fake /sys/class/infiniband: ``<hca>:<port>`` -> (link layer, state)."""
    for name, (link_layer, state) in ports.items():
        hca, port = name.split(":")
        port_dir = root / hca / "ports" / port
        port_dir.mkdir(parents=True)
        (port_dir / "link_layer").write_text(f"{link_layer}\n")
        (port_dir / "state").write_text(f"{state}\n")
    return root


def test_nccl_and_ucx_use_only_the_rdma_ports_they_can_open(tmp_path: Path, monkeypatch):
    ports = {
        "mlx5_0:1": ("InfiniBand", "4: ACTIVE"),
        "mlx5_1:1": ("InfiniBand", "1: DOWN"),
        "bond0:1": ("Ethernet", "4: ACTIVE"),
    }
    monkeypatch.setattr(rdma, "SYSFS_INFINIBAND", _sysfs(tmp_path / "ib", ports))
    assert host_env() == {"NCCL_IB_HCA": "mlx5_0,mlx5_1"}
    assert rdma.rdma_net_devices() == "mlx5_0:1"

    monkeypatch.setattr(rdma, "SYSFS_INFINIBAND", _sysfs(tmp_path / "roce", {"mlx5_0:1": ("Ethernet", "4: ACTIVE")}))
    assert host_env() == {}
    assert rdma.rdma_net_devices() == "mlx5_0:1"

    monkeypatch.setattr(rdma, "SYSFS_INFINIBAND", tmp_path / "none")
    assert host_env() == {}
    assert rdma.rdma_net_devices() == "all"


def test_engine_nodes_keep_autotune_files_per_node_on_shared_storage(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(engine_module.AUTOTUNE_CACHE_VAR, raising=False)
    wiring = Wiring({"engine": ["node-a", "node-b"]}, "engine", 1)
    env = engine_module.node_env(EngineConfig(), wiring, tmp_path)
    assert env == {engine_module.AUTOTUNE_CACHE_VAR: f"{tmp_path}/flashinfer-autotune/engine/node_1"}

    monkeypatch.setenv(engine_module.AUTOTUNE_CACHE_VAR, "/shared/autotune")
    env = engine_module.node_env(EngineConfig(), wiring, None)
    assert env == {engine_module.AUTOTUNE_CACHE_VAR: "/shared/autotune/engine/node_1"}

    local = Wiring({"engine": ["localhost"]}, "engine", 0)
    assert engine_module.node_env(EngineConfig(), local, tmp_path) == {}
    copies_weights = EngineConfig(vllm={"load_format": "modelexpress"})
    env = {"MX_INSTANT_TENSOR": "0", "MX_METADATA_PORT": "5855", "MX_WORKER_GRPC_PORT": "6855"}
    assert engine_module.node_env(copies_weights, local, tmp_path) == env


def test_engines_bind_gloo_and_ucx_to_their_node_nics(tmp_path: Path, monkeypatch):
    """P/D engines bind both. An expert-parallel engine needs gloo between nodes only if its group spans them."""
    monkeypatch.setattr(engine_module, "interface_of", lambda ip: "bond0")
    monkeypatch.setattr(engine_module, "rdma_net_devices", lambda: "mlx5_0:1,mlx5_1:1")
    config = InferenceConfig(deployment={"type": "disaggregated"}, slurm={}).components()["engine-decode"]
    env = engine_module.node_env(config, Wiring({"engine-decode": ["node-a"]}, "engine-decode", 0), tmp_path)
    assert env["GLOO_SOCKET_IFNAME"] == "bond0"
    assert env["UCX_NET_DEVICES"] == "mlx5_0:1,mlx5_1:1"

    for nodes, replicas, gloo in ((2, 1, "bond0"), (1, 2, None)):
        deployment = {"type": "multi_node", "num_nodes": nodes, "num_replicas": replicas}
        config = InferenceConfig(deployment=deployment, vllm={"enable_expert_parallel": True}, slurm={})
        wiring = Wiring({"engine": ["node-a", "node-b"]}, "engine", 1)
        env = engine_module.node_env(config.components()["engine"], wiring, tmp_path)
        assert env.get("GLOO_SOCKET_IFNAME") == gloo
        assert "UCX_NET_DEVICES" not in env


def test_modelexpress_uses_the_rdma_ports_ucx_can_open(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(engine_module, "rdma_net_devices", lambda: "mlx5_0:1")
    monkeypatch.setattr(torchrun, "rdma_net_devices", lambda: "mlx5_0:1")
    local = Wiring({"engine": ["localhost"]}, "engine", 0)
    for transport, devices in (("modelexpress", "mlx5_0:1"), ("filesystem", None)):
        engine = EngineConfig(weight_broadcast={"type": transport})
        assert engine_module.node_env(engine, local, tmp_path).get("UCX_NET_DEVICES") == devices
        for trainer in (TrainerConfig, SFTTrainerConfig):
            config = trainer(weight_broadcast={"type": transport})
            assert torchrun.trainer_defaults(config).get("UCX_NET_DEVICES") == devices


def test_a_process_takes_its_env_from_its_config_then_its_launcher_then_the_defaults(monkeypatch):
    monkeypatch.setattr(os, "environ", {"OMP_NUM_THREADS": "8", "UCX_TLS": "rc", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "5"})
    monkeypatch.setattr(startup, "set_proc_title", lambda title: None)
    monkeypatch.setattr(startup, "host_env", lambda: {"NCCL_IB_HCA": "mlx5_0", "VLLM_X": "host"})
    config = EngineConfig(env_vars={"VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "20"})
    startup.start_component("Engine", config, {"UCX_TLS": "all", "VLLM_X": "1"}, argv=["engine"])
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert os.environ["UCX_TLS"] == "rc"
    assert os.environ["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] == "20"
    assert (os.environ["PYTHONUNBUFFERED"], os.environ["NCCL_IB_HCA"], os.environ["VLLM_X"]) == ("1", "mlx5_0", "1")


def test_an_engine_sets_its_node_env_where_neither_its_launcher_nor_its_env_vars_do(monkeypatch):
    monkeypatch.setattr(engine_module, "start_component", lambda *args: None)
    monkeypatch.setitem(sys.modules, "prime_rl.inference.server", types.SimpleNamespace(setup_vllm_env=lambda c: None))
    autotune = engine_module.AUTOTUNE_CACHE_VAR
    node = {"GLOO_SOCKET_IFNAME": "bond0", "UCX_NET_DEVICES": "mlx5_0:1", autotune: "/shared/engine/node_1"}
    monkeypatch.setattr(engine_module, "node_env", lambda config, wiring, run_dir: dict(node))
    monkeypatch.setattr(startup, "_launcher_keys", frozenset({"GLOO_SOCKET_IFNAME", autotune}))
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth9")
    monkeypatch.setenv("UCX_NET_DEVICES", "all")
    monkeypatch.setenv(autotune, "/shared")
    engine_module.setup_engine_process(EngineConfig(env_vars={"UCX_NET_DEVICES": "all"}))
    assert (os.environ["GLOO_SOCKET_IFNAME"], os.environ["UCX_NET_DEVICES"]) == ("eth9", "all")
    # The base that the launcher set still gets a dir per node, so each autotune file keeps a single writer.
    assert os.environ[autotune] == "/shared/engine/node_1"

    monkeypatch.setattr(startup, "_launcher_keys", frozenset())
    engine_module.setup_engine_process(EngineConfig())
    assert (os.environ["GLOO_SOCKET_IFNAME"], os.environ["UCX_NET_DEVICES"]) == ("bond0", "mlx5_0:1")


def test_one_mooncake_master_serves_every_role_from_the_first_engine_node():
    deployment = {"type": "disaggregated", "decode_kv_cache_offload": {**MOONCAKE, "lease_ttl_s": 90}}
    config = InferenceConfig(deployment=deployment, slurm={}, kv_cache_offload=MOONCAKE)
    master = config.components()["mooncake"]
    assert isinstance(master, MooncakeMasterConfig) and master.lease_ttl_s == 90
    assert config.placement()["mooncake"].colocate == ["engine-prefill"]
    assert json.loads(dump_launch(config)[LAUNCH_FILE])["components"]["mooncake"]["role"] == "mooncake"
    assert "mooncake" not in InferenceConfig(deployment={"type": "disaggregated"}, slurm={}).components()


def test_an_engine_starts_its_per_rank_servers_as_rank_servers(monkeypatch):
    commands = []

    class Exited:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.args = command

        def poll(self):
            return 0

    config = EngineConfig()
    server = engine_module.RankServer(config, [0], {})
    monkeypatch.setattr(engine_module, "rank_servers", lambda config, wiring, gpus: [server])
    monkeypatch.setattr(engine_module, "get_physical_gpu_ids", lambda: [0])
    monkeypatch.setattr(engine_module, "stop_process_groups", lambda processes, timeout=None: None)
    monkeypatch.setattr(engine_module.subprocess, "Popen", Exited)
    assert engine_module.serve_per_rank(config) == 1
    [command] = commands
    assert command[1:4] == ["-m", "prime_rl.components.engine", engine_module.RANK_SERVER]


def test_rank_servers_skip_the_node_setup_of_their_engine(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_module, "rank_server", lambda config: calls.append("rank_server"))
    monkeypatch.setattr(engine_module, "engine", lambda config: calls.append("engine"))
    monkeypatch.setattr(sys, "argv", ["engine", engine_module.RANK_SERVER])
    engine_module.main()
    monkeypatch.setattr(sys, "argv", ["engine"])
    engine_module.main()
    assert calls == ["rank_server", "engine"]


def test_an_engine_that_stops_cleanly_exits_non_zero(monkeypatch):
    monkeypatch.setattr(engine_module, "setup_engine_process", lambda config: None)
    monkeypatch.setattr(engine_module, "serve", lambda config: None)

    with pytest.raises(SystemExit) as stop:
        engine_module.engine(EngineConfig())

    assert stop.value.code == 1


def test_the_slurm_job_leaves_node_setup_to_the_processes(tmp_path: Path):
    deployment = {"type": "disaggregated", "decode_kv_cache_offload": MOONCAKE}
    config = InferenceConfig(deployment=deployment, slurm={}, kv_cache_offload=MOONCAKE, output_dir=tmp_path)
    script = write_slurm_script(config).read_text()
    for setup in ("NCCL_IB_HCA", "UCX_NET_DEVICES", "GLOO_SOCKET_IFNAME", "AUTOTUNE_CACHE_DIR", "mooncake_client @"):
        assert setup not in script


@pytest.mark.parametrize(
    ("launcher_keys", "env_vars", "nic"),
    [
        (set(), {}, "mlx5_0:1"),
        ({"UCX_NET_DEVICES"}, {}, "set"),
        (set(), {"UCX_NET_DEVICES": "set"}, "set"),
    ],
    ids=["detected", "launcher", "env_vars"],
)
def test_a_rank_server_takes_its_nearest_nic_unless_its_launcher_or_config_sets_one(
    monkeypatch, launcher_keys: set[str], env_vars: dict[str, str], nic: str
):
    envs = []

    class Exited:
        def __init__(self, command, env, **kwargs):
            envs.append(env)
            self.args = command

        def poll(self):
            return 0

    config = InferenceConfig(deployment={"type": "disaggregated"}, slurm={}).components()["engine-prefill"]
    config = config.model_copy(update={"env_vars": env_vars})
    monkeypatch.setattr(startup, "_launcher_keys", frozenset(launcher_keys))
    monkeypatch.setenv("UCX_NET_DEVICES", "set")
    server = engine_module.RankServer(config, [0], {})
    monkeypatch.setattr(engine_module, "rank_servers", lambda config, wiring, gpus: [server])
    monkeypatch.setattr(engine_module, "get_physical_gpu_ids", lambda: [0])
    monkeypatch.setattr(engine_module, "stop_process_groups", lambda processes, timeout=None: None)
    monkeypatch.setattr(engine_module, "nic_env", lambda gpu: {"UCX_NET_DEVICES": "mlx5_0:1", "UCX_MAX_RMA_RAILS": "1"})
    monkeypatch.setattr(engine_module.subprocess, "Popen", Exited)
    engine_module.serve_per_rank(config)
    [env] = envs
    assert env["UCX_NET_DEVICES"] == nic
    assert env["UCX_MAX_RMA_RAILS"] == "1"


def test_the_master_of_an_inference_deployment_gets_its_env_vars():
    config = InferenceConfig(kv_cache_offload=MOONCAKE, env_vars={"HF_HOME": "/models"})
    assert config.components()["mooncake"].env_vars == {"HF_HOME": "/models"}
