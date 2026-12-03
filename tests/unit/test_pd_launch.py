import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from prime_rl.configs.inference import InferenceConfig, MooncakeKVCacheOffloadConfig
from prime_rl.configs.mooncake import MooncakeMasterEntrypointConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.router import RouterEntrypointConfig
from prime_rl.entrypoints.inference import apply_multi_node_dp_env, inference_local, write_slurm_script
from prime_rl.entrypoints.mooncake import (
    build_mooncake_client_cmd,
    build_mooncake_master_cmd,
    build_standalone_store_config,
    resolve_device_name,
)
from prime_rl.entrypoints.rl import rl
from prime_rl.entrypoints.router import router_command
from prime_rl.utils.config import cli
from prime_rl.utils.process import wait_for_port

BREAKABLE_OFF = "export VLLM_USE_BREAKABLE_CUDAGRAPH=0"


def _script(tmp_path: Path, prefill_vllm_overrides: dict) -> str:
    deployment = {"type": "disaggregated", "prefill_vllm_overrides": prefill_vllm_overrides}
    config = InferenceConfig(deployment=deployment, slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "inference.json", tmp_path / "logs", script_path)
    return script_path.read_text()


def test_prefill_keeps_breakable_cudagraphs_unless_it_runs_deepep_high_throughput(tmp_path):
    """vLLM cannot capture the DeepEP high-throughput dispatch in a breakable CUDA graph, so prefill turns them off
    for that backend (the default). With another backend it keeps them, and with them its prefill CUDA graphs."""
    assert BREAKABLE_OFF in _script(tmp_path, {})
    assert BREAKABLE_OFF in _script(tmp_path, {"all2all_backend": "deepep_high_throughput"})
    assert BREAKABLE_OFF not in _script(tmp_path, {"all2all_backend": "flashinfer_nvlink_one_sided"})


def test_router_entrypoint_builds_pd_and_colocated_commands(tmp_path: Path):
    pd_config = tmp_path / "inference-pd.json"
    pd_config.write_text(
        json.dumps(
            {
                "vllm": {"tensor_parallel_size": 1, "data_parallel_size": 8, "data_parallel_size_local": 8},
                "router": {
                    "type": "vllm-router",
                    "policy": "consistent_hash",
                    "request_timeout_secs": 900,
                    "pd_turn_retries": 3,
                },
                "deployment": {
                    "type": "disaggregated",
                    "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 480},
                },
                "use_pd_kv_transfer": True,
            }
        )
    )
    parsed = cli(
        RouterEntrypointConfig,
        args=[
            "@",
            pd_config.as_posix(),
            "--server.host",
            "0.0.0.0",
            "--server.port",
            "8000",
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
        "--vllm-pd-disaggregation",
        "--prefill",
        "http://p0:8100",
        "--prefill",
        "http://p1:8100",
        "--decode",
        "http://d0:8200",
        "--intra-node-data-parallel-size",
        "8",
        "--pd-turn-retries",
        "3",
        "--pd-bidirectional-kv",
        "--pd-bidirectional-ttl-secs",
        "450",
    ]

    dp1 = RouterEntrypointConfig(
        router=None,
        vllm={"tensor_parallel_size": 8, "data_parallel_size": 1, "data_parallel_size_local": 1},
        prefill_urls=["http://p0:8100"],
        decode_urls=["http://d0:8200"],
    )
    cmd = router_command(dp1)
    assert "--intra-node-data-parallel-size" not in cmd
    assert cmd[cmd.index("--policy") + 1] == "sticky_least_loaded"
    assert cmd[cmd.index("--request-timeout-secs") + 1] == "14400"

    with pytest.raises(ValueError, match="llm-d"):
        router_command(
            RouterEntrypointConfig(
                router={"type": "llm-d"},
                prefill_urls=["http://p0:8100"],
                decode_urls=["http://d0:8200"],
            )
        )


def test_apply_multi_node_dp_env_sets_hybrid_lb_rank_and_head(monkeypatch):
    monkeypatch.setenv("PRL_DP_BIND_HOST", "10.0.0.7")
    monkeypatch.setenv("PRL_DP_HEAD_HOST", "run-decode-0-0.run.ns.svc.cluster.local")

    monkeypatch.setenv("PRL_DP_NODE_RANK", "0")
    head_cfg = InferenceConfig(vllm={"data_parallel_size": 32, "data_parallel_size_local": 8, "api_server_count": 8})
    apply_multi_node_dp_env(head_cfg)
    assert head_cfg.to_namespace().data_parallel_start_rank == 0
    assert head_cfg.to_namespace().data_parallel_address == "10.0.0.7"

    monkeypatch.setenv("PRL_DP_NODE_RANK", "3")
    peer_cfg = InferenceConfig(vllm={"data_parallel_size": 32, "data_parallel_size_local": 8, "api_server_count": 8})
    apply_multi_node_dp_env(peer_cfg)
    assert peer_cfg.to_namespace().data_parallel_start_rank == 24
    assert peer_cfg.to_namespace().data_parallel_address == "run-decode-0-0.run.ns.svc.cluster.local"

    single_node = InferenceConfig(vllm={"data_parallel_size": 8, "data_parallel_size_local": 8, "api_server_count": 8})
    apply_multi_node_dp_env(single_node)
    assert not hasattr(single_node.to_namespace(), "data_parallel_start_rank")


def test_mooncake_entrypoint_commands_and_config(tmp_path: Path):
    pd_config = tmp_path / "inference-pd.json"
    pd_config.write_text(
        json.dumps(
            {
                "kv_cache_offload": {
                    "type": "mooncake",
                    "cpu": {"num_bytes": 1000},
                    "disk": {"path": "/mnt/kv"},
                    "lease_ttl_s": 45.5,
                    "device_name": "mlx5_0",
                },
                "deployment": {
                    "type": "disaggregated",
                    "decode_kv_cache_offload": {
                        "type": "mooncake",
                        "cpu": {"num_bytes": 0},
                        "lease_ttl_s": 60.0,
                    },
                },
            }
        )
    )
    parsed = cli(MooncakeMasterEntrypointConfig, args=["@", pd_config.as_posix()])
    assert build_mooncake_master_cmd(parsed) == [
        "mooncake_master",
        "-rpc_port=50051",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        "-http_metadata_server_port=8080",
        "-default_kv_lease_ttl=60000",
        "-enable_offload=true",
        "-root_fs_dir=/mnt/kv",
    ]

    colocated = MooncakeMasterEntrypointConfig(
        kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 2048}, "lease_ttl_s": 30.0}
    )
    assert build_mooncake_master_cmd(colocated) == [
        "mooncake_master",
        "-rpc_port=50051",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        "-http_metadata_server_port=8080",
        "-default_kv_lease_ttl=30000",
    ]

    # Disaggregated PrimeRuns resolve offload into inference-prefill.json / inference-decode.json.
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
        args=[
            "@",
            pd_base.as_posix(),
            "--role-configs",
            prefill_role.as_posix(),
            decode_role.as_posix(),
        ],
    )
    assert build_mooncake_master_cmd(parsed_roles) == [
        "mooncake_master",
        "-rpc_port=50051",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        "-http_metadata_server_port=8080",
        "-default_kv_lease_ttl=75000",
    ]

    with pytest.raises(ValueError, match="No Mooncake"):
        build_mooncake_master_cmd(MooncakeMasterEntrypointConfig())

    with pytest.raises(ValueError, match="same path"):
        build_mooncake_master_cmd(
            MooncakeMasterEntrypointConfig(
                deployment={
                    "type": "disaggregated",
                    "prefill_kv_cache_offload": {
                        "type": "mooncake",
                        "cpu": {"num_bytes": 1000},
                        "disk": {"path": "/mnt/a"},
                    },
                    "decode_kv_cache_offload": {
                        "type": "mooncake",
                        "cpu": {"num_bytes": 1000},
                        "disk": {"path": "/mnt/b"},
                    },
                }
            )
        )

    offload = MooncakeKVCacheOffloadConfig(
        cpu={"num_bytes": 4096},
        disk={"path": "/mnt/kv"},
        device_name="mlx5_0",
    )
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
    assert build_mooncake_client_cmd(
        MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 4096}),
        local_ip="10.0.0.2",
        master_host="mc-master",
        device_name="mlx5_1,mlx5_2",
    ) == [
        "mooncake_client",
        "-host=10.0.0.2",
        "-port=50052",
        "-master_server_address=mc-master:50051",
        "-metadata_server=http://mc-master:8080/metadata",
        "-protocol=rdma",
        "-global_segment_size=4096",
        "-device_names=mlx5_1,mlx5_2",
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


def test_wait_for_port_handles_ready_timeout_and_early_exit():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        wait_for_port("127.0.0.1", port, timeout=2.0, poll_interval=0.05)

    # Bound and immediately closed ephemeral port is unreachable.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        unused_port = probe.getsockname()[1]

    exited = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"])
    exited.wait(timeout=5)
    with pytest.raises(RuntimeError, match="exited with code 7"):
        wait_for_port("127.0.0.1", unused_port, timeout=5.0, poll_interval=0.05, process=exited, name="client")

    with pytest.raises(TimeoutError, match="Timed out"):
        wait_for_port("127.0.0.1", unused_port, timeout=0.1, poll_interval=0.02)


def test_resolve_device_name_prefers_env_over_config(monkeypatch):
    offload = MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 1000}, device_name="mlx5_0")
    monkeypatch.setenv("MOONCAKE_DEVICE_NAME", "mlx5_2,mlx5_3")
    assert resolve_device_name(offload) == "mlx5_2,mlx5_3"
    assert resolve_device_name(MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 1000})) == "mlx5_2,mlx5_3"

    monkeypatch.setenv("MOONCAKE_DEVICE_NAME", "")
    assert resolve_device_name(offload) == "mlx5_0"

    monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
    assert resolve_device_name(offload) == "mlx5_0"
    assert resolve_device_name(MooncakeKVCacheOffloadConfig(cpu={"num_bytes": 1000})) == ""


def test_inference_local_mooncake_requires_master_or_config_path(monkeypatch):
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    config = InferenceConfig(kv_cache_offload={"type": "mooncake", "cpu": {"num_bytes": 1000}})
    with pytest.raises(RuntimeError, match="MOONCAKE_MASTER_HOST or MOONCAKE_CONFIG_PATH"):
        inference_local(config)


def test_rl_local_mooncake_requires_slurm_or_store_env(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    run_dir = tmp_path / "run"
    config = RLConfig(
        output_dir=run_dir,
        trainer={},
        orchestrator={},
        inference={"kv_cache_offload": {"type": "mooncake", "cpu": {"num_bytes": 1000}}},
    )
    with pytest.raises(ValueError, match="MOONCAKE_MASTER_HOST or MOONCAKE_CONFIG_PATH"):
        rl(config)
    assert not run_dir.exists()


@pytest.mark.parametrize("disaggregated", [False, True])
def test_slurm_mooncake_store_runs_the_shared_entrypoints(tmp_path: Path, disaggregated: bool):
    """The SLURM template starts the master and each node's client through the same prime-rl entrypoints
    Kubernetes runs, instead of building mooncake_master / mooncake_client command lines itself."""
    offload = {"type": "mooncake", "cpu": {"num_bytes": 1000}, "lease_ttl_s": 45.0}
    if disaggregated:
        deployment = {"type": "disaggregated", "decode_kv_cache_offload": None}
    else:
        deployment = {"type": "multi_node", "num_nodes": 2}
    config = InferenceConfig(deployment=deployment, kv_cache_offload=offload, slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "inference.json", tmp_path / "logs", script_path)
    script = script_path.read_text()

    assert 'python -m prime_rl.entrypoints.mooncake @ "$MC_BASE_CONFIG"' in script
    assert "python -m prime_rl.entrypoints.mooncake_client" in script
    assert 'MC_BASE_CONFIG="$CONFIG_PATH"' in script
    # The flags live in the entrypoints only.
    assert "-default_kv_lease_ttl" not in script
    assert "-global_segment_size" not in script
    if disaggregated:
        assert '--role-configs "$CONFIG_DIR/inference-prefill.json" "$CONFIG_DIR/inference-decode.json"' in script
        assert 'MC_ROLE_CONFIG="$CONFIG_DIR/inference-$MC_ROLE.json"' in script
        # Decode doesn't offload, so only prefill nodes start a client.
        assert 'if [ "$MC_ROLE" = "prefill" ]' in script
        assert 'if [ "$MC_ROLE" = "decode" ]' not in script
    else:
        assert "--role-configs" not in script
        assert 'if [ "$MC_ROLE" = "all" ]' in script
    subprocess.run(["bash", "-n", script_path.as_posix()], check=True)
