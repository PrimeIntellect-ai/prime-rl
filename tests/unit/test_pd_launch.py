import json
from pathlib import Path

import pytest

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.router import RouterEntrypointConfig
from prime_rl.entrypoints.inference import apply_multi_node_dp_env, write_slurm_script
from prime_rl.entrypoints.router import router_command
from prime_rl.utils.config import cli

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
