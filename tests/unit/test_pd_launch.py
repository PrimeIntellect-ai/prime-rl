import json
from pathlib import Path

import pytest

from prime_rl.components.engine import apply_multi_node_dp_env
from prime_rl.components.router import router_command
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.inference import write_config, write_pd_configs, write_slurm_script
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


@pytest.mark.parametrize(
    "deployment",
    [
        {"type": "multi_node", "num_nodes": 2},
        {"type": "disaggregated", "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 480}},
    ],
)
def test_engine_parses_per_rank_configs_like_inference(tmp_path: Path, deployment: dict):
    """SLURM ranks run ``engine @ <per-rank config>``. It must serve the same engine as ``inference`` with a null
    router."""
    config = InferenceConfig(
        deployment=deployment,
        slurm={},
        output_dir=tmp_path,
        kv_cache_offload={"type": "native", "cpu": {"num_bytes": 2**30}},
    )
    write_config(config, tmp_path, exclude={"deployment", "slurm", "dry_run"}, engine_only=True)
    write_pd_configs(config, tmp_path)
    paths = sorted(tmp_path.glob("inference*.json"))
    assert len(paths) == (3 if deployment["type"] == "disaggregated" else 1)
    for path in paths:
        args = ["@", path.as_posix(), "--server.port", "8100", "--vllm.data-parallel-size", "1"]
        engine, inference = cli(EngineConfig, args=args), cli(InferenceConfig, args=args)
        assert inference.router is None
        assert engine.model_dump() == inference.model_dump(include=set(EngineConfig.model_fields))
        assert vars(engine.to_namespace()) == vars(inference.to_namespace())


def test_inference_rejects_unknown_keys():
    """``EngineConfig`` ignores the keys of a whole inference config; the public ``InferenceConfig`` still rejects
    typos."""
    EngineConfig(backend_port=8100)
    with pytest.raises(ValueError, match="backend_prot"):
        InferenceConfig(backend_prot=8100)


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
        RouterConfig,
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

    dp1 = RouterConfig(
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
            RouterConfig(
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
