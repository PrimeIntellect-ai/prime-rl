import subprocess
from pathlib import Path

import pytest

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.entrypoints import rl
from prime_rl.entrypoints.inference import write_slurm_script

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


def test_colocated_pd_launch(tmp_path):
    deployment = dict(type="disaggregated", prefill_gpus_per_node=4, num_prefill_replicas=3, num_decode_replicas=3)
    inference = dict(deployment=deployment, vllm={"tensor_parallel_size": 2})
    config = InferenceConfig(**inference, slurm={}, output_dir=tmp_path)
    assert config.deployment.num_nodes == 3
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "inference.json", tmp_path, script_path)
    script = script_path.read_text()
    assert "#SBATCH --nodes=3" in script
    assert "balance hdr(x-session-id)" in script
    assert "path /finish_session" in script
    # Exercise the generated shell on one host. Replace the GPU processes with
    # probes that report the same arguments the real launch helpers receive.
    setup = """
    set -eu
    CONFIG_DIR=/cfg LOG_DIR=/log INFER_NODE_RANK=2 LOCAL_IP=10.0.0.3
    PREFILL_PORT=8100 DECODE_PORT=8200 local_router_port=8001 DECODE_COMPILE_CFG='{}'
    rank_log() { echo "$2"; }
    launch_inference_rank() { echo "$CONFIG_PATH $1 $2 $3 $4 $6 $7"; }
    launch_router() { echo "$2"; }
    """
    group = script[script.index('    local_workers=""') :].splitlines()
    end = next(i for i, line in enumerate(group) if "launch_router pd" in line)
    output = subprocess.check_output(["bash", "-c", setup + "\n".join(group[: end + 1])], text=True)
    assert output.splitlines() == [
        "/cfg/inference-prefill.json 8100 0,1 2 13345 5600 0",
        "/cfg/inference-prefill.json 8101 2,3 2 13345 5600 1",
        "/cfg/inference-decode.json 8200 4,5 2 13346 5602 2",
        "/cfg/inference-decode.json 8201 6,7 2 13346 5602 3",
        " --prefill http://10.0.0.3:8100 --prefill http://10.0.0.3:8101"
        " --decode http://10.0.0.3:8200 --decode http://10.0.0.3:8201",
    ]


def test_colocated_pd_rejects_bad_splits():
    for overrides, message in [
        ({"prefill_gpus_per_node": 3}, "multiple"),
        ({"prefill_gpus_per_node": 8}, "multiple"),
        ({"decode_nodes_per_replica": 2}, "one node"),
        ({"num_decode_replicas": 2}, "one prefill group"),
        ({"decode_port": 8101}, "distinct valid"),
    ]:
        with pytest.raises(ValueError, match=message):
            InferenceConfig(
                slurm={},
                deployment={"type": "disaggregated", "prefill_gpus_per_node": 4, **overrides},
                vllm={"tensor_parallel_size": 2},
            )


@pytest.mark.parametrize("hosts", [1, 4])
def test_colocated_rl_addresses_and_metrics(tmp_path, hosts):
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "slurm": {},
            "deployment": {"type": "multi_node", "num_train_nodes": 4, "num_infer_nodes": hosts},
            "inference": {
                "deployment": {
                    "type": "disaggregated",
                    "prefill_gpus_per_node": 4,
                    "num_prefill_replicas": hosts,
                    "num_decode_replicas": hosts,
                },
                "vllm": {"tensor_parallel_size": 2},
            },
            "output_dir": tmp_path,
        }
    )
    assert config.orchestrator.inference_metrics_roles == ["prefill", "prefill", "decode", "decode"] * hosts
    script_path = tmp_path / "rl.sbatch"
    rl.write_slurm_script(config, tmp_path, tmp_path, script_path)
    script = script_path.read_text()
    assert f"#SBATCH --nodes={hosts + 4}" in script
    assert ("haproxy -db" in script) == (hosts > 1)
    subprocess.run(["bash", "-n", str(script_path)], check=True)
    inner = script.split("<<'LAUNCH_SH'\n", 1)[1].split("\nLAUNCH_SH", 1)[0]
    subprocess.run(["bash", "-n"], input=inner, text=True, check=True)
    start = script.index('for host in "${INFER_HOSTS[@]}"; do')
    end = script.index("\ndone", start) + len("\ndone")
    setup = "INFER_HOSTS=(alpha beta); ADMIN_URLS=; PREFILL_PORT=8100; DECODE_PORT=8200\n"
    urls = subprocess.check_output(["bash", "-c", setup + script[start:end] + '\necho "$ADMIN_URLS"'], text=True)
    assert urls.split() == [
        f"http://{host}:{port}/v1" for host in ("alpha", "beta") for port in (8100, 8101, 8200, 8201)
    ]
