import subprocess

from flashinfer.autotuner import autotuner
from flashinfer.autotuner.autotuner import AutoTuner
from vllm.model_executor.warmup import flashinfer_autotune_cache

from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.inference import write_slurm_script
from prime_rl.inference.vllm.patches import monkey_patch_flashinfer_autotune_cache_per_environment

ENV_A = {"flashinfer_version": "0.7.3", "cublas_version": "13.1.1", "gpu": "NVIDIA B200"}
ENV_B = {**ENV_A, "cublas_version": "12.9.2"}


def _cache_file(monkeypatch, environment):
    monkeypatch.setattr(autotuner, "_collect_metadata", lambda: dict(environment))
    root = flashinfer_autotune_cache.flashinfer_autotune_root()
    return root / "config-hash" / "autotune_configs_dp0_rank0.json"


def test_autotune_files_are_kept_per_environment(tmp_path, monkeypatch):
    """Another environment's file at the same path is never loaded or overwritten, so without a directory per
    environment the first environment to write a path keeps it and every other one re-tunes on every boot."""
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        flashinfer_autotune_cache, "flashinfer_autotune_root", flashinfer_autotune_cache.flashinfer_autotune_root
    )
    monkey_patch_flashinfer_autotune_cache_per_environment()
    patched = flashinfer_autotune_cache.flashinfer_autotune_root
    monkey_patch_flashinfer_autotune_cache_per_environment()
    assert flashinfer_autotune_cache.flashinfer_autotune_root is patched

    path_a = _cache_file(monkeypatch, ENV_A)
    tuner = AutoTuner()
    tuner._file_configs["op"] = ("RunnerA", 1)
    tuner.save_configs(str(path_a))

    path_b = _cache_file(monkeypatch, ENV_B)
    assert path_b.parent.parent != path_a.parent.parent
    assert path_b.parent.parent.parent == tmp_path
    tuner = AutoTuner()
    tuner._file_configs["op"] = ("RunnerB", 2)
    tuner.save_configs(str(path_b))
    assert AutoTuner().load_configs(str(path_b))

    # B saving into A's file is refused, which is what kept a shared path from ever healing.
    tuner.save_configs(str(path_a))
    assert _cache_file(monkeypatch, ENV_A) == path_a
    tuner = AutoTuner()
    assert tuner.load_configs(str(path_a))
    assert tuner._file_configs["op"] == ("RunnerA", 1)


def test_slurm_inference_nodes_keep_autotune_files_per_node_on_shared_storage(tmp_path):
    config = InferenceConfig(slurm={}, output_dir=tmp_path)
    script_path = tmp_path / "inference.sbatch"
    write_slurm_script(config, tmp_path / "engine.json", tmp_path / "logs", script_path)
    [line] = [line for line in script_path.read_text().splitlines() if "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=" in line]

    def cache_dir(env: dict[str, str]) -> str:
        script = f"{line}\necho $VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
        env = {"OUTPUT_DIR": str(tmp_path), "INFER_NODE_RANK": "3", **env}
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout

    assert cache_dir({}) == f"{tmp_path}/flashinfer-autotune/node_3\n"
    assert cache_dir({"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/shared/autotune"}) == "/shared/autotune/node_3\n"
