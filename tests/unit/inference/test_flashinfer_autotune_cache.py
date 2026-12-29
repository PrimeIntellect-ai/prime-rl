from types import SimpleNamespace

from flashinfer.autotuner import autotuner
from flashinfer.autotuner.autotuner import AutoTuner
from vllm.model_executor.warmup import flashinfer_autotune_cache

from prime_rl.inference.patches import (
    monkey_patch_flashinfer_autotune_cache_hash_stable,
    monkey_patch_flashinfer_autotune_cache_per_environment,
)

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


def _fake_runner(
    *,
    model_path: str,
    cudagraph_mode: str,
    capture_sizes: list[int],
    max_batched_tokens: int = 4096,
    hidden_size: int = 4096,
):
    import json

    hf_cfg = json.dumps({"_name_or_path": model_path, "architectures": ["DeepseekV4ForCausalLM"], "hidden_size": hidden_size})
    factors = {
        "model": {
            "model": model_path,
            "model_weights": model_path,
            "quantization": "mxfp8",
            "dtype": "bfloat16",
            "hf_config": hf_cfg,
            "hf_text_config": hf_cfg,
        },
        "speculative": {"model": "PrimeIntellect/dspark-v3", "num_speculative_tokens": 3},
        "compilation": {
            "cudagraph_mode": cudagraph_mode,
            "cudagraph_capture_sizes": capture_sizes,
            "max_cudagraph_capture_size": max(capture_sizes),
            "decode_cudagraph_capture_request_sizes": capture_sizes,
            "backend": "inductor",
        },
        "scheduler": {"max_num_batched_tokens": max_batched_tokens},
    }
    cache_config = SimpleNamespace(mamba_block_size=None, kv_cache_layout=None)
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        compile_factors=lambda include_version=False: dict(factors),
    )
    return SimpleNamespace(vllm_config=vllm_config)


def test_autotune_hash_stable_across_checkpoints_and_cudagraph_schedules(monkeypatch):
    monkeypatch.setattr(
        flashinfer_autotune_cache,
        "flashinfer_autotune_cache_hash",
        flashinfer_autotune_cache.flashinfer_autotune_cache_hash,
    )
    monkey_patch_flashinfer_autotune_cache_hash_stable()
    patched = flashinfer_autotune_cache.flashinfer_autotune_cache_hash
    monkey_patch_flashinfer_autotune_cache_hash_stable()
    assert flashinfer_autotune_cache.flashinfer_autotune_cache_hash is patched

    r1 = _fake_runner(
        model_path="/exports/step_1000",
        cudagraph_mode="FULL_AND_PIECEWISE",
        capture_sizes=[1, 2, 4, 8, 16],
    )
    r2 = _fake_runner(
        model_path="/exports/step_2000",
        cudagraph_mode="FULL_DECODE_ONLY",
        capture_sizes=[1, 4, 16],
    )
    r_diff_tokens = _fake_runner(
        model_path="/exports/step_2000",
        cudagraph_mode="FULL_DECODE_ONLY",
        capture_sizes=[1, 4, 16],
        max_batched_tokens=16384,
    )

    assert flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r1) == (
        flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r2)
    )
    assert flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r1) != (
        flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r_diff_tokens)
    )
    r_diff_arch = _fake_runner(
        model_path="/exports/step_2000",
        cudagraph_mode="FULL_DECODE_ONLY",
        capture_sizes=[1, 4, 16],
        hidden_size=8192,
    )
    assert flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r1) != (
        flashinfer_autotune_cache.flashinfer_autotune_cache_hash(r_diff_arch)
    )


def test_autotune_hash_normalizes_cache_with_runtime_fields(monkeypatch):
    from pydantic import ConfigDict, Field
    from pydantic.dataclasses import dataclass

    @dataclass(config=ConfigDict(extra="forbid"))
    class Config:
        cache_config: int
        num_hash_lookahead_tokens: int = Field(default=0, init=False)

        def compile_factors(self, *, include_version):
            return {"cache": self.cache_config}

    monkeypatch.setattr(flashinfer_autotune_cache, "_normalize_cache_config_for_hash", lambda cache: 1)
    monkeypatch.setattr(
        flashinfer_autotune_cache,
        "flashinfer_autotune_cache_hash",
        flashinfer_autotune_cache.flashinfer_autotune_cache_hash,
    )
    monkey_patch_flashinfer_autotune_cache_hash_stable()
    runner = SimpleNamespace(vllm_config=Config(cache_config=2))
    normalized = SimpleNamespace(vllm_config=Config(cache_config=1))
    fn = flashinfer_autotune_cache.flashinfer_autotune_cache_hash
    assert fn(runner) == fn(normalized)
    assert runner.vllm_config.cache_config == 2
