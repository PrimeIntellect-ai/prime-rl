import pytest
from obstore.store import LocalStore
from transformers import Qwen3Config

import prime_rl.utils.ckpt_store as ckpt_store
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.inference.server import setup_model_source
from prime_rl.utils.ckpt_store import remote_model_files_dir


@pytest.fixture
def step_dir(tmp_path):
    step_dir = tmp_path / "checkpoints" / "step_5"
    (step_dir / "trainer").mkdir(parents=True)
    Qwen3Config().save_pretrained(step_dir)
    return step_dir


def test_a_checkpoint_step_dir_starts_inference_from_placeholder_weights(step_dir):
    config = EngineConfig(vllm={"model": str(step_dir)})
    setup_model_source(config)
    assert config.vllm.load_format == "dummy"

    explicit = EngineConfig(vllm={"model": str(step_dir), "load_format": "auto"})
    setup_model_source(explicit)
    assert explicit.vllm.load_format == "auto"

    hf = EngineConfig(vllm={"model": "Qwen/Qwen3-0.6B"})
    setup_model_source(hf)
    assert getattr(hf.vllm, "load_format", None) is None


@pytest.mark.parametrize(
    ("vllm", "match"),
    [
        ({"enable_lora": True}, "LoRA sends only the adapter"),
        ({"speculative_config": {"method": "mtp"}}, "reads its draft weights from model.name"),
    ],
)
def test_a_checkpoint_step_dir_rejects_what_needs_hf_weights(step_dir, vllm: dict, match: str):
    with pytest.raises(ValueError, match=match):
        setup_model_source(EngineConfig(vllm={"model": str(step_dir), **vllm}))


@pytest.fixture
def remote_step_url(tmp_path, monkeypatch):
    root = tmp_path / "remote"
    (root / "step_5" / "trainer").mkdir(parents=True)
    (root / "step_5" / "trainer" / "__0_0.distcp").write_bytes(b"weights")
    Qwen3Config().save_pretrained(root / "step_5")
    monkeypatch.setattr(ckpt_store, "from_url", {"s3://bucket/run": LocalStore(root)}.__getitem__)
    monkeypatch.setattr(ckpt_store, "CACHE_DIR", tmp_path / "cache")
    return "s3://bucket/run/step_5"


@pytest.mark.parametrize("tokenizer", [None, "s3://bucket/run/step_5", "Qwen/Qwen3-0.6B"])
def test_a_remote_checkpoint_step_serves_from_local_model_files_under_its_url(remote_step_url, tokenizer):
    config = EngineConfig(vllm={"model": remote_step_url, "tokenizer": tokenizer})
    setup_model_source(config)

    local_dir = remote_model_files_dir(remote_step_url)
    assert config.vllm.model == str(local_dir)
    assert config.vllm.tokenizer == (tokenizer if tokenizer == "Qwen/Qwen3-0.6B" else str(local_dir))
    assert config.vllm.load_format == "dummy"
    assert config.to_namespace().served_model_name == [remote_step_url]
    assert sorted(path.name for path in local_dir.iterdir()) == ["config.json"]


def test_a_remote_checkpoint_step_rejects_lora(remote_step_url):
    with pytest.raises(ValueError, match="LoRA sends only the adapter"):
        setup_model_source(EngineConfig(vllm={"model": remote_step_url, "enable_lora": True}))


@pytest.mark.parametrize(
    ("vllm", "served"),
    [
        ({}, "Qwen/Qwen3-0.6B"),
        ({"enable_lora": True}, "Qwen/Qwen3-0.6B-base"),
        ({"served_model_name": ["mine"]}, "mine"),
    ],
)
def test_the_engine_serves_the_model_under_its_configured_name(vllm, served):
    config = EngineConfig(vllm={"model": "Qwen/Qwen3-0.6B", **vllm})

    assert config.to_namespace().served_model_name == [served]
