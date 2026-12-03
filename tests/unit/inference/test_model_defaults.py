import json

import pytest
from vllm.config import AttentionConfig

from prime_rl.configs.inference import InferenceConfig
from prime_rl.inference.server import setup_model_defaults


def local_model(tmp_path, model_type: str) -> str:
    """A local model directory, named unlike any Hub repo, whose config.json has `model_type`."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(tmp_path)


def test_deepseek_v4_engines_compute_indexer_logits_in_fp32(tmp_path):
    config = InferenceConfig(
        vllm={"model": local_model(tmp_path, "deepseek_v4"), "attention_config": {"sparse_mla_shard_q": False}}
    )
    setup_model_defaults(config)

    attention_config = config.to_namespace().attention_config
    assert attention_config == {"sparse_mla_shard_q": False, "indexer_logits_dtype": "float32"}
    assert AttentionConfig(**attention_config).indexer_logits_dtype == "float32"


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v32", "qwen3"])
def test_other_models_keep_vllms_indexer_logits_dtype(tmp_path, model_type):
    config = InferenceConfig(vllm={"model": local_model(tmp_path, model_type)})
    setup_model_defaults(config)

    assert not hasattr(config.to_namespace(), "attention_config")


@pytest.mark.parametrize("dtype", ["bfloat16", "auto"])
def test_an_explicit_indexer_logits_dtype_wins(tmp_path, dtype):
    config = InferenceConfig(
        vllm={"model": local_model(tmp_path, "deepseek_v4"), "attention_config": {"indexer_logits_dtype": dtype}}
    )
    setup_model_defaults(config)

    assert config.to_namespace().attention_config == {"indexer_logits_dtype": dtype}
