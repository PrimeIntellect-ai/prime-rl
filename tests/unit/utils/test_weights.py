import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from prime_rl.trainer.models.afmoe import AfmoeForCausalLM
from prime_rl.trainer.models.deepseek_v4 import DeepseekV4ForCausalLM
from prime_rl.trainer.models.glm4_moe import Glm4MoeForCausalLM
from prime_rl.trainer.models.glm_moe_dsa import GlmMoeDsaForCausalLM
from prime_rl.trainer.models.laguna import LagunaForCausalLM
from prime_rl.trainer.models.minimax_m2 import MiniMaxM2ForCausalLM
from prime_rl.trainer.models.nemotron_h import NemotronHForCausalLM
from prime_rl.trainer.models.qwen3_5 import Qwen3_5ForCausalLM
from prime_rl.utils.weights import load_state_dict, load_state_dict_keys, resolve_wire_dtype, safetensors_paths


def test_resolve_wire_dtype():
    def keep_in_fp32(key: str) -> bool:
        return key.endswith("A_log")

    assert resolve_wire_dtype(keep_in_fp32, "layers.0.linear_attn.A_log", torch.bfloat16) is torch.float32
    assert resolve_wire_dtype(keep_in_fp32, "layers.0.self_attn.q_proj.weight", torch.bfloat16) is torch.bfloat16

    # The default is whatever the transport asked for, not hardcoded bf16.
    assert resolve_wire_dtype(keep_in_fp32, "layers.0.self_attn.q_proj.weight", torch.float8_e4m3fn) is (
        torch.float8_e4m3fn
    )

    # A plain transformers model declares nothing, so every key takes the default.
    assert resolve_wire_dtype(None, "layers.0.linear_attn.A_log", torch.bfloat16) is torch.bfloat16


@pytest.mark.parametrize(
    ("model_cls", "fp32_key", "ordinary_key"),
    [
        (NemotronHForCausalLM, "model.layers.0.mamba.A_log", "model.layers.0.mamba.in_proj.weight"),
        (Qwen3_5ForCausalLM, "model.layers.0.linear_attn.A_log", "model.layers.0.self_attn.q_proj.weight"),
        (Qwen3_5ForCausalLM, "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.norm.weight"),
        (Glm4MoeForCausalLM, "model.layers.0.mlp.router.selection_bias", "model.layers.0.self_attn.q_proj.weight"),
        (GlmMoeDsaForCausalLM, "model.layers.0.mlp.router.selection_bias", "model.layers.0.self_attn.q_proj.weight"),
        (AfmoeForCausalLM, "model.layers.1.mlp.router.selection_bias", "model.layers.1.mlp.router.gate.weight"),
        (LagunaForCausalLM, "model.layers.1.mlp.router.selection_bias", "model.layers.1.mlp.router.gate.weight"),
        (MiniMaxM2ForCausalLM, "model.layers.0.mlp.router.selection_bias", "model.layers.0.mlp.router.gate.weight"),
        (DeepseekV4ForCausalLM, "model.layers.0.attn_hc.fn", "model.layers.0.self_attn.q_b_proj.weight"),
    ],
)
def test_declared_keys_travel_in_fp32(model_cls, fp32_key, ordinary_key):
    keep_in_fp32 = model_cls.keep_in_fp32_for_weight_transfer

    assert resolve_wire_dtype(keep_in_fp32, fp32_key, torch.bfloat16) is torch.float32
    assert resolve_wire_dtype(keep_in_fp32, ordinary_key, torch.bfloat16) is torch.bfloat16


def test_safetensors_loading_respects_index_json(tmp_path: Path):
    w0 = torch.tensor([1.0, 2.0])
    w1 = torch.tensor([3.0, 4.0])
    save_file({"a": w0}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"b": w1}, tmp_path / "model-00002-of-00002.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    # Extra unindexed files (e.g. consolidated.safetensors or alternate-format copies) must be ignored.
    (tmp_path / "consolidated.safetensors").write_bytes(b"not a valid safetensors file")
    save_file({"extra": torch.tensor([9.0])}, tmp_path / "extra.safetensors")

    assert safetensors_paths(tmp_path) == [
        tmp_path / "model-00001-of-00002.safetensors",
        tmp_path / "model-00002-of-00002.safetensors",
    ]
    assert load_state_dict_keys(tmp_path) == ["a", "b"]
    loaded = load_state_dict(tmp_path)
    assert set(loaded) == {"a", "b"}
    torch.testing.assert_close(loaded["a"], w0)
    torch.testing.assert_close(loaded["b"], w1)


def test_safetensors_paths_rejects_missing_indexed_shard(tmp_path: Path):
    save_file({"a": torch.tensor([1.0])}, tmp_path / "model-00001-of-00002.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )

    with pytest.raises(RuntimeError, match="lists missing safetensors files"):
        load_state_dict_keys(tmp_path)


def test_safetensors_loading_falls_back_to_glob_without_index(tmp_path: Path):
    w0 = torch.tensor([1.0])
    w1 = torch.tensor([2.0])
    save_file({"a": w0}, tmp_path / "shard-0.safetensors")
    save_file({"b": w1}, tmp_path / "shard-1.safetensors")

    assert load_state_dict_keys(tmp_path) == ["a", "b"]
    loaded = load_state_dict(tmp_path)
    assert set(loaded) == {"a", "b"}
    torch.testing.assert_close(loaded["a"], w0)
    torch.testing.assert_close(loaded["b"], w1)
