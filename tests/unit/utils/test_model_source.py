import hashlib
import json

import pytest

from prime_rl.utils.model_source import ModelSource, base_identity, check_base, resolve_model_source


def test_base_identity_hashes_the_files_the_index_lists(tmp_path):
    (tmp_path / "shards").mkdir()
    (tmp_path / "shards" / "model-00001.safetensors").write_bytes(b"shard 1")
    (tmp_path / "shards" / "model-00002.safetensors").write_bytes(b"shard 2")
    (tmp_path / "consolidated.safetensors").write_bytes(b"not loaded")
    weight_map = {"a": "shards/model-00001.safetensors", "b": "shards/model-00002.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    base_identity.cache_clear()
    files = base_identity(str(tmp_path))["files"]
    assert files == {
        name: hashlib.sha256(f"shard {i}".encode()).hexdigest()
        for i, name in enumerate(sorted(set(weight_map.values())), 1)
    }

    (tmp_path / "consolidated.safetensors").write_bytes(b"changed, still not loaded")
    base_identity.cache_clear()
    assert base_identity(str(tmp_path))["files"] == files

    (tmp_path / "shards" / "model-00002.safetensors").write_bytes(b"new shard 2")
    base_identity.cache_clear()
    assert base_identity(str(tmp_path))["files"] != files


def test_an_hf_model_dir_named_like_a_step_is_an_hf_model(tmp_path):
    hf_dir = tmp_path / "broadcasts" / "step_50"
    hf_dir.mkdir(parents=True)
    (hf_dir / "model.safetensors").write_bytes(b"weights")
    step_dir = tmp_path / "checkpoints" / "step_50"
    (step_dir / "trainer").mkdir(parents=True)

    base_identity.cache_clear()
    assert resolve_model_source(str(hf_dir)) == ModelSource(str(hf_dir), root_is_step=False)
    assert base_identity(str(hf_dir))["type"] == "hf"
    assert resolve_model_source(str(step_dir)) == ModelSource(str(step_dir), root_is_step=True)


def test_a_previous_format_hub_base_is_checked_by_name():
    recorded = {"type": "hf", "name": "PrimeIntellect/Qwen3-0.6B", "files": None}
    check_base(recorded, "PrimeIntellect/Qwen3-0.6B", "step_3")
    with pytest.raises(ValueError, match="trained on PrimeIntellect/Qwen3-0.6B, but the base is"):
        check_base(recorded, "PrimeIntellect/Qwen3-0.6B-Reverse-Text-SFT", "step_3")
