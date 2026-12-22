import hashlib
import json

from prime_rl.utils.model_source import base_identity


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
