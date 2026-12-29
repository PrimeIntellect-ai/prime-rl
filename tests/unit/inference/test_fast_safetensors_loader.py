import torch
from safetensors.torch import save_file
from vllm.model_executor.model_loader import default_loader, weight_utils

from prime_rl.inference.patches import monkey_patch_fast_network_safetensors_loader


def _write_shards(tmp_path):
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    expected_all = {
        "layers.0.attn.wq.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "layers.0.ffn.experts.0.w1.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        "layers.0.ffn.experts.5.w1.weight": torch.arange(8, 16, dtype=torch.float32).reshape(2, 4),
        "layers.1.ffn.experts.1.w2.weight": torch.arange(6, dtype=torch.uint8).reshape(2, 3),
        "layers.1.ffn.experts.7.w2.weight": torch.arange(6, 12, dtype=torch.uint8).reshape(2, 3),
    }
    save_file(
        {k: expected_all[k] for k in list(expected_all)[:3]},
        str(shard1),
    )
    save_file(
        {k: expected_all[k] for k in list(expected_all)[3:]},
        str(shard2),
    )
    return [str(shard1), str(shard2)], expected_all


def test_fast_network_safetensors_loader_loads_and_filters_experts(tmp_path, monkeypatch):
    files, expected_all = _write_shards(tmp_path)
    monkeypatch.setenv("PRIME_FAST_SAFETENSORS", "force")
    monkeypatch.setattr(weight_utils, "safetensors_weights_iterator", weight_utils.safetensors_weights_iterator)
    monkeypatch.setattr(default_loader, "safetensors_weights_iterator", default_loader.safetensors_weights_iterator)
    monkeypatch.setattr(weight_utils, "_prefetch_all_checkpoints", lambda *args, **kwargs: None)

    monkey_patch_fast_network_safetensors_loader()
    patched = weight_utils.safetensors_weights_iterator
    monkey_patch_fast_network_safetensors_loader()
    assert weight_utils.safetensors_weights_iterator is patched
    assert default_loader.safetensors_weights_iterator is patched

    # Filter to experts {0, 1}: dense weights + experts 0 and 1 must be yielded; experts 5 and 7 skipped.
    loaded = {
        name: tensor.clone()
        for name, tensor in weight_utils.safetensors_weights_iterator(
            files,
            use_tqdm_on_load=False,
            safetensors_load_strategy="prefetch",
            local_expert_ids={0, 1},
        )
    }
    assert set(loaded.keys()) == {
        "layers.0.attn.wq.weight",
        "layers.0.ffn.experts.0.w1.weight",
        "layers.1.ffn.experts.1.w2.weight",
    }
    for name, tensor in loaded.items():
        assert torch.equal(tensor, expected_all[name])


def test_fast_network_safetensors_loader_falls_back_on_local_fs(tmp_path, monkeypatch):
    files, _ = _write_shards(tmp_path)
    called_original = []

    def fake_original(hf_weights_files, *args, **kwargs):
        called_original.append(list(hf_weights_files))
        yield "sentinel", torch.zeros(1)

    monkeypatch.setenv("PRIME_FAST_SAFETENSORS", "1")
    monkeypatch.setattr(weight_utils, "safetensors_weights_iterator", fake_original)
    monkeypatch.setattr(default_loader, "safetensors_weights_iterator", fake_original)
    monkeypatch.setattr(weight_utils, "_get_fs_type", lambda _: "ext4")

    monkey_patch_fast_network_safetensors_loader()
    out = list(weight_utils.safetensors_weights_iterator(files, use_tqdm_on_load=False))
    assert called_original == [files]
    assert len(out) == 1 and out[0][0] == "sentinel"
