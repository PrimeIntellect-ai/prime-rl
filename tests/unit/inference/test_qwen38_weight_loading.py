from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.distributed import parallel_state
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

from prime_rl.inference.vllm.qwen38_weight_loading import patch_qwen38_hc_padding_shard


@pytest.mark.parametrize(("hc_lowrank", "pad_size"), [(16, 12), (12, 0)])
def test_hc_padding_shard_is_not_expected_from_checkpoints(hc_lowrank, pad_size, monkeypatch):
    monkeypatch.setattr(GatedResidual, "__init__", GatedResidual.__init__)
    # Stands in for the TP group the HyperConnection's linears read their rank from.
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    patch_qwen38_hc_padding_shard()
    patched = GatedResidual.__init__
    patch_qwen38_hc_padding_shard()
    assert GatedResidual.__init__ is patched

    hc = GatedResidual(HyperConnectionConfig(hc_lowrank=hc_lowrank))
    assert hc.pad_size == pad_size
    linear = hc.input_mix_weight_down_block_inject
    # Checkpoints carry only the down and block-inject rows.
    for shard_id, rows in ((0, hc.hc_lowrank), (1, hc.hc_count)):
        weight = torch.ones(rows, hc.hyper_hidden_size)
        weight.shard_id = shard_id
        set(linear.load_weights([("weight", weight)]))
    assert linear.pop_missing_shards() == []
