import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from prime_rl.trainer.models.fusions import fuse_gate_up_projections, write_back_loaded_packed_parameters
from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertMaster, all_gather_expert_weights_in_fp8


class Experts(nn.Module):
    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(num_experts, 8, 16))
        self.down_proj_bias = nn.Parameter(torch.randn(num_experts, 8))


class GatedExperts(nn.Module):
    def __init__(self, num_experts: int = 4, hidden_dim: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, 16))
        self.up_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, 16))
        self.down_proj = nn.Parameter(torch.randn(num_experts, 16, hidden_dim))


def fused(experts: GatedExperts) -> GatedExperts:
    fuse_gate_up_projections(experts)
    return experts


def fp8_all_gathered(experts: nn.Module) -> nn.Module:
    all_gather_expert_weights_in_fp8(experts, shard_size=1)
    assert type(experts.down_proj.data) is Fp8ExpertMaster
    return experts


def test_checkpoints_hold_plain_tensors_with_the_fp8_all_gather_on_or_off(tmp_path):
    on, off = fp8_all_gathered(Experts()), Experts()
    dcp.save(on.state_dict(), checkpoint_id=tmp_path / "on", no_dist=True)
    dcp.save(off.state_dict(), checkpoint_id=tmp_path / "off", no_dist=True)

    resumed_off = Experts()
    dcp.load(resumed_off.state_dict(), checkpoint_id=tmp_path / "on", no_dist=True)
    assert torch.equal(resumed_off.down_proj, on.down_proj._tensor)

    resumed_on = fp8_all_gathered(Experts())
    dcp.load(resumed_on.state_dict(), checkpoint_id=tmp_path / "off", no_dist=True)
    assert type(resumed_on.down_proj.data) is Fp8ExpertMaster
    assert torch.equal(resumed_on.down_proj._tensor, off.down_proj)

    torch.save(on.state_dict(), tmp_path / "weights.pt")
    assert type(torch.load(tmp_path / "weights.pt", weights_only=True)["down_proj"]) is torch.Tensor


def test_the_experts_must_split_evenly_over_the_fsdp_ranks():
    with pytest.raises(ValueError, match="split evenly"):
        all_gather_expert_weights_in_fp8(Experts(num_experts=4), shard_size=3)


def test_fused_gate_up_checkpoints_hold_the_logical_tensors_with_the_fp8_all_gather_on_or_off(tmp_path):
    on, off = fp8_all_gathered(fused(GatedExperts())), fused(GatedExperts())
    assert type(on.gate_up_proj.data) is Fp8ExpertMaster
    dcp.save(on.state_dict(), checkpoint_id=tmp_path / "on", no_dist=True)
    dcp.save(off.state_dict(), checkpoint_id=tmp_path / "off", no_dist=True)

    resumed_off = fused(GatedExperts())
    state_dict = resumed_off.state_dict()
    assert {"gate_proj", "up_proj"} <= state_dict.keys()
    dcp.load(state_dict, checkpoint_id=tmp_path / "on", no_dist=True)
    write_back_loaded_packed_parameters(resumed_off, state_dict)
    assert torch.equal(resumed_off.gate_up_proj, on.gate_up_proj._tensor)
    assert torch.equal(resumed_off.down_proj, on.down_proj._tensor)

    resumed_on = fp8_all_gathered(fused(GatedExperts()))
    state_dict = resumed_on.state_dict()
    dcp.load(state_dict, checkpoint_id=tmp_path / "off", no_dist=True)
    write_back_loaded_packed_parameters(resumed_on, state_dict)
    assert type(resumed_on.gate_up_proj.data) is Fp8ExpertMaster
    assert torch.equal(resumed_on.gate_up_proj._tensor, off.gate_up_proj)
    assert torch.equal(resumed_on.down_proj._tensor, off.down_proj)

    torch.save(on.state_dict(), tmp_path / "weights.pt")
    loaded = torch.load(tmp_path / "weights.pt", weights_only=True)
    assert {type(loaded[name]) for name in ("gate_proj", "up_proj", "down_proj")} == {torch.Tensor}
    assert torch.equal(torch.cat((loaded["gate_proj"], loaded["up_proj"]), dim=1), on.gate_up_proj._tensor)
