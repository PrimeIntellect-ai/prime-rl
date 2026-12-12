import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertMaster, all_gather_expert_weights_in_fp8


class Experts(nn.Module):
    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(num_experts, 8, 16))
        self.down_proj_bias = nn.Parameter(torch.randn(num_experts, 8))


def fp8_all_gathered(experts: Experts) -> Experts:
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
    with pytest.raises(ValueError, match="split evenly.*set model.moe.compute.fp8_all_gather = false"):
        all_gather_expert_weights_in_fp8(Experts(num_experts=4), shard_size=3)
    gathered = Experts(num_experts=4)
    gathered.down_proj = nn.Parameter(torch.randn(4, 128, 128))
    with pytest.raises(ValueError, match='split evenly.*set backend = "grouped"'):
        all_gather_expert_weights_in_fp8(gathered, shard_size=3, interleave_gate_up=True)


@pytest.mark.parametrize("shape", [(4, 96, 128), (4, 128, 200)])
def test_gathered_backend_needs_expert_dims_in_whole_fp8_blocks(shape):
    experts = Experts()
    experts.down_proj = nn.Parameter(torch.randn(shape))
    with pytest.raises(ValueError, match="multiples of 128"):
        all_gather_expert_weights_in_fp8(experts, shard_size=1, interleave_gate_up=True)
    assert type(experts.down_proj.data) is torch.Tensor
    all_gather_expert_weights_in_fp8(experts, shard_size=1)
    assert isinstance(experts.down_proj.data, Fp8ExpertMaster)


def test_copy_dispatch_returns_destination_identity():
    src = Fp8ExpertMaster(torch.randn(4, 8, 16), interleave_rows=True)
    plain_dst = torch.empty(4, 8, 16)
    out = Fp8ExpertMaster.__torch_dispatch__(
        torch.ops.aten.copy_.default, (torch.Tensor, Fp8ExpertMaster), (plain_dst, src), {}
    )
    assert out is plain_dst and type(out) is torch.Tensor
    assert torch.equal(plain_dst, src._tensor)

    master_dst = Fp8ExpertMaster(torch.empty(4, 8, 16), interleave_rows=False)
    out_master = Fp8ExpertMaster.__torch_dispatch__(
        torch.ops.aten.copy_.default, (Fp8ExpertMaster, Fp8ExpertMaster), (master_dst, src), {}
    )
    assert out_master is master_dst and master_dst._interleave_rows is False
    assert torch.equal(master_dst._tensor, src._tensor)


def test_muon_steps_fp8_expert_master():
    from prime_rl.trainer.optim.muon import Muon

    torch.manual_seed(0)
    on, off = fp8_all_gathered(Experts()), Experts()
    off.down_proj.data.copy_(on.down_proj._tensor)
    grad = torch.randn_like(off.down_proj)
    on.down_proj.grad = grad.clone()
    off.down_proj.grad = grad.clone()

    Muon([{"params": [on.down_proj], "algorithm": "muon"}], lr=1e-2).step()
    Muon([{"params": [off.down_proj], "algorithm": "muon"}], lr=1e-2).step()

    assert type(on.down_proj.data) is Fp8ExpertMaster
    assert torch.equal(on.down_proj._tensor, off.down_proj)
