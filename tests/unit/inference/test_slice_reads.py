import pytest
import torch

pytest.importorskip("modelexpress_rl")

from modelexpress_rl.refit.reshard import geometry, transfer_plan
from modelexpress_rl.refit.reshard.slice_plan import Shard

from prime_rl.inference.vllm.slice_reads import patch_slice_reads, slice_first
from prime_rl.trainer.models.gpt_oss.converting_gpt_oss import GptOssExperts
from prime_rl.trainer.models.inkling2.converting_inkling2 import InterleavedGateUp

EXPERTS, INTERMEDIATE, HIDDEN, RANKS = 8, 6, 4, 2


def replay(op_chain: tuple, tensor: torch.Tensor) -> torch.Tensor:
    for name, args, kwargs in op_chain:
        tensor = getattr(tensor, name)(*args, **dict(kwargs))
    return tensor


def record(conversion, slices) -> list:
    """The copies that ModelExpress records for a loader that copies ``slices`` of the converted experts."""
    shape = (EXPERTS, INTERMEDIATE, HIDDEN)
    names = ["experts.gate_proj", "experts.up_proj", "experts.down_proj"]
    manifest = [(name, torch.bfloat16, shape) for name in names]
    manifest += [(f"{name}_bias", torch.bfloat16, shape[:2]) for name in names]
    weights = geometry.build_lazy_weights(manifest)
    recorder = weights[names[0]]._recorder
    conversion.prime_to_hf(weights)
    for source in slices(weights):
        parameter = torch.nn.Parameter(torch.empty(source.shape, dtype=torch.bfloat16, device="meta"))
        recorder.destinations, recorder.current = [("weight", parameter)], "weight"
        with torch.no_grad():
            parameter.data.copy_(source)
    return recorder.copies


def inkling2_slices(weights):
    fused = weights["experts.w13_weight"]
    return [fused[expert][offset::2] for expert in range(EXPERTS) for offset in (0, 1)]


def gpt_oss_slices(weights):
    fused = weights["experts.gate_up_proj"]
    down = weights["experts.down_proj"]
    return [weight[start : start + 4].permute(0, 2, 1) for start in (0, 4) for weight in (fused, down)]


CASES = {
    "inkling2": (InterleavedGateUp("experts.w13_weight", "experts.gate_proj", "experts.up_proj"), inkling2_slices),
    "gpt_oss": (GptOssExperts("experts"), gpt_oss_slices),
}


@pytest.mark.parametrize("name", CASES)
def test_an_engine_reads_only_its_experts(name, monkeypatch):
    monkeypatch.setattr(transfer_plan, "_plan_local_replay", transfer_plan._plan_local_replay)
    patch_slice_reads()
    copies = record(*CASES[name])
    assert copies
    shape, rows = (EXPERTS, INTERMEDIATE, HIDDEN), EXPERTS // RANKS
    shards = [Shard((rank * rows, 0, 0), (rows, *shape[1:]), str(rank), 0, 2) for rank in range(RANKS)]
    source = transfer_plan.SourceInfo(shape, torch.bfloat16, 2, shards)
    values = torch.arange(EXPERTS * INTERMEDIATE * HIDDEN).view(shape)
    for index, copy in enumerate(copies):
        pull = transfer_plan._plan_local_replay(
            copy, source, index, buffer_indices=tuple(range(RANKS)), max_segments_per_copy=64
        )
        wanted = replay(copy.op_chain, values)
        assert sum(read.nbytes for read in pull.segments) == wanted.numel() * 2
        simplified = slice_first(copy.op_chain, shape)
        assert torch.equal(replay(simplified, values), wanted)


ANY = slice(None)
VIEWS = {
    "transposed": (("transpose", (0, 1), ()), ("narrow", (-1, 1, 2), ()), ("select", (0, -1), ())),
    "permuted": (("permute", (2, 0, 1), ()), ("__getitem__", ((slice(1, 3), 0),), ())),
    "added": (("unsqueeze", (-2,), ()), ("narrow", (3, 1, 2), ()), ("permute", ((3, 2, 0, 1),), ())),
    "added_and_removed": (("unsqueeze", (0,), ()), ("select", (1, 1), ()), ("select", (0, 0), ())),
    "sliced_twice": (
        ("transpose", (1, 2), ()),
        ("narrow", (1, 1, 3), ()),
        ("__getitem__", ((ANY, slice(1, None)),), ()),
    ),
    "then_flattened": (
        ("transpose", (1, 2), ()),
        ("select", (0, 1), ()),
        ("flatten", (0, 1), ()),
        ("narrow", (0, 2, 5), ()),
    ),
    "every_other_row": (("transpose", (0, 1), ()), ("__getitem__", (slice(0, None, 2),), ()), ("select", (1, 0), ())),
}


@pytest.mark.parametrize("name", VIEWS)
def test_the_view_stays_the_same(name):
    values = torch.arange(24).view(2, 3, 4)
    assert torch.equal(replay(slice_first(VIEWS[name], (2, 3, 4)), values), replay(VIEWS[name], values))


@pytest.mark.parametrize(
    "op_chain",
    [
        (("select", (0, 1), ()), ("narrow", (0, 1, 2), ())),
        (("view", (2, 12), ()), ("transpose", (0, 1), ()), ("select", (0, 0), ())),
    ],
)
def test_other_steps_stay_as_recorded(op_chain):
    assert slice_first(op_chain, (2, 3, 4)) == op_chain
