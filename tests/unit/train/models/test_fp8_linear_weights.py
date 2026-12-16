from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.models.layers.fp8_linear import (
    Float8BlockwiseLinear,
    Fp8LinearMaster,
    all_gather_linear_weight_in_fp8,
)
from prime_rl.trainer.models.layers.quantized_weights import (
    cache_casts_per_optimizer_step,
    num_masters,
    state_dict_holds_masters,
)
from prime_rl.utils.weights import gather_weights_parallel

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="DeepGEMM's FP8 GEMMs and the Triton fp8e4nv casts need Hopper (SM90) or newer",
    ),
]

BF16_PARAMS = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
DIM = 256


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


def bits(t: torch.Tensor) -> torch.Tensor:
    return (
        t.view(torch.uint8) if t.element_size() == 1 else t.view(torch.int16 if t.element_size() == 2 else torch.int32)
    )


class Block(nn.Module):
    """Two FP8 linears, one with a block whose scale is far above its neighbours'."""

    def __init__(self, fp8_all_gather: bool, world_size: int):
        super().__init__()
        torch.manual_seed(0)
        up = nn.Linear(DIM, 128 * world_size * 2, bias=False, device="cuda")
        nn.init.normal_(up.weight, std=0.05)
        up.weight.data[:128, :128] *= 40
        down = nn.Linear(128 * world_size * 2, DIM, bias=False, device="cuda")
        nn.init.normal_(down.weight, std=0.05)
        self.up = Float8BlockwiseLinear.from_linear(up)
        self.down = Float8BlockwiseLinear.from_linear(down)
        if fp8_all_gather:
            assert all_gather_linear_weight_in_fp8(self.up, world_size)
            assert all_gather_linear_weight_in_fp8(self.down, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.up(x))


def run_steps(
    fp8_all_gather: bool,
    world_size: int,
    mesh,
    compiled: bool,
    steps: int = 2,
    micro_steps: int = 3,
    cache_casts: bool = False,
):
    """Outputs, gradients and transferred weights of a few optimizer steps of FSDP-sharded `Block` micro steps."""
    model = Block(fp8_all_gather, world_size)
    if compiled:
        model.compile()
    num_wrapped = num_masters(model)
    fully_shard(model, mesh=mesh, mp_policy=BF16_PARAMS)
    state_dict_holds_masters(model, num_wrapped)
    if cache_casts:
        cache_casts_per_optimizer_step(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    generator = torch.Generator(device="cuda").manual_seed(dist.get_rank())
    outputs, grads = [], []
    for _ in range(steps):
        for _ in range(micro_steps):
            x = torch.randn(512, DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
            out = model(x)
            out.float().square().mean().backward()
            outputs.append(out.detach())
        grads.append([p.grad.to_local().clone() for p in model.parameters()])
        optimizer.step()
        optimizer.zero_grad()
    return outputs, grads, gather_weights_parallel(model, model.state_dict())


def matches_bf16_all_gather_worker(rank: int, world_size: int, init_file: str, compiled: bool) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    mesh = init_device_mesh("cuda", (world_size,))
    plain = run_steps(False, world_size, mesh, compiled)
    gathered = run_steps(True, world_size, mesh, compiled)
    for step, (a, b) in enumerate(zip(plain[0], gathered[0])):
        assert torch.equal(bits(a), bits(b)), f"micro step {step}: outputs differ on rank {rank}"
    for step, (a, b) in enumerate(zip(plain[1], gathered[1])):
        for index, (grad_a, grad_b) in enumerate(zip(a, b)):
            assert torch.equal(bits(grad_a), bits(grad_b)), f"step {step}: gradient {index} differs on rank {rank}"
    assert plain[2].keys() == gathered[2].keys()
    for key, weight in gathered[2].items():
        assert type(weight) is torch.Tensor and torch.equal(bits(plain[2][key]), bits(weight)), f"transferred {key}"
    dist.destroy_process_group()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("world_size", [pytest.param(n, marks=needs_gpus(n)) for n in (1, 2)])
def test_fp8_all_gather_matches_the_bf16_all_gather_bitwise(tmp_path, world_size, compiled):
    """Over optimizer steps of several micro steps each, the FP8 all-gather gives the outputs and gradients of the bf16
    all-gather that each GEMM casts itself, bit for bit, and weight transfers read the same masters."""
    mp.spawn(matches_bf16_all_gather_worker, args=(world_size, str(tmp_path / "init"), compiled), nprocs=world_size)


@pytest.mark.parametrize("shards", [2, 4])
def test_shard_casts_stack_to_the_full_cast(shards):
    weight = torch.randn(2 * 128 * shards, 384, device="cuda", dtype=torch.bfloat16)
    full = Fp8LinearMaster(weight).cast(weight)
    parts = [Fp8LinearMaster(chunk).cast(chunk) for chunk in weight.chunk(shards)]
    for operand, *shard_operands in zip(full, *parts):
        assert torch.equal(bits(operand), bits(torch.cat(shard_operands)))


def test_shards_without_whole_blocks_keep_the_bf16_all_gather():
    linear = Float8BlockwiseLinear.from_linear(nn.Linear(DIM, 128 * 2 + 128, bias=False, device="cuda"))
    assert not all_gather_linear_weight_in_fp8(linear, 2)
    with pytest.raises(ValueError, match="whole 128-row blocks"):
        Fp8LinearMaster(linear.weight.data[:192]).cast(linear.weight.data[:192])


def test_uneven_shard_raises_on_every_rank():
    """FSDP gives the last rank of an uneven split a shorter shard; every rank raises instead of one waiting in the
    all-gather."""
    mesh = SimpleNamespace(size=lambda: 4)
    for rows in (2, 2, 2, 1):  # FSDP's chunks of 7 rows over 4 ranks
        with pytest.raises(ValueError, match="evenly"):
            Fp8LinearMaster(torch.zeros(rows, 256)).fsdp_pre_all_gather(mesh, (7, 256), None, None, BF16_PARAMS)


def cast_once_per_step_worker(rank: int, world_size: int, init_file: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    mesh = init_device_mesh("cuda", (world_size,))
    casts = []
    cast = Fp8LinearMaster.cast
    Fp8LinearMaster.cast = lambda self, shard: casts.append(1) or cast(self, shard)
    recast = run_steps(True, world_size, mesh, compiled=False)
    num_recasts = len(casts)
    casts.clear()
    cached = run_steps(True, world_size, mesh, compiled=False, cache_casts=True)
    # Two linears, two optimizer steps: one cast each per step, against one per all-gather
    assert len(casts) == 2 * 2 < num_recasts, (len(casts), num_recasts)
    for a, b in zip(
        recast[0] + [g for step in recast[1] for g in step], cached[0] + [g for step in cached[1] for g in step]
    ):
        assert torch.equal(bits(a), bits(b)), f"cached casts change the outputs or gradients on rank {rank}"
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [pytest.param(n, marks=needs_gpus(n)) for n in (1, 2)])
def test_casts_cached_per_optimizer_step(tmp_path, world_size):
    """With the casts cached per optimizer step, each weight is cast once per step, and the outputs and gradients
    stay bitwise those of a cast per all-gather, across optimizer steps that change the masters."""
    mp.spawn(cast_once_per_step_worker, args=(world_size, str(tmp_path / "init")), nprocs=world_size)
