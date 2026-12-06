import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.models.layers import fp8_weights
from prime_rl.trainer.models.layers.expert_compute import DeepGemmFP8ExpertCompute
from prime_rl.trainer.models.layers.fp8_linear import Float8BlockwiseLinear
from prime_rl.trainer.models.layers.fp8_weights import all_gather_dense_weight_in_fp8, all_gather_expert_weights_in_fp8
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.models.layers.quantized_weights import clear_weight_casts
from prime_rl.utils.weights import gather_weights_parallel

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="DeepGEMM's FP8 GEMMs and the Triton fp8e4nv casts need Hopper (SM90) or newer",
    ),
]

BF16_PARAMS = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
DIM, HIDDEN, EXPERTS = 256, 512, 8


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


WORLD_SIZES = [pytest.param(n, marks=needs_gpus(n)) for n in (1, 2)]


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


class Block(nn.Module):
    """An FP8 linear feeding FP8 routed experts, with one token group per expert."""

    def __init__(self, quantized_all_gather: bool, world_size: int):
        super().__init__()
        torch.manual_seed(0)
        linear = nn.Linear(DIM, DIM * world_size, bias=False, device="cuda", dtype=torch.float32)
        nn.init.normal_(linear.weight, std=0.05)
        linear.weight.data[:128, :128] *= 40  # a block with a far larger scale than its neighbours
        self.proj = Float8BlockwiseLinear.from_linear(linear)
        self.down = nn.Linear(DIM * world_size, DIM, bias=False, device="cuda", dtype=torch.float32)
        self.experts = GroupedExperts(DIM, HIDDEN, EXPERTS, compute=DeepGemmFP8ExpertCompute()).cuda()
        self.experts.init_weights(0.05)
        if quantized_all_gather:
            assert all_gather_dense_weight_in_fp8(self.proj, world_size)
            all_gather_expert_weights_in_fp8(self.experts, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(self.proj(x))
        counts = torch.full((EXPERTS,), x.shape[0] // EXPERTS, device=x.device, dtype=torch.int32)
        return self.experts(h, counts)


def spawn(worker, world_size: int, tmp_path, *args) -> None:
    mp.spawn(worker, args=(world_size, str(tmp_path / "init"), *args), nprocs=world_size)


def init_worker(rank: int, world_size: int, init_file: str):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    return init_device_mesh("cuda", (world_size,))


def run_steps(quantized_all_gather: bool, world_size: int, mesh, compiled: bool, steps: int = 2, micro_steps: int = 3):
    """Outputs, gradients and transferred weights of a few optimizer steps of FSDP-sharded `Block` micro steps."""
    model = Block(quantized_all_gather, world_size)
    if compiled:
        model.compile()
    fully_shard(model, mesh=mesh, mp_policy=BF16_PARAMS)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    generator = torch.Generator(device="cuda").manual_seed(dist.get_rank())
    outputs, grads = [], []
    for _ in range(steps):
        for _ in range(micro_steps):
            x = torch.randn(EXPERTS * 128, DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
            out = model(x)
            out.float().square().mean().backward()
            outputs.append(out.detach())
        grads.append([p.grad.to_local().clone() for p in model.parameters()])
        clear_weight_casts()
        optimizer.step()
        optimizer.zero_grad()
    return outputs, grads, gather_weights_parallel(model)


def matches_plain_fsdp_worker(rank: int, world_size: int, init_file: str, compiled: bool) -> None:
    mesh = init_worker(rank, world_size, init_file)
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
@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_fp8_all_gather_matches_the_bf16_all_gather_bitwise(tmp_path, world_size, compiled):
    """Over optimizer steps of several micro steps each, the FP8 all-gather gives the outputs and gradients of the bf16
    all-gather that each GEMM casts itself, bit for bit, and weight transfers read the same masters."""
    spawn(matches_plain_fsdp_worker, world_size, tmp_path, compiled)


def test_one_cast_per_optimizer_step(tmp_path, monkeypatch):
    """Every micro step's forward, recompute and backward reuses the shard casts until `clear_weight_casts`."""
    casts = []
    cast = fp8_weights.grouped_per_block_cast_to_fp8_triton
    monkeypatch.setattr(
        fp8_weights, "grouped_per_block_cast_to_fp8_triton", lambda *args: casts.append(1) or cast(*args)
    )
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        run_steps(True, 1, init_device_mesh("cuda", (1,)), compiled=False, steps=2, micro_steps=4)
    finally:
        dist.destroy_process_group()
    # One linear and three expert weights per step
    assert len(casts) == 2 * 4
