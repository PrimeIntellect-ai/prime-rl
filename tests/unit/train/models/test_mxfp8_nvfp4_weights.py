import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.configs.components.trainer.moe import NVFP4MoEComputeConfig
from prime_rl.trainer.models.fusions import fuse_gate_up_projections
from prime_rl.trainer.models.layers import mxfp8_weights
from prime_rl.trainer.models.layers.expert_compute import MXFP8ExpertCompute
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.models.layers.mxfp8_linear import MXFP8Linear
from prime_rl.trainer.models.layers.mxfp8_weights import (
    all_gather_expert_weights_in_mxfp8,
    all_gather_linear_weight_in_mxfp8,
    link_phased_shards,
)
from prime_rl.trainer.models.layers.nvfp4_weights import all_gather_expert_weights_in_nvfp4
from prime_rl.trainer.models.layers.quantized_weights import clear_weight_casts

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="the MXFP8 and NVFP4 GEMMs need Blackwell (SM100)",
    ),
]

BF16_PARAMS = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
DIM, HIDDEN, EXPERTS = 256, 512, 8


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


WORLD_SIZES = [pytest.param(n, marks=needs_gpus(n)) for n in (1, 2)]


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def mxfp8_kernel():
    import prime_kernels

    return prime_kernels.load("mxfp8_moe")


def experts(compute) -> GroupedExperts:
    module = GroupedExperts(DIM, HIDDEN, EXPERTS, compute=compute).cuda()
    module.init_weights(0.05)
    fuse_gate_up_projections(module)
    return module


class MXFP8Block(nn.Module):
    """An MXFP8 linear feeding MXFP8 routed experts, with one token group per expert."""

    def __init__(self, gathered: bool, world_size: int, wgrad_with_hp: bool):
        super().__init__()
        linear = nn.Linear(DIM, DIM * world_size, bias=False, device="cuda", dtype=torch.float32)
        nn.init.normal_(linear.weight, std=0.05)
        linear.weight.data[:32, :32] *= 40  # a block with a far larger scale than its neighbours
        self.proj = MXFP8Linear.from_linear(linear, wgrad_with_hp=wgrad_with_hp)
        self.down = nn.Linear(DIM * world_size, DIM, bias=False, device="cuda", dtype=torch.float32)
        self.experts = experts(MXFP8ExpertCompute(mxfp8_kernel(), high_precision_wgrad=wgrad_with_hp))
        if gathered:
            assert all_gather_linear_weight_in_mxfp8(self.proj, world_size)
            all_gather_expert_weights_in_mxfp8(self.experts, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(self.proj(x))
        counts = torch.full((EXPERTS,), x.shape[0] // EXPERTS, device=x.device, dtype=torch.int32)
        return self.experts(h, counts)


class NVFP4Block(nn.Module):
    """A linear feeding NVFP4 routed experts, with one token group per expert."""

    def __init__(self, gathered: bool, world_size: int, wgrad_with_hp: bool):
        super().__init__()
        from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute

        self.proj = nn.Linear(DIM, DIM, bias=False, device="cuda", dtype=torch.float32)
        compute = NVFP4ExpertCompute(
            mxfp8_kernel(), four_over_six=False, flashinfer_env=NVFP4MoEComputeConfig().flashinfer_env
        )
        self.experts = experts(compute)
        if gathered:
            all_gather_expert_weights_in_nvfp4(self.experts, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        counts = torch.full((EXPERTS,), x.shape[0] // EXPERTS, device=x.device, dtype=torch.int32)
        return self.experts(self.proj(x), counts)


class Model(nn.Module):
    """A checkpointed block in its own FSDP unit, which FSDP gathers again for the backward, and an MXFP8 head in the
    root unit, which FSDP keeps gathered from the forward to the backward."""

    def __init__(self, block: type[nn.Module], gathered: bool, world_size: int, wgrad_with_hp: bool, compiled: bool):
        super().__init__()
        torch.manual_seed(0)
        self.block = checkpoint_wrapper(block(gathered, world_size, wgrad_with_hp))
        linear = nn.Linear(DIM, DIM, bias=False, device="cuda", dtype=torch.float32)
        nn.init.normal_(linear.weight, std=0.05)
        self.head = MXFP8Linear.from_linear(linear, wgrad_with_hp=wgrad_with_hp)
        if gathered:
            assert all_gather_linear_weight_in_mxfp8(self.head, world_size)
        if compiled:
            self.block.compile()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block(x))


def spawn(worker, world_size: int, tmp_path, *args) -> None:
    mp.spawn(worker, args=(world_size, str(tmp_path / "init"), *args), nprocs=world_size)


def init_worker(rank: int, world_size: int, init_file: str):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    return init_device_mesh("cuda", (world_size,))


def run_steps(block, gathered, world_size, mesh, compiled, wgrad_with_hp, steps: int = 2, micro_steps: int = 3):
    """Outputs and gradients of a few optimizer steps of FSDP-sharded `Model` micro steps."""
    model = Model(block, gathered, world_size, wgrad_with_hp, compiled)
    fully_shard(model.block, mesh=mesh, mp_policy=BF16_PARAMS)
    fully_shard(model, mesh=mesh, mp_policy=BF16_PARAMS)
    link_phased_shards(model)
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
    return outputs, grads


def matches_plain_fsdp_worker(rank, world_size, init_file, block, compiled, wgrad_with_hp) -> None:
    mesh = init_worker(rank, world_size, init_file)
    plain = run_steps(block, False, world_size, mesh, compiled, wgrad_with_hp)
    gathered = run_steps(block, True, world_size, mesh, compiled, wgrad_with_hp)
    for step, (a, b) in enumerate(zip(plain[0], gathered[0])):
        assert torch.equal(bits(a), bits(b)), f"micro step {step}: outputs differ on rank {rank}"
    for step, (a, b) in enumerate(zip(plain[1], gathered[1])):
        for index, (grad_a, grad_b) in enumerate(zip(a, b)):
            assert torch.equal(bits(grad_a), bits(grad_b)), f"step {step}: gradient {index} differs on rank {rank}"
    dist.destroy_process_group()


@pytest.mark.parametrize("wgrad_with_hp", [False, True], ids=["mxfp8_wgrad", "hp_wgrad"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_mxfp8_all_gather_matches_the_bf16_all_gather_bitwise(tmp_path, world_size, compiled, wgrad_with_hp):
    """Over optimizer steps of several checkpointed micro steps each, the MXFP8 all-gather gives the outputs and
    gradients of the bf16 all-gather that each GEMM casts itself, bit for bit."""
    spawn(matches_plain_fsdp_worker, world_size, tmp_path, MXFP8Block, compiled, wgrad_with_hp)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_nvfp4_all_gather_matches_the_bf16_all_gather_bitwise(tmp_path, world_size):
    """The NVFP4 expert all-gather gives the outputs and gradients of the bf16 all-gather, bit for bit."""
    spawn(matches_plain_fsdp_worker, world_size, tmp_path, NVFP4Block, False, False)


def test_one_cast_per_optimizer_step(tmp_path, monkeypatch):
    """Every micro step's forward, recompute and backward reuse the shard casts until `clear_weight_casts`."""
    casts = []
    for cls in (mxfp8_weights.MXFP8LinearShard, mxfp8_weights.MXFP8ExpertShard):
        monkeypatch.setattr(cls, "cast", lambda self, shard, cast=cls.cast: casts.append(1) or cast(self, shard))
    mesh = init_worker(0, 1, str(tmp_path / "init"))
    try:
        run_steps(MXFP8Block, True, 1, mesh, compiled=False, wgrad_with_hp=True, steps=2, micro_steps=4)
    finally:
        dist.destroy_process_group()
    # Two linears and two expert weights per step
    assert len(casts) == 2 * 4
