from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.models.layers.fp8_linear import (
    Float8BlockwiseLinear,
    Fp8LinearMaster,
    all_gather_linear_weight_in_fp8,
)
from prime_rl.trainer.models.layers.quantized_weights import (
    QuantizedMaster,
    all_gather_expert_weights,
    cache_casts_per_optimizer_step,
    num_masters,
    state_dict_holds_masters,
)
from prime_rl.utils.weights import gather_weights_parallel


def capability(major: int, exact: bool, reason: str):
    has = torch.cuda.is_available() and (
        torch.cuda.get_device_capability()[0] == major if exact else torch.cuda.get_device_capability()[0] >= major
    )
    return pytest.mark.skipif(not has, reason=reason)


SM90 = capability(
    9, exact=False, reason="DeepGEMM's FP8 GEMMs and the Triton fp8e4nv casts need Hopper (SM90) or newer"
)
SM100 = capability(10, exact=True, reason="the MXFP8 and NVFP4 GEMMs need Blackwell (SM100)")
pytestmark = [pytest.mark.gpu]

BF16_PARAMS = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
DIM, EXPERTS = 256, 8


def mega_moe_available() -> bool:
    if not torch.cuda.is_available():
        return False
    from prime_rl.trainer.models.layers.mega_moe import mega_moe_available

    return mega_moe_available("mxfp8")


MEGA_MOE = pytest.mark.skipif(not mega_moe_available(), reason="needs prime-mega-moe's MXFP8 kernels (SM100)")


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


def bits(t: torch.Tensor) -> torch.Tensor:
    return (
        t.view(torch.uint8) if t.element_size() == 1 else t.view(torch.int16 if t.element_size() == 2 else torch.int32)
    )


def mxfp8_kernel():
    import prime_kernels

    return prime_kernels.load("mxfp8_moe")


def linear(rows: int, columns: int) -> nn.Linear:
    module = nn.Linear(columns, rows, bias=False, device="cuda")
    nn.init.normal_(module.weight, std=0.05)
    module.weight.data[:32, :32] *= 40  # a block with a far larger scale than its neighbours
    return module


def mxfp8_linear(rows: int, columns: int, wgrad_with_hp: bool):
    from prime_rl.trainer.models.layers.mxfp8_linear import MXFP8Linear

    return MXFP8Linear.from_linear(linear(rows, columns), wgrad_with_hp=wgrad_with_hp)


def gather_mxfp8_linear(module: nn.Module, world_size: int) -> None:
    from prime_rl.trainer.models.layers.mxfp8_weights import all_gather_linear_weight_in_mxfp8

    assert all_gather_linear_weight_in_mxfp8(module, world_size)


def experts(compute):
    from prime_rl.trainer.models.fusions import fuse_gate_up_projections
    from prime_rl.trainer.models.layers.moe import GroupedExperts

    module = GroupedExperts(DIM, 512, EXPERTS, compute=compute).cuda()
    module.init_weights(0.05)
    fuse_gate_up_projections(module)
    return module


class FP8Block(nn.Module):
    """Two FP8 linears."""

    def __init__(self, gathered: bool, world_size: int, wgrad_with_hp: bool):
        super().__init__()
        self.up = Float8BlockwiseLinear.from_linear(linear(128 * world_size * 2, DIM))
        self.down = Float8BlockwiseLinear.from_linear(linear(DIM, 128 * world_size * 2))
        if gathered:
            assert all_gather_linear_weight_in_fp8(self.up, world_size)
            assert all_gather_linear_weight_in_fp8(self.down, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.up(x))


class MXFP8Block(nn.Module):
    """An MXFP8 linear feeding MXFP8 routed experts, with one token group per expert."""

    def __init__(self, gathered: bool, world_size: int, wgrad_with_hp: bool):
        super().__init__()
        from prime_rl.trainer.models.layers.expert_compute import MXFP8ExpertCompute

        self.proj = mxfp8_linear(DIM * world_size, DIM, wgrad_with_hp)
        self.down = nn.Linear(DIM * world_size, DIM, bias=False, device="cuda")
        compute = MXFP8ExpertCompute(mxfp8_kernel(), high_precision_wgrad=wgrad_with_hp)
        self.experts = experts(compute)
        if gathered:
            gather_mxfp8_linear(self.proj, world_size)
            all_gather_expert_weights(self.experts, compute.quantized_master_cls, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        counts = torch.full((EXPERTS,), x.shape[0] // EXPERTS, device=x.device, dtype=torch.int32)
        return self.experts(self.down(self.proj(x)), counts)


class NVFP4Block(nn.Module):
    """A linear feeding NVFP4 routed experts, with one token group per expert."""

    def __init__(self, gathered: bool, world_size: int, wgrad_with_hp: bool):
        super().__init__()
        from prime_rl.configs.components.trainer.moe import NVFP4MoEComputeConfig
        from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute

        self.proj = nn.Linear(DIM, DIM, bias=False, device="cuda")
        compute = NVFP4ExpertCompute(
            mxfp8_kernel(), four_over_six=False, flashinfer_env=NVFP4MoEComputeConfig().flashinfer_env
        )
        self.experts = experts(compute)
        if gathered:
            all_gather_expert_weights(self.experts, compute.quantized_master_cls, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        counts = torch.full((EXPERTS,), x.shape[0] // EXPERTS, device=x.device, dtype=torch.int32)
        return self.experts(self.proj(x), counts)


class Model(nn.Module):
    """A checkpointed block in its own FSDP unit, which FSDP gathers again for the backward, and a head of the
    block's format in the root unit, which FSDP keeps gathered from the forward to the backward."""

    def __init__(self, block: type[nn.Module], gathered: bool, world_size: int, wgrad_with_hp: bool, compiled: bool):
        super().__init__()
        torch.manual_seed(0)
        self.block = checkpoint_wrapper(block(gathered, world_size, wgrad_with_hp))
        if block is FP8Block:
            self.head = Float8BlockwiseLinear.from_linear(linear(128 * world_size, DIM))
            if gathered:
                assert all_gather_linear_weight_in_fp8(self.head, world_size)
        else:
            self.head = mxfp8_linear(32 * world_size, DIM, wgrad_with_hp)
            if gathered:
                gather_mxfp8_linear(self.head, world_size)
        if compiled:
            self.block.compile()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block(x))


def run_steps(
    block,
    gathered,
    world_size,
    mesh,
    compiled,
    wgrad_with_hp,
    steps: int = 2,
    micro_steps: int = 3,
    cache_casts: bool = False,
):
    """Outputs, gradients and transferred weights of a few optimizer steps of FSDP-sharded `Model` micro steps."""
    model = Model(block, gathered, world_size, wgrad_with_hp, compiled)
    num_wrapped = num_masters(model)
    assert (num_wrapped > 0) == gathered
    fully_shard(model.block, mesh=mesh, mp_policy=BF16_PARAMS)
    fully_shard(model, mesh=mesh, mp_policy=BF16_PARAMS)
    state_dict_holds_masters(model, num_wrapped)
    if cache_casts:
        cache_casts_per_optimizer_step(model)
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
        optimizer.step()
        optimizer.zero_grad()
    return outputs, grads, gather_weights_parallel(model, model.state_dict())


def matches_bf16_all_gather_worker(rank, world_size, init_file, block, compiled, wgrad_with_hp) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    mesh = init_device_mesh("cuda", (world_size,))
    plain = run_steps(block, False, world_size, mesh, compiled, wgrad_with_hp)
    gathered = run_steps(block, True, world_size, mesh, compiled, wgrad_with_hp)
    for step, (a, b) in enumerate(zip(plain[0], gathered[0])):
        assert torch.equal(bits(a), bits(b)), f"micro step {step}: outputs differ on rank {rank}"
    for step, (a, b) in enumerate(zip(plain[1], gathered[1])):
        for index, (grad_a, grad_b) in enumerate(zip(a, b)):
            assert torch.equal(bits(grad_a), bits(grad_b)), f"step {step}: gradient {index} differs on rank {rank}"
    assert plain[2].keys() == gathered[2].keys()
    for key, weight in gathered[2].items():
        assert type(weight) is torch.Tensor and torch.equal(bits(plain[2][key]), bits(weight)), f"transferred {key}"
    dist.destroy_process_group()


def gpus(*counts: int):
    return [pytest.param(n, marks=needs_gpus(n)) for n in counts]


# NVFP4 and the MXFP8 experts keep the bf16 all-gather on a one-rank mesh
@pytest.mark.parametrize(
    ("block", "world_size", "wgrad_with_hp"),
    [
        *(pytest.param(FP8Block, n, False, marks=[SM90, needs_gpus(n)], id=f"fp8-{n}gpu") for n in (1, 2)),
        *(
            pytest.param(MXFP8Block, n, hp, marks=[SM100, needs_gpus(n)], id=f"mxfp8-{wgrad}-{n}gpu")
            for n in (1, 2)
            for hp, wgrad in ((False, "mxfp8_wgrad"), (True, "hp_wgrad"))
        ),
        pytest.param(NVFP4Block, 2, False, marks=[SM100, needs_gpus(2)], id="nvfp4-2gpu"),
    ],
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_quantized_all_gather_matches_the_bf16_all_gather_bitwise(tmp_path, block, world_size, wgrad_with_hp, compiled):
    """Over optimizer steps of several checkpointed micro steps each, the quantized all-gather gives the outputs and
    gradients of the bf16 all-gather that each GEMM casts itself, bit for bit, and weight transfers read the same
    masters."""
    mp.spawn(
        matches_bf16_all_gather_worker,
        args=(world_size, str(tmp_path / "init"), block, compiled, wgrad_with_hp),
        nprocs=world_size,
    )


def cast_once_per_step_worker(rank, world_size, init_file, block, wgrad_with_hp) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    mesh = init_device_mesh("cuda", (world_size,))
    # Building the model imports the format's masters
    num_wrapped = num_masters(Model(block, True, world_size, wgrad_with_hp, compiled=False))
    casts, subclasses = [], list(QuantizedMaster.__subclasses__())
    while subclasses:
        master_cls = subclasses.pop()
        subclasses += master_cls.__subclasses__()
        if "cast" in master_cls.__dict__:
            original = master_cls.cast
            master_cls.cast = lambda self, shard, original=original: casts.append(1) or original(self, shard)
    args = (block, True, world_size, mesh, False, wgrad_with_hp)
    recast = run_steps(*args)
    num_recasts = len(casts)
    casts.clear()
    cached = run_steps(*args, cache_casts=True)
    # One cast per weight per optimizer step (2 steps), against one per all-gather
    assert len(casts) == 2 * num_wrapped < num_recasts, (len(casts), num_recasts)
    for a, b in zip(
        recast[0] + [g for step in recast[1] for g in step], cached[0] + [g for step in cached[1] for g in step]
    ):
        assert torch.equal(bits(a), bits(b)), f"cached casts change the outputs or gradients on rank {rank}"
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("block", "world_size", "wgrad_with_hp"),
    [
        *(pytest.param(FP8Block, n, False, marks=[SM90, needs_gpus(n)], id=f"fp8-{n}gpu") for n in (1, 2)),
        *(pytest.param(MXFP8Block, n, False, marks=[SM100, needs_gpus(n)], id=f"mxfp8-{n}gpu") for n in (1, 2)),
        pytest.param(NVFP4Block, 2, False, marks=[SM100, needs_gpus(2)], id="nvfp4-2gpu"),
    ],
)
def test_casts_cached_per_optimizer_step(tmp_path, block, world_size, wgrad_with_hp):
    """With the casts cached per optimizer step, each weight is cast once per step, and the outputs and gradients stay
    bitwise those of a cast per all-gather, across optimizer steps that change the masters."""
    mp.spawn(
        cast_once_per_step_worker,
        args=(world_size, str(tmp_path / "init"), block, wgrad_with_hp),
        nprocs=world_size,
    )


def fp8_linear_master(weight):
    return Fp8LinearMaster(weight)


def mxfp8_linear_master(weight):
    from torchao.prototype.mx_formats import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    from prime_rl.trainer.models.layers.mxfp8_weights import MXFP8LinearMaster

    return MXFP8LinearMaster(weight, KernelPreference.AUTO, ScaleCalculationMode.RCEIL)


def mxfp8_expert_master(weight):
    from prime_rl.trainer.models.layers.mxfp8_weights import MXFP8ExpertMaster

    return MXFP8ExpertMaster(weight)


def mega_moe_gate_up_master(weight):
    from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master

    return MegaMoeMXFP8Master(weight, True)


def mega_moe_down_master(weight):
    from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master

    return MegaMoeMXFP8Master(weight, False)


def nvfp4_expert_master(weight):
    from prime_rl.trainer.models.layers.nvfp4_weights import NVFP4ExpertMaster

    return NVFP4ExpertMaster(weight)


@pytest.mark.parametrize(
    ("master", "rows_per_shard", "shape"),
    [
        pytest.param(fp8_linear_master, 256, (384,), marks=SM90, id="fp8_linear"),
        pytest.param(mxfp8_linear_master, 64, (384,), marks=SM100, id="mxfp8_linear"),
        pytest.param(mxfp8_expert_master, 2, (256, 128), marks=SM100, id="mxfp8_experts"),
        pytest.param(nvfp4_expert_master, 2, (256, 128), marks=SM100, id="nvfp4_experts"),
        pytest.param(mega_moe_gate_up_master, 2, (512, 256), marks=[SM100, MEGA_MOE], id="mega_moe_gate_up"),
        pytest.param(mega_moe_down_master, 2, (256, 256), marks=[SM100, MEGA_MOE], id="mega_moe_down"),
    ],
)
@pytest.mark.parametrize("shards", [2, 4])
def test_shard_casts_stack_to_the_full_cast(master, rows_per_shard, shape, shards):
    """Each rank's cast of its shard, concatenated over the ranks as FSDP's all-gather does, is the full weight's
    cast."""
    weight = torch.randn(rows_per_shard * shards, *shape, device="cuda", dtype=torch.bfloat16)
    weight[:1] *= 40
    full = master(weight).cast(weight)
    parts = [master(chunk).cast(chunk) for chunk in weight.chunk(shards)]
    for operand, *shard_operands in zip(full, *parts):
        assert torch.equal(bits(operand), bits(torch.cat(shard_operands)))


@SM100
@pytest.mark.parametrize("wgrad_with_hp", [False, True], ids=["mxfp8_wgrad", "hp_wgrad"])
def test_mxfp8_linear_on_a_bf16_weight_is_torchaos_mx_mm(wgrad_with_hp):
    """Without the all-gather, the MXFP8 linear computes what torchao's `mx_mm` does, bit for bit."""
    from torchao.prototype.moe_training.mxfp8_linear import _to_mxfp8_then_scaled_mm

    module = mxfp8_linear(512, DIM, wgrad_with_hp)
    weight = module.weight.detach().bfloat16().requires_grad_()
    x = torch.randn(4, 128, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    module.weight = nn.Parameter(weight)
    ours = module(x)
    grads = torch.autograd.grad(ours.float().square().mean(), (x, module.weight))
    reference = _to_mxfp8_then_scaled_mm(
        x, weight, module.kernel_preference, module.scale_calculation_mode, wgrad_with_hp=wgrad_with_hp
    )
    reference_grads = torch.autograd.grad(reference.float().square().mean(), (x, weight))
    assert torch.equal(bits(ours), bits(reference))
    for grad, reference_grad in zip(grads, reference_grads):
        assert torch.equal(bits(grad), bits(reference_grad))


@SM100
@pytest.mark.parametrize("wgrad_with_hp", [False, True], ids=["mxfp8_wgrad", "hp_wgrad"])
def test_mxfp8_grouped_gemm_on_a_bf16_weight_is_prime_kernels(wgrad_with_hp):
    """Without the all-gather, the MXFP8 grouped GEMM computes what prime-kernels' does, bit for bit."""
    from prime_rl.trainer.models.layers.mxfp8_grouped_gemm import mxfp8_grouped_gemm
    from prime_rl.trainer.models.layers.mxfp8_weights import grouped_gemm_module

    gemm_module = grouped_gemm_module()
    weight = (torch.randn(EXPERTS, 512, DIM, device="cuda") * 0.05).bfloat16().requires_grad_()
    x = torch.randn(EXPERTS * 128, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.arange(1, EXPERTS + 1, device="cuda", dtype=torch.int32) * 128
    ours = mxfp8_grouped_gemm(
        x, weight.transpose(-2, -1), offsets, gemm_module=gemm_module, high_precision_wgrad=wgrad_with_hp
    )
    reference = gemm_module.grouped_gemm(x, weight.transpose(-2, -1), offsets, high_precision_wgrad=wgrad_with_hp)
    assert torch.equal(bits(ours), bits(reference))
    grads = torch.autograd.grad(ours.float().square().mean(), (x, weight))
    reference_grads = torch.autograd.grad(reference.float().square().mean(), (x, weight))
    for grad, reference_grad in zip(grads, reference_grads):
        assert torch.equal(bits(grad), bits(reference_grad))


@SM90
def test_fp8_shards_without_whole_blocks_keep_the_bf16_all_gather():
    module = Float8BlockwiseLinear.from_linear(nn.Linear(DIM, 128 * 2 + 128, bias=False, device="cuda"))
    assert not all_gather_linear_weight_in_fp8(module, 2)
    with pytest.raises(ValueError, match="whole 128-row blocks"):
        Fp8LinearMaster(module.weight.data[:192]).cast(module.weight.data[:192])


def test_uneven_shard_raises_on_every_rank():
    """FSDP gives the last rank of an uneven split a shorter shard; every rank raises instead of one waiting in the
    all-gather."""
    mesh = SimpleNamespace(size=lambda: 4)
    for rows in (2, 2, 2, 1):  # FSDP's chunks of 7 rows over 4 ranks
        with pytest.raises(ValueError, match="evenly"):
            Fp8LinearMaster(torch.zeros(rows, 256)).fsdp_pre_all_gather(mesh, (7, 256), None, None, BF16_PARAMS)


@SM100
@MEGA_MOE
@pytest.mark.parametrize("gate_up", [True, False])
def test_fused_mega_moe_cast_matches_both_operand_layouts(gate_up):
    from prime_rl.trainer.models.kernels import fused_weight
    from prime_rl.trainer.models.layers.mega_moe import mxfp8_down_operands, mxfp8_gate_up_operands
    from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master

    w = torch.randn(2, 4096, 4096 if gate_up else 2048, device="cuda", dtype=torch.bfloat16)
    if not fused_weight.supported(w, gate_up):
        pytest.skip("requires SM100")
    w[:, :32, :128] = 0
    w[:, 32:64, :128] = 1e-11
    if gate_up:
        row, col = mxfp8_gate_up_operands(w, transposed=True)
    else:
        row, col = mxfp8_down_operands(w, forward=True, transposed=True)
    actual = MegaMoeMXFP8Master(w, gate_up).cast(w)
    for packed, expected in zip(actual, (row[0], row[1].mT, col[0], col[1].mT), strict=True):
        assert packed.stride() == expected.stride()
        assert torch.equal(packed.view(torch.uint8), expected.view(torch.uint8))


MEGA_E, MEGA_K, MEGA_H, MEGA_I, MEGA_T = 16, 4, 1024, 512, 512


def mega_moe_experts(gathered: bool, rank: int, local_experts: int):
    from prime_rl.trainer.models.fusions import fuse_gate_up_projections
    from prime_rl.trainer.models.layers.activations import ClampedSilu
    from prime_rl.trainer.models.layers.moe import GroupedExperts
    from prime_rl.trainer.models.layers.mxfp8_weights import MegaMoeMXFP8Master

    torch.manual_seed(1 + rank)
    module = GroupedExperts(MEGA_H, MEGA_I, local_experts, activation=ClampedSilu(10.0)).cuda()
    module.init_weights(0.02)
    fuse_gate_up_projections(module)
    module.to(torch.bfloat16)
    if gathered:  # what a one-rank FSDP mesh would all-gather: the master's cast of the local experts
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(module, name).data
            master = MegaMoeMXFP8Master(weight, name == "gate_up_proj")
            module.register_parameter(name, nn.Parameter(master.gathered(master.cast(weight), torch.bfloat16)))
    return module


def mega_moe_worker(rank: int, world_size: int, init_file: str, llep: bool, compiled: bool) -> None:
    import torch.nn.functional as F

    from prime_rl.configs.components.trainer.moe import MegaMoeLLEPConfig
    from prime_rl.trainer.models.layers.llep_mega_moe import LLEPMegaMoEExpertCompute
    from prime_rl.trainer.models.layers.mega_moe import MegaMoEExpertCompute

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )
    group = dist.group.WORLD
    num_sms = torch.cuda.get_device_properties(rank).multi_processor_count - 32
    args = (MEGA_E, MEGA_K, MEGA_H, MEGA_I, group, MEGA_T, num_sms)
    compute = (
        LLEPMegaMoEExpertCompute(*args, MegaMoeLLEPConfig(), precision="mxfp8")
        if llep
        else MegaMoEExpertCompute(*args, precision="mxfp8")
    )
    generator = torch.Generator().manual_seed(5 + rank)
    indices = torch.stack([torch.randperm(MEGA_E, generator=generator)[:MEGA_K] for _ in range(MEGA_T)]).cuda()
    scores = (F.softmax(torch.randn(MEGA_T, MEGA_K, generator=generator), dim=-1) * 1.5).cuda()
    x = torch.randn(MEGA_T, MEGA_H, generator=generator).cuda().bfloat16()
    dy = (torch.randn(MEGA_T, MEGA_H, generator=generator) * 1e-3).cuda().bfloat16()

    def run(gathered: bool):
        experts = mega_moe_experts(gathered, rank, MEGA_E // world_size)
        fn = torch.compile(compute) if compiled else compute
        x_, scores_ = x.clone().requires_grad_(), scores.clone().requires_grad_()
        y = fn(experts, x_, scores_, indices)
        y.backward(dy)
        return y.detach(), x_.grad, scores_.grad, experts.gate_up_proj.grad, experts.down_proj.grad

    def deviation(a, b) -> float:
        squares = torch.tensor([(a.float() - b.float()).square().sum(), b.float().square().sum()], device="cuda")
        dist.all_reduce(squares)
        return (squares[0] / squares[1]).sqrt().item()

    plain, again, gathered = run(False), run(False), run(True)
    for name, a, b, c in zip(("y", "dx", "dscores", "dw1", "dw2"), plain, again, gathered):
        if name in ("y", "dx"):
            assert torch.equal(bits(a), bits(c)), f"{name} differs on rank {rank}"
        else:  # the kernels accumulate these with atomics: the gathered run differs as two plain runs do
            assert deviation(c, a) <= max(4 * deviation(b, a), 1e-6), f"{name} differs beyond run-to-run noise"
    dist.barrier()
    compute.destroy()
    dist.destroy_process_group()


@SM100
@MEGA_MOE
@needs_gpus(2)
@pytest.mark.parametrize("llep", [False, True], ids=["mega_moe", "llep"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_mega_moe_on_all_gathered_weights_matches_the_bf16_weights(tmp_path, llep, compiled):
    """Mega MoE (and LLEP) on MXFP8 all-gathered expert weights gives the output and input gradient of the bf16 weights
    bit for bit, and their weight and routing gradients up to the kernels' run-to-run noise."""
    mp.spawn(mega_moe_worker, args=(2, str(tmp_path / "init"), llep, compiled), nprocs=2)
