import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.distributed.per_rank.copy_engine_transport import copy_engine_transport
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import GatheredTokenDispatcher
from prime_rl.trainer.distributed.per_rank.gathered_fp8 import GatheredFp8Compute
from prime_rl.trainer.distributed.per_rank.transport import nccl_transport
from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight
from prime_rl.trainer.models.kernels.fp8_utils import (
    GROUP_ALIGNMENT,
    grouped_per_block_cast_to_fp8_triton,
    ue8m0_for_device,
)
from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertMaster, Fp8ExpertWeight, GatheredFp8ExpertMaster
from prime_rl.trainer.models.layers.quantized_weights import all_gather_expert_weights

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="the FP8 weight casts use Triton fp8e4nv, which needs Hopper (SM90) or newer",
    ),
]

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="the gathered experts need SM90: its GEMM configs, weight-gradient kernel and fp32 block scales",
)

BF16_PARAMS = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
FP8_RTOL = 0.1


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


def spawn(worker, world_size: int, tmp_path, *args) -> None:
    mp.spawn(worker, args=(world_size, str(tmp_path / "init"), *args), nprocs=world_size)


def init_worker(rank: int, world_size: int, init_file: str):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    return init_device_mesh("cuda", (world_size,))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


def gathered(module: nn.Module, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    module.unshard()
    weight = getattr(module, name)
    data, scale = weight._data.clone(), weight._scale.clone()
    module.reshard()
    return data, scale


class Experts(nn.Module):
    def __init__(self, experts: int, width: int, latent: int):
        super().__init__()
        torch.manual_seed(0)
        self.gate_up_proj = nn.Parameter(torch.randn(experts, 2 * width, latent, device="cuda") * latent**-0.5)
        self.down_proj = nn.Parameter(torch.randn(experts, latent, width, device="cuda") * width**-0.5)


def expert_gather_worker(rank: int, world_size: int, init_file: str) -> None:
    mesh = init_worker(rank, world_size, init_file)
    experts = Experts(experts=4, width=128, latent=256)
    full = {name: param.detach().clone() for name, param in experts.named_parameters()}
    ue8m0 = ue8m0_for_device()
    all_gather_expert_weights(experts, Fp8ExpertMaster if ue8m0 else GatheredFp8ExpertMaster, world_size)
    fully_shard(experts, mesh=mesh, mp_policy=BF16_PARAMS)
    for name, interleave in (("gate_up_proj", not ue8m0), ("down_proj", False)):
        data, scale = gathered(experts, name)
        weight = full[name].bfloat16()
        if not ue8m0:
            expected_data, expected_scale = cast_weight(weight.contiguous(), interleave=interleave)
            assert torch.equal(bits(data), bits(expected_data)), f"{name}: gathered FP8 blocks differ on rank {rank}"
            assert torch.equal(scale, expected_scale), f"{name}: gathered block scales differ on rank {rank}"
        if not interleave:
            grouped_data, grouped_scale = grouped_per_block_cast_to_fp8_triton(weight, ue8m0, GROUP_ALIGNMENT)
            assert torch.equal(bits(data), bits(grouped_data)), f"{name}: not the grouped path's cast on rank {rank}"
            assert torch.equal(scale, grouped_scale), f"{name}: not the grouped path's scales on rank {rank}"
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [pytest.param(n, marks=needs_gpus(n)) for n in (1, 2, 4)])
def test_expert_weights_gather_to_the_blocks_of_the_full_master_weight(tmp_path, world_size):
    """FSDP's FP8 all-gather of 3-D expert weights gives every rank the grouped FP8 path's cast of the bf16 rounding of
    the full master weight, bitwise. On SM90 that is also `cast_weight` of it, checked with the gate_up rows
    interleaved as the gathered experts take them; SM100's power-of-two scales have no interleaved cast."""
    spawn(expert_gather_worker, world_size, tmp_path)


class ExpertWeights(nn.Module):
    def __init__(self, gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
        super().__init__()
        self.gate_up_proj, self.down_proj = gate_up_proj, down_proj


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.float() - reference.float()).norm() / reference.float().norm()).item()


def gathered_run(compute, weights: ExpertWeights, x, scores, selected, probe, transport=None):
    group = dist.group.WORLD
    transport = transport or copy_engine_transport(group)
    dispatcher = GatheredTokenDispatcher(8, selected.shape[1], group, transport, compute)
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    out, _ = dispatcher.run(x, scores, selected, weights, score_before_experts=False)
    (out.float() * probe).sum().backward()
    return out.detach(), x.grad, scores.grad, weights.gate_up_proj.grad, weights.down_proj.grad


def fp8_vs_bf16_worker(rank: int, world_size: int, init_file: str) -> None:
    init_worker(rank, world_size, init_file)
    torch.manual_seed(0)
    local_experts, width, latent, tokens = 4, 128, 256, 192
    w1 = (torch.randn(local_experts, 2 * width, latent, device="cuda") * latent**-0.5).bfloat16()
    w2 = (torch.randn(local_experts, latent, width, device="cuda") * width**-0.5).bfloat16()
    torch.manual_seed(1 + rank)
    x = torch.randn(tokens, latent, device="cuda", dtype=torch.bfloat16)
    selected = torch.rand(tokens, local_experts * world_size, device="cuda").argsort(dim=1)[:, :2].contiguous()
    scores = torch.rand(tokens, 2, device="cuda")
    probe = torch.randn(tokens, latent, device="cuda")
    fp8_weights = ExpertWeights(
        Fp8ExpertWeight(*cast_weight(w1, interleave=True), torch.bfloat16).requires_grad_(),
        Fp8ExpertWeight(*cast_weight(w2), torch.bfloat16).requires_grad_(),
    )
    bf16_weights = ExpertWeights(w1.clone().requires_grad_(), w2.clone().requires_grad_())
    fp8 = gathered_run(GatheredFp8Compute(), fp8_weights, x, scores, selected, probe)
    bf16 = gathered_run(GatheredBf16Compute(), bf16_weights, x, scores, selected, probe)
    names = ("output", "input gradient", "routing-weight gradient", "gate_up weight gradient", "down weight gradient")
    for name, actual, reference in zip(names, fp8, bf16, strict=True):
        assert actual is not None and actual.shape == reference.shape, f"rank {rank}: no {name} reached its leaf"
        error = relative_error(actual, reference)
        assert error < FP8_RTOL, f"rank {rank}: {name} is {error} off the bf16 copy-engine experts"
    dist.destroy_process_group()


@requires_sm90
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=needs_gpus(2))])
def test_fp8_gathered_experts_hand_every_gradient_to_its_leaf(tmp_path, world_size):
    """The FP8 gathered experts (`GatheredFp8Compute`) on the copy engines on 2 ranks give the output and the gradients of the tokens, the
    routing weights and both expert weights within FP8 rounding of the bf16 copy-engine experts on the same weights."""
    spawn(fp8_vs_bf16_worker, world_size, tmp_path)


GRADIENT_NAMES = (
    "output",
    "input gradient",
    "routing-weight gradient",
    "gate_up weight gradient",
    "down weight gradient",
)


def fp8_expert_runner(rank: int, world_size: int):
    """A function that runs the FP8 gathered experts with the given dispatcher options on one fixed case (the same
    weights on every rank, per-rank tokens) and returns the output and the gradients of `GRADIENT_NAMES`."""
    torch.manual_seed(0)
    local_experts, width, latent, tokens = 4, 128, 256, 192
    w1 = (torch.randn(local_experts, 2 * width, latent, device="cuda") * latent**-0.5).bfloat16()
    w2 = (torch.randn(local_experts, latent, width, device="cuda") * width**-0.5).bfloat16()
    torch.manual_seed(1 + rank)
    x = torch.randn(tokens, latent, device="cuda", dtype=torch.bfloat16)
    selected = torch.rand(tokens, local_experts * world_size, device="cuda").argsort(dim=1)[:, :2].contiguous()
    scores = torch.rand(tokens, 2, device="cuda")
    probe = torch.randn(tokens, latent, device="cuda")

    def run(transport=None, **options):
        weights = ExpertWeights(
            Fp8ExpertWeight(*cast_weight(w1, interleave=True), torch.bfloat16).requires_grad_(),
            Fp8ExpertWeight(*cast_weight(w2), torch.bfloat16).requires_grad_(),
        )
        return gathered_run(GatheredFp8Compute(**options), weights, x, scores, selected, probe, transport)

    return run


def nccl_transport_worker(rank: int, world_size: int, init_file: str) -> None:
    init_worker(rank, world_size, init_file)
    run = fp8_expert_runner(rank, world_size)
    for opts in ({}, {"fp8_dispatch": True}):
        copy_engine, nccl = run(**opts), run(nccl_transport(dist.group.WORLD), **opts)
        for name, actual, reference in zip(GRADIENT_NAMES, nccl, copy_engine, strict=True):
            assert torch.equal(actual, reference), f"rank {rank}: the NCCL transport changed the {name}"
    dist.destroy_process_group()


@requires_sm90
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=needs_gpus(2))])
def test_fp8_experts_are_bitwise_the_same_on_nccl_and_copy_engines(tmp_path, world_size):
    """The FP8 gathered experts give bitwise the same output and gradients on the NCCL transport as on the copy
    engines: the transport moves the same rows, and the compute is the same."""
    spawn(nccl_transport_worker, world_size, tmp_path)


def fp8_dispatch_worker(rank: int, world_size: int, init_file: str) -> None:
    init_worker(rank, world_size, init_file)
    run = fp8_expert_runner(rank, world_size)
    bf16_tokens, fp8_tokens = run(), run(fp8_dispatch=True)
    for name, actual, reference in zip(GRADIENT_NAMES, fp8_tokens, bf16_tokens, strict=True):
        if name != "gate_up weight gradient":
            assert torch.equal(actual, reference), f"rank {rank}: the FP8 dispatch changed the {name}"
    error = relative_error(fp8_tokens[3], bf16_tokens[3])
    assert 0 < error < FP8_RTOL, f"rank {rank}: gate_up weight gradient is {error} off the BF16-token dispatch"
    dist.destroy_process_group()


@requires_sm90
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=needs_gpus(2))])
def test_fp8_dispatch_changes_only_the_gate_up_weight_gradient(tmp_path, world_size):
    """With ``fp8_dispatch`` the FP8 gathered experts give bitwise the same output and input, routing-weight and
    down weight gradients as with BF16 tokens (the sender casts as the receiver would), and a gate_up weight gradient
    within FP8 rounding of it (it re-casts the FP8 tokens)."""
    spawn(fp8_dispatch_worker, world_size, tmp_path)
