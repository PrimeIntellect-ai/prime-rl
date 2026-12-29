import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed import ReduceOp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.distributed.bf16_grad_transport import BF16TransportReduceScatter, use_bf16_grad_transport

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def needs_gpus(world_size: int):
    return pytest.mark.skipif(torch.cuda.device_count() < world_size, reason=f"needs {world_size} GPUs")


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


def spawn(worker, world_size: int, tmp_path) -> None:
    mp.spawn(worker, args=(world_size, str(tmp_path / "init")), nprocs=world_size)


def init_worker(rank: int, world_size: int, init_file: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)


def _reduce_scatter_worker(rank: int, world_size: int, init_file: str) -> None:
    init_worker(rank, world_size, init_file)
    numel = world_size * 3_000_008  # 8-element aligned chunks, not a multiple of the sum kernel's block
    generator = torch.Generator(device="cuda").manual_seed(rank)
    grads = torch.randn(numel, device="cuda", generator=generator).mul_(1e-6).bfloat16().float()
    for op in [ReduceOp.SUM, ReduceOp.AVG, ReduceOp.PREMUL_SUM(1 / 192)]:
        nccl = torch.empty(numel // world_size, device="cuda")
        dist.reduce_scatter_single(nccl, grads.clone(), op=op)
        ours = torch.empty_like(nccl)
        transport = BF16TransportReduceScatter(input_numel=numel)
        packed = transport.allocate(grads.shape, dtype=torch.float32, device=grads.device)
        assert packed.dtype == torch.bfloat16
        packed.copy_(grads)
        transport(ours, packed, dist.group.WORLD, op)
        staged = torch.empty_like(ours)
        BF16TransportReduceScatter()(staged, grads.clone(), dist.group.WORLD, op)
        assert torch.equal(bits(ours), bits(staged))
        if world_size == 2:  # NCCL's ring adds the peer's chunk, then its own, as the transport does
            assert torch.equal(bits(ours), bits(nccl)), op
        else:  # NCCL may pick another algorithm and order
            torch.testing.assert_close(ours, nccl, rtol=1e-6, atol=0)
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [pytest.param(n, marks=needs_gpus(n)) for n in (2, 4)])
def test_reduce_scatter_matches_fp32_sum(world_size, tmp_path):
    spawn(_reduce_scatter_worker, world_size, tmp_path)


def _model_grads(transport: bool) -> list[torch.Tensor]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).cuda()
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model[0], mesh=mesh, mp_policy=mp_policy)
    # One unit of two modules, which share its FSDP state
    fully_shard([model[1], model[2]], mesh=mesh, mp_policy=mp_policy)
    for layer in (model[0], model[2]):
        layer.set_gradient_divide_factor(6.0)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    if transport:
        # One rank per "node", so every group qualifies
        assert len(use_bf16_grad_transport(model, ranks_per_node=1)) == 2
    generator = torch.Generator(device="cuda").manual_seed(dist.get_rank())
    for _ in range(2):
        model(torch.randn(64, 256, device="cuda", generator=generator)).square().sum().backward()
    return [p.grad.to_local() for p in model.parameters()]


def _fsdp_worker(rank: int, world_size: int, init_file: str) -> None:
    init_worker(rank, world_size, init_file)
    for nccl, ours in zip(_model_grads(transport=False), _model_grads(transport=True)):
        assert torch.equal(bits(ours), bits(nccl))
    dist.destroy_process_group()


@needs_gpus(2)
def test_fsdp_gradients_match_nccl_reduce_scatter(tmp_path):
    spawn(_fsdp_worker, 2, tmp_path)
