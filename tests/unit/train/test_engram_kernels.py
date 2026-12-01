"""The n-gram table kernels (`engram_kernels.py`), the fast deduplicating lookup and Muon's fused table AdamW, ported
from PrimeIntellect-ai/prime-pt#563. Each test runs on CPU (the PyTorch fallbacks) and, with a GPU, on CUDA (the
Triton kernels)."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.trainer.distributed.engram_kernels import (
    chunked_segmented_reduce_triton,
    fast_deduplicate_sorted,
    fused_engram_adamw_dense_triton,
    gather_rows_triton,
)
from prime_rl.trainer.distributed.ngram_lookup import FastDeduplicatingRowShardedLookup, deduplicate_sorted
from prime_rl.trainer.optim.muon import Muon, _adamw_

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.fixture(autouse=True)
def _drop_compiled_graphs():
    """These tests compile Muon's update helpers for devices and dtypes other test files do not use. Drop those
    graphs so later tests in the same process stay within dynamo's recompile limit, past which the helpers run
    eagerly and round differently."""
    yield
    torch._dynamo.reset()


def _skip_without(device: str, gpus: int = 1) -> None:
    if device == "cuda" and torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPU(s)")


@pytest.mark.parametrize("device", DEVICES)
def test_fast_deduplicate_sorted_matches_deduplicate_sorted(device):
    _skip_without(device)
    torch.manual_seed(0)
    # Heavy duplicates, singletons, ranks that get no ids and an uneven last shard
    ids = torch.cat(
        [
            torch.zeros(200, dtype=torch.long, device=device),
            torch.randint(0, 50, (500,), device=device),
            torch.randint(150, 200, (300,), device=device),
        ]
    ).view(25, 40)
    unique_ref, inverse_ref, counts_ref = deduplicate_sorted(ids, rows_per_rank=37, num_ranks=6)
    unique, inverse, positions, unique_idx, counts = fast_deduplicate_sorted(ids, rows_per_rank=37, num_ranks=6)
    num_unique = int(counts_ref.sum())
    assert torch.equal(counts, counts_ref)
    assert torch.equal(unique[:num_unique].long(), unique_ref[:num_unique])
    assert torch.equal(inverse.long(), inverse_ref)
    assert torch.equal(ids.reshape(-1)[positions].to(torch.int32), unique[unique_idx.long()])

    empty = torch.empty((0, 4), dtype=torch.long, device=device)
    unique, inverse, _, _, counts = fast_deduplicate_sorted(empty, rows_per_rank=10, num_ranks=3)
    assert unique.numel() == 0 and inverse.shape == (0, 4)
    assert torch.equal(counts, torch.zeros(3, dtype=torch.long, device=device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size", [4, 16, 64])
def test_chunked_segmented_reduce_handles_cross_chunk_and_hot_rows(device, chunk_size):
    _skip_without(device)
    torch.manual_seed(7)
    # Row 0 appears 300 times (across many chunks), row 1 once, row 2 70 times, the rest 1 to 5 times.
    ids = torch.cat(
        [
            torch.zeros(300, dtype=torch.long, device=device),
            torch.ones(1, dtype=torch.long, device=device),
            torch.full((70,), 2, dtype=torch.long, device=device),
            torch.randint(3, 80, (250,), device=device),
        ]
    )
    ids = ids[torch.randperm(ids.numel(), device=device)]
    _, inverse, positions, unique_idx, _ = fast_deduplicate_sorted(ids)
    num_unique = int(unique_idx[-1]) + 1
    grad = torch.randn(ids.numel(), 128, device=device, dtype=torch.bfloat16)
    expected = torch.zeros((num_unique, 128), device=device).index_add_(0, inverse.long(), grad.float()).mul_(0.25)

    reduce = [
        chunked_segmented_reduce_triton(
            grad, positions, unique_idx, num_unique, out_dtype=torch.float32, scale=0.25, chunk_size=chunk_size
        )
        for _ in range(2)
    ]
    assert torch.equal(reduce[0], reduce[1])  # deterministic
    torch.testing.assert_close(reduce[0], expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_rows_is_indexing(device, dtype):
    _skip_without(device)
    torch.manual_seed(1)
    table = torch.randn(1024, 128, device=device).to(dtype)
    ids = torch.randint(0, 1024, (32, 12), device=device, dtype=torch.int32)
    assert torch.equal(gather_rows_triton(table, ids), table[ids.long()])


def _compiled_adamw(X, G, M, V, lr, beta1, beta2, weight_decay, step, epsilon):
    """Muon's foreach AdamW, compiled on CUDA and eager on CPU."""
    update = _adamw_ if X[0].is_cuda else _adamw_._torchdynamo_orig_callable
    scalars = [torch.tensor(value) for value in (lr, beta1, beta2, weight_decay, step, epsilon)]
    update(X, G, M, V, *scalars)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weight_decay", [0.0, 0.01])
@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_fused_adamw_matches_muons_adamw(device, weight_decay, grad_dtype):
    _skip_without(device)
    torch.manual_seed(2)
    x_ref = torch.randn(512, 128, device=device)
    m_ref = torch.randn_like(x_ref) * 0.05
    v_ref = torch.rand_like(x_ref) * 1e-3
    grad = (torch.randn(512, 128, device=device) * 0.1).to(grad_dtype)
    x, m, v = x_ref.clone(), m_ref.clone(), v_ref.clone()
    with torch.no_grad():
        _compiled_adamw([x_ref], [grad], [m_ref], [v_ref], 0.0145, 0.9, 0.95, weight_decay, 9, 1e-8)
        fused_engram_adamw_dense_triton(
            x, grad, m, v, lr=0.0145, beta1=0.9, beta2=0.95, weight_decay=weight_decay, step=9, eps=1e-8
        )
    torch.testing.assert_close(m, m_ref, rtol=0, atol=1e-7)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=2e-9)
    # Within 1 ULP: the kernel contracts x - (m / denom) * lr into an FMA
    torch.testing.assert_close(x, x_ref, rtol=1e-6, atol=1e-6)


def _muon_with_table(fused: bool, device: str) -> tuple[Muon, nn.Parameter, nn.Parameter, nn.Parameter]:
    torch.manual_seed(3)
    table = nn.Parameter(torch.randn(256, 64, device=device))
    norm = nn.Parameter(torch.randn(64, device=device))
    matrix = nn.Parameter(torch.randn(64, 64, device=device))
    groups = [dict(params=[matrix], algorithm="muon"), dict(params=[norm, table], algorithm="adamw")]
    optimizer = Muon(groups, lr=0.01, weight_decay=0.01, fused_adamw_params=[table] if fused else ())
    return optimizer, table, norm, matrix


@pytest.mark.gpu
def test_muon_fused_table_adamw_matches_the_foreach_adamw():
    _skip_without("cuda")
    runs = []
    for fused in (False, True):
        optimizer, *params = _muon_with_table(fused, "cuda")
        for step in range(3):
            generator = torch.Generator(device="cuda").manual_seed(step)
            for param in params:
                param.grad = torch.randn(param.shape, device="cuda", generator=generator).to(torch.bfloat16).float()
            optimizer.step()
        runs.append((params, optimizer))
    (reference, reference_optimizer), (fused, fused_optimizer) = runs
    for param, expected in zip(fused, reference):
        torch.testing.assert_close(param, expected, rtol=1e-6, atol=1e-6)
    # The same state keys, so checkpoints load either way
    for param, expected in zip(fused, reference):
        assert fused_optimizer.state[param].keys() == reference_optimizer.state[expected].keys()


def test_muon_fused_adamw_keeps_the_foreach_path_off_cuda():
    reference, *reference_params = _muon_with_table(False, "cpu")
    fused, *fused_params = _muon_with_table(True, "cpu")
    for optimizer, params in ((reference, reference_params), (fused, fused_params)):
        for param in params:
            param.grad = torch.ones_like(param)
        optimizer.step()
    for param, expected in zip(fused_params, reference_params):
        assert torch.equal(param, expected)


def test_muon_rejects_fused_adamw_params_outside_the_adamw_groups():
    matrix = nn.Parameter(torch.randn(8, 8))
    with pytest.raises(ValueError, match="not AdamW parameters"):
        Muon([dict(params=[matrix], algorithm="muon")], lr=0.01, fused_adamw_params=[matrix])


# Uneven shards over 2 ranks; rank 1's ids of the second table all fall in rank 0's rows (a zero split).
NUM_ROWS = [37, 64]
HEAD_DIM = 16


def _ids_of(rank: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(rank)
    high = [NUM_ROWS[0], 32 if rank == 1 else NUM_ROWS[1]]
    return [torch.randint(0, rows, (6 + rank, 3), generator=generator) for rows in high]


def _loss_scales(rank: int, ids: list[torch.Tensor]) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(10 + rank)
    return [torch.randn(*table.shape, HEAD_DIM, generator=generator) for table in ids]


def _fast_lookup_worker(rank: int, init_file: str, out_dir: str, device: str) -> None:
    backend = "nccl" if device == "cuda" else "gloo"
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=f"file://{init_file}", rank=rank, world_size=2)
    mesh = init_device_mesh(device, (2,))
    torch.manual_seed(0)
    tables = [torch.randn(rows, HEAD_DIM) for rows in NUM_ROWS]
    weights = [nn.Parameter(distribute_tensor(table.to(device), mesh, [Shard(0)])) for table in tables]
    lookup = FastDeduplicatingRowShardedLookup(mesh)
    ids = [table_ids.to(device) for table_ids in _ids_of(rank)]
    plans = lookup.plan(NUM_ROWS, ids)
    sent = [lookup.send(weight, plan) for weight, plan in zip(weights, plans)]
    outputs = [lookup.receive(rows, plan) for rows, plan in zip(sent, plans)]
    scales = [scale.to(device) for scale in _loss_scales(rank, ids)]
    sum((output * scale).sum() for output, scale in zip(outputs, scales)).backward()
    grads = [weight.grad.full_tensor().cpu() for weight in weights]
    torch.save({"outputs": [output.detach().cpu() for output in outputs], "grads": grads}, f"{out_dir}/{rank}.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("device", DEVICES)
def test_fast_row_sharded_lookup_matches_the_whole_table(tmp_path, device):
    _skip_without(device, gpus=2)
    mp.spawn(_fast_lookup_worker, args=(str(tmp_path / "init"), str(tmp_path), device), nprocs=2)
    torch.manual_seed(0)
    tables = [nn.Parameter(torch.randn(rows, HEAD_DIM)) for rows in NUM_ROWS]
    results = [torch.load(tmp_path / f"{rank}.pt") for rank in range(2)]
    for rank, result in enumerate(results):
        ids = _ids_of(rank)
        expected = [F.embedding(table_ids, table) for table_ids, table in zip(ids, tables)]
        sum((rows * scale).sum() for rows, scale in zip(expected, _loss_scales(rank, ids))).backward()
        for output, rows in zip(result["outputs"], expected):
            assert torch.equal(output, rows.detach())
    # The weight gradient sums both ranks' lookups
    for result in results:
        for grad, table in zip(result["grads"], tables):
            torch.testing.assert_close(grad, table.grad, rtol=1e-5, atol=1e-5)


def test_fast_lookup_refuses_tables_beyond_int32():
    lookup = FastDeduplicatingRowShardedLookup.__new__(FastDeduplicatingRowShardedLookup)
    with pytest.raises(ValueError, match="2\\*\\*31"):
        lookup.plan([2**31], [torch.zeros(1, dtype=torch.long)])
