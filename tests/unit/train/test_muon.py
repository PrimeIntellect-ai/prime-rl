import copy
import math

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.trainer.optim.muon import (
    NEWTON_SCHULZ,
    Muon,
    _Matrix,
    _Sharding,
    newton_schulz,
    orthogonalize,
    plan_buckets,
)
from prime_rl.trainer.optim.offload_muon import _lr_ratios

DEFAULT = NEWTON_SCHULZ["default"]


def newton_schulz_fp32(G: torch.Tensor, schedule=DEFAULT) -> torch.Tensor:
    X = G.mT if G.size(-2) > G.size(-1) else G
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * schedule.safety)
    for a, b, c in schedule.coefficients:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if G.size(-2) > G.size(-1) else X


def newton_schulz_plain(G: torch.Tensor, schedule=DEFAULT) -> torch.Tensor:
    """The plain Newton-Schulz (no fused GEMM epilogues): normalized in bf16, iterated in the schedule's dtype."""
    X = G.bfloat16()
    X = X.mT if G.size(-2) > G.size(-1) else X
    X = (X / (X.norm(dim=(-2, -1), keepdim=True) * schedule.safety + 1e-8)).to(schedule.dtype)
    for a, b, c in schedule.coefficients:
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if G.size(-2) > G.size(-1) else X


def test_lr_ratios_scale_each_packed_matrix_of_a_row_shard():
    # Packed QKV of 256 + 128 + 128 rows and 64 columns, sharded 200/128/184 along its rows: rank 1 holds rows
    # 200-327, the last 56 rows of q and the first 72 of k
    partitions, columns = (256, 128, 128), 64
    shard = torch.empty(128, columns)
    sharding = _Sharding(dim=0, group=None, rank=1, sizes=(200, 128, 184))
    matrix = _Matrix(shard, partitions, sharding, lr_ratio=0.0)
    q, k = (0.2 * math.sqrt(max(rows, columns)) for rows in partitions[:2])
    assert _lr_ratios(matrix, update_rms=0.2) == [(0, 56 * columns, q), (56 * columns, 128 * columns, k)]
    # One matrix, or equal scales, take one range over the whole shard
    assert _lr_ratios(_Matrix(shard, (128,), None, lr_ratio=0.0), update_rms=0.2) == [
        (0, 128 * columns, 0.2 * math.sqrt(128))
    ]


@pytest.mark.gpu
@pytest.mark.parametrize("schedule", list(NEWTON_SCHULZ))
@pytest.mark.parametrize("shape", [(1, 1024, 3072), (1, 3072, 1024), (8, 768, 2048), (4, 100, 60)])
def test_newton_schulz_is_as_accurate_as_the_plain_iteration(shape, schedule):
    torch.manual_seed(0)
    G = torch.randn(shape, device="cuda")
    reference = newton_schulz_fp32(G, NEWTON_SCHULZ[schedule])

    def error(X: torch.Tensor) -> float:
        return ((X.float() - reference).norm() / reference.norm()).item()

    plain = error(newton_schulz_plain(G, NEWTON_SCHULZ[schedule]))
    assert error(newton_schulz(G, NEWTON_SCHULZ[schedule], 1e-8)) <= 1.25 * plain


def test_orthogonalize_packed_matrices_each_on_their_own():
    torch.manual_seed(0)
    packed = torch.randn(3, 48 + 16 + 16, 32)
    equal = torch.randn(2, 4 * 8, 32)
    out_packed, out_equal = orthogonalize([packed, equal], [(48, 16, 16), (8,) * 4], DEFAULT, [1e-8, 1e-8])
    for out, x, parts in ((out_packed, packed, (48, 16, 16)), (out_equal, equal, (8,) * 4)):
        expected = torch.cat([newton_schulz(part, DEFAULT, 1e-8) for part in x.split(parts, dim=-2)], dim=-2)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=0)


def test_plan_buckets_keeps_order_and_balances_every_bucket():
    # Layers of a dense model: q, k, v, o, gate, up, down
    costs = [2.0, 0.1, 0.1, 2.0, 4.8, 4.8, 4.8] * 36
    nbytes = [32, 8, 8, 32, 96, 96, 96] * 36
    buckets = plan_buckets(costs, nbytes, world_size=8, bucket_bytes=100)
    assert [i for bucket in buckets for i, _ in bucket] == list(range(len(costs)))
    for bucket in buckets:
        assert sum(nbytes[i] for i, _ in bucket) <= 8 * 100
        loads = [sum(costs[i] for i, owner in bucket if owner == rank) for rank in range(8)]
        assert max(loads) - min(loads) <= max(costs[i] for i, _ in bucket)


def reference_muon_step(params, grads, states, partitions, lr=0.02, mu=0.95, weight_decay=0.1):
    """Muon with Nesterov momentum and an update RMS of 0.2, one matrix at a time."""
    for name, X in params.items():
        M = states[name]
        M.mul_(mu).add_(grads[name])
        U = (M * mu + grads[name]).bfloat16()
        parts = partitions.get(name, (X.size(-2),))
        updates = []
        for part in U.split(parts, dim=-2):
            O = newton_schulz(part.reshape(-1, *part.shape[-2:]), DEFAULT, 1e-8).reshape(part.shape)
            updates.append(O.float() * lr * 0.2 * math.sqrt(max(part.shape[-2:])))
        X.mul_(1 - lr * weight_decay).sub_(torch.cat(updates, dim=-2))


def test_muon_matches_reference():
    shapes = {"wide": (16, 48), "tall": (40, 24), "qkv": (48, 16), "experts": (3, 32, 16)}
    partitions = {"qkv": (32, 8, 8), "experts": (16, 16)}
    torch.manual_seed(0)
    params = {name: torch.nn.Parameter(torch.randn(shape)) for name, shape in shapes.items()}
    reference = {name: p.detach().clone() for name, p in params.items()}
    states = {name: torch.zeros(shape) for name, shape in shapes.items()}
    optimizer = Muon(
        [dict(params=list(params.values()), algorithm="muon")],
        lr=0.02,
        weight_decay=0.1,
        matrix_partitions={params[name]: parts for name, parts in partitions.items()},
    )
    for _ in range(3):
        grads = {name: torch.randn(shape) for name, shape in shapes.items()}
        for name, p in params.items():
            p.grad = grads[name]
        optimizer.step()
        reference_muon_step(reference, grads, states, partitions)
    for name, p in params.items():
        torch.testing.assert_close(p.detach(), reference[name], atol=1e-5, rtol=1e-5)


def test_subset_steps_match_the_full_step():
    """An offloaded step updates one chunk of units at a time, after the trainer has moved on (zero_grad)."""

    def train(chunked: bool) -> list[torch.Tensor]:
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (40, 24), (3, 32, 16), (24,)]]
        optimizer = Muon(
            [dict(params=params[:3], algorithm="muon"), dict(params=params[3:], algorithm="adamw")],
            lr=0.02,
            matrix_partitions={params[2]: (16, 16)},
            bucket_bytes=2048,
        )
        for step in range(3):
            for p in params:
                p.grad = torch.randn(p.shape)
            if chunked and step > 0:
                subset_step = optimizer.begin_subset_step()
                optimizer.zero_grad()
                for unit in reversed(subset_step.units):
                    subset_step.step_params(unit)
            else:
                optimizer.step()
        assert [group["step"] for group in optimizer.param_groups] == [3, 3]
        return [p.detach() for p in params]

    for reference, chunked in zip(train(False), train(True)):
        assert torch.equal(reference, chunked)


def test_resume_from_state_dict_matches_continuous_training():
    """load_state_dict replaces the param group dicts: the optimizer must keep working on the new ones."""

    def make():
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (3, 32, 16), (24,)]]
        groups = [dict(params=params[:2], algorithm="muon"), dict(params=params[2:], algorithm="adamw")]
        return params, Muon(groups, lr=0.02, matrix_partitions={params[1]: (16, 16)})

    def train(params, optimizer, steps):
        for step in steps:
            torch.manual_seed(step)
            for p in params:
                p.grad = torch.randn(p.shape)
            optimizer.step()

    params, optimizer = make()
    train(params, optimizer, range(2))
    saved = ([p.detach().clone() for p in params], copy.deepcopy(optimizer.state_dict()))
    train(params, optimizer, range(2, 4))

    resumed_params, resumed = make()
    with torch.no_grad():
        for p, value in zip(resumed_params, saved[0]):
            p.copy_(value)
    resumed.load_state_dict(saved[1])
    train(resumed_params, resumed, range(2, 4))
    for p, q in zip(params, resumed_params):
        assert torch.equal(p, q)


def test_steps_of_one_param_group_at_a_time_match_the_full_step():
    """Optimizer offload steps one param group at a time, swapping ``param_groups`` for a one-group list."""

    def train(one_group_at_a_time: bool) -> list[torch.Tensor]:
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(shape)) for shape in [(16, 48), (3, 32, 16), (8, 16), (24,)]]
        groups = [
            dict(params=params[:1], algorithm="muon"),
            dict(params=params[1:2], algorithm="muon"),
            dict(params=params[2:3], algorithm="muon"),
            dict(params=params[3:], algorithm="adamw"),
        ]
        optimizer = Muon(groups, lr=0.02, matrix_partitions={params[1]: (16, 16)})
        for _ in range(3):
            for p in params:
                p.grad = torch.randn(p.shape)
            if one_group_at_a_time:
                all_groups = optimizer.param_groups
                for group in all_groups:
                    optimizer.param_groups = [group]
                    optimizer.step()
                optimizer.param_groups = all_groups
            else:
                optimizer.step()
        return [p.detach() for p in params]

    for reference, grouped in zip(train(False), train(True)):
        torch.testing.assert_close(grouped, reference, atol=1e-6, rtol=0)


# On 4 ranks a dim of 5 shards as 2, 2, 1, 0: uneven, and empty on the last rank
SHARDED_PARAMS = {
    "rows": ((5, 8), Shard(0)),  # gathered onto an owner
    "cols": ((6, 5), Shard(1)),  # gathered onto an owner
    "qkv": ((8, 6), Shard(0)),  # packed (4, 2, 2), gathered
    "experts": ((3, 4, 6), Shard(0)),  # whole matrices on each rank: orthogonalized locally
    "bias": ((5,), Shard(0)),  # AdamW
}


class _Params(torch.nn.Module):
    def __init__(self, tensors: dict[str, torch.Tensor]):
        super().__init__()
        for name, tensor in tensors.items():
            self.register_parameter(name, torch.nn.Parameter(tensor))


def _sharded(full: dict[str, torch.Tensor], mesh) -> dict[str, torch.Tensor]:
    if mesh is None:
        return full
    return {name: distribute_tensor(t, mesh, [SHARDED_PARAMS[name][1]]) for name, t in full.items()}


def _make_sharded_muon(mesh) -> tuple[_Params, Muon]:
    torch.manual_seed(0)
    model = _Params(_sharded({name: torch.randn(shape) for name, (shape, _) in SHARDED_PARAMS.items()}, mesh))
    params = dict(model.named_parameters())
    groups = [
        dict(params=[params[name] for name in ("rows", "cols", "qkv", "experts")], algorithm="muon"),
        dict(params=[params["bias"]], algorithm="adamw"),
    ]
    # Tiny buckets: the gathered matrices move in several buckets
    optimizer = Muon(groups, lr=0.02, weight_decay=0.1, matrix_partitions={params["qkv"]: (4, 2, 2)}, bucket_bytes=64)
    return model, optimizer


def _sharded_step(model: _Params, optimizer: Muon, step: int, mesh) -> None:
    torch.manual_seed(100 + step)
    grads = _sharded({name: torch.randn(shape) for name, (shape, _) in SHARDED_PARAMS.items()}, mesh)
    for name, param in model.named_parameters():
        param.grad = grads[name]
    optimizer.step()


def _sharded_worker(rank: int, world_size: int, tmp_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/process_group", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        reference, reference_optimizer = _make_sharded_muon(None)
        model, optimizer = _make_sharded_muon(mesh)
        for step in range(3):
            _sharded_step(reference, reference_optimizer, step, None)
            _sharded_step(model, optimizer, step, mesh)
        for name, param in model.named_parameters():
            # Same arithmetic up to how Newton-Schulz batches the matrices; a misrouted shard is off by ~1e-2
            torch.testing.assert_close(
                param.full_tensor(), reference.get_parameter(name).detach(), atol=5e-4, rtol=0, msg=name
            )

        # The trainer's checkpoint without offload: DCP of the optimizer state dict, loaded into a template that
        # every rank (also one holding empty shards) must build with an entry for every parameter
        dcp.save(get_optimizer_state_dict(model, optimizer), checkpoint_id=f"{tmp_dir}/checkpoint")
        resumed, resumed_optimizer = _make_sharded_muon(mesh)
        with torch.no_grad():
            for param, value in zip(resumed.parameters(), model.parameters()):
                param.copy_(value)
        # The trainer creates the state before a load, which DCP would otherwise create with a zero-gradient step
        resumed_optimizer.initialize_state()
        stepped, stepped_optimizer = _make_sharded_muon(mesh)
        expected = get_optimizer_state_dict(stepped, stepped_optimizer)["state"]
        state_dict = get_optimizer_state_dict(resumed, resumed_optimizer)
        assert state_dict["state"].keys() == expected.keys()
        for name, state in state_dict["state"].items():
            assert state.keys() == expected[name].keys(), name
            for key, value in state.items():
                assert value.placements == expected[name][key].placements, (name, key)
                torch.testing.assert_close(value.to_local(), expected[name][key].to_local(), atol=0, rtol=0)
        dcp.load(state_dict, checkpoint_id=f"{tmp_dir}/checkpoint")
        set_optimizer_state_dict(resumed, resumed_optimizer, state_dict)
        _sharded_step(model, optimizer, 3, mesh)
        _sharded_step(resumed, resumed_optimizer, 3, mesh)
        for (name, param), resumed_param in zip(model.named_parameters(), resumed.parameters()):
            assert torch.equal(param.full_tensor(), resumed_param.full_tensor()), name
    finally:
        dist.destroy_process_group()


def test_sharded_muon_with_uneven_and_empty_shards_matches_and_resumes(tmp_path):
    """Uneven and empty Shard(0) / Shard(1) shards: matches unsharded Muon, and a DCP save and load resumes."""
    mp.spawn(_sharded_worker, args=(4, str(tmp_path)), nprocs=4, join=True)
