import copy
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.optim import AdamW

from prime_rl.trainer.optim.cpu_adam import load_cpu_adamw_kernel
from prime_rl.trainer.optim.full_offload_muon import FullOffloadMuonRunner
from prime_rl.trainer.optim.muon import Muon, build_newton_schulz
from prime_rl.trainer.optim.offload import _MasterWeight, _wrap_dtensor
from prime_rl.trainer.optim.sign_sgd import SignSGD
from prime_rl.trainer.optim.state_offload import CPUOffloadOptimizer
from prime_rl.trainer.optim.subset_step import expected_state_specs, pack_units, subset_step_for


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_muon_params(seed: int = 0) -> tuple[list[nn.Parameter], dict[int, tuple[int, ...]]]:
    gen = torch.Generator().manual_seed(seed)
    # Packed QKV matrix, plain matrix, batched 3D expert stack, Sinkhorn embedding, AdamW norm, AdamW bias
    qkv = nn.Parameter(torch.randn(24, 16, generator=gen))
    mlp = nn.Parameter(torch.randn(16, 16, generator=gen))
    experts = nn.Parameter(torch.randn(3, 8, 8, generator=gen))
    emb = nn.Parameter(torch.randn(12, 16, generator=gen))
    norm = nn.Parameter(torch.randn(16, generator=gen))
    bias = nn.Parameter(torch.randn(16, generator=gen))
    params = [qkv, mlp, experts, emb, norm, bias]
    partitions = {0: (8, 8, 8)}
    return params, partitions


def _build_muon(
    params: list[nn.Parameter],
    partitions_by_idx: dict[int, tuple[int, ...]],
    *,
    algorithm: str,
    sinkhorn: bool,
    bf16_momentum: bool,
    bucket_bytes: int = 1024,
) -> Muon:
    qkv, mlp, experts, emb, norm, bias = params
    groups = [
        dict(params=[qkv, mlp, experts], algorithm=algorithm),
        dict(params=[norm], algorithm="adamw"),
        dict(params=[bias], algorithm="adamw", weight_decay=0.0),
    ]
    if sinkhorn:
        groups.append(dict(params=[emb], algorithm="sinkhorn", weight_decay=0.0, tau=1e-3, iters=11, lr_scale=1.0))
    else:
        groups[1]["params"].append(emb)
    partitions = {params[idx]: sizes for idx, sizes in partitions_by_idx.items()}
    return Muon(
        groups,
        lr=1e-2,
        mu=0.9,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        nesterov=algorithm != "dimuon",
        newton_schulz=build_newton_schulz("polar_express", steps=5, dtype="bf16"),
        bf16_momentum=bf16_momentum,
        matrix_partitions=partitions,
        bucket_bytes=bucket_bytes,
    )


@pytest.mark.parametrize(
    "algorithm,sinkhorn,bf16_momentum",
    [
        ("muon", False, False),
        ("muon", True, False),
        ("muon", True, True),
        ("dimuon", False, False),
        ("dimuon", True, True),
    ],
)
def test_cpu_offload_optimizer_muon_variants_bitwise_match(algorithm, sinkhorn, bf16_momentum):
    ref_params, part_idx = _make_muon_params(seed=11)
    off_params = [nn.Parameter(p.detach().clone()) for p in ref_params]

    ref_opt = _build_muon(ref_params, part_idx, algorithm=algorithm, sinkhorn=sinkhorn, bf16_momentum=bf16_momentum)
    off_opt = CPUOffloadOptimizer(
        _build_muon(off_params, part_idx, algorithm=algorithm, sinkhorn=sinkhorn, bf16_momentum=bf16_momentum),
        pin_memory=False,
        chunk_bytes=512,  # Force multiple chunks per step
    )

    gen = torch.Generator().manual_seed(99)
    for step_idx in range(3):
        for i, (rp, op) in enumerate(zip(ref_params, off_params)):
            # Skip bias grad on step 1 to exercise dynamic active-parameter chunking
            if step_idx == 1 and i == len(ref_params) - 1:
                rp.grad = None
                op.grad = None
                continue
            g = torch.randn(rp.shape, generator=gen)
            rp.grad = g.clone()
            op.grad = g.clone()
        ref_opt.step()
        off_opt.step()
        ref_opt.zero_grad()
        # CPUOffloadOptimizer eagerly frees consumed gradients during step()
        assert all(p.grad is None for p in off_params)

    for rp, op in zip(ref_params, off_params):
        torch.testing.assert_close(op, rp, rtol=0, atol=0)
        for key in ref_opt.state[rp]:
            torch.testing.assert_close(off_opt.state[op][key], ref_opt.state[rp][key], rtol=0, atol=0)
            if key == "momentum" and bf16_momentum and rp is not ref_params[-1] and rp is not ref_params[-2]:
                if sinkhorn or rp is not ref_params[3]:
                    assert off_opt.state[op][key].dtype == torch.bfloat16


@pytest.mark.parametrize("fused", [False, True])
def test_cpu_offload_optimizer_adamw_bitwise_match(fused):
    gen = torch.Generator().manual_seed(7)
    ref_params = [nn.Parameter(torch.randn(s, generator=gen)) for s in [(16, 16), (8, 32), (17,), (33, 7)]]
    off_params = [nn.Parameter(p.detach().clone()) for p in ref_params]

    ref_opt = AdamW(
        [{"params": ref_params[:2], "weight_decay": 0.01}, {"params": ref_params[2:], "weight_decay": 0.0}],
        lr=1e-2,
        fused=fused,
    )
    off_opt = CPUOffloadOptimizer(
        AdamW(
            [{"params": off_params[:2], "weight_decay": 0.01}, {"params": off_params[2:], "weight_decay": 0.0}],
            lr=1e-2,
            fused=fused,
        ),
        pin_memory=False,
        chunk_bytes=1024,  # Force multiple chunks
    )

    for _ in range(3):
        for rp, op in zip(ref_params, off_params):
            g = torch.randn(rp.shape, generator=gen)
            rp.grad = g.clone()
            op.grad = g.clone()
        ref_opt.step()
        off_opt.step()
        ref_opt.zero_grad()

    for rp, op in zip(ref_params, off_params):
        torch.testing.assert_close(op, rp, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(off_opt.state[op][key], ref_opt.state[rp][key], rtol=0, atol=0)


def test_cpu_offload_optimizer_sign_sgd_and_state_dict_repack():
    gen = torch.Generator().manual_seed(13)
    ref_p = [nn.Parameter(torch.randn(16, 16, generator=gen)), nn.Parameter(torch.randn(8, generator=gen))]
    off_p = [nn.Parameter(p.detach().clone()) for p in ref_p]
    ref_opt = SignSGD(ref_p, lr=1e-2, weight_decay=0.01)
    off_opt = CPUOffloadOptimizer(SignSGD(off_p, lr=1e-2, weight_decay=0.01), pin_memory=False, chunk_bytes=128)
    for _ in range(2):
        for rp, op in zip(ref_p, off_p):
            g = torch.randn(rp.shape, generator=gen)
            rp.grad = g.clone()
            op.grad = g.clone()
        ref_opt.step()
        off_opt.step()
        ref_opt.zero_grad()
    for rp, op in zip(ref_p, off_p):
        torch.testing.assert_close(op, rp, rtol=0, atol=0)

    # Verify load_state_dict into a fresh CPUOffloadOptimizer repacks cleanly and matches continued training.
    a_params, part_idx = _make_muon_params(seed=23)
    b_params = [nn.Parameter(p.detach().clone()) for p in a_params]
    a_opt = CPUOffloadOptimizer(
        _build_muon(a_params, part_idx, algorithm="dimuon", sinkhorn=True, bf16_momentum=True),
        pin_memory=False,
        chunk_bytes=512,
    )
    b_opt = CPUOffloadOptimizer(
        _build_muon(b_params, part_idx, algorithm="dimuon", sinkhorn=True, bf16_momentum=True),
        pin_memory=False,
        chunk_bytes=512,
    )
    for _ in range(2):
        for p in a_params:
            p.grad = torch.randn(p.shape, generator=gen)
        a_opt.step()

    # Copy weights and optimizer state dict into b_opt (which replaces state tensors with non-slab tensors).
    with torch.no_grad():
        for ap, bp in zip(a_params, b_params):
            bp.copy_(ap)
    b_opt.load_state_dict(copy.deepcopy(a_opt.state_dict()))

    for ap, bp in zip(a_params, b_params):
        g = torch.randn(ap.shape, generator=gen)
        ap.grad = g.clone()
        bp.grad = g.clone()
    a_opt.step()
    b_opt.step()
    for ap, bp in zip(a_params, b_params):
        torch.testing.assert_close(bp, ap, rtol=0, atol=0)


def _dist_offload_worker(
    rank: int, world_size: int, port: int, algorithm: str, bf16_momentum: bool, chunk_bytes: int
) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        gen = torch.Generator().manual_seed(42)
        # Include uneven & empty-on-rank-1 shards: (1, 8) has 0 rows on rank 1!
        full_tensors = [
            torch.randn(16, 16, generator=gen),  # packed QKV (8, 4, 4)
            torch.randn(5, 8, generator=gen),  # uneven rows across 2 ranks (3 vs 2)
            torch.randn(1, 8, generator=gen),  # empty shard on rank 1!
            torch.randn(10, 8, generator=gen),  # Sinkhorn embedding
            torch.randn(16, generator=gen),  # AdamW norm
        ]

        def make_dtensors(dtype: torch.dtype = torch.float32) -> list[nn.Parameter]:
            return [nn.Parameter(distribute_tensor(t.to(dtype).clone(), mesh, [Shard(0)])) for t in full_tensors]

        # 1. Un-offloaded reference Muon/Dimuon
        ref_params = make_dtensors(torch.float32)
        # 2. CPUOffloadOptimizer (offload="optimizer")
        opt_off_params = make_dtensors(torch.float32)
        # 3. FullOffloadMuonRunner (offload="full"): BF16 model compute weights (FP32 norm) + CPU FP32 DTensor masters
        full_model_params = [
            nn.Parameter(
                distribute_tensor(t.to(torch.float32 if idx == 4 else torch.bfloat16).clone(), mesh, [Shard(0)])
            )
            for idx, t in enumerate(full_tensors)
        ]
        full_masters: list[nn.Parameter] = []
        master_weights: dict[int, _MasterWeight] = {}
        for idx, (full_t, mp_param) in enumerate(zip(full_tensors, full_model_params)):
            cpu_master = distribute_tensor(full_t.float().clone(), mesh, [Shard(0)]).to_local().contiguous()
            master_param = nn.Parameter(_wrap_dtensor(cpu_master, mp_param, requires_grad=True), requires_grad=True)
            full_masters.append(master_param)
            compute_dtype = torch.float32 if idx == 4 else torch.bfloat16
            master_weights[id(master_param)] = _MasterWeight(mp_param, cpu_master, compute_dtype, torch.bfloat16)

        def build(ps: list[nn.Parameter]) -> Muon:
            groups = [
                dict(params=ps[:3], algorithm=algorithm),
                dict(params=[ps[3]], algorithm="sinkhorn", weight_decay=0.0, tau=1e-3, iters=11, lr_scale=1.0),
                dict(params=[ps[4]], algorithm="adamw"),
            ]
            return Muon(
                groups,
                lr=1e-2,
                mu=0.9,
                betas=(0.9, 0.95),
                weight_decay=0.01,
                nesterov=algorithm != "dimuon",
                newton_schulz=build_newton_schulz("polar_express", steps=5, dtype="bf16"),
                bf16_momentum=bf16_momentum,
                matrix_partitions={ps[0]: (8, 4, 4)},
                bucket_bytes=512,
            )

        ref_opt = build(ref_params)
        opt_off = CPUOffloadOptimizer(build(opt_off_params), pin_memory=False, chunk_bytes=chunk_bytes)
        full_muon = build(full_masters)
        # Initialize CPU state slabs for FullOffloadMuonRunner (matching FullCPUOffloadOptimizer._initialize_cpu_optimizer_state)
        for group in full_muon.param_groups:
            for p in group["params"]:
                local_master = master_weights[id(p)].cpu_tensor
                for key, dtype in expected_state_specs(full_muon, p, group):
                    full_muon.state[p][key] = _wrap_dtensor(
                        torch.zeros(local_master.shape, dtype=dtype),
                        master_weights[id(p)].model_param,
                        requires_grad=False,
                    )
        runner = FullOffloadMuonRunner(full_muon, master_weights, num_threads=2, chunk_bytes=chunk_bytes)

        # Also test non-unit gradient_scale (clipping)
        grad_scale = 0.25
        for step_idx in range(3):
            raw_grads = [torch.randn(t.shape, generator=gen) for t in full_tensors]
            full_grad_map: dict[int, torch.Tensor] = {}
            for i, g_full in enumerate(raw_grads):
                # Skip param 2 on step 1 to verify partial-gradient handling
                if step_idx == 1 and i == 2:
                    ref_params[i].grad = None
                    opt_off_params[i].grad = None
                    continue
                # Use BF16 grads for matrix/Sinkhorn params, FP32 for AdamW norm (matching GradientOffloadManager)
                g_dtype = torch.float32 if i == 4 else torch.bfloat16
                g_dt = distribute_tensor(g_full.to(g_dtype), mesh, [Shard(0)])
                # Reference and CPUOffloadOptimizer receive FP32-typed DTensor grads (exact values of the BF16-scaled
                # grads, since 0.25 is exact in BF16).
                g_scaled_local = g_dt.to_local().clone()
                if g_scaled_local.numel() > 0:
                    g_scaled_local.mul_(grad_scale)
                ref_params[i].grad = _wrap_dtensor(g_scaled_local.float().clone(), ref_params[i])
                opt_off_params[i].grad = _wrap_dtensor(g_scaled_local.float().clone(), opt_off_params[i])
                # FullOffloadMuonRunner receives unscaled CPU accumulated grad + gradient_scale
                full_grad_map[id(full_masters[i])] = g_dt.to_local().contiguous()

            ref_opt.step()
            opt_off.step()
            runner.step(full_grad_map, gradient_scale=grad_scale)
            ref_opt.zero_grad()

        # Verify CPUOffloadOptimizer AND FullOffloadMuonRunner match un-offloaded reference bitwise!
        for i in range(len(full_tensors)):
            ref_local = ref_params[i].to_local()
            opt_local = opt_off_params[i].to_local()
            full_master_local = master_weights[id(full_masters[i])].cpu_tensor
            full_model_local = full_model_params[i].to_local()

            torch.testing.assert_close(opt_local, ref_local, rtol=0, atol=0)
            torch.testing.assert_close(full_master_local, ref_local, rtol=0, atol=0)
            expected_compute = ref_local.to(master_weights[id(full_masters[i])].compute_dtype)
            torch.testing.assert_close(full_model_local, expected_compute, rtol=0, atol=0)

            for key in ref_opt.state[ref_params[i]]:
                ref_s = ref_opt.state[ref_params[i]][key].to_local()
                opt_s = opt_off.state[opt_off_params[i]][key].to_local()
                full_s = full_muon.state[full_masters[i]][key].to_local()
                torch.testing.assert_close(opt_s, ref_s, rtol=0, atol=0)
                torch.testing.assert_close(full_s, ref_s, rtol=0, atol=0)

        runner.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "algorithm,bf16_momentum,chunk_bytes",
    [
        ("muon", False, 256),
        ("muon", True, 256),
        ("dimuon", False, 256),
        ("dimuon", True, 256),
        # Large chunk_bytes packs BF16 Muon/Sinkhorn grads and FP32 AdamW grads into a single chunk
        # while applying non-unit gradient_scale (regression test for mixed-dtype _foreach_mul_).
        ("muon", False, 1 << 20),
    ],
)
def test_distributed_unified_offload_bitwise_equivalence(algorithm, bf16_momentum, chunk_bytes):
    load_cpu_adamw_kernel()
    port = _free_port()
    mp.spawn(_dist_offload_worker, args=(2, port, algorithm, bf16_momentum, chunk_bytes), nprocs=2, join=True)


def test_pack_units_respects_boundaries_and_never_splits_unit():
    p1 = nn.Parameter(torch.empty(4, 4))
    p2 = nn.Parameter(torch.empty(4, 4))
    p3 = nn.Parameter(torch.empty(16, 16))
    units = [[p1], [p2], [p3]]
    chunks = pack_units(units, unit_bytes=lambda u: sum(p.numel() for p in u), max_bytes=32)
    assert chunks == [[p1, p2], [p3]]

    # Subset step on AdamW splits into multiple bounded units
    adamw = AdamW([p1, p2, p3], lr=1e-3)
    for p in (p1, p2, p3):
        p.grad = torch.ones_like(p)
    step = subset_step_for(adamw, chunk_bytes=256)
    assert len(step.units) == 2
    assert [p for u in step.units for p in u] == [p1, p2, p3]
