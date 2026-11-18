"""The fused-gather dispatchers on CPU (gloo) against SwiGLU experts behind the grouped-GEMM dispatchers, and the slot
kernels against their PyTorch reference."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from prime_rl.trainer.distributed.per_rank import kernels
from prime_rl.trainer.distributed.per_rank.dispatcher import (
    FusedGatherLocalTokenDispatcher,
    FusedGatherPerRankTokenDispatcher,
)
from prime_rl.trainer.distributed.per_rank.fused_gather import fused_gather_experts
from prime_rl.trainer.distributed.per_rank.ops import SlotMap, scatter_slots, sum_slots
from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher, TorchTokenDispatcher

NUM_EXPERTS, TOP_K, DIM, HIDDEN = 16, 3, 6, 4


def _routing(rank: int, num_tokens: int, local_experts_only: bool):
    """Random tokens, scores and distinct experts; with local_experts_only every token stays on its rank's experts."""
    generator = torch.Generator().manual_seed(rank)
    x = torch.randn(num_tokens, DIM, generator=generator)
    scores = torch.rand(num_tokens, TOP_K, generator=generator)
    choices, offset = NUM_EXPERTS, 0
    if local_experts_only:
        choices = NUM_EXPERTS // dist.get_world_size()
        offset = rank * choices
    selected = [torch.randperm(choices, generator=generator)[:TOP_K] + offset for _ in range(num_tokens)]
    selected = torch.stack(selected) if selected else torch.zeros(0, TOP_K, dtype=torch.int64)
    return x, scores, selected


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slot_kernels_match_reference(dtype):
    """The CUDA kernels of the slot-map ops match their PyTorch reference, values and gradients, and the weighted
    slot sum matches a PyTorch weighted sum."""
    generator = torch.Generator().manual_seed(0)
    segments, slots, num_rows, cols = 300, 8, 700, 200
    index = torch.full((segments * slots,), -1, dtype=torch.int32)
    index[torch.randperm(segments * slots, generator=generator)[:num_rows]] = torch.randperm(
        num_rows, generator=generator
    ).int()
    index = index.view(segments, slots)
    tensors = {
        "rows": torch.randn(num_rows, cols, generator=generator).to(dtype),
        "segments": torch.randn(segments, cols, generator=generator).to(dtype),
        "grad_rows": torch.randn(num_rows, cols, generator=generator).to(dtype),
        "grad_segments": torch.randn(segments, cols, generator=generator).to(dtype),
    }
    results = []
    for device in ("cpu", "cuda"):
        slot_map = SlotMap(index.to(device), num_rows)
        t = {name: v.detach().to(device).requires_grad_(not name.startswith("grad")) for name, v in tensors.items()}
        summed = sum_slots(t["rows"], slot_map)
        scattered = scatter_slots(t["segments"], slot_map)
        ((summed * t["grad_segments"]).sum() + (scattered * t["grad_rows"]).sum()).float().backward()
        results.append([summed, scattered, t["rows"].grad, t["segments"].grad])
    for expected, actual in zip(*results, strict=True):
        torch.testing.assert_close(actual.cpu(), expected)

    weights = torch.rand(segments, slots, generator=generator)
    padded = torch.cat((tensors["rows"].float(), torch.zeros(1, cols)))
    rows = padded[torch.where(index >= 0, index.long(), num_rows)]
    expected = (rows * weights.unsqueeze(-1)).sum(dim=1).to(dtype)
    actual = kernels.sum_slots(tensors["rows"].cuda(), index.cuda(), weights.cuda())
    torch.testing.assert_close(actual.cpu(), expected)


def _swiglu_weights(first_expert: int, num_local: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)
    w1 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM, generator=generator)[first_expert : first_expert + num_local]
    w2 = torch.randn(NUM_EXPERTS, DIM, HIDDEN, generator=generator)[first_expert : first_expert + num_local]
    return w1.clone().requires_grad_(), w2.clone().requires_grad_()


def _run_swiglu(dispatcher, fused_gather, x, scores, selected, first_expert, num_local, grad_seed, compiled=False):
    """Output and gradients (tokens, scores, both weights) of SwiGLU experts behind ``dispatcher``: on the grouped
    expert input (rows after the last group give 0) or, ``fused_gather``, through the fused-gather experts' ops."""
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    w1, w2 = _swiglu_weights(first_expert, num_local)

    def grouped(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        bounds = [0, *torch.cumsum(counts.long(), dim=0).tolist()]
        outputs = []
        for e in range(num_local):
            gate, up = (x[bounds[e] : bounds[e + 1]] @ w1[e].t()).chunk(2, dim=-1)
            outputs.append((torch.nn.functional.silu(gate) * up) @ w2[e].t())
        return torch.cat(outputs + [x.new_zeros(x.shape[0] - bounds[-1], DIM)])

    def experts(x: torch.Tensor, *routing: torch.Tensor) -> torch.Tensor:
        return fused_gather_experts(x, w1, w2, *routing)

    def forward(x: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        plan = dispatcher.plan(selected)
        output = dispatcher.run(
            x, scores, selected, experts if fused_gather else grouped, score_before_experts=False, plan=plan
        )
        return output[0] if dispatcher.overlaps_shared_expert else output

    if compiled:
        torch._dynamo.reset()
        forward = torch.compile(forward, fullgraph=True, backend="aot_eager")
    output = forward(x, scores)
    weight = torch.randn(output.shape, generator=torch.Generator().manual_seed(grad_seed))
    (output * weight).sum().backward()
    return output.detach(), x.grad, scores.grad, w1.grad, w2.grad


@pytest.mark.parametrize("num_tokens", [0, 3, 8])
def test_fused_gather_local_dispatch_matches_reference(num_tokens):
    x, scores, selected = _routing(0, num_tokens, False)
    expected = _run_swiglu(LocalTokenDispatcher(NUM_EXPERTS, TOP_K, 8), False, x, scores, selected, 0, NUM_EXPERTS, 10)
    fused_gather = FusedGatherLocalTokenDispatcher(NUM_EXPERTS, TOP_K)
    for compiled in (False, True):
        actual = _run_swiglu(fused_gather, True, x, scores, selected, 0, NUM_EXPERTS, 10, compiled)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-5)


def _per_rank_worker(rank: int, world_size: int, store_path: str, result_path: str) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    torch._dynamo.config.capture_scalar_outputs = True
    group = dist.group.WORLD
    num_local = NUM_EXPERTS // world_size
    first_expert = rank * num_local
    results = []
    for index, (num_tokens, local_only) in enumerate(
        ((5 + 3 * rank, False), (0 if rank == 1 else 4, False), (6, True))
    ):
        x, scores, selected = _routing(rank, num_tokens, local_only)
        args = (x, scores, selected, first_expert, num_local, rank + 10)
        expected = _run_swiglu(TorchTokenDispatcher(NUM_EXPERTS, TOP_K, 4, group), False, *args)
        fused_gather = FusedGatherPerRankTokenDispatcher(NUM_EXPERTS, TOP_K, group)
        for compiled in (False, True) if index == 0 else (False,):
            results.append((_run_swiglu(fused_gather, True, *args, compiled), expected))
    torch.save(results, f"{result_path}.{rank}")
    dist.destroy_process_group()


def test_fused_gather_per_rank_dispatch_matches_per_expert_dispatch():
    """The fused-gather experts behind the per-rank dispatch (2 ranks: spread routing, an empty rank, local experts
    only) against SwiGLU experts behind the per-expert dispatch: outputs and the gradients of the tokens, the routing
    weights and the expert weights."""
    world_size = 2
    with tempfile.TemporaryDirectory() as tmp:
        store_path, result_path = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        mp.spawn(_per_rank_worker, args=(world_size, store_path, result_path), nprocs=world_size)
        for rank in range(world_size):
            for actual, expected in torch.load(f"{result_path}.{rank}"):
                for a, e in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-5)
