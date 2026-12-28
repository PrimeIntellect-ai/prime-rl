"""Expert-parallel token dispatchers on CPU (gloo): one copy per rank vs one copy per expert."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from prime_rl.configs.components.trainer.model import ActivationCheckpointConfig
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.distributed.per_rank.compute import ExpertWeight
from prime_rl.trainer.distributed.per_rank.dispatcher import FusedLocalTokenDispatcher, FusedPerRankTokenDispatcher
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import GatheredTokenDispatcher
from prime_rl.trainer.distributed.per_rank.ops import SlotMap, scatter_slots, sum_slots
from prime_rl.trainer.distributed.per_rank.transport import local_transport, nccl_transport
from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher, TorchTokenDispatcher

NUM_EXPERTS, TOP_K, DIM = 16, 3, 6


def _scaled_square_experts(first_expert: int):
    """Expert e squares its input and scales it by the global expert number + 1 (rows after the last group give 0)."""

    def experts(x: torch.Tensor, counts: torch.Tensor, host_counts: torch.Tensor | None = None) -> torch.Tensor:
        if host_counts is not None and not torch.compiler.is_compiling():
            assert torch.equal(host_counts, counts.cpu().to(host_counts.dtype)), "the dispatch's host copy of counts"
        expert = torch.searchsorted(
            torch.cumsum(counts.long(), dim=0), torch.arange(x.shape[0], device=x.device), right=True
        )
        scale = torch.where(expert < len(counts), first_expert + 1 + expert, 0).to(x.dtype)
        return x.square() * scale.unsqueeze(1)

    return experts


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


def _run(dispatcher, x, scores, selected, score_before_experts, first_expert, grad_seed, compiled=False):
    x = x.clone().requires_grad_()
    scores = scores.clone().requires_grad_()
    experts = _scaled_square_experts(first_expert)

    def forward(x: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        plan = dispatcher.plan(selected)
        return dispatcher.run(x, scores, selected, experts, score_before_experts=score_before_experts, plan=plan)

    if compiled:  # pretraining compiles MoE blocks with fullgraph=True: the dispatch must not break the graph
        torch._dynamo.reset()
        forward = torch.compile(forward, fullgraph=True, backend="aot_eager")
    output = forward(x, scores)
    weight = torch.randn(output.shape, generator=torch.Generator().manual_seed(grad_seed)).to(output.device)
    (output * weight).sum().backward()
    return output.detach(), x.grad, scores.grad


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("num_tokens", [0, 3, 8])
@pytest.mark.parametrize("alignment", [8, 128])
@pytest.mark.parametrize("score_before_experts", [False, True])
def test_fused_local_dispatch_matches_reference(device, num_tokens, alignment, score_before_experts):
    x, scores, selected = _routing(0, num_tokens, False)
    reference = LocalTokenDispatcher(NUM_EXPERTS, TOP_K, alignment)
    fused = FusedLocalTokenDispatcher(NUM_EXPERTS, TOP_K, alignment)
    expected_input, expected_counts, _ = reference.dispatch(
        x, scores, selected, score_before_experts=score_before_experts
    )
    x, scores, selected = x.to(device), scores.to(device), selected.to(device)
    routed_input, counts, state = fused.dispatch(x, scores, selected, score_before_experts=score_before_experts)
    assert routed_input.shape[0] % alignment == 0
    torch.testing.assert_close(routed_input.cpu(), expected_input)
    torch.testing.assert_close(counts.cpu(), expected_counts)

    routed_input.requires_grad_()
    fused.combine(routed_input, state).sum().backward()
    padding = state.expert.padding_rows
    assert routed_input.grad is not None and padding is not None
    assert torch.count_nonzero(routed_input.grad[padding[padding >= 0].long()]) == 0

    expected = _run(reference, x.cpu(), scores.cpu(), selected.cpu(), score_before_experts, 0, 10)
    actual = _run(fused, x, scores, selected, score_before_experts, 0, 10)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), e, rtol=1e-5, atol=1e-6)


def _worker(rank: int, world_size: int, store_path: str, result_path: str) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    torch._dynamo.config.capture_scalar_outputs = True  # as apply_compile sets it
    group = dist.group.WORLD
    first_expert = rank * (NUM_EXPERTS // world_size)
    results = []
    for score_before_experts in (False, True):
        for alignment in (1, 4):
            routings = ((5 + 3 * rank, False), (0 if rank == 1 else 4, False), (6, True))
            for index, (num_tokens, local_only) in enumerate(routings):
                x, scores, selected = _routing(rank, num_tokens, local_only)
                per_expert = TorchTokenDispatcher(NUM_EXPERTS, TOP_K, alignment, group)
                args = (x, scores, selected, score_before_experts, first_expert, rank + 10)
                expected = _run(per_expert, *args)
                # Compiling takes most of the time: on two ranks, the compiled dispatch runs every routing (an empty
                # rank, local experts only) once, and both scoring orders, with one alignment.
                compile_too = world_size == 2 and alignment == 4 and (not score_before_experts or index == 0)
                per_rank = FusedPerRankTokenDispatcher(NUM_EXPERTS, TOP_K, alignment, group)
                for compiled in (False, True) if compile_too else (False,):
                    results.append((_run(per_rank, *args, compiled), expected))
    torch.save(results, f"{result_path}.{rank}")
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_per_rank_dispatch_matches_per_expert_dispatch(world_size):
    with tempfile.TemporaryDirectory() as tmp:
        store_path, result_path = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        mp.spawn(_worker, args=(world_size, store_path, result_path), nprocs=world_size)
        for rank in range(world_size):
            for actual, expected in torch.load(f"{result_path}.{rank}"):
                for a, e in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-6)


class _DispatchBlock(nn.Module):
    def __init__(self, dispatcher, experts) -> None:
        super().__init__()
        self.dispatcher, self.experts = dispatcher, experts

    def forward(self, x: torch.Tensor, scores: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        plan = self.dispatcher.plan(selected)
        return self.dispatcher.run(x, scores, selected, self.experts, score_before_experts=False, plan=plan)


def _checkpointed_dispatch_worker(
    rank: int, world_size: int, store_path: str, result_path: str, compiled: bool
) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    torch._dynamo.config.capture_scalar_outputs = True  # as apply_compile sets it
    equal_split_all_to_alls = 0
    all_to_all_single = dist.all_to_all_single

    def counting_all_to_all_single(output, tensor, output_split_sizes=None, input_split_sizes=None, **kwargs):
        nonlocal equal_split_all_to_alls
        equal_split_all_to_alls += output_split_sizes is None
        return all_to_all_single(output, tensor, output_split_sizes, input_split_sizes, **kwargs)

    dist.all_to_all_single = counting_all_to_all_single
    experts = _scaled_square_experts(rank * (NUM_EXPERTS // world_size))
    wrap = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode="full"))
    dispatcher = FusedPerRankTokenDispatcher(NUM_EXPERTS, TOP_K, 4, dist.group.WORLD)
    x, scores, selected = _routing(rank, 5 + 3 * rank, False)
    block = wrap(_DispatchBlock(dispatcher, experts))
    if compiled:  # the compiled backward is AOTAutograd's partition, which recomputes what the policy does not save
        torch._dynamo.reset()
        block = torch.compile(block, fullgraph=True, backend="aot_eager")
    block(x.requires_grad_(), scores, selected).sum().backward()
    torch.save(equal_split_all_to_alls, f"{result_path}.{rank}")
    dist.destroy_process_group()


@pytest.mark.parametrize("compiled", [False, True])
def test_checkpoint_recompute_does_not_replay_the_counts_exchange(compiled):
    """Under full activation checkpointing, eager or compiled, the per-rank dispatch's counts all-to-all runs in
    the forward only."""
    world_size = 2
    with tempfile.TemporaryDirectory() as tmp:
        store_path, result_path = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        mp.spawn(_checkpointed_dispatch_worker, args=(world_size, store_path, result_path, compiled), nprocs=world_size)
        for rank in range(world_size):
            assert torch.load(f"{result_path}.{rank}") == 1


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slot_kernels_match_reference(dtype):
    """The CUDA kernels of the slot-map ops match their PyTorch reference, values and gradients, with routing weights
    and padding rows."""
    generator = torch.Generator().manual_seed(0)
    segments, slots, num_rows, cols = 300, 8, 700, 200
    # 650 slots own a row each; the other 50 rows are padding.
    rows = torch.randperm(num_rows, generator=generator)
    index = torch.full((segments * slots,), -1, dtype=torch.int32)
    index[torch.randperm(segments * slots, generator=generator)[:650]] = rows[:650].int()
    padding_rows = torch.cat((rows[650:], torch.full((6,), -1))).int()
    tensors = {
        "rows": torch.randn(num_rows, cols, generator=generator).to(dtype),
        "segments": torch.randn(segments, cols, generator=generator).to(dtype),
        "weights": torch.rand(segments, slots, generator=generator),
        "grad_rows": torch.randn(num_rows, cols, generator=generator).to(dtype),
        "grad_segments": torch.randn(segments, cols, generator=generator).to(dtype),
    }
    results = []
    for device in ("cpu", "cuda"):
        slot_map = SlotMap(index.view(segments, slots).to(device), num_rows, padding_rows.to(device))
        t = {name: v.detach().to(device).requires_grad_(not name.startswith("grad")) for name, v in tensors.items()}
        summed = sum_slots(t["rows"], slot_map, t["weights"])
        scattered = scatter_slots(t["segments"], slot_map, t["weights"])
        ((summed * t["grad_segments"]).sum() + (scattered * t["grad_rows"]).sum()).float().backward()
        results.append([summed, scattered, t["rows"].grad, t["segments"].grad, t["weights"].grad])
    for expected, actual in zip(*results, strict=True):
        torch.testing.assert_close(actual.cpu(), expected)


HIDDEN = 4


class _Fp32Compute(GatheredBf16Compute):
    """The BF16 gathered compute on the weights as they are (fp32 here), to compare at fp32 tolerances."""

    def weights(self, experts):
        return ExpertWeight.of(experts.gate_up_proj, [experts.gate_up_proj]), ExpertWeight.of(
            experts.down_proj, [experts.down_proj]
        )


class _Experts(nn.Module):
    """SwiGLU experts as `GroupedExperts` holds them with the gate_up fusion."""

    def __init__(self, first_expert: int, num_local: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(123)
        w1 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM, generator=generator)[first_expert : first_expert + num_local]
        w2 = torch.randn(NUM_EXPERTS, DIM, HIDDEN, generator=generator)[first_expert : first_expert + num_local]
        self.gate_up_proj = nn.Parameter(w1.clone())
        self.down_proj = nn.Parameter(w2.clone())


def _run_swiglu(dispatcher, x, scores, selected, first_expert, num_local, grad_seed, compiled=False):
    """Output and gradients (tokens, scores, both weights) of SwiGLU experts behind ``dispatcher``: on the grouped
    expert input (rows after the last group give 0) or, for a `GatheredTokenDispatcher`, the gathered experts."""
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    experts = _Experts(first_expert, num_local)
    w1, w2 = experts.gate_up_proj, experts.down_proj
    gathered = isinstance(dispatcher, GatheredTokenDispatcher)

    def grouped(x: torch.Tensor, counts: torch.Tensor, host_counts: torch.Tensor | None = None) -> torch.Tensor:
        bounds = [0, *torch.cumsum(counts.long(), dim=0).tolist()]
        outputs = []
        for e in range(num_local):
            gate, up = (x[bounds[e] : bounds[e + 1]] @ w1[e].t()).chunk(2, dim=-1)
            outputs.append((torch.nn.functional.silu(gate) * up) @ w2[e].t())
        return torch.cat(outputs + [x.new_zeros(x.shape[0] - bounds[-1], DIM)])

    def forward(x: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if gathered:
            output, _ = dispatcher.run(x, scores, selected, experts, score_before_experts=False)
            return output
        return dispatcher.run(x, scores, selected, grouped, score_before_experts=False)

    if compiled:
        torch._dynamo.reset()
        forward = torch.compile(forward, fullgraph=True, backend="aot_eager")
    output = forward(x, scores)
    weight = torch.randn(output.shape, generator=torch.Generator().manual_seed(grad_seed))
    (output * weight).sum().backward()
    return output.detach(), x.grad, scores.grad, w1.grad, w2.grad


@pytest.mark.parametrize("num_tokens", [0, 3, 8])
def test_gathered_local_dispatch_matches_reference(num_tokens):
    x, scores, selected = _routing(0, num_tokens, False)
    expected = _run_swiglu(LocalTokenDispatcher(NUM_EXPERTS, TOP_K, 8), x, scores, selected, 0, NUM_EXPERTS, 10)
    gathered = GatheredTokenDispatcher(NUM_EXPERTS, TOP_K, None, local_transport(), _Fp32Compute())
    for compiled in (False, True):
        actual = _run_swiglu(gathered, x, scores, selected, 0, NUM_EXPERTS, 10, compiled)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-5)


def _gathered_worker(rank: int, world_size: int, store_path: str, result_path: str) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    torch._dynamo.config.capture_scalar_outputs = True
    group = dist.group.WORLD
    num_local = NUM_EXPERTS // world_size
    first_expert = rank * num_local
    gathered = GatheredTokenDispatcher(NUM_EXPERTS, TOP_K, group, nccl_transport(group), _Fp32Compute())
    results = []
    for index, (num_tokens, local_only) in enumerate(
        ((5 + 3 * rank, False), (0 if rank == 1 else 4, False), (6, True))
    ):
        x, scores, selected = _routing(rank, num_tokens, local_only)
        args = (x, scores, selected, first_expert, num_local, rank + 10)
        expected = _run_swiglu(TorchTokenDispatcher(NUM_EXPERTS, TOP_K, 4, group), *args)
        for compiled in (False, True) if index == 0 else (False,):
            results.append((_run_swiglu(gathered, *args, compiled), expected))
    torch.save(results, f"{result_path}.{rank}")
    dist.destroy_process_group()


def test_gathered_per_rank_dispatch_matches_per_expert_dispatch():
    """The gathered experts behind the gathered dispatch over the NCCL transport (gloo here; 2 ranks: spread routing,
    an empty rank, local experts only) against SwiGLU experts behind the per-expert dispatch: outputs and the
    gradients of the tokens, the routing weights and the expert weights."""
    world_size = 2
    with tempfile.TemporaryDirectory() as tmp:
        store_path, result_path = os.path.join(tmp, "store"), os.path.join(tmp, "result")
        mp.spawn(_gathered_worker, args=(world_size, store_path, result_path), nprocs=world_size)
        for rank in range(world_size):
            for actual, expected in torch.load(f"{result_path}.{rank}"):
                for a, e in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-5)
