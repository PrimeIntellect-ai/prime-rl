"""LLEP on the gathered dispatch (`per_rank/llep.py`) on 4 GPUs (torchrun runs this file), on the copy-engine and the
NCCL transports. Against the plain gathered dispatch over the same virtual experts, holding copies of the foreign
experts' weights: the outputs and the gradients of the tokens, of the routing weights and of the experts that were not
split are bitwise equal; a split expert's weight gradient, summed in fp32 and rounded once, is the plain dispatch's
over the real experts up to the order of the sum. With nothing to move, LLEP is bitwise the plain dispatch. Two layers
sharing the foreign slots, compiled under full or selective activation checkpointing, are bitwise the eager layers
without it, and compile once for every routing."""

import os
import sys
from typing import Callable

import pytest
import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.components.trainer.model import ActivationCheckpointConfig
from prime_rl.configs.components.trainer.moe import GatheredLLEPConfig
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.distributed.per_rank.copy_engine_transport import copy_engine_transport
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import GatheredTokenDispatcher
from prime_rl.trainer.distributed.per_rank.transport import nccl_transport

pytestmark = [pytest.mark.gpu]

NUM_EXPERTS, TOP_K, DIM, HIDDEN, TOKENS = 16, 4, 256, 128, 1024
CONFIG = GatheredLLEPConfig(min_chunk=64, max_foreign=2)
TIMEOUT = 900


class _Experts(nn.Module):
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.num_experts = NUM_EXPERTS
        self.gate_up_proj = nn.Parameter(w1.clone())
        self.down_proj = nn.Parameter(w2.clone())


def _inputs(rank: int, hot: bool):
    """This rank's tokens, routing weights and experts: with ``hot``, every token's experts include experts 0 and 1
    (rank 0's), which leaves rank 0 with more than twice the mean load."""
    generator = torch.Generator(device="cuda").manual_seed(rank)
    x = torch.randn(TOKENS, DIM, generator=generator, device="cuda").bfloat16()
    scores = torch.rand(TOKENS, TOP_K, generator=generator, device="cuda")
    order = torch.rand(TOKENS, NUM_EXPERTS, generator=generator, device="cuda")
    if hot:
        order[:, :2] += 1.0
    return x, scores, order.topk(TOP_K, dim=1).indices


def _run(dispatcher, experts: _Experts, x, scores, selected, plan=None):
    experts.zero_grad(set_to_none=True)
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    output, _ = dispatcher.run(x, scores, selected, experts, score_before_experts=False, plan=plan)
    weight = torch.randn(output.shape, generator=torch.Generator(device="cuda").manual_seed(7), device="cuda")
    (output.float() * weight).sum().backward()
    torch.cuda.synchronize()
    return output.detach(), x.grad, scores.grad, experts.gate_up_proj.grad, experts.down_proj.grad


def _compare(transport_name: str) -> None:
    from prime_rl.trainer.distributed.per_rank.llep import LLEPBf16Compute, LLEPState, LLEPTokenDispatcher

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    transport = copy_engine_transport(group) if transport_name == "copy_engine" else nccl_transport(group)
    num_local = NUM_EXPERTS // world
    generator = torch.Generator(device="cuda").manual_seed(123)
    w1 = (torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM, generator=generator, device="cuda") * DIM**-0.5).bfloat16()
    w2 = (torch.randn(NUM_EXPERTS, DIM, HIDDEN, generator=generator, device="cuda") * HIDDEN**-0.5).bfloat16()
    mine = slice(rank * num_local, (rank + 1) * num_local)
    experts = _Experts(w1[mine], w2[mine])
    compute = GatheredBf16Compute()
    plain = GatheredTokenDispatcher(NUM_EXPERTS, TOP_K, group, transport, compute)
    llep_compute = LLEPBf16Compute(LLEPState(group, NUM_EXPERTS, DIM, HIDDEN, CONFIG))
    llep = LLEPTokenDispatcher(NUM_EXPERTS, TOP_K, group, transport, llep_compute)
    names = ("output", "x", "scores", "w1", "w2")
    for hot in (True, False):
        x, scores, selected = _inputs(rank, hot)
        expected = _run(plain, experts, x, scores, selected)
        plan = llep.plan(selected)
        foreign = plan.foreign
        moves = bool((foreign >= 0).any())
        assert moves == hot, f"hot={hot}: the plan {'moves nothing' if hot else 'moves experts'}"
        runs = [_run(llep, experts, x, scores, selected, plan)]
        # Again with a new plan: the slots and their flags are reused.
        runs.append(_run(llep, experts, x, scores, selected))
        if not moves:
            for run in runs:
                for name, a, e in zip(names, run, expected, strict=True):
                    assert torch.equal(a, e), f"nothing moved, {name} differs from the plain dispatch"
            continue
        # The plain dispatch over the virtual experts, each rank holding copies of its foreign experts.
        held = foreign[rank].long().clamp(min=0)
        virtual_experts = _Experts(torch.cat((w1[mine], w1[held])), torch.cat((w2[mine], w2[held])))
        num_virtual = world * (num_local + CONFIG.max_foreign)
        virtual = GatheredTokenDispatcher(num_virtual, TOP_K, group, transport, compute)
        reference = _run(virtual, virtual_experts, x, scores, plan.vids)
        split = sorted({int(e) - mine.start for e in foreign.reshape(-1).tolist() if mine.start <= e < mine.stop})
        whole = torch.ones(num_local, dtype=torch.bool, device="cuda")
        whole[split] = False
        for run in runs:
            for name, a, v in zip(names[:3], run[:3], reference[:3], strict=True):
                assert torch.equal(a, v), f"{name} differs from the plain dispatch over the virtual experts"
            for name, a, v, e in zip(names[3:], run[3:], reference[3:], expected[3:], strict=True):
                assert torch.equal(a[whole], v[:num_local][whole]), f"{name}: an unsplit expert's gradient differs"
                if not split:
                    continue
                # The plain dispatch sums the split experts' rows in another order: close up to a bf16 step at
                # the gradient's scale, which elements that nearly cancel show.
                scale = e[~whole].abs().amax().item()
                torch.testing.assert_close(
                    a[~whole], e[~whole], atol=scale * 2**-8, rtol=2**-7, msg=lambda m: f"{name} ({scale=}): {m}"
                )
    dist.destroy_process_group()


class _Layer(nn.Module):
    def __init__(self, dispatcher, experts: _Experts) -> None:
        super().__init__()
        self.dispatcher, self.experts = dispatcher, experts

    def forward(self, x: torch.Tensor, scores: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        plan = self.dispatcher.plan(selected)
        return self.dispatcher.run(x, scores, selected, self.experts, score_before_experts=False, plan=plan)[0]


def _run_layers(modules, layers: list[_Layer], x, scores, selected: list[torch.Tensor]):
    for layer in layers:
        layer.experts.zero_grad(set_to_none=True)
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    out = x
    for module, layer_selected in zip(modules, selected, strict=True):
        out = module(out, scores, layer_selected)
    weight = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(7), device="cuda")
    (out.float() * weight).sum().backward()
    torch.cuda.synchronize()
    weights = [p.grad for layer in layers for p in (layer.experts.gate_up_proj, layer.experts.down_proj)]
    return [out.detach(), x.grad, scores.grad, *weights]


def _compiled(transport_name: str) -> None:
    from torch._dynamo.utils import counters

    from prime_rl.trainer.distributed.per_rank.llep import LLEPBf16Compute, LLEPState, LLEPTokenDispatcher

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch._dynamo.config.capture_scalar_outputs = True  # as apply_compile sets it
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    transport = copy_engine_transport(group) if transport_name == "copy_engine" else nccl_transport(group)
    num_local = NUM_EXPERTS // world
    mine = slice(rank * num_local, (rank + 1) * num_local)
    compute = LLEPBf16Compute(LLEPState(group, NUM_EXPERTS, DIM, HIDDEN, CONFIG))
    layers = []
    for seed in (123, 456):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        w1 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM, generator=generator, device="cuda") * DIM**-0.5
        w2 = torch.randn(NUM_EXPERTS, DIM, HIDDEN, generator=generator, device="cuda") * HIDDEN**-0.5
        experts = _Experts(w1[mine].bfloat16(), w2[mine].bfloat16())
        layers.append(_Layer(LLEPTokenDispatcher(NUM_EXPERTS, TOP_K, group, transport, compute), experts))
    for mode in ("full", "selective"):
        wrap = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=mode))
        torch._dynamo.reset()
        compiled = [torch.compile(wrap(layer), fullgraph=True) for layer in layers]
        for step in range(2):
            x, scores, first = _inputs(rank + 10 * step, hot=True)
            second = _inputs(rank + 10 * step + 5, hot=True)[2]
            expected = _run_layers(layers, layers, x, scores, [first, second])
            graphs = counters["stats"]["unique_graphs"]
            actual = _run_layers(compiled, layers, x, scores, [first, second])
            if step:
                assert counters["stats"]["unique_graphs"] == graphs, f"{mode}: a new routing recompiled"
            for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
                assert torch.equal(a, e), f"{mode}, step {step}: tensor {i} differs from the eager layers"
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
@pytest.mark.parametrize("transport, mode", [("copy_engine", "eager"), ("nccl", "eager"), ("copy_engine", "compiled")])
def test_llep_matches_the_plain_dispatch_over_its_virtual_experts(run_process: Callable, transport, mode) -> None:
    pytest.importorskip("deep_gemm.llep")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4", __file__, transport, mode,
    ]  # fmt: skip
    assert run_process(command, timeout=TIMEOUT).returncode == 0


if __name__ == "__main__":
    (_compare if sys.argv[2] == "eager" else _compiled)(sys.argv[1])
