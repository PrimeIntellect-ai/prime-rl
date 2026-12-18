"""The gathered dispatch on the copy-engine transport against the NCCL transport: outputs and the gradients of the
tokens, the routing weights and both expert weights, on 2 GPUs (torchrun runs this file). Every rank gets a
different token count, so that the slots are sized by the group's largest transfer."""

import os
import sys
from typing import Callable

import pytest
import torch
import torch.distributed as dist
from torch import nn

from prime_rl.trainer.distributed.per_rank.copy_engine_transport import copy_engine_transport
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import GatheredTokenDispatcher
from prime_rl.trainer.distributed.per_rank.transport import nccl_transport

pytestmark = [pytest.mark.gpu]

NUM_EXPERTS, TOP_K, DIM, HIDDEN = 16, 4, 256, 128
TIMEOUT = 600


class _Experts(nn.Module):
    """This rank's experts, as `GroupedExperts` holds them with the gate_up fusion."""

    def __init__(self, num_local: int, first_expert: int) -> None:
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(123)
        w1 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, DIM, generator=generator, device="cuda") * DIM**-0.5
        w2 = torch.randn(NUM_EXPERTS, DIM, HIDDEN, generator=generator, device="cuda") * HIDDEN**-0.5
        local = slice(first_expert, first_expert + num_local)
        self.gate_up_proj = nn.Parameter(w1[local].bfloat16())
        self.down_proj = nn.Parameter(w2[local].bfloat16())


def _routing(rank: int, num_tokens: int):
    generator = torch.Generator(device="cuda").manual_seed(rank)
    x = torch.randn(num_tokens, DIM, generator=generator, device="cuda").bfloat16()
    scores = torch.rand(num_tokens, TOP_K, generator=generator, device="cuda")
    selected = torch.stack(
        [torch.randperm(NUM_EXPERTS, generator=generator, device="cuda")[:TOP_K] for _ in range(num_tokens)]
    )
    return x, scores, selected


def _run(dispatcher, experts: _Experts, x, scores, selected, grad_seed: int):
    experts.zero_grad(set_to_none=True)
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()

    plan = dispatcher.plan(selected)
    output, _ = dispatcher.run(x, scores, selected, experts, score_before_experts=False, plan=plan)
    weight = torch.randn(output.shape, generator=torch.Generator(device="cuda").manual_seed(grad_seed), device="cuda")
    (output.float() * weight).sum().backward()
    torch.cuda.synchronize()
    return output.detach(), x.grad, scores.grad, experts.gate_up_proj.grad, experts.down_proj.grad


def _compare() -> None:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    num_local = NUM_EXPERTS // world
    experts = _Experts(num_local, rank * num_local)
    compute, copy_engine = GatheredBf16Compute(), copy_engine_transport(group)
    dispatcher = GatheredTokenDispatcher(NUM_EXPERTS, TOP_K, group, copy_engine, compute)
    reference = GatheredTokenDispatcher(NUM_EXPERTS, TOP_K, group, nccl_transport(group), compute)
    # The first transfer sizes the slots by the group's largest; the second grows them.
    for num_tokens in (96 + 64 * rank, 256 + 32 * rank):
        x, scores, selected = _routing(rank, num_tokens)
        expected = _run(reference, experts, x, scores, selected, rank + 10)
        for _ in range(2):  # the second pass reuses the slots
            actual = _run(dispatcher, experts, x, scores, selected, rank + 10)
            for name, a, e in zip(("output", "x", "scores", "w1", "w2"), actual, expected, strict=True):
                torch.testing.assert_close(a, e, msg=lambda m: f"{num_tokens} tokens, {name}: {m}")
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_copy_engine_dispatch_matches_gathered_dispatch(run_process: Callable) -> None:
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", __file__]
    assert run_process(command, timeout=TIMEOUT).returncode == 0


if __name__ == "__main__":
    _compare()
