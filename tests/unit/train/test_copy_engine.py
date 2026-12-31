"""The copy-engine all-to-all started in a backward, where its driver calls are the first CUDA work on autograd's
thread, and transfers whose sizes differ per rank and grow (2 GPUs, torchrun runs this file)."""

import os
import sys
from typing import Callable

import pytest
import torch
import torch.distributed as dist

from prime_rl.trainer.distributed.copy_engine import Copy, CopyEngineAllToAll, engine
from prime_rl.trainer.distributed.per_rank.copy_engine_transport import _ALIGN, copy_engine_transport
from prime_rl.trainer.distributed.per_rank.transport import Splits

pytestmark = [pytest.mark.gpu]

NUM_WORDS = 1024
NUM_COLS = 8
TIMEOUT = 300


class _PullInBackward(torch.autograd.Function):
    """Identity whose backward only starts and waits for the transfer that its forward acquired and wrote."""

    @staticmethod
    def forward(ctx, x, eng, sent, received, peer):
        epoch, slot = eng.acquire()
        slot.copy_(sent.view(torch.uint8))
        ctx.eng, ctx.epoch = eng, epoch
        ctx.groups = [([Copy(received, 0, peer, 0, received.nbytes)], (received,))]
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.eng.wait(ctx.eng.start(ctx.epoch, ctx.groups))
        return grad, None, None, None, None


def _transfer_in_backward() -> None:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    peer = 1 - rank
    sent = torch.arange(NUM_WORDS, dtype=torch.int32, device="cuda") + rank * NUM_WORDS
    received = torch.empty_like(sent)
    eng = CopyEngineAllToAll(dist.group.WORLD, sent.nbytes)
    x = torch.zeros(1, device="cuda", requires_grad=True)
    y = _PullInBackward.apply(x, eng, sent, received, peer)
    y.backward(torch.ones_like(y))
    torch.cuda.synchronize()
    expected = torch.arange(NUM_WORDS, dtype=torch.int32, device="cuda") + peer * NUM_WORDS
    assert torch.equal(received, expected), f"rank {rank} received {received.tolist()}, not rank {peer}'s rows"
    assert torch.equal(x.grad, torch.ones_like(x))
    dist.destroy_process_group()


def _rows(sender: int, receiver: int, num_rows: int) -> torch.Tensor:
    values = torch.arange(num_rows * NUM_COLS, dtype=torch.int32, device="cuda").view(num_rows, NUM_COLS)
    return values + sender * 1_000_000 + receiver * 10_000


def _send_every_row_to_every_rank(group_name: str, tokens: list[int]) -> None:
    """Every rank sends all of its ``tokens[rank]`` rows to every rank, sizing the engine as the dispatch does."""
    rank, world = dist.get_rank(), dist.get_world_size()
    slot_bytes = world * tokens[rank] * NUM_COLS * 4 + _ALIGN
    engine(group_name, slot_bytes)
    sent = torch.cat([_rows(rank, receiver, tokens[rank]) for receiver in range(world)])
    received = torch.empty((sum(tokens), NUM_COLS), dtype=torch.int32, device="cuda")

    def write(outs: list[torch.Tensor], owns: list) -> None:
        outs[0].copy_(sent)
        dst, lo, hi, shift = owns[0]
        dst[shift : shift + hi - lo].copy_(sent[lo:hi])

    send = [[tokens[sender]] * world for sender in range(world)]
    transport = copy_engine_transport(dist.group.WORLD)
    (out,) = transport.wait(transport.start(Splits.from_matrix(send, rank), [[received]], write, slot_bytes))
    torch.cuda.synchronize()
    expected = torch.cat([_rows(sender, rank, tokens[sender]) for sender in range(world)])
    assert torch.equal(out, expected), f"rank {rank} received the wrong rows for tokens {tokens}"


def _uneven_transfers() -> None:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    group_name = dist.group.WORLD.group_name
    first = [8 * (rank + 1) for rank in range(world)]
    larger = [4 * tokens + 3 for tokens in first]
    for tokens in (first, first, first):
        _send_every_row_to_every_rank(group_name, tokens)
    assert engine(group_name).slot_bytes == world * max(first) * NUM_COLS * 4 + _ALIGN
    for tokens in (larger, larger, first, larger):
        _send_every_row_to_every_rank(group_name, tokens)
    assert engine(group_name).slot_bytes == world * max(larger) * NUM_COLS * 4 + _ALIGN
    dist.destroy_process_group()


SCENARIOS = {"backward": _transfer_in_backward, "uneven": _uneven_transfers}


def _torchrun(scenario: str) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", __file__, scenario]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_transfer_started_in_backward(run_process: Callable) -> None:
    assert run_process(_torchrun("backward"), timeout=TIMEOUT).returncode == 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_uneven_and_growing_transfers(run_process: Callable) -> None:
    assert run_process(_torchrun("uneven"), timeout=TIMEOUT).returncode == 0


if __name__ == "__main__":
    SCENARIOS[sys.argv[1]]()
