from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.trainer.distributed.ngram_lookup import DeduplicatingRowShardedLookup, LocalLookup, RowShardedLookup
from prime_rl.trainer.models.layers.ngram import NGramRows

# Uneven shards over 2 ranks; rank 1's ids of the second table all fall in rank 0's rows (a zero split).
NUM_ROWS = [37, 64]


def ids_of(rank: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(rank)
    high = [NUM_ROWS[0], 32 if rank == 1 else NUM_ROWS[1]]
    return [torch.randint(0, rows, (6 + rank, 3), generator=generator) for rows in high]


def loss_scales(rank: int, ids: list[torch.Tensor]) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(10 + rank)
    return [torch.randn(*table.shape, 4, generator=generator) for table in ids]


def sharded_lookup(rank: int, init_file: str, out_dir: str, deduplicate: bool) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(0)
    weights = [nn.Parameter(distribute_tensor(torch.randn(rows, 4), mesh, [Shard(0)])) for rows in NUM_ROWS]
    lookup: Any = (DeduplicatingRowShardedLookup if deduplicate else RowShardedLookup)(mesh)
    ids = ids_of(rank)
    plans = lookup.plan(NUM_ROWS, ids)
    sent = [lookup.send(weight, plan) for weight, plan in zip(weights, plans)]
    outputs = [lookup.receive(rows, plan) for rows, plan in zip(sent, plans)]
    sum((output * scale).sum() for output, scale in zip(outputs, loss_scales(rank, ids))).backward()
    grads = [weight.grad.full_tensor() for weight in weights]
    torch.save({"outputs": [output.detach() for output in outputs], "grads": grads}, f"{out_dir}/{rank}.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("deduplicate", [False, True], ids=["rows", "deduplicated"])
def test_row_sharded_lookup_matches_the_whole_table(tmp_path, deduplicate):
    mp.spawn(sharded_lookup, args=(str(tmp_path / "init"), str(tmp_path), deduplicate), nprocs=2)
    torch.manual_seed(0)
    tables = [nn.Parameter(torch.randn(rows, 4)) for rows in NUM_ROWS]
    results = [torch.load(tmp_path / f"{rank}.pt") for rank in range(2)]
    for rank, result in enumerate(results):
        ids = ids_of(rank)
        expected = [F.embedding(table_ids, table) for table_ids, table in zip(ids, tables)]
        sum((rows * scale).sum() for rows, scale in zip(expected, loss_scales(rank, ids))).backward()
        for output, rows in zip(result["outputs"], expected):
            assert torch.equal(output, rows.detach())
    # The weight gradient sums both ranks' lookups.
    for result in results:
        for grad, table in zip(result["grads"], tables):
            torch.testing.assert_close(grad, table.grad)


def test_ngram_rows_are_read_once():
    lookup = LocalLookup()
    table = torch.randn(8, 4)
    ids = torch.randint(0, 8, (5, 2))
    (plan,) = lookup.plan([8], [ids])
    rows = NGramRows({3: (lookup, lookup.send(table, plan), plan)})
    assert rows.embed(0) is None
    assert torch.equal(rows.embed(3), F.embedding(ids, table).flatten(-2).unsqueeze(0))
    with pytest.raises(RuntimeError, match="already read"):
        rows.embed(3)
