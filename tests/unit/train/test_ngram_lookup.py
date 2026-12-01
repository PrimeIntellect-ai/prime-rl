import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from prime_rl.trainer.distributed.ngram_lookup import RowShardedLookup

WORLD_SIZE = 2
NUM_ROWS = (37, 64)  # 37 rows shard unevenly over 2 ranks (19 + 18)
HEAD_DIM = 4


def _rank_ids(rank: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + rank)
    # Rank 0 looks up table 0's rows on its own shard only, so it sends nothing to rank 1: a zero split.
    first_table_rows = 19 if rank == 0 else NUM_ROWS[0]
    return [
        torch.randint(0, first_table_rows, (3, 5, 2), generator=generator),
        torch.randint(0, NUM_ROWS[1], (3, 5, 2), generator=generator),
    ]


def _worker(rank: int, world_size: int, tmp_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/process_group", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        full_weights = [torch.randn(rows, HEAD_DIM, generator=torch.Generator().manual_seed(rows)) for rows in NUM_ROWS]
        weights = [nn.Parameter(distribute_tensor(weight.clone(), mesh, [Shard(0)])) for weight in full_weights]
        references = [nn.Parameter(weight.clone()) for weight in full_weights]
        ids = _rank_ids(rank)

        lookup = RowShardedLookup(mesh)
        plans = lookup.plan(NUM_ROWS, ids)
        rows = [lookup.send(weight, plan) for weight, plan in zip(weights, plans, strict=True)]
        outputs = [lookup.receive(table_rows, plan) for table_rows, plan in zip(rows, plans, strict=True)]
        expected = [F.embedding(table_ids, weight) for table_ids, weight in zip(ids, references, strict=True)]
        for output, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(output, reference, rtol=0, atol=0)

        grads = [torch.randn(output.shape, generator=torch.Generator().manual_seed(rank)) for output in outputs]
        sum((output * grad).sum() for output, grad in zip(outputs, grads, strict=True)).backward()
        sum((output * grad).sum() for output, grad in zip(expected, grads, strict=True)).backward()
        for weight, reference in zip(weights, references, strict=True):
            # Every rank's lookups add to the owners' rows: the reference sums the ranks' full-table gradients.
            reference_grad = reference.grad.clone()
            dist.all_reduce(reference_grad)
            torch.testing.assert_close(weight.grad.full_tensor(), reference_grad)
    finally:
        dist.destroy_process_group()


def test_row_sharded_lookup_matches_embedding(tmp_path):
    mp.spawn(_worker, args=(WORLD_SIZE, str(tmp_path)), nprocs=WORLD_SIZE, join=True)
