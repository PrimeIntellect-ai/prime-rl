import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor.parallel import parallelize_module

from prime_rl.trainer.distributed.ngram_lookup import (
    DeduplicatingRowShardedLookup,
    FastDeduplicatingRowShardedLookup,
    RowShardedLookup,
)
from prime_rl.trainer.distributed.ngram_parallel import NGramRowParallel
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.utils.logger import get_logger


def configure_ngram_runtime(model: nn.Module, parallel_dims: ParallelDims, *, fast_lookup: bool = False) -> None:
    """Row-shard every n-gram table over the head mesh. With ``fast_lookup``, every table looks up through
    `FastDeduplicatingRowShardedLookup`, deduplicated or not."""
    tables = [module for module in model.modules() if isinstance(module, NGramTable)]
    if not tables:
        return
    head_mesh = parallel_dims.get_mesh("head")
    num_ranks = head_mesh.size()
    if num_ranks == 1:
        return

    # One lookup per kind, shared by its tables, so `NGramEmbeddings.start` starts them together.
    if fast_lookup:
        fast = FastDeduplicatingRowShardedLookup(head_mesh)
        lookups = {False: fast, True: fast}
    else:
        lookups = {False: RowShardedLookup(head_mesh), True: DeduplicatingRowShardedLookup(head_mesh)}
    for table in tables:
        parallelize_module(table, device_mesh=head_mesh, parallelize_plan=NGramRowParallel())
        table.set_lookup(lookups[table.deduplicate_lookups])
    # NCCL connects the ranks of an all-to-all at its first use: do that now, before weights and activations fill
    # the GPU, instead of in the middle of a forward.
    probe = torch.zeros(num_ranks, device=head_mesh.device_type)
    dist.all_to_all_single(torch.empty_like(probe), probe, group=head_mesh.get_group())

    lookup = "fast deduplicating lookup" if fast_lookup else "default lookup"
    get_logger().info(f"Row-sharded {len(tables)} n-gram tables over the head mesh ({num_ranks} ranks, {lookup})")
