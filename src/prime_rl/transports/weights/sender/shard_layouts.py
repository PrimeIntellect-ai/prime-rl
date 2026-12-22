from functools import cache

from modelexpress_rl.train.engines.fsdp import publisher


def remember_shard_layouts() -> None:
    """Compute where this rank's shard of each weight starts only once: MX asks on every broadcast, and for a strided
    shard PyTorch lists the index of every row to answer, which takes 30 s for an n-gram table of 160M rows."""
    if not hasattr(publisher.compute_local_shape_and_global_offset, "cache_info"):
        publisher.compute_local_shape_and_global_offset = cache(publisher.compute_local_shape_and_global_offset)
