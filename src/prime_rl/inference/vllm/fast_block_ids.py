"""Faster per-request block-id lists in the EngineCore scheduler, with the same result.

DeepSeek-V4-Flash has six KV cache groups. Two sliding-window groups have block sizes 4 and 8, so an 80k-token request
holds ~34k block objects. Most of them are the one shared null block, which fills the out-of-window prefix of the
sliding-window groups. Several per-request paths visit every block with one Python step per block:

- ``KVCacheBlocks.get_block_ids`` (``[blk.block_id for blk in group]`` per group). It builds a new request's
  ``NewRequestData`` in ``schedule`` and ``get_block_ids_for_computed_tokens`` when a request finishes
  (``_free_request`` -> ``_connector_finished``).
- NIXL's ``update_state_after_alloc`` counts each group's prefix-cache-hit blocks with a Python loop over all blocks.

Behind ``PRIME_FAST_BLOCK_IDS=1``:

- ``get_block_ids`` writes a leading run of null blocks as one repeated id and converts the rest with
  ``map(attrgetter("block_id"))``. The run is found by binary search and checked at C speed with ``list.count``, as
  vLLM's ``null_head_len`` does. Blocks equal to the run's first block have its id, because ``block_id`` is a
  compared dataclass field.
- NIXL's ``update_state_after_alloc`` gets the request's blocks without each group's leading null blocks. The method
  reads the blocks only through ``get_unhashed_block_ids_all_groups()``, which drops those blocks itself, and a count
  of hashed non-null blocks, which they never add to. So the result is the same.

Both patches apply only to the exact vLLM source they were written against (checked by hash at patch time).
``PRIME_FAST_BLOCK_IDS_VERIFY=1`` also computes the original and compares (counts logged every 60 s, a mismatch logged
as an error). In verify mode the original result is used.
"""

from __future__ import annotations

import hashlib
import inspect
import operator
import os
import time

from vllm.logger import init_logger

logger = init_logger("vllm.prime_rl.fast_block_ids")

ENV = "PRIME_FAST_BLOCK_IDS"
VERIFY_ENV = "PRIME_FAST_BLOCK_IDS_VERIFY"

# Module switches (read on every call): ACTIVE selects the patched code, VERIFY also runs the original and compares.
ACTIVE = True
VERIFY = os.environ.get(VERIFY_ENV) == "1"

# sha256 (first 16 hex) of the vLLM sources these patches rely on.
_GET_IDS_SRC = "8e7be13745b89c6c"  # KVCacheBlocks.get_block_ids
_ALLOC_SRC = "ced6ad168a30a438"  # NixlPullConnectorScheduler.update_state_after_alloc

_BID = operator.attrgetter("block_id")
_STATS = {"get_block_ids": 0, "null_run_blocks": 0, "alloc_trims": 0, "verified": 0, "mismatch": 0}
_LAST_LOG = [0.0]


def fast_block_ids_enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _src_hash(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


def _log_stats() -> None:
    now = time.monotonic()
    if now - _LAST_LOG[0] < 60:
        return
    _LAST_LOG[0] = now
    logger.info("Fast block ids%s: %s", " verify" if VERIFY else "", dict(_STATS))


def group_block_ids(group) -> list[int]:
    """``[blk.block_id for blk in group]``, writing a leading run of one null block as its id repeated."""
    if type(group) is list and len(group) > 1 and group[0].is_null:
        first = group[0]
        lo, hi = 1, len(group)
        while lo < hi:
            mid = (lo + hi) // 2
            if group[mid].is_null:
                lo = mid + 1
            else:
                hi = mid
        # group[:lo] is the leading null run if the nulls are contiguous; count() (identity first, then dataclass
        # equality, which includes block_id) confirms every block in it has the first block's id.
        if group[:lo].count(first) == lo:
            _STATS["null_run_blocks"] += lo
            ids = [first.block_id] * lo
            ids.extend(map(_BID, group[lo:]))
            return ids
    return list(map(_BID, group))


def _hashed_non_null(group) -> int:
    return len([block for block in group if block.block_hash is not None and not block.is_null])


def monkey_patch_fast_block_ids() -> None:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks

    orig_get = KVCacheBlocks.get_block_ids
    if getattr(orig_get, "_prime_fast", False):
        return
    if _src_hash(orig_get) != _GET_IDS_SRC:
        logger.warning("Fast block ids: KVCacheBlocks.get_block_ids differs from the expected source; not patched")
    else:

        def get_block_ids(self, allow_none=False, *, group_ids=None):
            if not ACTIVE:
                return orig_get(self, allow_none, group_ids=group_ids)
            groups = self.blocks if group_ids is None else tuple(self.blocks[group_id] for group_id in group_ids)
            if allow_none and all(len(group) == 0 for group in groups):
                return None
            result = tuple(group_block_ids(group) for group in groups)
            _STATS["get_block_ids"] += 1
            if VERIFY:
                ref = orig_get(self, allow_none, group_ids=group_ids)
                _STATS["verified"] += 1
                if result != ref:
                    _STATS["mismatch"] += 1
                    logger.error("Fast block ids: get_block_ids mismatch (group sizes %s)", [len(g) for g in groups])
                _log_stats()
                return ref
            _log_stats()
            return result

        setattr(get_block_ids, "__wrapped__", orig_get)
        setattr(get_block_ids, "_prime_fast", True)
        KVCacheBlocks.get_block_ids = get_block_ids

    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_scheduler
        from vllm.v1.core.kv_cache_utils import trim_null_head
    except ImportError:
        logger.info("Fast block ids: no NIXL pull scheduler; update_state_after_alloc not patched")
        return
    cls = pull_scheduler.NixlPullConnectorScheduler
    orig_alloc = cls.update_state_after_alloc
    if getattr(orig_alloc, "_prime_fast", False):
        return
    if _src_hash(orig_alloc) != _ALLOC_SRC:
        logger.warning("Fast block ids: NIXL update_state_after_alloc differs from the expected source; not patched")
        return

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if ACTIVE and type(blocks) is KVCacheBlocks and request.kv_transfer_params:
            trimmed = KVCacheBlocks(tuple(trim_null_head(group) for group in blocks.blocks))
            _STATS["alloc_trims"] += 1
            if VERIFY:
                same = trimmed.get_unhashed_block_ids_all_groups() == blocks.get_unhashed_block_ids_all_groups() and [
                    _hashed_non_null(g) for g in trimmed.blocks
                ] == [_hashed_non_null(g) for g in blocks.blocks]
                _STATS["verified"] += 1
                if not same:
                    _STATS["mismatch"] += 1
                    logger.error("Fast block ids: update_state_after_alloc inputs differ for %s", request.request_id)
            else:
                blocks = trimmed
            _log_stats()
        return orig_alloc(self, request, blocks, num_external_tokens)

    setattr(update_state_after_alloc, "__wrapped__", orig_alloc)
    setattr(update_state_after_alloc, "_prime_fast", True)
    cls.update_state_after_alloc = update_state_after_alloc
    logger.info(
        "Fast block ids: get_block_ids %s, NIXL update_state_after_alloc patched",
        "patched" if getattr(KVCacheBlocks.get_block_ids, "_prime_fast", False) else "not patched",
    )
