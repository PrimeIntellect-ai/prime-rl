"""Faster local prefix-cache lookup in the EngineCore scheduler, with the same result.

A new decode request's ``get_computed_blocks`` walks the prompt's block hashes one block at a time per KV cache
group: with DeepSeek-V4's hash block size of 4 tokens a 78k-token prompt has 19.4k hashes, and each step of the walk
is several Python calls (``BlockPool.get_cached_block`` -> ``make_block_hash_with_group_id`` -> ``int.to_bytes`` ->
``BlockHashToBlockMap.get_one_block``). This patch, behind ``PRIME_FAST_PREFIX_LOOKUP=1``, does two things:

- ``BlockPool.get_cached_block`` builds the key and reads the map inline (no per-group helper calls).
- Phase 1 of ``FullAttentionManager.find_longest_cache_hit`` (the longest run of cached full blocks from the start)
  looks hashes up in chunks with C-level ``map`` calls and stops at the first chunk with a miss. Lookups are pure
  dict reads, so reading a few hashes past the first miss changes nothing; the blocks kept are the ones before it.

- ``SlidingWindowManager.find_longest_cache_hit`` (right-to-left search for the window's run of cached blocks, which
  walks the whole uncached tail of a prompt one ``get_cached_block`` call per block) looks the hashes up a chunk at a
  time the same way and runs the original run/alignment logic over the looked-up block ids.

All apply only to the stock ``BlockPool`` / ``BlockHashToBlockMap`` and to the exact vLLM source they were written
against (checked by hash at patch time); anything else uses the original code. ``PRIME_FAST_PREFIX_LOOKUP_VERIFY=1``
runs the original next to the patched code on every call and compares hit lengths and block ids (counts logged every
60 s, a mismatch logged as an error); the original result is returned in verify mode.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import operator
import os
import threading
import time

from vllm.logger import init_logger

logger = init_logger("vllm.prime_rl.fast_prefix_lookup")

ENV = "PRIME_FAST_PREFIX_LOOKUP"
VERIFY_ENV = "PRIME_FAST_PREFIX_LOOKUP_VERIFY"

# Module switches (read on every call): ACTIVE selects the patched code, VERIFY also runs the original and compares.
ACTIVE = True
VERIFY = os.environ.get(VERIFY_ENV) == "1"

# sha256 (first 16 hex) of the vLLM sources this patch mirrors.
_FIND_SRC = "20085f4e02e2c518"
_GET_SRC = "900b7434e95c66f6"
_SWA_FIND_SRC = "61df37ab496c9ac3"

_FIRST_CHUNK = 16
_MAX_CHUNK = 1024

_SUFFIX: dict[int, bytes] = {}
_STATS = {"calls": 0, "swa_calls": 0, "verified": 0, "mismatch": 0, "blocks": 0}
_LOCK = threading.Lock()
_LAST_LOG = [0.0]


def fast_prefix_lookup_enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _src_hash(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


def _suffix(group_id: int) -> bytes:
    s = _SUFFIX.get(group_id)
    if s is None:
        # make_block_hash_with_group_id: 4-byte big-endian unsigned group id appended to the hash
        s = _SUFFIX[group_id] = group_id.to_bytes(4, "big", signed=False)
    return s


def _log_stats() -> None:
    now = time.monotonic()
    if now - _LAST_LOG[0] < 60:
        return
    _LAST_LOG[0] = now
    logger.info("Fast prefix lookup%s: %s", " verify" if VERIFY else "", dict(_STATS))


def _block_ids(result) -> tuple:
    blocks, hit_length = result
    return hit_length, tuple(tuple(b.block_id for b in group) for group in blocks)


def monkey_patch_fast_prefix_lookup() -> None:
    from vllm.v1.core import block_pool as bp
    from vllm.v1.core import single_type_kv_cache_manager as stm

    BlockPool = bp.BlockPool
    BlockHashToBlockMap = bp.BlockHashToBlockMap
    if getattr(BlockPool.get_cached_block, "_prime_fast", False):
        return

    orig_get = BlockPool.get_cached_block
    orig_get_one = BlockHashToBlockMap.get_one_block
    if _src_hash(orig_get) != _GET_SRC:
        logger.warning("Fast prefix lookup: BlockPool.get_cached_block source changed, not patching")
        return

    def _fast_map(block_pool):
        """The plain dict + block list of the pool's hash map, or None if this pool is not the stock one."""
        m = getattr(block_pool, "cached_block_hash_to_block", None)
        if type(m) is not BlockHashToBlockMap or getattr(type(m), "get_one_block", None) is not orig_get_one:
            return None
        return m

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        m = _fast_map(self) if ACTIVE else None
        if m is None:
            return orig_get(self, block_hash, kv_cache_group_ids)
        get = m._cache.get
        blocks = m._blocks
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_id = get(block_hash + _suffix(group_id))
            if block_id is None:
                out = None
                break
            cached_blocks.append(blocks[block_id])
        else:
            out = cached_blocks
        if VERIFY:
            ref = orig_get(self, block_hash, kv_cache_group_ids)
            same = (ref is None and out is None) or (
                ref is not None and out is not None and len(ref) == len(out) and all(a is b for a, b in zip(ref, out))
            )
            with _LOCK:
                _STATS["verified"] += 1
                if not same:
                    _STATS["mismatch"] += 1
                    logger.error(
                        "Fast prefix lookup verify: get_cached_block mismatch for group ids %s", kv_cache_group_ids
                    )
            return ref
        return out

    setattr(get_cached_block, "_prime_fast", True)
    setattr(get_cached_block, "__wrapped__", orig_get)
    BlockPool.get_cached_block = get_cached_block

    cdiv = stm.cdiv
    resolve_block_hashes = stm.resolve_block_hashes
    add = operator.add
    repeat = itertools.repeat

    def _phase1(full_block_hashes, n_max, kv_cache_group_ids, m, computed_blocks) -> None:
        """Append to computed_blocks[g] the cached blocks of the longest prefix of full_block_hashes[:n_max] cached
        in every group: the original loop's result, looked up a chunk at a time."""
        get = m._cache.get
        getblock = m._blocks.__getitem__
        suffixes = [_suffix(g) for g in kv_cache_group_ids]
        it = itertools.islice(full_block_hashes, n_max)
        chunk = _FIRST_CHUNK
        while True:
            hashes = list(itertools.islice(it, chunk))
            if not hashes:
                return
            n = len(hashes)
            ids_per_group = []
            for s in suffixes:
                ids = list(map(get, map(add, hashes, repeat(s))))
                if None in ids:
                    n = min(n, ids.index(None))
                ids_per_group.append(ids)
            for computed, ids in zip(computed_blocks, ids_per_group):
                computed.extend(map(getblock, ids[:n]))
            if n < len(hashes):
                return
            chunk = min(2 * chunk, _MAX_CHUNK)

    def _find_fast(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        block_size,
        manager_config,
        alignment_tokens,
        dcp_world_size,
        num_request_tokens,
    ):
        # Mirrors FullAttentionManager.find_longest_cache_hit (source hash _FIND_SRC); only Phase 1 differs.
        if dcp_world_size > 1:
            block_size *= dcp_world_size
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )
        fine_grained = alignment_tokens < block_size and block_size % alignment_tokens == 0
        if fine_grained:
            assert isinstance(block_hashes, stm.Sequence)
            full_block_hashes = stm.BlockHashListWithBlockSize(block_hashes, alignment_tokens, block_size)
        else:
            full_block_hashes = block_hashes

        computed_blocks = tuple([] for _ in range(len(kv_cache_group_ids)))
        _phase1(
            full_block_hashes,
            max_length // block_size,
            kv_cache_group_ids,
            block_pool.cached_block_hash_to_block,
            computed_blocks,
        )
        hit_length = len(computed_blocks[0]) * block_size

        if fine_grained:
            scale_factor = block_size // alignment_tokens
            first_partial_idx = len(computed_blocks[0]) * scale_factor
            max_partial_idx = min(
                first_partial_idx + scale_factor - 1,
                max_length // alignment_tokens,
                len(block_hashes),
            )
            for fine_idx in range(max_partial_idx - 1, first_partial_idx - 1, -1):
                cached_tail = block_pool.get_cached_block(block_hashes[fine_idx], kv_cache_group_ids)
                if not cached_tail:
                    continue
                for computed, cached in zip(computed_blocks, cached_tail):
                    computed.append(cached)
                hit_length = (fine_idx + 1) * alignment_tokens
                break

        hit_length -= hit_length % alignment_tokens
        num_blocks = cdiv(hit_length, block_size)
        for computed in computed_blocks:
            del computed[num_blocks:]
        return computed_blocks, hit_length

    def _swa_find_fast(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        block_size,
        manager_config,
        alignment_tokens,
        dcp_world_size,
        num_request_tokens,
    ):
        # Mirrors SlidingWindowManager.find_longest_cache_hit (source hash _SWA_FIND_SRC): the same right-to-left
        # scan over "is block i cached in every group", on block ids looked up a chunk at a time.
        assert isinstance(manager_config.params, stm.SlidingWindowManager.Params), (
            "SlidingWindowManager can only be used for sliding window groups"
        )
        assert dcp_world_size == 1, "DCP not support sliding window attn now."
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )
        need = cdiv(manager_config.params.sliding_window - 1, block_size)
        max_num_blocks = max_length // block_size
        m = block_pool.cached_block_hash_to_block
        get = m._cache.get
        suffixes = [_suffix(g) for g in kv_cache_group_ids]
        plain = type(block_hashes) is list
        check_align = block_size != alignment_tokens

        run = 0  # length of the current run of cached blocks, which starts (rightmost) at an aligned block
        match_at = -1
        hi = max_num_blocks
        chunk = _FIRST_CHUNK
        while hi > 0 and match_at < 0:
            lo = max(0, hi - chunk)
            hashes = block_hashes[lo:hi] if plain else [block_hashes[k] for k in range(lo, hi)]
            ids = list(map(get, map(add, hashes, repeat(suffixes[0]))))
            for s in suffixes[1:]:
                other = list(map(get, map(add, hashes, repeat(s))))
                ids = [a if b is not None else None for a, b in zip(ids, other)]
            for k in range(hi - lo - 1, -1, -1):
                if ids[k] is None:
                    run = 0
                    continue
                if run == 0 and check_align and ((lo + k + 1) * block_size) % alignment_tokens != 0:
                    continue
                run += 1
                if run >= need:
                    match_at = lo + k
                    break
            hi = lo
            chunk = min(2 * chunk, _MAX_CHUNK)

        getblock = m._blocks.__getitem__
        first = match_at if match_at >= 0 else 0
        computed_blocks = tuple(
            ([block_pool.null_block] * first if match_at >= 0 else [])
            + [getblock(get(block_hashes[j] + s)) for j in range(first, first + run)]
            for s in suffixes
        )
        if match_at < 0:
            while check_align and len(computed_blocks[0]) * block_size % alignment_tokens != 0:
                for computed in computed_blocks:
                    computed.pop()
        return computed_blocks, len(computed_blocks[0]) * block_size

    def _install(manager, src_hash: str, find_fast, stat: str) -> None:
        orig = manager.__dict__["find_longest_cache_hit"].__func__
        if _src_hash(orig) != src_hash:
            logger.warning(
                f"Fast prefix lookup: {manager.__name__}.find_longest_cache_hit source changed, not patching it"
            )
            return

        def find_longest_cache_hit(
            cls,
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            block_size,
            manager_config,
            alignment_tokens,
            dcp_world_size=1,
            num_request_tokens=None,
        ):
            args = (
                block_hashes,
                max_length,
                kv_cache_group_ids,
                block_pool,
                block_size,
                manager_config,
                alignment_tokens,
                dcp_world_size,
                num_request_tokens,
            )
            if not (
                ACTIVE
                and kv_cache_group_ids
                and _fast_map(block_pool) is not None
                and type(block_pool).get_cached_block is get_cached_block
            ):
                return orig(cls, *args)
            out = find_fast(cls, *args)
            with _LOCK:
                _STATS[stat] += 1
                _STATS["blocks"] += len(out[0][0]) if out[0] else 0
            if VERIFY:
                ref = orig(cls, *args)
                same = _block_ids(ref) == _block_ids(out)
                with _LOCK:
                    _STATS["verified"] += 1
                    if not same:
                        _STATS["mismatch"] += 1
                        logger.error(
                            "Fast prefix lookup verify: find_longest_cache_hit mismatch (%s: hit %d vs %d)",
                            cls.__name__,
                            ref[1],
                            out[1],
                        )
                out = ref
            _log_stats()
            return out

        setattr(find_longest_cache_hit, "_prime_fast", True)
        setattr(find_longest_cache_hit, "__wrapped__", orig)
        manager.find_longest_cache_hit = classmethod(find_longest_cache_hit)
        logger.info(f"Fast prefix lookup: patched {manager.__name__}.find_longest_cache_hit")

    _install(stm.FullAttentionManager, _FIND_SRC, _find_fast, "calls")
    _install(stm.SlidingWindowManager, _SWA_FIND_SRC, _swa_find_fast, "swa_calls")
