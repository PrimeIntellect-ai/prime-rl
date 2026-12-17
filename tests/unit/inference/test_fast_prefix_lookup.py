"""The fast prefix-cache lookup returns exactly what vLLM's own lookup returns (same blocks, same hit length)."""

import random
import time

import pytest

from prime_rl.inference.vllm import fast_prefix_lookup as fpl

bp = pytest.importorskip("vllm.v1.core.block_pool")
stm = pytest.importorskip("vllm.v1.core.single_type_kv_cache_manager")
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def patched():
    orig_get = bp.BlockPool.get_cached_block
    orig_find = stm.FullAttentionManager.__dict__["find_longest_cache_hit"]
    orig_swa = stm.SlidingWindowManager.__dict__["find_longest_cache_hit"]
    fpl.monkey_patch_fast_prefix_lookup()
    assert getattr(bp.BlockPool.get_cached_block, "_prime_fast", False)
    assert getattr(stm.FullAttentionManager.find_longest_cache_hit, "_prime_fast", False)
    assert getattr(stm.SlidingWindowManager.find_longest_cache_hit, "_prime_fast", False)
    yield
    bp.BlockPool.get_cached_block = orig_get
    stm.FullAttentionManager.find_longest_cache_hit = orig_find
    stm.SlidingWindowManager.find_longest_cache_hit = orig_swa


def _full(block_size):
    return dict(block_size=block_size, manager_config=stm.FullAttentionManager.config())


def _pool(rng, hashes, group_ids, hash_block_size, block_size, hole_p):
    """A block pool holding, per group, the blocks of the request's hashes viewed at block_size, with random holes
    (evicted blocks) and a random cached prefix length."""
    view = (
        stm.BlockHashListWithBlockSize(hashes, hash_block_size, block_size) if block_size != hash_block_size else hashes
    )
    keys = list(view)
    # fine-grained views also cache tail hashes at hash granularity
    keys += list(hashes) if block_size != hash_block_size else []
    # Building a pool costs time per block, so it holds only the blocks the keys can take.
    num_blocks = len(keys) * len(group_ids) + 1
    pool = bp.BlockPool(num_blocks, True, hash_block_size)
    ids = iter(rng.sample(range(num_blocks), len(keys) * len(group_ids)))
    cached_upto = rng.randint(0, len(keys))
    for g in group_ids:
        for i, h in enumerate(keys):
            if i >= cached_upto and rng.random() < 0.7:
                continue
            if rng.random() < hole_p:
                continue
            pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, g), pool.blocks[next(ids)])
    return pool


def _ids(result):
    blocks, hit = result
    return hit, [[b.block_id for b in grp] for grp in blocks]


@pytest.mark.parametrize(
    "hash_block_size,block_size,alignment", [(4, 4, 4), (4, 64, 4), (4, 64, 64), (4, 256, 4), (16, 16, 16), (4, 8, 4)]
)
@pytest.mark.parametrize("group_ids", [[0], [1, 3]])
def test_same_result_as_vllm(hash_block_size, block_size, alignment, group_ids):
    rng = random.Random(hash_block_size * 1000 + block_size + alignment + len(group_ids))
    find_fast = stm.FullAttentionManager.find_longest_cache_hit
    orig = stm.FullAttentionManager.find_longest_cache_hit.__wrapped__
    for trial in range(40):
        n = rng.choice([0, 1, 5, 64, 300, 2000])
        hashes = [rng.randbytes(32) for _ in range(n)]
        pool = _pool(rng, hashes, group_ids, hash_block_size, block_size, hole_p=rng.choice([0.0, 0.001, 0.05]))
        for max_length in {n * hash_block_size, max(0, n * hash_block_size - 1), rng.randint(0, n * hash_block_size)}:
            kwargs = dict(
                block_hashes=hashes,
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=pool,
                alignment_tokens=alignment,
                **_full(block_size),
            )
            fpl.ACTIVE = True
            fast = find_fast(**kwargs)
            ref = orig(stm.FullAttentionManager, **kwargs)
            assert _ids(fast) == _ids(ref), (trial, n, max_length)
            # identical block objects, not just ids
            assert all(a is b for fg, rg in zip(fast[0], ref[0]) for a, b in zip(fg, rg))
            for h in rng.sample(hashes, min(len(hashes), 20)):
                a = pool.get_cached_block(h, group_ids)
                b = bp.BlockPool.get_cached_block.__wrapped__(pool, h, group_ids)
                assert (a is None and b is None) or [x.block_id for x in a] == [x.block_id for x in b]


def test_inactive_and_verify_use_original():
    rng = random.Random(7)
    hashes = [rng.randbytes(32) for _ in range(500)]
    pool = _pool(rng, hashes, [0], 4, 64, 0.0)
    args = (hashes, 2000, [0], pool, 64, stm.FullAttentionManager.config(), 4)
    ref = _ids(stm.FullAttentionManager.find_longest_cache_hit.__wrapped__(stm.FullAttentionManager, *args))
    try:
        fpl.ACTIVE = False
        assert _ids(stm.FullAttentionManager.find_longest_cache_hit(*args)) == ref
        fpl.ACTIVE, fpl.VERIFY = True, True
        before = dict(fpl._STATS)
        assert _ids(stm.FullAttentionManager.find_longest_cache_hit(*args)) == ref
        assert fpl._STATS["verified"] > before["verified"] and fpl._STATS["mismatch"] == before["mismatch"]
    finally:
        fpl.ACTIVE, fpl.VERIFY = True, False


def test_faster_on_long_prompt():
    rng = random.Random(1)
    hashes = [rng.randbytes(32) for _ in range(19400)]
    pool = bp.BlockPool(30000, True, 4)
    for i, h in enumerate(hashes):
        pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, 0), pool.blocks[i])
    args = (hashes, 19400 * 4, [0], pool, 4, stm.FullAttentionManager.config(), 4)
    orig = stm.FullAttentionManager.find_longest_cache_hit.__wrapped__

    def best(f):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    t_ref = best(lambda: orig(stm.FullAttentionManager, *args))
    t_fast = best(lambda: stm.FullAttentionManager.find_longest_cache_hit(*args))
    print(f"19.4k-block walk: original {1e3 * t_ref:.2f} ms, fast {1e3 * t_fast:.2f} ms")
    assert t_fast < t_ref


def _swa(window):
    return stm.SlidingWindowManager.config(sliding_window=window)


def _swa_pool(rng, keys, group_ids, hash_block_size):
    """Cache the keys (block-size view) in runs: long cached stretches, uncached stretches, single holes."""
    num_blocks = len(keys) * len(group_ids) + 1
    pool = bp.BlockPool(num_blocks, True, hash_block_size)
    ids = iter(rng.sample(range(1, num_blocks), len(keys) * len(group_ids)))
    state = rng.random() < 0.5
    cached = []
    for _ in keys:
        if rng.random() < 0.02:
            state = not state
        cached.append(state and rng.random() > 0.01)
    for g in group_ids:
        for h, c in zip(keys, cached):
            if c or rng.random() < 0.002:
                pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, g), pool.blocks[next(ids)])
    return pool


@pytest.mark.parametrize(
    "hash_block_size,block_size,alignment,window",
    [(4, 4, 4, 128), (4, 4, 256, 128), (4, 8, 256, 128), (4, 64, 256, 512), (16, 16, 16, 64), (4, 4, 4, 1)],
)
@pytest.mark.parametrize("group_ids", [[0], [1, 3]])
def test_sliding_window_same_result_as_vllm(hash_block_size, block_size, alignment, window, group_ids):
    rng = random.Random(hash_block_size * 7919 + block_size * 31 + alignment + window + len(group_ids))
    swa = stm.SlidingWindowManager
    find_fast = swa.find_longest_cache_hit
    orig = find_fast.__wrapped__
    assert getattr(find_fast, "_prime_fast", False)
    for trial in range(30):
        n = rng.choice([0, 3, 40, 700, 6000])
        hashes = [rng.randbytes(32) for _ in range(n)]
        view = (
            stm.BlockHashListWithBlockSize(hashes, hash_block_size, block_size)
            if block_size != hash_block_size
            else hashes
        )
        pool = _swa_pool(rng, list(view), group_ids, hash_block_size)
        top = n * hash_block_size
        for max_length in {top, max(0, top - 5), rng.randint(0, top), (rng.randint(0, top) // 256) * 256}:
            args = (hashes, max_length, group_ids, pool, block_size, _swa(window), alignment)
            fast = find_fast(*args)
            ref = orig(swa, *args)
            assert _ids(fast) == _ids(ref), (trial, n, max_length)
            assert all(a is b for fg, rg in zip(fast[0], ref[0]) for a, b in zip(fg, rg))


def test_sliding_window_faster_on_uncached_tail():
    rng = random.Random(3)
    hashes = [rng.randbytes(32) for _ in range(19400)]
    pool = bp.BlockPool(30000, True, 4)
    for i, h in enumerate(hashes[:4000]):  # cached prefix, uncached 15.4k-block tail
        pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, 0), pool.blocks[i + 1])
    args = (hashes, 19400 * 4, [0], pool, 4, _swa(128), 4)
    swa = stm.SlidingWindowManager
    orig = swa.find_longest_cache_hit.__wrapped__

    def best(f):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    t_ref = best(lambda: orig(swa, *args))
    t_fast = best(lambda: swa.find_longest_cache_hit(*args))
    print(f"sliding window, 15.4k uncached tail blocks: original {1e3 * t_ref:.2f} ms, fast {1e3 * t_fast:.2f} ms")
    assert _ids(swa.find_longest_cache_hit(*args)) == _ids(orig(swa, *args))
    assert t_fast < t_ref
