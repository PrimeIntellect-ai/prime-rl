"""The fast block-id lists are exactly vLLM's (same ids per group), and NIXL's update_state_after_alloc sees the same
unhashed block ids and prefix-hit counts with the leading null blocks dropped."""

import random
import time

import pytest

from prime_rl.inference.vllm import fast_block_ids as fbi

bp = pytest.importorskip("vllm.v1.core.block_pool")
kcm = pytest.importorskip("vllm.v1.core.kv_cache_manager")
from vllm.v1.core.kv_cache_utils import trim_null_head  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def patched():
    orig_get = kcm.KVCacheBlocks.get_block_ids
    nixl = None
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_scheduler

        nixl = pull_scheduler.NixlPullConnectorScheduler
        orig_alloc = nixl.update_state_after_alloc
    except ImportError:
        pass
    fbi.monkey_patch_fast_block_ids()
    assert getattr(kcm.KVCacheBlocks.get_block_ids, "_prime_fast", False)
    if nixl is not None:
        assert getattr(nixl.update_state_after_alloc, "_prime_fast", False)
    yield
    kcm.KVCacheBlocks.get_block_ids = orig_get
    if nixl is not None:
        nixl.update_state_after_alloc = orig_alloc


def _groups(rng, pool, shapes):
    """One block list per (null_run, live, kind): a leading null run, then live blocks; kind 'gap' puts nulls between
    live blocks too (a run that is not contiguous), 'hashed' gives some live blocks a block hash."""
    free = iter(rng.sample(range(1, len(pool.blocks)), sum(live for _, live, _ in shapes)))
    groups = []
    for null_run, live, kind in shapes:
        blocks = [pool.null_block] * null_run + [pool.blocks[next(free)] for _ in range(live)]
        if kind == "gap" and live > 2:
            for i in rng.sample(range(null_run + 1, len(blocks)), min(3, live - 1)):
                blocks[i] = pool.null_block
        groups.append(blocks)
    return groups


SHAPES = [
    [(0, 0, "")],
    [(1, 0, "")],
    [(5, 0, "")],
    [(0, 1, "")],
    [(0, 7, "")],
    [(20000, 33, ""), (10000, 17, ""), (1250, 3, ""), (0, 313, ""), (1250, 2, ""), (1250, 3, "")],
    [(3, 40, "gap"), (0, 40, "gap"), (100, 5, "gap")],
    [(1, 1, ""), (2, 1, ""), (0, 0, "")],
]


@pytest.mark.parametrize("shape", SHAPES)
def test_same_block_ids_as_vllm(shape):
    rng = random.Random(len(str(shape)))
    pool = bp.BlockPool(60000, True, 4)
    groups = _groups(rng, pool, shape)
    blocks = kcm.KVCacheBlocks(tuple(groups))
    orig = kcm.KVCacheBlocks.get_block_ids.__wrapped__
    for allow_none in (False, True):
        assert blocks.get_block_ids(allow_none) == orig(blocks, allow_none)
        for group_ids in ([0], list(range(len(groups)))[::-1]):
            assert blocks.get_block_ids(allow_none, group_ids=group_ids) == orig(
                blocks, allow_none, group_ids=group_ids
            )
    # an empty tuple group, as vLLM's empty KVCacheBlocks has
    empty = kcm.KVCacheBlocks(tuple(() for _ in groups))
    assert empty.get_block_ids() == orig(empty)
    assert empty.get_block_ids(allow_none=True) is None


def test_verify_mode_returns_original_and_counts():
    rng = random.Random(5)
    pool = bp.BlockPool(30000, True, 4)
    blocks = kcm.KVCacheBlocks(tuple(_groups(rng, pool, SHAPES[5])))
    try:
        fbi.VERIFY = True
        before = dict(fbi._STATS)
        assert blocks.get_block_ids() == kcm.KVCacheBlocks.get_block_ids.__wrapped__(blocks)
        assert fbi._STATS["verified"] > before["verified"] and fbi._STATS["mismatch"] == before["mismatch"]
    finally:
        fbi.VERIFY = False


@pytest.mark.parametrize("shape", SHAPES)
def test_nixl_inputs_unchanged_without_null_head(shape):
    """What NIXL's update_state_after_alloc reads from the blocks is the same with each group's null head dropped."""
    rng = random.Random(len(str(shape)) + 1)
    pool = bp.BlockPool(60000, True, 4)
    groups = _groups(rng, pool, shape)
    for g in groups:
        for b in g:
            if not b.is_null and b.block_hash is None and rng.random() < 0.5:
                b.block_hash = rng.randbytes(36)
    blocks = kcm.KVCacheBlocks(tuple(groups))
    trimmed = kcm.KVCacheBlocks(tuple(trim_null_head(g) for g in groups))
    assert trimmed.get_unhashed_block_ids_all_groups() == blocks.get_unhashed_block_ids_all_groups()
    assert [fbi._hashed_non_null(g) for g in trimmed.blocks] == [fbi._hashed_non_null(g) for g in blocks.blocks]


def test_faster_on_long_request():
    rng = random.Random(1)
    pool = bp.BlockPool(60000, True, 4)
    blocks = kcm.KVCacheBlocks(tuple(_groups(rng, pool, SHAPES[5])))
    orig = kcm.KVCacheBlocks.get_block_ids.__wrapped__

    def best(f):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    t_ref = best(lambda: orig(blocks))
    t_fast = best(lambda: blocks.get_block_ids())
    print(f"34k-block request: original {1e3 * t_ref:.2f} ms, fast {1e3 * t_fast:.2f} ms")
    assert blocks.get_block_ids() == orig(blocks)
    assert t_fast < t_ref
