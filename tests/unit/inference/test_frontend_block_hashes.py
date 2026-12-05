import msgspec
import numpy as np
import pytest
from vllm import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.request import Request

from prime_rl.inference.vllm import frontend_block_hashes as fbh


def _request(n: int, seed: int = 0, **kw) -> EngineCoreRequest:
    prompt = np.random.default_rng(seed).integers(0, 129000, n, dtype=np.int32).tolist()
    return EngineCoreRequest(
        request_id=f"r{seed}",
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=kw.pop("cache_salt", None),
        data_parallel_rank=None,
        **kw,
    )


@pytest.fixture
def frontend(monkeypatch):
    """An installed patch with a fresh hasher state (and the vLLM globals it touches restored afterwards)."""
    from vllm.v1.engine import core_client

    monkeypatch.setenv(fbh.PROCS_ENV, "0")  # thread path unless a test asks for the hashing process
    monkeypatch.setattr(fbh, "_HASHER", fbh._FrontendHasher())
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", getattr(kv_cache_utils, "NONE_HASH", None), raising=False)
    monkeypatch.setattr(core_client, "_with_packed_prompt", core_client._with_packed_prompt)
    monkeypatch.setattr(core_client.MPClient, "_apply_ready_response", core_client.MPClient._apply_ready_response)
    monkeypatch.delattr(core_client, "_prime_frontend_block_hashes", raising=False)
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCore

    sent = []

    async def _add_request(self, request, *args, **kwargs):  # stands in for AsyncLLM's: encode as the client does
        sent.append(core_client._with_packed_prompt(request))

    monkeypatch.setattr(AsyncLLM, "_add_request", _add_request)
    monkeypatch.setattr(EngineCore, "preprocess_add_request", EngineCore.preprocess_add_request)
    fbh.monkey_patch_frontend_block_hashes()
    core_client._test_sent = sent
    return core_client


def _engine_hashes(req: EngineCoreRequest, cfg: PrefixHashConfig, none_hash: bytes):
    """What EngineCore.preprocess_add_request computes: the engine's hasher, or the request's accepted hashes."""
    hasher = kv_cache_utils.get_request_block_hasher(
        cfg.hash_block_size, get_hash_fn_by_name(cfg.hash_algo), cfg.num_lookahead_tokens
    )
    kv_cache_utils.NONE_HASH = none_hash
    sent = kv_cache_utils.frontend_block_hashes(req, cfg)
    return Request.from_engine_core_request(req, hasher, sent), sent


@pytest.mark.parametrize("block,lookahead", [(4, 3), (4, 0), (64, 1), (256, 0)])
@pytest.mark.parametrize("salt", [None, "salt"])
def test_frontend_hashes_are_the_engines(frontend, block, lookahead, salt):
    fn = get_hash_fn_by_name("sha256")
    none_hash = fn("engine-seed")  # not the frontend's own NONE_HASH: it must come from the config
    cfg = PrefixHashConfig(
        hash_algo="sha256", hash_block_size=block, none_hash=none_hash, num_lookahead_tokens=lookahead
    )
    fbh._HASHER.set_config("engine0", cfg)
    for n in (3, block + lookahead - 1, block + lookahead, 10_007):
        req = _request(n, seed=n, cache_salt=salt)
        sent = frontend._with_packed_prompt(req)
        assert req.block_hashes is None  # the frontend's own request is not modified
        assert sent.block_hashes is not None and len(sent.block_hashes) == max(n - lookahead, 0) // block
        ref, own = _engine_hashes(msgspec.structs.replace(sent, block_hashes=None), cfg, none_hash)
        assert own is None
        got, accepted = _engine_hashes(sent, cfg, none_hash)
        assert accepted is sent.block_hashes  # the engine uses them instead of hashing
        assert list(got.block_hashes) == list(ref.block_hashes)


def test_no_hashes_when_engines_disagree_or_inactive(frontend, monkeypatch):
    fn = get_hash_fn_by_name("sha256")
    a = PrefixHashConfig(hash_algo="sha256", hash_block_size=4, none_hash=fn("a"), num_lookahead_tokens=0)
    b = PrefixHashConfig(hash_algo="sha256", hash_block_size=4, none_hash=fn("b"), num_lookahead_tokens=0)
    fbh._HASHER.set_config("e0", a)
    assert frontend._with_packed_prompt(_request(100)).block_hashes is not None
    monkeypatch.setattr(fbh, "ACTIVE", False)
    assert frontend._with_packed_prompt(_request(100)).block_hashes is None
    monkeypatch.setattr(fbh, "ACTIVE", True)
    fbh._HASHER.set_config("e1", b)
    assert frontend._with_packed_prompt(_request(100)).block_hashes is None
    fbh._HASHER = fbh._FrontendHasher()
    fbh._HASHER.set_config("e0", None)  # engine without prefix caching or connector
    assert frontend._with_packed_prompt(_request(100)).block_hashes is None


def test_async_frontend_hashes_off_the_event_loop(frontend):
    import asyncio
    import threading

    from vllm.v1.engine.async_llm import AsyncLLM

    fn = get_hash_fn_by_name("sha256")
    cfg = PrefixHashConfig(hash_algo="sha256", hash_block_size=4, none_hash=fn("s"), num_lookahead_tokens=0)
    fbh._HASHER.set_config("e0", cfg)
    threads = set()
    hashes = fbh._HASHER.hashes

    def spy(request):
        threads.add(threading.current_thread().name)
        return hashes(request)

    fbh._HASHER.hashes = spy
    req = _request(4001, seed=7)

    async def main():
        await AsyncLLM._add_request(None, req, None, None, 0, None)

    asyncio.run(main())
    (sent,) = frontend._test_sent
    assert threads and all(t.startswith("prime-block-hashes") for t in threads)
    ref, _ = _engine_hashes(msgspec.structs.replace(sent, block_hashes=None), cfg, cfg.none_hash)
    assert sent.block_hashes is not None and list(sent.block_hashes) == list(ref.block_hashes)
    assert not fbh._PRECOMPUTED


@pytest.mark.parametrize("block,lookahead,salt", [(4, 0, None), (64, 1, "salt")])
def test_async_frontend_hashes_in_a_hashing_process(frontend, monkeypatch, block, lookahead, salt):
    import asyncio

    from vllm.v1.engine.async_llm import AsyncLLM

    monkeypatch.setenv(fbh.PROCS_ENV, "1")
    fn = get_hash_fn_by_name("sha256")
    cfg = PrefixHashConfig(hash_algo="sha256", hash_block_size=block, none_hash=fn("p"), num_lookahead_tokens=lookahead)
    fbh._HASHER.set_config("e0", cfg)
    assert fbh._HASHER.pool is not None
    called = []
    fbh._HASHER.hashes = lambda request: called.append(1)  # the thread path must not run
    try:
        reqs = [_request(n, seed=n, cache_salt=salt) for n in (5, 4001, 80_003)]

        async def main():
            for req in reqs:
                await AsyncLLM._add_request(None, req, None, None, 0, None)

        asyncio.run(main())
        assert not called
        for req, sent in zip(reqs, frontend._test_sent):
            ref, _ = _engine_hashes(msgspec.structs.replace(sent, block_hashes=None), cfg, cfg.none_hash)
            assert sent.block_hashes is not None and list(sent.block_hashes) == list(ref.block_hashes)
            assert len(sent.block_hashes) == max(len(req.prompt_token_ids) - lookahead, 0) // block
        assert not fbh._PRECOMPUTED
    finally:
        fbh._HASHER.pool.shutdown(wait=True)
