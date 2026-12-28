"""Hash prompt blocks in the API server process instead of the EngineCore's input thread.

vLLM's EngineCore hashes every new request's prompt blocks for prefix caching and KV connectors
(``Request.update_block_hashes`` in ``EngineCore.preprocess_add_request``), in its input thread. The hashes are
computed at the GCD of the KV cache groups' block sizes, which is 4 tokens for DeepSeek-V4 (groups of 64, 64, 256, 4,
8 and 64 tokens), so a 75k-token prompt takes ~19k chained sha256 hashes, about 60 ms of pure Python per request.
That thread shares the GIL with the engine's busy loop, so every new request slows that rank's scheduling, and under
data parallelism every other rank waits for it at the next step's DP sync.

vLLM 0.34 already lets a frontend send the hashes with the request (``EngineCoreRequest.block_hashes``, computed with
the ``PrefixHashConfig`` that each engine reports in its ready response); the engine uses them when their count
matches the prompt and otherwise hashes as before. Its Python frontend never sends them. Opt-in with
``PRIME_FRONTEND_BLOCK_HASHES=1``: the frontend keeps each engine's ``PrefixHashConfig`` and, for every request it
sends to an engine, builds the engine's own ``Request`` from it with the engine's block hasher (the same vLLM code,
hash function, block size, lookahead and ``NONE_HASH``) and sends the resulting hashes along. The hashes are
therefore bitwise the engine's own, and so is every prefix-cache and KV-connector decision that reads them.

The async frontend (``AsyncLLM``) hashes before it registers the request, off its event loop: in a spawned hashing
process (``PRIME_FRONTEND_BLOCK_HASHES_PROCS``, default 1 per API server; the request goes there msgpack-encoded as
it goes to the engine, and the process runs the engine's own ``Request`` construction on the decoded copy), or with
``PRIME_FRONTEND_BLOCK_HASHES_PROCS=0`` in a worker thread, where the pure-Python hashing still holds the API
server's GIL in switch-interval slices and delays its event loop by several ms per tick. A request cancelled while
it is hashed is never sent, as if it had been cancelled before it arrived. Sync clients hash inline where they
encode the request. If the hashing process dies, the frontend falls back to the thread.

The frontend hashes only when all engines it talks to report the same config (one engine per API server, as with
an external DP load balancer); and not for requests with multimodal features or prompt embeddings (the engine may
rewrite multimodal features before hashing), which the engine keeps hashing itself.

``PRIME_FRONTEND_BLOCK_HASHES_VERIFY=1`` (debug only, it costs the hashing it saves) has the engine hash every
request that came with frontend hashes itself as well and compare; mismatches are logged as errors and counted.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter

from vllm.logger import init_logger

logger = init_logger("vllm.prime_rl.frontend_block_hashes")

ENV = "PRIME_FRONTEND_BLOCK_HASHES"
VERIFY_ENV = "PRIME_FRONTEND_BLOCK_HASHES_VERIFY"
PROCS_ENV = "PRIME_FRONTEND_BLOCK_HASHES_PROCS"
LOG_INTERVAL_S = 300.0

# Set to False to stop hashing in the frontend (requests then go out without hashes and the engine hashes them).
ACTIVE = True
# EngineCore: rehash requests that came with frontend hashes and compare (PRIME_FRONTEND_BLOCK_HASHES_VERIFY=1).
VERIFY = os.environ.get(VERIFY_ENV) == "1"


def frontend_block_hashes_enabled() -> bool:
    return os.environ.get(ENV) == "1"


class _FrontendHasher:
    """The engines' prefix hash config as reported in their ready responses, and a block hasher for it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.configs: dict = {}
        self.hasher = None
        self.pool = None  # ProcessPoolExecutor of hashing processes for the async frontend, or None (thread)
        self.pool_cfg = None
        self.counts: dict[str, float] = {"requests": 0, "blocks": 0, "ms": 0.0}
        self.last_log = time.monotonic()

    def set_config(self, key, cfg) -> None:
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core import kv_cache_utils
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher

        with self.lock:
            self.configs[key] = cfg
            distinct = {
                (c.hash_algo, c.hash_block_size, c.none_hash, c.num_lookahead_tokens) if c is not None else None
                for c in self.configs.values()
            }
            if len(distinct) != 1 or cfg is None:
                if self.hasher is not None or len(distinct) != 1:
                    logger.info(f"Frontend block hashes off: engines report {len(distinct)} prefix hash configs")
                self.hasher = None
                return
            # The hasher chains each prompt's first block from kv_cache_utils.NONE_HASH, which only EngineCore sets
            # (from the hash function and PYTHONHASHSEED); use the engine's.
            kv_cache_utils.NONE_HASH = cfg.none_hash
            self.hasher = get_request_block_hasher(
                cfg.hash_block_size, get_hash_fn_by_name(cfg.hash_algo), cfg.num_lookahead_tokens
            )
            logger.info(
                f"Frontend block hashes on: {cfg.hash_algo}, {cfg.hash_block_size}-token blocks, "
                f"{cfg.num_lookahead_tokens} lookahead tokens"
            )
            self._start_pool(cfg)

    def _start_pool(self, cfg) -> None:
        """(Re)start the hashing processes for this config; called under self.lock."""
        procs = int(os.environ.get(PROCS_ENV, "1"))
        key = (cfg.hash_algo, cfg.hash_block_size, cfg.none_hash, cfg.num_lookahead_tokens)
        if procs <= 0 or self.pool_cfg == key:
            return
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        try:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            self.pool = ProcessPoolExecutor(
                max_workers=procs,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_child_init,
                initargs=key,
            )
            self.pool_cfg = key
            self.pool.submit(_child_ping)  # start the process (imports, hasher) now rather than on the first request
            logger.info(f"Frontend block hashes: {procs} hashing process(es)")
        except Exception as e:  # no process pool here: hash in a thread
            logger.warning(f"Frontend block hashes: no hashing process ({e!r}), hashing in a thread")
            self.pool = None
            self.pool_cfg = None

    def pool_failed(self, e: BaseException) -> None:
        with self.lock:
            if self.pool is not None:
                logger.error(f"Frontend block hashes: hashing process failed ({e!r}), hashing in a thread from now on")
                self.pool.shutdown(wait=False, cancel_futures=True)
                self.pool = None

    def eligible(self, request) -> bool:
        return not (
            self.hasher is None
            or not ACTIVE
            or request.block_hashes is not None
            or request.prompt_token_ids is None
            or request.prompt_embeds is not None
            or request.mm_features
        )

    def hashes(self, request):
        """The engine's prompt block hashes for ``request`` (an EngineCoreRequest), or None to let it hash."""
        from vllm.v1.request import Request

        hasher = self.hasher
        if not self.eligible(request):
            return None
        t0 = time.perf_counter()
        hashes = Request.from_engine_core_request(request, hasher).block_hashes
        self.counts["requests"] += 1
        self.counts["blocks"] += len(hashes)
        self.counts["ms"] += 1000 * (time.perf_counter() - t0)
        now = time.monotonic()
        if now - self.last_log > LOG_INTERVAL_S:
            self.last_log = now
            n = max(1, self.counts["requests"])
            logger.info(
                f"Frontend block hashes: {self.counts['requests']} requests, {self.counts['blocks'] / n:.0f} blocks "
                f"and {self.counts['ms'] / n:.1f} ms per request"
            )
            self.counts = {"requests": 0, "blocks": 0, "ms": 0.0}
        return list(hashes)


# Hashing process side: the engine's block hasher for the frontend's config, and the engine's request decoder.
_CHILD: dict = {}


def _child_init(hash_algo, hash_block_size, none_hash, num_lookahead_tokens) -> None:
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request
    from vllm.v1.serial_utils import MsgpackDecoder

    from prime_rl.inference.patches import monkey_patch_keep_prefix_cache_across_lora_updates

    # A spawned process does not load vLLM's plugins, and this patch changes the hashes
    monkey_patch_keep_prefix_cache_across_lora_updates()
    kv_cache_utils.NONE_HASH = none_hash
    _CHILD["hasher"] = get_request_block_hasher(hash_block_size, get_hash_fn_by_name(hash_algo), num_lookahead_tokens)
    _CHILD["decoder"] = MsgpackDecoder(EngineCoreRequest)
    _CHILD["Request"] = Request


def _child_ping() -> bool:
    return True


def _child_hash(frames: list[bytes]):
    """Block hashes of the msgpack-encoded EngineCoreRequest in frames: one bytes of 32-byte hashes, or a list."""
    request = _CHILD["decoder"].decode(frames)
    hashes = _CHILD["Request"].from_engine_core_request(request, _CHILD["hasher"]).block_hashes
    if all(len(h) == 32 for h in hashes):
        return b"".join(hashes)
    return list(hashes)


def _split_hashes(out) -> list:
    if isinstance(out, list):
        return out
    return [out[i : i + 32] for i in range(0, len(out), 32)]


_HASHER = _FrontendHasher()
# Request id -> hashes computed off the event loop by AsyncLLM._add_request, taken where the request is encoded.
_PRECOMPUTED: dict[str, list] = {}
_EXECUTOR = None


def _executor():
    global _EXECUTOR
    if _EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor

        _EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prime-block-hashes")
    return _EXECUTOR


def monkey_patch_frontend_block_hashes() -> None:
    import msgspec
    from vllm.v1.engine import EngineCoreReadyResponse, core_client

    if getattr(core_client, "_prime_frontend_block_hashes", False):
        return
    core_client._prime_frontend_block_hashes = True

    MPClient = core_client.MPClient
    apply_ready_response = MPClient._apply_ready_response

    def _apply_ready_response(self, payload: bytes) -> None:
        apply_ready_response(self, payload)
        cfg = msgspec.msgpack.decode(payload, type=EngineCoreReadyResponse).prefix_hash_config if payload else None
        _HASHER.set_config((id(self), len(_HASHER.configs)), cfg)

    MPClient._apply_ready_response = _apply_ready_response

    # The one place every client (sync, async, DP) prepares an ADD request for the wire.
    with_packed_prompt = core_client._with_packed_prompt

    def _with_packed_prompt(request):
        packed = with_packed_prompt(request)
        hashes = _PRECOMPUTED.pop(request.request_id, None)
        if hashes is None:
            hashes = _HASHER.hashes(packed)
        if hashes is None or packed.block_hashes is not None:
            return packed
        return msgspec.structs.replace(packed, block_hashes=hashes)

    core_client._with_packed_prompt = _with_packed_prompt
    _patch_engine_verify()

    try:
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError:  # no async frontend in this process
        return
    add_request = AsyncLLM._add_request

    encoder = []

    async def _hash_off_loop(request):
        import asyncio

        loop = asyncio.get_running_loop()
        pool = _HASHER.pool
        if pool is not None:
            from vllm.v1.serial_utils import MsgpackEncoder

            if not encoder:
                encoder.append(MsgpackEncoder())
            t0 = time.perf_counter()
            frames = [bytes(f) for f in encoder[0].encode(with_packed_prompt(request))]
            try:
                out = await loop.run_in_executor(pool, _child_hash, frames)
            except Exception as e:  # BrokenProcessPool, pickling, ...: the thread path from now on
                _HASHER.pool_failed(e)
            else:
                hashes = _split_hashes(out)
                with _HASHER.lock:
                    _HASHER.counts["requests"] += 1
                    _HASHER.counts["blocks"] += len(hashes)
                    _HASHER.counts["ms"] += 1000 * (time.perf_counter() - t0)
                return hashes
        return await loop.run_in_executor(_executor(), _HASHER.hashes, request)

    async def _add_request(self, request, *args, **kwargs):
        if _HASHER.eligible(request):
            hashes = await _hash_off_loop(request)
            if hashes is not None:
                _PRECOMPUTED[request.request_id] = hashes
        try:
            return await add_request(self, request, *args, **kwargs)
        finally:
            _PRECOMPUTED.pop(request.request_id, None)

    AsyncLLM._add_request = _add_request


def _patch_engine_verify() -> None:
    """EngineCore side of PRIME_FRONTEND_BLOCK_HASHES_VERIFY: rehash requests that came with hashes and compare."""
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.request import Request

    preprocess_add_request = EngineCore.preprocess_add_request
    counts: Counter = Counter()
    last = [time.monotonic()]

    def preprocess(self, request):
        if not VERIFY:
            return preprocess_add_request(self, request)
        sent = request.block_hashes
        out = preprocess_add_request(self, request)
        if sent is not None and self.request_block_hasher is not None:
            own = Request.from_engine_core_request(request, self.request_block_hasher).block_hashes
            n = len(request.prompt_token_ids) if request.prompt_token_ids is not None else 0
            if list(sent) != list(own):
                counts["mismatch"] += 1
                logger.error(
                    f"Frontend block hashes differ from the engine's for request {request.request_id}: "
                    f"{len(sent)} sent, {len(own)} engine, prompt {n} tokens"
                )
            else:
                counts["equal"] += 1
                counts["blocks"] += len(own)
                # the engine kept the sent list (frontend_block_hashes accepted it) rather than hashing itself
                counts["used"] += int(out[0].block_hashes is sent)
        else:
            counts["no_frontend_hashes"] += 1
        now = time.monotonic()
        if now - last[0] > 60:
            last[0] = now
            logger.info(f"Frontend block hashes verify: {dict(counts)}")
        return out

    EngineCore.preprocess_add_request = preprocess
