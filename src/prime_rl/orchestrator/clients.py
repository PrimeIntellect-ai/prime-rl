from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

import httpx
import verifiers.v1 as vf
from httpx import AsyncClient
from openai import AsyncOpenAI
from renderers import RendererConfig
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    retry_never,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
)
from verifiers.v1.clients.base import build_async_openai
from verifiers.v1.configs.client import (
    BaseClientConfig,
    EvalClientConfig,
    TrainClientConfig,
    resolve_api_key,
    resolve_headers,
)

from prime_rl.configs.base import copy_validated
from prime_rl.configs.blocks.algorithm import FrozenModelConfig
from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER, ClientConfig, has_default_base_url
from prime_rl.configs.blocks.endpoints import InferenceEndpoints, reachable_host
from prime_rl.utils.logger import get_logger
from prime_rl.utils.wiring import Wiring

ClientT = TypeVar("ClientT", bound=ClientConfig)


def wire_inference_client(client: ClientT, inference: InferenceEndpoints | None, wiring: Wiring) -> ClientT:
    """``client`` pointed at the router of the run's ``inference`` on the hosts of ``wiring``, if it keeps its
    default ``base_url``."""
    if inference is None or not has_default_base_url(client):
        return client
    router = reachable_host(wiring.host("router"), inference.router_host)
    return copy_validated(client, base_url=f"http://{router}:{inference.router_port}/v1")


class PrefillScorer:
    """Prefill-scores token ids against a pool's endpoint, lazily resolving
    a single OpenAI client from the pool's train client config."""

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None

    async def score(self, config: vf.ClientConfig, model: str, token_ids: list[int]) -> list[float]:
        if self._client is None:
            # Prefill scoring uses the SDK even when generation uses the eval relay.
            self._client = build_async_openai(config)
        return await prefill_logprobs(self._client, model, token_ids)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()


class ModelScorer:
    """Prefill-scores token ids under one model of one endpoint."""

    def __init__(self, config: vf.ClientConfig, model: str) -> None:
        self.config = config
        self.model = model
        self._scorer = PrefillScorer()

    async def score(self, token_ids: list[int]) -> list[float]:
        """One logprob per token, 0.0 for the leading token."""
        return await self._scorer.score(self.config, self.model, token_ids)


# Concurrent session releases per endpoint. The release client has one connection per slot, so
# requests never wait in httpx's pool, where a pool timeout can leak connections for good
# (encode/httpcore#1099). A release that waits longer than the queue timeout for a slot is
# dropped, which bounds how long a slow router can delay episode completion.
SESSION_RELEASE_CONCURRENCY = 32
SESSION_RELEASE_QUEUE_TIMEOUT_S = 30.0


class InferenceClient:
    """Data-plane clients for one inference endpoint (the router of the policy
    deployment, or an external API for frozen models)."""

    def __init__(
        self,
        client_config: ClientConfig,
        model_name: str,
        train_client_type: str = "openai_chat_completions",
        eval_client_type: str = "openai_chat_completions",
        renderer_config: RendererConfig | None = None,
        renderer_model_name: str | None = None,
        release_sessions: bool = False,
    ):
        """``renderer_model_name`` is where the renderer loads the tokenizer from, by default ``model_name``.
        ``release_sessions`` unpins each finished session from its engine (a prl-router's ``/finish_session``)."""
        renderer_model_name = (renderer_model_name or model_name) if train_client_type == "renderer" else None
        self.train_client = setup_client(
            client_config,
            client_type=train_client_type,
            renderer_config=renderer_config,
            renderer_model_name=renderer_model_name,
        )
        self.eval_client = setup_client(client_config, client_type=eval_client_type)
        self._scorer = PrefillScorer()
        self._session_client_config = client_config if release_sessions else None
        self._session_client = _setup_session_client(client_config) if release_sessions else None
        self._session_release_slots = asyncio.Semaphore(SESSION_RELEASE_CONCURRENCY)
        self.sessions_released = 0
        self.session_releases_failed = 0
        self.model_name = model_name

    async def score(self, token_ids: list[int]) -> list[float]:
        """Prefill-score ``token_ids`` under this endpoint's model (one logprob
        per token, 0.0 for the leading token)."""
        return await self._scorer.score(self.train_client, self.model_name, token_ids)

    async def aclose(self) -> None:
        await self._scorer.aclose()
        if self._session_client is not None:
            await self._session_client.aclose()

    async def finish_sessions(self, session_ids: list[str]) -> None:
        """Release completed sessions when the client-facing router supports it."""
        if self._session_client is None or not session_ids:
            return

        async def finish_session(session_id: str) -> Exception | None:
            try:
                await asyncio.wait_for(self._session_release_slots.acquire(), SESSION_RELEASE_QUEUE_TIMEOUT_S)
            except TimeoutError as error:
                return error
            client = self._session_client
            try:
                await _admin_request(
                    client,
                    "POST",
                    "/finish_session",
                    timeout_s=5.0,
                    params={"session_id": session_id},
                )
            except httpx.PoolTimeout as error:
                # Releases never outnumber the pool's connections, so a pool timeout means httpcore
                # leaked connections some other way. Only a new client recovers.
                if client is self._session_client:
                    get_logger().warning(f"Replacing the inference session release client after {error!r}")
                    self._session_client = _setup_session_client(self._session_client_config)
                    await client.aclose()
                return error
            except Exception as error:
                return error
            finally:
                self._session_release_slots.release()

        errors = await asyncio.gather(*(finish_session(session_id) for session_id in session_ids))
        failed = [error for error in errors if error is not None]
        failed_before = self.session_releases_failed
        self.sessions_released += len(session_ids) - len(failed)
        self.session_releases_failed += len(failed)
        # Log each time the total doubles, so a burst of failures logs a handful of lines.
        if self.session_releases_failed.bit_length() > failed_before.bit_length():
            get_logger().warning(
                f"{self.session_releases_failed} inference session releases have failed in total; the router "
                f"expires unreleased sessions after its session TTL. Latest error: {failed[0]!r}"
            )

    def session_release_gauges(self) -> dict[str, float]:
        return {
            "sessions/released": float(self.sessions_released),
            "sessions/release_failed": float(self.session_releases_failed),
        }


# Per-attempt read timeout for admin ops, overridable per call. The admin
# AsyncClient uses `timeout=None`, so without this a stuck server would hang the
# weight update forever: the read timeout converts a hang into a TimeoutException
# that tenacity retries. Sized for `/pause`, which drains in-flight requests
# (mode="keep") and so can legitimately take a while.
ADMIN_TIMEOUT_S = 300.0
# `/update_weights` reads the whole checkpoint on every engine, which can take
# longer than the other admin ops.
UPDATE_WEIGHTS_TIMEOUT_S = 720.0
ENGINES_BEHIND_TIMEOUT_S = 5.0


# Per-attempt and total bounds for `/load_lora_adapter`. A LoRA load is fast
# (small adapter file + KV cache reset, single-digit seconds in practice).
# `LORA_LOAD_READ_TIMEOUT_S` converts a hang into a TimeoutException so tenacity
# retries; `LORA_LOAD_TOTAL_TIMEOUT_S` is the wall-clock budget across all retries — pick whichever
# stop condition fires first.
LORA_LOAD_READ_TIMEOUT_S = 30.0
LORA_LOAD_TOTAL_TIMEOUT_S = 120.0


# An engine-wide update must not stall on a stale connection from an earlier request.
ADMIN_LIMITS = httpx.Limits(max_connections=4, max_keepalive_connections=0)
ENGINES_HEADER = "X-Prl-Engines"
TIMEOUT_HEADER = "X-Prl-Timeout-S"
# The status of an engine that is gone: the router cannot reach it, its connection broke, or its core died.
ENGINE_LOST = 502


def _is_retryable_admin_error(exception: BaseException) -> bool:
    """Check if an exception should trigger a retry for an admin op (pause/resume/update_weights)."""
    if isinstance(exception, httpx.HTTPStatusError):
        # Retry on transient server errors (5xx, e.g. engine briefly unresponsive);
        # client errors (4xx) won't fix themselves on retry.
        return exception.response.status_code >= 500
    # Retry on transport-level failures (timeouts, connection resets, etc.) so the
    # per-attempt read timeout below turns a stuck server into a bounded retry loop
    # instead of hanging forever on the global timeout=None admin client.
    if isinstance(exception, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


def _is_retryable_lora_error(exception: BaseException) -> bool:
    """Check if an exception should trigger a retry for LoRA loading."""
    if isinstance(exception, httpx.HTTPStatusError):
        # 404: the adapter files have not propagated yet. 500: the engine failed while loading. 502, 503 and 504:
        # the router did not reach the engine, reached it before an earlier phase failed, or timed out.
        return exception.response.status_code in (404, 500, 502, 503, 504)
    # Retry on transport-level failures (timeouts, connection resets, etc.) so
    # the per-call read timeout below turns a stuck server into a bounded retry
    # loop instead of propagating as a hard failure on the first hiccup.
    if isinstance(exception, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


class AdminPlane:
    """Admin plane of the policy inference deployment, through its prl-router. The router sends every
    ``/admin/<path>`` request to each engine at ``<path>`` and answers with one result per engine, in the order of
    its ``/engines``; it pauses prefill engines before decode engines."""

    # Per-engine times of the last update_weights phases (pause, transfer, resume).
    # Replaced, never mutated.
    update_times: dict[str, list[float]] = {}

    after_transfer: Callable[[], Awaitable[None]] | None = None
    """Runs after each policy transfer while the engines are still paused (a draft swap)."""

    def __init__(self, client_config: ClientConfig):
        self.client = setup_admin_client(client_config, limits=ADMIN_LIMITS, send_admin_token=True)
        self._skip_model_check = client_config.skip_model_check
        self._wait_for_ready_timeout = client_config.wait_for_ready_timeout
        self._modelexpress_lock = asyncio.Lock()
        self._modelexpress: dict | None = None
        """The body of `/init_broadcaster`, once ModelExpress is initialized."""
        self._engines: list[dict] | None = None

    async def wait_for_ready(self, model_name: str) -> None:
        """Wait until the router reports every engine healthy, then check that every engine serves the model."""
        await check_health(self.client, timeout=self._wait_for_ready_timeout)
        if self._skip_model_check:
            return
        for result in await self.fanout("GET", "/v1/models", retry=None, allow_failures=True):
            check_has_model(result, model_name)

    async def engines(self) -> list[dict]:
        """The engines behind the router: ``{"url", "role"}`` each, in fan-out order. An endpoint without
        ``/engines`` (a standalone vLLM server or an external API) is one engine of role ``server``."""
        if self._engines is None:
            response = await self.client.get("/engines", timeout=ADMIN_TIMEOUT_S)
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            if response.status_code == 200 and "engines" in body:
                self._engines = body["engines"]
            elif response.status_code in (404, 405):
                self._engines = [{"url": str(self.client.base_url), "role": "server", "direct": True}]
            else:
                response.raise_for_status()
                raise RuntimeError(f"{self.client.base_url}/engines answered without an engine list")
        return self._engines

    @property
    def engine_count(self) -> int:
        """How many engines the router listed, 0 before the first request to them."""
        return len(self._engines or ())

    async def fanout(
        self,
        method: str,
        path: str,
        *,
        timeout_s: float = ADMIN_TIMEOUT_S,
        retry: Callable[[BaseException], bool] | None = _is_retryable_admin_error,
        retry_for_s: float | None = None,
        allow_failures: bool = False,
        headers: dict[str, str] | None = None,
        engines: list[int] | None = None,
        skip_lost: bool = False,
        **kwargs,
    ) -> list[dict]:
        """Run ``method path`` on every engine through the router. Returns the per-engine results in ``/engines``
        order. Each engine gets ``timeout_s``. A failure that ``retry`` accepts reruns the request, for up to
        ``retry_for_s`` (default ``2 * timeout_s``), on the engines that failed or were not reached only: an engine
        that succeeded must not, for example, load the weights twice. Raises ``httpx.HTTPStatusError`` when an engine
        still failed, unless ``allow_failures``, which returns the failed engines' results too and never retries.
        ``engines`` limits the request to these indices. ``skip_lost`` leaves out the engines that the router could not
        reach, or whose connection broke."""
        if engines == []:
            return []
        headers = {**(headers or {}), TIMEOUT_HEADER: str(timeout_s)}
        if engines is not None:
            headers[ENGINES_HEADER] = ",".join(map(str, engines))
        # The router pauses prefill engines before decode engines, and each group gets the full timeout.
        phases = 2 if path == "/pause" else 1
        known = await self.engines()
        if not known:
            raise RuntimeError("router reported no engines")
        direct = known[0].get("direct", False)
        results: dict[int, dict] = {}
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(retry) if retry is not None and not allow_failures else retry_never,
            stop=stop_after_delay(retry_for_s or 2 * timeout_s) | stop_after_attempt(10),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            reraise=True,
        ):
            with attempt:
                failed = [index for index, result in results.items() if _failed(result, skip_lost)]
                if failed:
                    headers[ENGINES_HEADER] = ",".join(map(str, failed))
                if direct:
                    results[0] = await self._direct_request(method, path, known[0], timeout_s, kwargs)
                    if not allow_failures and not 200 <= results[0]["status"] < 300:
                        raise _status_error(results[0], method, path)
                else:
                    response = await self.client.request(
                        method,
                        f"/admin{path}",
                        headers=headers,
                        # Longer than the router's per-engine timeout, so the router reports which engine timed out.
                        timeout=httpx.Timeout(connect=10.0, read=phases * timeout_s + 30.0, write=60.0, pool=10.0),
                        **kwargs,
                    )
                    try:
                        attempt_results = response.json()["results"]
                    except (ValueError, KeyError, TypeError):
                        response.raise_for_status()
                        raise
                    results.update((result["index"], result) for result in attempt_results)
                    failures = [result for result in attempt_results if _failed(result, skip_lost)]
                    if failures and not allow_failures:
                        for result in failures:
                            get_logger().error(
                                f"Admin {method} {path} failed on {result['url']}: HTTP {result['status']}"
                            )
                        raise _status_error(failures[0], method, path)
        answered = [results[index] for index in sorted(results)]
        if not skip_lost:
            return answered
        for result in answered:
            if result["status"] == ENGINE_LOST:
                get_logger().warning(f"Admin {method} {path} skipped {result['url']}: {result['body']}")
        return [result for result in answered if result["status"] != ENGINE_LOST]

    async def _direct_request(self, method: str, path: str, engine: dict, timeout_s: float, kwargs: dict) -> dict:
        """Run ``method path`` on an endpoint that is not a router, as the router reports an engine's result."""
        start = time.perf_counter()
        response = await self.client.request(method, path, timeout=timeout_s, **kwargs)
        is_json = response.headers.get("content-type", "").startswith("application/json")
        if is_json:
            try:
                body = response.json()
            except ValueError:
                body = response.text
        else:
            body = response.text
        return {
            "index": 0,
            "url": engine["url"],
            "role": engine["role"],
            "status": response.status_code,
            "elapsed_s": time.perf_counter() - start,
            "body": body,
        }

    async def engines_behind(self, step: int) -> list[int]:
        """The engines that are back but do not serve v{step}: ones that restarted, or that missed the update."""
        try:
            results = await self.fanout(
                "GET", "/weight_version", timeout_s=ENGINES_BEHIND_TIMEOUT_S, allow_failures=True
            )
        except httpx.TransportError as error:
            get_logger().warning(f"Could not ask the router for the engines' weight versions: {error!r}")
            return []
        whole = _whole_groups([result for result in results if result["status"] == 200])
        return [result["index"] for result in whole if result["body"]["weight_version"] != str(step)]

    async def update_weights(
        self,
        weight_dir: Path | None,
        *,
        step: int = 0,
        on_paused: Callable[[], None] | None = None,
        engines: list[int] | None = None,
    ) -> None:
        """Load a checkpoint from disk on every engine, or on ``engines`` only."""
        weight_dir_posix = weight_dir.as_posix() if weight_dir is not None else None
        await self._update("/update_weights", {"weight_dir": weight_dir_posix}, step, on_paused, engines)

    async def _update(
        self,
        path: str,
        payload: dict,
        step: int,
        on_paused: Callable[[], None] | None,
        engines: list[int] | None,
        retry: Callable[[BaseException], bool] | None = _is_retryable_admin_error,
    ) -> None:
        """Resume only after the engines have installed the policy and any draft swap has succeeded. An engine that is
        gone misses the update."""
        paused = await self._pause(step, await self._present() if engines is None else engines)
        if on_paused is not None:
            on_paused()
        ready = _indices(paused)
        if self._modelexpress is not None:
            # A no-op on an engine that has it. One that restarted since the last update does not.
            ready = await self._init_broadcaster(ready)
        transferred = await self.fanout(
            "POST",
            path,
            json={**payload, "weight_version": step},
            timeout_s=UPDATE_WEIGHTS_TIMEOUT_S,
            retry=retry,
            engines=ready,
            skip_lost=True,
        )
        if self.after_transfer is not None and engines is None:
            await self.after_transfer()
        resumed = await self._resume(step, _indices(transferred))
        if engines is None:
            self.update_times = {
                "pause": _elapsed(paused),
                "transfer": _elapsed(transferred),
                "resume": _elapsed(resumed),
            }

    async def _present(self, engines: list[int] | None = None) -> list[int]:
        """Those of ``engines``, or of all, that are not gone and whose group is whole."""
        return _indices(_whole_groups(await self.fanout("GET", "/weight_version", engines=engines, skip_lost=True)))

    async def _pause(self, step: int, engines: list[int]) -> list[dict]:
        """Pause engines, waiting for their steps in flight. Returns the results of those that are not gone."""
        get_logger().debug(f"Pausing inference engines to update weights to policy v{step}")
        params = {"mode": "keep", "clear_cache": "false"}
        return await self.fanout("POST", "/pause", params=params, engines=engines, skip_lost=True)

    async def _resume(self, step: int, engines: list[int]) -> list[dict]:
        """Resume engines. Resuming is idempotent, so retrying transient failures is safe; a dropped /resume would leave
        engines paused indefinitely."""
        resumed = await self.fanout("POST", "/resume", engines=engines, skip_lost=True)
        get_logger().debug(f"{len(resumed)} inference engines resumed on policy v{step}")
        return resumed

    async def update_draft_weights(self, weight_dir: Path) -> None:
        """Load a draft checkpoint from disk on every engine. Call while the engines are paused."""
        await self.fanout(
            "POST",
            "/update_draft_weights",
            json={"weight_dir": weight_dir.as_posix()},
            timeout_s=UPDATE_WEIGHTS_TIMEOUT_S,
            retry=None,
            skip_lost=True,
        )

    async def draft_digests(self) -> list[str]:
        """One digest of the draft-owned tensors per inference worker."""
        results = await self.fanout("GET", "/weight_fingerprint/draft", skip_lost=True)
        return [
            hashlib.sha256(json.dumps(sorted((name, t["sha256"]) for name, t in worker.items())).encode()).hexdigest()
            for result in results
            for worker in result["body"]["results"]
        ]

    async def update_modelexpress_weights(
        self,
        *,
        version_uid: str,
        step: int = 0,
        on_paused: Callable[[], None] | None = None,
        engines: list[int] | None = None,
    ) -> None:
        """Install an exact MX version; keep inference paused if installation is uncertain."""
        async with self._modelexpress_lock:
            if not version_uid:
                raise ValueError("modelexpress requires version_uid")
            await self._update(
                "/update_weights_from_modelexpress",
                {"version_uid": version_uid},
                step,
                on_paused,
                engines,
                retry=None,
            )

    async def update_sparse_weights(
        self, *, server_url: str, version_uid: str, step: int, engines: list[int] | None = None
    ) -> None:
        """Install a version that the ModelExpress server at ``server_url`` knows and that holds what changed, on every
        engine, or on ``engines`` only. The engines read the changes while they serve. Then each pauses on its own to
        write them, so none waits for a slower one, such as one that has to read all weights. All pause at once for a
        draft swap, and in a disaggregated deployment, where the router has to pause prefill engines before decode
        engines. An engine that is gone misses the update."""
        async with self._modelexpress_lock:
            payload = {"server_url": server_url, "version_uid": version_uid, "weight_version": step}

            async def on_engines(path: str, engines: list[int], **options) -> list[dict]:
                json, timeout_s = payload | options, UPDATE_WEIGHTS_TIMEOUT_S
                return await self.fanout(
                    "POST", path, json=json, timeout_s=timeout_s, retry=None, engines=engines, skip_lost=True
                )

            swaps_draft = self.after_transfer is not None and engines is None
            pulled = await on_engines("/pull_sparse_weights", await self._present(engines))
            times = {"pull": _elapsed(pulled)}
            # The read can take long, and a group that lost a server meanwhile cannot pause anymore
            ready = await self._present(_indices(pulled))
            at_once = swaps_draft or any(engine["role"] in ("prefill", "decode") for engine in await self.engines())
            if at_once:
                paused = await self._pause(step, ready)
                times["pause"], ready = _elapsed(paused), _indices(paused)
            applied = await on_engines("/apply_sparse_weights", ready, is_paused=at_once)
            times = {phase: [x["body"][phase] for x in applied] for phase in ("pause", "transfer", "resume")} | times
            if swaps_draft:
                await self.after_transfer()
            if at_once:
                times["resume"] = _elapsed(await self._resume(step, _indices(applied)))
            if engines is None:
                self.update_times = times

    async def initialize_modelexpress(
        self,
        host: str,
        port: int,
        timeout: int,
        staging_buffer_bytes: int | None,
        staging_buffers_count: int,
    ) -> None:
        # Every engine gets the same request: each worker names itself, so no inference layout is needed here.
        self._modelexpress = {
            "host": host,
            "port": port,
            "timeout": timeout,
            "session_id": uuid.uuid4().hex,
            "staging_buffer_bytes": staging_buffer_bytes,
            "staging_buffers_count": staging_buffers_count,
        }
        await self._init_broadcaster()

    async def _init_broadcaster(self, engines: list[int] | None = None) -> list[int]:
        """Connect the engines to ModelExpress. Returns those that are not gone."""
        assert self._modelexpress is not None
        return _indices(
            await self.fanout(
                "POST",
                "/init_broadcaster",
                json=self._modelexpress,
                timeout_s=max(ADMIN_TIMEOUT_S, self._modelexpress["timeout"]),
                retry=None,
                engines=engines,
                skip_lost=True,
            )
        )

    async def load_lora_adapter(
        self, lora_name: str, lora_path: Path, step: int, engines: list[int] | None = None
    ) -> None:
        """Load a LoRA adapter on every engine through our wrapper around vLLM's /v1/load_lora_adapter.

        The prefix cache is not reset here; the orchestrator salts it per weight version (see
        ``orchestrator/envs.py``) so KV computed under old weights is never reused. Retries while the adapter
        files are missing, which can happen due to NFS propagation delays."""
        get_logger().debug(f"Loading LoRA adapter {lora_name} from {lora_path}")
        await self.fanout(
            "POST",
            "/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": lora_path.as_posix()},
            params={"weight_version": step},
            timeout_s=LORA_LOAD_READ_TIMEOUT_S,
            retry=_is_retryable_lora_error,
            retry_for_s=LORA_LOAD_TOTAL_TIMEOUT_S,
            engines=engines,
        )

    async def aclose(self) -> None:
        await self.client.aclose()


def _failed(result: dict, skip_lost: bool) -> bool:
    if skip_lost and result["status"] == ENGINE_LOST:
        return False
    return not 200 <= result["status"] < 300


def _indices(results: list[dict]) -> list[int]:
    return [result["index"] for result in results]


def _whole_groups(results: list[dict]) -> list[dict]:
    """The ``/weight_version`` results of the groups whose every server answered. A pause of only some of a group's
    servers waits for the others. The servers of a group are neighbors in the fan-out order."""
    answered = set(_indices(results))

    def is_whole(result: dict) -> bool:
        first = result["index"] - result["body"]["group_rank"]
        return answered.issuperset(range(first, first + result["body"]["group_size"]))

    return [result for result in results if is_whole(result)]


def _elapsed(results: list[dict]) -> list[float]:
    return [result["elapsed_s"] for result in results]


async def check_inference_ready(client_config: ClientConfig, model_name: str) -> None:
    """One-shot readiness check of an inference endpoint (health + model
    listing) with transient clients — for frozen endpoints that never need a
    persistent admin plane."""
    admin = AdminPlane(client_config)
    try:
        await admin.wait_for_ready(model_name)
    finally:
        await admin.aclose()


async def connect_frozen_client(
    config: FrozenModelConfig, *, renderer_config: RendererConfig | None = None
) -> InferenceClient:
    """Connect to an externally hosted frozen model and wait for it."""
    get_logger().info(f"Initializing frozen model pool (model={config.name}, base_url={config.base_url})")
    if renderer_config is not None:
        clients = InferenceClient(
            config, model_name=config.name, train_client_type="renderer", renderer_config=renderer_config
        )
    else:
        clients = InferenceClient(config, model_name=config.name)
    await check_inference_ready(config, config.name)
    return clients


def setup_client(
    client_config: ClientConfig,
    client_type: str = "openai_chat_completions",
    renderer_config: RendererConfig | None = None,
    renderer_model_name: str | None = None,
) -> vf.ClientConfig:
    """Build a v1 client config for the base URL. ``client_type``
    ``renderer`` → token-in/out (``TrainClientConfig``, with the renderer the env
    server should use forwarded as a serialized config so it doesn't fall back to the
    default renderer); otherwise plain chat-completions (``EvalClientConfig``)."""
    is_renderer = client_type == "renderer"
    config_cls = TrainClientConfig if is_renderer else EvalClientConfig
    extra: dict = (
        {
            "renderer": renderer_config,
            "renderer_model_name": renderer_model_name,
        }
        if is_renderer
        else {"cache_retention": "long"}
    )
    return config_cls(**client_config.model_dump(include=set(BaseClientConfig.model_fields)), **extra)


def _setup_session_client(client_config: ClientConfig) -> AsyncClient:
    """Create the client that releases router sessions, with a connection per release slot."""
    limits = httpx.Limits(
        max_connections=SESSION_RELEASE_CONCURRENCY, max_keepalive_connections=SESSION_RELEASE_CONCURRENCY
    )
    return setup_admin_client(client_config, limits=limits)


def setup_admin_client(
    client_config: ClientConfig,
    limits: httpx.Limits = httpx.Limits(max_connections=4, max_keepalive_connections=1),
    *,
    send_admin_token: bool = False,
) -> AsyncClient:
    """Create a client for the root routes of ``base_url`` (the router), on its own connection pool so admin
    requests never queue behind streaming requests.

    ``send_admin_token`` attaches the admin token to every request; the router forwards it to the engines."""
    headers = resolve_headers(client_config)
    api_key = resolve_api_key(client_config)
    if api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    if send_admin_token and client_config.admin_token_var is not None:
        admin_token = os.environ.get(client_config.admin_token_var)
        if admin_token:
            headers[ADMIN_TOKEN_HEADER] = admin_token
    return AsyncClient(
        base_url=client_config.base_url.rstrip("/").removesuffix("/v1"),
        headers=headers,
        limits=limits,
        timeout=httpx.Timeout(None),
    )


def check_has_model(result: dict, model_name: str) -> None:
    """Raise unless an engine's ``/v1/models`` result lists ``model_name``."""
    body = result["body"]
    if result["status"] != 200 or not isinstance(body, dict) or "data" not in body:
        raise RuntimeError(
            f"Listing the models of {result['url']} failed with status {result['status']}: {str(body)[:300]}"
        )
    # A LoRA server lists the model name only once the adapter is loaded; until then
    # the base model (served as ``<model>-base``) carries it as its ``root``.
    if not any(model_name in (model["id"], model.get("root")) for model in body["data"]):
        raise ValueError(f"Model {model_name} was not found in the inference pool on {result['url']}")


def _status_error(result: dict, method: str, path: str) -> httpx.HTTPStatusError:
    request = httpx.Request(method, f"{result['url']}{path}")
    response = httpx.Response(result["status"], request=request, text=str(result["body"]))
    return httpx.HTTPStatusError(
        f"{method} {path} on {result['url']}: {result['status']}", request=request, response=response
    )


async def check_health(
    admin_client: AsyncClient, interval: int = 1, log_interval: int = 30, timeout: int = 3600
) -> None:
    """Wait until ``/health`` responds. The router answers it once every engine is healthy."""
    logger = get_logger()
    wait_time = 0
    logger.debug("Pinging /health until the inference pool is ready")
    while wait_time < timeout:
        try:
            response = await admin_client.get("/health")
            if response.status_code == 404:
                logger.warning("The route /health does not exist. Skipping health check.")
                return
            response.raise_for_status()
            logger.debug(f"Inference pool is ready after {wait_time} seconds")
            return
        except Exception as e:
            if wait_time % log_interval == 0 and wait_time > 0:
                logger.info(f"Waiting for inference pool at {admin_client.base_url} to start up ({wait_time}s elapsed)")
                logger.debug(f"Inference pool at {admin_client.base_url} not ready: {e!r}")
            await asyncio.sleep(interval)
            wait_time += interval
    msg = f"Inference pool is not ready after {wait_time} (>{timeout}) seconds. Aborting..."
    logger.error(msg)
    raise TimeoutError(msg)


async def _admin_request(
    client: AsyncClient,
    method: str,
    path: str,
    *,
    timeout_s: float = ADMIN_TIMEOUT_S,
    retry_errors: bool = True,
    **kwargs,
) -> httpx.Response:
    """Send an admin request with a bounded per-attempt timeout, retrying transient errors unless ``retry_errors``
    is off. The total wall-clock budget across all retries is twice the per-attempt timeout."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_is_retryable_admin_error) if retry_errors else retry_never,
        stop=stop_after_delay(2 * timeout_s) | stop_after_attempt(10),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    ):
        with attempt:
            response = await client.request(
                method,
                path,
                timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=60.0, pool=10.0),
                **kwargs,
            )
            response.raise_for_status()
    return response


async def prefill_logprobs(openai: AsyncOpenAI, model: str, token_ids: list[int]) -> list[float]:
    """Prefill-score ``token_ids`` under ``model`` via ``/inference/v1/generate``
    + ``prompt_logprobs`` (the prime-rl server-side extension in
    ``inference/vllm/serving_tokens.py``). Returns one logprob per token (0.0 for
    the leading token, which has no preceding context)."""
    # `/inference/v1/generate` is mounted at server root, not under `/v1`: pass an
    # absolute URL so the SDK skips the base-url merge. The SDK has no model for its
    # response: `cast_to=httpx.Response` lets the SDK still build the request (auth,
    # retries, timeouts) and hand back the raw response for us to read.
    base = str(openai.base_url).rstrip("/").removesuffix("/v1")
    http_response = await openai.post(
        f"{base}/inference/v1/generate",
        cast_to=httpx.Response,
        body={
            "model": model,
            "token_ids": token_ids,
            "sampling_params": {"max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "prompt_logprobs": 1},
        },
    )
    # `prompt_logprobs[i]` is a `{token_id: Logprob}` dict, or `None` for the
    # leading token (no preceding context). Flatten to `list[float]`.
    flat: list[float] = []
    for entry in http_response.json()["prompt_logprobs"] or []:
        if not entry:
            flat.append(0.0)
            continue
        flat.append(float(next(iter(entry.values()))["logprob"]))
    return flat
