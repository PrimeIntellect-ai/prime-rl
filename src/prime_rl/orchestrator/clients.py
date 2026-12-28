from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, TypeVar

import httpx
import verifiers.v1 as vf
from httpx import AsyncClient
from openai import AsyncOpenAI
from renderers import RendererConfig
from tenacity import (
    AsyncRetrying,
    retry,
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
from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER, ClientConfig, PolicyClientConfig, has_default_base_url
from prime_rl.configs.blocks.endpoints import InferenceEndpoints, reachable_host
from prime_rl.orchestrator.inference_metrics import resolve_client_roles
from prime_rl.utils.logger import get_logger
from prime_rl.utils.wiring import Wiring

ClientT = TypeVar("ClientT", bound=ClientConfig)


def wire_inference_client(
    client: ClientT, roles: list[str | None] | None, inference: InferenceEndpoints | None, wiring: Wiring
) -> tuple[ClientT, list[str | None] | None]:
    """``client`` and its admin URLs' P/D ``roles`` for the run's ``inference`` on the hosts of ``wiring``: a
    default ``base_url`` points at the router, and unset admin URLs at every engine API server, which admin
    requests reach without the router."""
    if inference is None:
        return client, roles
    update: dict = {}
    if has_default_base_url(client):
        router = reachable_host(wiring.host("router"), inference.router_host)
        update["base_url"] = f"http://{router}:{inference.router_port}/v1"
    if client.admin_base_url is None:
        servers = [
            (url, engine.role) for engine in inference.engines for url in engine.urls(wiring.nodes(engine.component))
        ]
        update["admin_base_url"] = [f"{url}/v1" for url, _ in servers]
        if roles is None and any(role is not None for _, role in servers):
            roles = [role for _, role in servers]
    return copy_validated(client, **update), roles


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
    ):
        """``renderer_model_name`` is where the renderer loads the tokenizer from, by default ``model_name``."""
        renderer_model_name = (renderer_model_name or model_name) if train_client_type == "renderer" else None
        self.train_client = setup_client(
            client_config,
            client_type=train_client_type,
            renderer_config=renderer_config,
            renderer_model_name=renderer_model_name,
        )
        self.eval_client = setup_client(client_config, client_type=eval_client_type)
        self._scorer = PrefillScorer()
        # Managed routed deployments set admin_base_url so engine admin traffic
        # bypasses the client-facing router. External and frozen clients do not.
        self._session_client_config = (
            client_config.model_copy(update={"admin_base_url": None})
            if client_config.admin_base_url is not None
            else None
        )
        self._session_client = (
            _setup_session_client(self._session_client_config) if self._session_client_config is not None else None
        )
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
                await _admin_post(
                    client,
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


# An engine-wide update must not stall on a stale connection from an earlier request.
ENGINE_ADMIN_LIMITS = httpx.Limits(max_connections=4, max_keepalive_connections=0)


class AdminPlane:
    """Admin plane of the policy inference deployment: one httpx client per
    engine process. The router serves no admin routes (pause/resume,
    update_weights, init_broadcaster, load_lora_adapter live on the engines),
    so these clients bypass it via ``admin_base_url``.

    The client order is load-bearing: ``admin_base_url`` order must match the
    GPU rank order used by NCCL/NIXL initialization and the metrics collector's
    role list index."""

    roles: list[str | None] | None = None
    """P/D role of each client, in client order. Prefill engines pause before decode engines."""

    # Per-engine times of the last update_weights phases (pause, transfer, resume).
    # Replaced, never mutated.
    update_times: dict[str, list[float]] = {}

    after_transfer: Callable[[], Awaitable[None]] | None = None
    """Runs after each policy transfer while the engines are still paused (a draft swap)."""

    def __init__(self, client_config: ClientConfig, roles: list[str | None] | None = None):
        self.clients = setup_admin_clients(client_config, limits=ENGINE_ADMIN_LIMITS, send_admin_token=True)
        self.roles = roles
        # When admin URLs bypass a router, also health-check the client-facing
        # (router) endpoint - it only starts serving once its workers are healthy.
        self._router_clients = (
            setup_admin_clients(client_config.model_copy(update={"admin_base_url": None}))
            if client_config.admin_base_url
            else []
        )
        self._skip_model_check = client_config.skip_model_check
        self._wait_for_ready_timeout = client_config.wait_for_ready_timeout
        self._modelexpress_lock = asyncio.Lock()

    async def wait_for_ready(self, model_name: str) -> None:
        # The engines are waited on even when a router fronts them: the llm-d
        # router (Envoy) 404s /health, which check_health treats as "no health
        # route", so the router alone is not a readiness signal. The router
        # owns the info-level waiting log; the per-engine waits log at debug.
        await asyncio.gather(
            check_health(self.clients, timeout=self._wait_for_ready_timeout, quiet=bool(self._router_clients)),
            check_health(self._router_clients, timeout=self._wait_for_ready_timeout),
        )
        await maybe_check_has_model(self.clients, model_name, skip_model_check=self._skip_model_check)

    async def initialize_nccl(
        self,
        *,
        host: str,
        port: int,
        timeout: int,
        inference_world_size: int,
    ) -> None:
        gpus_per_server = inference_world_size // len(self.clients)
        get_logger().info(
            f"Initializing NCCL broadcast: {len(self.clients)} servers, "
            f"inference_world_size={inference_world_size}, gpus_per_server={gpus_per_server}"
        )

        async def initialize_client(admin_client: AsyncClient, rank_offset: int) -> None:
            try:
                response = await admin_client.post(
                    "/init_broadcaster",
                    json={
                        "host": host,
                        "port": port,
                        "rank_offset": rank_offset,
                        "inference_world_size": inference_world_size,
                        "timeout": timeout,
                    },
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 404:
                    raise
                get_logger().warning(
                    "The route /init_broadcaster does not exist. Skipping NCCL broadcast initialization."
                )

        await asyncio.gather(
            *(
                initialize_client(admin_client, client_num * gpus_per_server)
                for client_num, admin_client in enumerate(self.clients)
            )
        )

    async def update_weights(
        self,
        weight_dir: Path | None,
        *,
        transport: Literal["filesystem", "nccl"],
        step: int = 0,
        on_paused: Callable[[], None] | None = None,
    ) -> None:
        """Update every inference engine through its configured weight transport."""
        weight_dir_posix = weight_dir.as_posix() if weight_dir is not None else None

        pause_times = await _pause_engines(self.clients, step=step, roles=self.roles)
        try:
            if on_paused is not None:
                on_paused()
            transfer_times = await _post_all(
                self.clients,
                "/update_weights",
                json={"weight_dir": weight_dir_posix, "weight_version": step},
                timeout_s=UPDATE_WEIGHTS_TIMEOUT_S,
                # The trainer sends an NCCL update once, so a retry would wait for weights that never come
                retry_errors=transport != "nccl",
            )
            if self.after_transfer is not None:
                await self.after_transfer()
        finally:
            resume_times = await _resume_engines(self.clients, roles=self.roles)
        self.update_times = {"pause": pause_times, "transfer": transfer_times, "resume": resume_times}

    async def update_draft_weights(self, weight_dir: Path) -> None:
        """Load a draft checkpoint from disk on every engine. Call while the engines are paused."""
        await _post_all(
            self.clients,
            "/update_draft_weights",
            json={"weight_dir": weight_dir.as_posix()},
            timeout_s=UPDATE_WEIGHTS_TIMEOUT_S,
            retry_errors=False,
        )

    async def draft_digests(self) -> list[str]:
        """One digest of the draft-owned tensors per inference worker."""

        async def fetch(client: AsyncClient) -> list[str]:
            response = await client.get("/weight_fingerprint/draft", timeout=ADMIN_TIMEOUT_S)
            response.raise_for_status()
            return [
                hashlib.sha256(
                    json.dumps(sorted((name, t["sha256"]) for name, t in worker.items())).encode()
                ).hexdigest()
                for worker in response.json()["results"]
            ]

        return [digest for digests in await asyncio.gather(*map(fetch, self.clients)) for digest in digests]

    async def update_modelexpress_weights(
        self,
        *,
        version_uid: str,
        step: int = 0,
        on_paused: Callable[[], None] | None = None,
    ) -> None:
        """Install an exact MX version; keep inference paused if installation is uncertain."""
        async with self._modelexpress_lock:
            if not version_uid:
                raise ValueError("modelexpress requires version_uid")
            pause_times = await _pause_engines(self.clients, step=step, roles=self.roles)
            if on_paused is not None:
                on_paused()

            async def install(client) -> float:
                start = time.perf_counter()
                response = await client.post(
                    "/update_weights_from_modelexpress",
                    json={"version_uid": version_uid, "weight_version": step},
                    timeout=httpx.Timeout(connect=10.0, read=UPDATE_WEIGHTS_TIMEOUT_S, write=60.0, pool=10.0),
                )
                response.raise_for_status()
                return time.perf_counter() - start

            results = await asyncio.gather(*(install(client) for client in self.clients), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            if self.after_transfer is not None:
                await self.after_transfer()
            resume_times = await _resume_engines(self.clients, roles=self.roles)
            self.update_times = {"pause": pause_times, "transfer": results, "resume": resume_times}

    async def initialize_modelexpress(
        self,
        host: str,
        port: int,
        timeout: int,
        staging_buffer_bytes: int | None,
        staging_buffers_count: int,
    ) -> None:
        # Every engine gets the same request: each worker names itself, so no inference layout is needed here.
        payload = {
            "host": host,
            "port": port,
            "timeout": timeout,
            "session_id": uuid.uuid4().hex,
            "staging_buffer_bytes": staging_buffer_bytes,
            "staging_buffers_count": staging_buffers_count,
        }

        async def initialize(client):
            response = await client.post("/init_broadcaster", json=payload, timeout=max(ADMIN_TIMEOUT_S, timeout))
            response.raise_for_status()

        await asyncio.gather(*(initialize(client) for client in self.clients))

    async def aclose(self) -> None:
        for client in self.clients + self._router_clients:
            await client.aclose()


def setup_admin_plane(
    client_config: PolicyClientConfig, model_name: str, roles: list[str | None] | None = None
) -> AdminPlane:
    dynamo = client_config.dynamo
    if dynamo is not None and dynamo.enabled:
        from prime_rl.inference.dynamo import DynamoAdminPlane

        return DynamoAdminPlane(client_config, model_name)
    return AdminPlane(client_config, roles)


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
    return setup_admin_clients(client_config, limits=limits)[0]


def setup_admin_clients(
    client_config: ClientConfig,
    limits: httpx.Limits = httpx.Limits(max_connections=4, max_keepalive_connections=1),
    *,
    send_admin_token: bool = False,
) -> list[AsyncClient]:
    """Create dedicated admin clients for weight update operations.

    Uses a separate connection pool to avoid queueing behind streaming requests.
    When admin_base_url is set, uses those URLs instead of base_url, allowing
    weight updates to bypass routers in disaggregated P/D deployments.

    ``send_admin_token`` attaches the admin token to every request. Only the clients
    that call the engines' admin routes set it, so routers never see the token.
    """
    urls = client_config.admin_base_url if client_config.admin_base_url else [client_config.base_url]

    def _setup_admin_client(base_url: str) -> httpx.AsyncClient:
        config = client_config.model_copy(update={"base_url": base_url})
        headers = resolve_headers(config)
        api_key = resolve_api_key(config)
        if api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        if send_admin_token and client_config.admin_token_var is not None:
            admin_token = os.environ.get(client_config.admin_token_var)
            if admin_token:
                headers[ADMIN_TOKEN_HEADER] = admin_token

        # Strip /v1 suffix since admin endpoints are at root level
        base_url = base_url.rstrip("/").removesuffix("/v1")

        return AsyncClient(
            base_url=base_url,
            headers=headers,
            limits=limits,
            timeout=httpx.Timeout(None),
        )

    return [_setup_admin_client(base_url) for base_url in urls]


async def maybe_check_has_model(
    admin_clients: list[AsyncClient], model_name: str, skip_model_check: bool = False
) -> None:
    if skip_model_check:
        return
    logger = get_logger()
    logger.debug(f"Checking if model {model_name} is in the inference pool")
    results = await asyncio.gather(*[admin_client.get("/v1/models") for admin_client in admin_clients])
    for admin_client, result in zip(admin_clients, results):
        body = result.json() if result.headers.get("content-type", "").startswith("application/json") else {}
        if result.status_code != 200 or "data" not in body:
            raise RuntimeError(
                f"Listing the models of {admin_client.base_url} failed with status {result.status_code}: "
                f"{result.text[:300]}"
            )
        models = body["data"]
        # A LoRA server lists the model name only once the adapter is loaded; until then
        # the base model (served as ``<model>-base``) carries it as its ``root``.
        if not any(model_name in (model["id"], model.get("root")) for model in models):
            raise ValueError(f"Model {model_name} was not found in the inference pool on {admin_client.base_url}")
    logger.debug(f"Model {model_name} was found in the inference pool")


async def check_health(
    admin_clients: list[AsyncClient],
    interval: int = 1,
    log_interval: int = 30,
    timeout: int = 3600,
    quiet: bool = False,
) -> None:
    """Wait until every client's /health responds. With ``quiet``, the periodic
    waiting lines log at debug instead of info - used for engines fronted by a
    router, so startup logs one waiting line instead of one per engine."""
    logger = get_logger()

    async def _check_health(admin_client: AsyncClient) -> None:
        wait_time = 0
        logger.debug("Pinging /health until the inference server is ready")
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
                    log = logger.debug if quiet else logger.info
                    log(f"Waiting for inference server at {admin_client.base_url} to start up ({wait_time}s elapsed)")
                    logger.debug(f"Inference server at {admin_client.base_url} not reachable: {e!r}")
                await asyncio.sleep(interval)
                wait_time += interval
        msg = f"Inference server is not ready after {wait_time} (>{timeout}) seconds. Aborting..."
        logger.error(msg)
        raise TimeoutError(msg)

    await asyncio.gather(*[_check_health(admin_client) for admin_client in admin_clients])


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


# Per-attempt read timeout for admin ops, overridable per call. The admin
# AsyncClient uses `timeout=None`, so without this a stuck server would hang the
# weight update forever: the read timeout converts a hang into a TimeoutException
# that tenacity retries. Sized for `/pause`, which drains in-flight requests
# (mode="keep") and so can legitimately take a while.
ADMIN_TIMEOUT_S = 300.0
# `/update_weights` runs a collective NCCL receive across all DP workers, which
# can take longer than the other admin ops.
UPDATE_WEIGHTS_TIMEOUT_S = 720.0


async def _admin_post(
    client: AsyncClient, path: str, *, timeout_s: float = ADMIN_TIMEOUT_S, retry_errors: bool = True, **kwargs
) -> None:
    """POST an admin op with a bounded per-attempt timeout, retrying transient errors unless ``retry_errors`` is off.

    The total wall-clock budget across all retries is twice the per-attempt timeout.
    """
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_is_retryable_admin_error) if retry_errors else retry_never,
        stop=stop_after_delay(2 * timeout_s) | stop_after_attempt(10),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    ):
        with attempt:
            response = await client.post(
                path,
                timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=60.0, pool=10.0),
                **kwargs,
            )
            response.raise_for_status()


async def _post_all(admin_clients: list[AsyncClient], path: str, **kwargs) -> list[float]:
    """POST ``path`` to every engine concurrently; returns each engine's request time."""

    async def post(client: AsyncClient) -> float:
        start = time.perf_counter()
        await _admin_post(client, path, **kwargs)
        return time.perf_counter() - start

    return await asyncio.gather(*[post(client) for client in admin_clients])


def _split_prefill(
    admin_clients: list[AsyncClient], roles: list[str | None] | None
) -> tuple[list[AsyncClient], list[AsyncClient]]:
    """The prefill engines and the other engines."""
    resolved_roles = resolve_client_roles(len(admin_clients), roles)
    prefill = [client for client, role in zip(admin_clients, resolved_roles, strict=True) if role == "prefill"]
    rest = [client for client, role in zip(admin_clients, resolved_roles, strict=True) if role != "prefill"]
    return prefill, rest


async def _pause_engines(
    admin_clients: list[AsyncClient], *, step: int, roles: list[str | None] | None = None
) -> list[float]:
    """Pause all inference engines, waiting for in-flight requests to drain.
    Returns each engine's pause time.

    Prefill engines pause first. A prefill engine's pause waits until decode has pulled the KV
    blocks it still holds, and a paused decode engine never pulls them: the prefill would wait
    for vLLM's NIXL KV lease to expire (30 s by default) and decode would later read the
    released blocks."""
    logger = get_logger()
    logger.debug(f"Pausing inference engines to update weights to policy v{step}")
    prefill, rest = _split_prefill(admin_clients, roles)
    pause_times: list[float] = []
    for clients in (prefill, rest):
        pause_times += await _post_all(clients, "/pause", params={"mode": "keep", "clear_cache": "false"})
    logger.debug(f"All inference engines paused in {min(pause_times):.2f}-{max(pause_times):.2f}s")
    return pause_times


async def _resume_engines(admin_clients: list[AsyncClient], *, roles: list[str | None] | None = None) -> list[float]:
    """Resume all inference engines after weight update. Returns each engine's resume time.

    Prefill engines resume last. Each engine extends its KV leases by the length of its own pause, and
    decode must not count on a lease for longer than prefill holds the blocks.

    Resuming is idempotent (it just clears the paused flag), so retrying transient
    failures is safe; a dropped /resume would leave engines paused indefinitely.
    """
    prefill, rest = _split_prefill(admin_clients, roles)
    resume_times: list[float] = []
    for clients in (rest, prefill):
        resume_times += await _post_all(clients, "/resume")
    get_logger().debug("All inference engines resumed")
    return resume_times


def _is_retryable_lora_error(exception: BaseException) -> bool:
    """Check if an exception should trigger a retry for LoRA loading."""
    if isinstance(exception, httpx.HTTPStatusError):
        # Retry on 404 (adapter not found) or 500 (server error during loading)
        return exception.response.status_code in (404, 500)
    # Retry on transport-level failures (timeouts, connection resets, etc.) so
    # the per-call read timeout below turns a stuck server into a bounded retry
    # loop instead of propagating as a hard failure on the first hiccup.
    if isinstance(exception, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


# Per-attempt and total bounds for `/load_lora_adapter`. A LoRA load is fast
# (small adapter file + KV cache reset, single-digit seconds in practice) but
# the global admin AsyncClient uses `timeout=None`, so a stuck server would
# hang the orchestrator forever.
# `LORA_LOAD_READ_TIMEOUT_S` converts a hang into a TimeoutException so tenacity
# retries; `LORA_LOAD_TOTAL_TIMEOUT_S` is the wall-clock budget across all retries — pick whichever
# stop condition fires first.
LORA_LOAD_READ_TIMEOUT_S = 30.0
LORA_LOAD_TOTAL_TIMEOUT_S = 120.0


async def load_lora_adapter(admin_plane: AdminPlane, lora_name: str, lora_path: Path, step: int) -> None:
    """Make a HTTP post request to the vLLM server to load a LoRA adapter.

    Uses our wrapper around vLLM's /v1/load_lora_adapter. The prefix cache is not reset
    here; the orchestrator salts it per weight version (see ``orchestrator/envs.py``) so
    KV computed under old weights is never reused.

    Retries with exponential backoff if the adapter files are not found,
    which can happen due to NFS propagation delays.
    """
    logger = get_logger()
    lora_path_posix = lora_path.as_posix()

    @retry(
        retry=retry_if_exception(_is_retryable_lora_error),
        stop=stop_after_delay(LORA_LOAD_TOTAL_TIMEOUT_S) | stop_after_attempt(10),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _load_lora_adapter(admin_client: AsyncClient) -> None:
        logger.debug(f"Sending request to load LoRA adapter {lora_name} from {lora_path}")
        response = await admin_client.post(
            "/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": lora_path_posix},
            params={"weight_version": step},
            timeout=httpx.Timeout(connect=10.0, read=LORA_LOAD_READ_TIMEOUT_S, write=60.0, pool=10.0),
        )
        response.raise_for_status()

    await asyncio.gather(*[_load_lora_adapter(client) for client in admin_plane.clients])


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
