"""Stable inference endpoint for independently scaled Kubernetes engine pools."""

import asyncio
import logging
import socket
from contextlib import suppress
from dataclasses import dataclass
from uuid import uuid4

import aiohttp
from aiohttp import web

from prime_rl.components.router import router_command
from prime_rl.configs.components.router import RouterConfig, VllmRouterConfig

logger = logging.getLogger(__name__)
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "upgrade", "host", "proxy-connection"}


@dataclass(frozen=True, order=True)
class Worker:
    role: str
    url: str


async def discover(role: str, address: str) -> set[Worker]:
    host, port = address.rsplit(":", 1)
    try:
        records = await asyncio.get_running_loop().getaddrinfo(host, int(port), family=socket.AF_INET)
    except socket.gaierror as error:
        if error.errno != socket.EAI_NONAME:
            raise
        return set()
    return {Worker(role, f"http://{addr[0]}:{port}") for *_, addr in records}


def admitted(versions: dict[Worker, int | None], roles: set[str], floor: int) -> tuple[Worker, ...]:
    workers = tuple(sorted(w for w, version in versions.items() if version is not None and version >= floor))
    return workers if {w.role for w in workers} == roles else ()


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass(eq=False)
class Backend:
    process: asyncio.subprocess.Process
    url: str
    workers: tuple[Worker, ...]
    requests: int = 0

    async def stop(self):
        if self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


class ElasticRouter:
    def __init__(self, config: RouterConfig, pools: dict[str, str]):
        if set(pools) not in ({"inference"}, {"prefill", "decode"}) or not isinstance(config.router, VllmRouterConfig):
            raise ValueError("Expected a vllm-router inference pool or prefill and decode pools")
        self.config = config
        self.pools = pools
        self.live: Backend | None = None
        self.draining: set[Backend] = set()
        self.ids: dict[Worker, str] = {}
        self.floor = -1
        self.version: int | None = None
        self.ready = asyncio.Event()
        self.session: aiohttp.ClientSession

    async def fetch(self, worker: Worker, path: str):
        try:
            async with self.session.get(worker.url + path, timeout=aiohttp.ClientTimeout(total=3)) as response:
                response.raise_for_status()
                if path == "/metrics":
                    return await response.text()
                return await response.json()
        except (aiohttp.ClientError, TimeoutError):
            return None

    async def launch(self, workers: tuple[Worker, ...]) -> Backend:
        # The Rust P/D router cannot add a typed worker through /add_worker.
        # Warm a replacement while the old process finishes in-flight requests.
        port = unused_port()
        config = self.config.model_copy(
            update={
                "host": "127.0.0.1",
                "port": port,
                "prometheus_port": unused_port(),
                "worker_urls": [w.url for w in workers if w.role == "inference"],
                "prefill_urls": [w.url for w in workers if w.role == "prefill"],
                "decode_urls": [w.url for w in workers if w.role == "decode"],
            }
        )
        process = await asyncio.create_subprocess_exec(*router_command(config))
        backend = Backend(process, f"http://127.0.0.1:{port}", workers)
        try:
            async with asyncio.timeout(20):
                while process.returncode is None:
                    try:
                        async with self.session.get(backend.url + "/health") as response:
                            if response.status == 200:
                                return backend
                    except aiohttp.ClientConnectionError:
                        pass
                    await asyncio.sleep(0.2)
            raise RuntimeError(f"vllm-router exited with {process.returncode}")
        except BaseException:
            await backend.stop()
            raise

    async def reconcile(self):
        found = await asyncio.gather(*(discover(role, addr) for role, addr in self.pools.items()))
        workers = sorted(set().union(*found))
        results = await asyncio.gather(*(self.fetch(w, "/weight_version") for w in workers))
        versions = {w: data["version"] for w, data in zip(workers, results, strict=True) if data is not None}
        self.ids = {w: self.ids.get(w) or uuid4().hex[:12] for w in workers}
        previous = self.live
        active = previous.workers if previous else ()
        # A DP group temporarily has no single label during an install. Never
        # acknowledge the switch until every routed group reports a version.
        for worker in active:
            if worker in versions and versions[worker] is None:
                versions[worker] = self.floor
        target = admitted(versions, set(self.pools), self.floor)
        if previous and previous.process.returncode is not None:
            self.live = None
            self.ready.clear()
            previous = None
        if target != (previous.workers if previous else ()):
            self.version = None
            self.live = await self.launch(target) if target else None
            if self.live:
                self.ready.set()
            else:
                self.ready.clear()
            if previous:
                self.draining.add(previous)
            logger.info("Serving %s", {r: sum(w.role == r for w in target) for r in self.pools})
        for old in list(self.draining):
            if not old.requests:
                await old.stop()
                self.draining.remove(old)
        labels = [versions[w] for w in target]
        if labels:
            self.floor = max(self.floor, min(labels))
        self.version = self.floor if labels and self.floor >= 0 else None

    async def watch(self):
        while True:
            try:
                await self.reconcile()
            except (socket.gaierror, TimeoutError, RuntimeError):
                self.version = None
                logger.exception("Retrying inference discovery")
                await asyncio.sleep(1)
            await asyncio.sleep(0.3)

    async def lifetime(self, app):
        timeout = aiohttp.ClientTimeout(total=self.config.router.request_timeout_secs)
        async with aiohttp.ClientSession(
            timeout=timeout,
            connector=aiohttp.TCPConnector(limit=0),
            auto_decompress=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            headers={"Accept-Encoding": "identity"},
        ) as self.session:
            task = asyncio.create_task(self.watch())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                if self.live:
                    self.draining.add(self.live)
                await asyncio.gather(*(backend.stop() for backend in self.draining))

    async def status(self, request):
        workers = self.live.workers if self.live else ()
        return web.json_response(
            {"version": self.version, "replicas": {role: sum(w.role == role for w in workers) for role in self.pools}}
        )

    async def metrics(self, request):
        workers = self.live.workers if self.live else ()
        ids = self.ids
        results = await asyncio.gather(*(self.fetch(w, "/metrics") for w in workers))
        if any(not result for result in results) or any(w not in ids for w in workers):
            raise web.HTTPServiceUnavailable(text="Incomplete pool scrape")
        return web.json_response(
            [
                {"id": ids[w], "role": None if w.role == "inference" else w.role, "metrics": text}
                for w, text in zip(workers, results, strict=True)
            ]
        )

    async def forward(self, request):
        if self.live is None and request.method == "POST":
            if request.path == "/finish_session":
                # The retired router owns this affinity and drops it on exit.
                return web.Response(status=204)
            # Preserve in-flight rollouts across a scale-to-zero interval.
            try:
                await asyncio.wait_for(self.ready.wait(), timeout=self.config.router.request_timeout_secs)
            except TimeoutError:
                raise web.HTTPServiceUnavailable() from None
        backend = self.live
        if backend is None:
            raise web.HTTPServiceUnavailable()
        backend.requests += 1
        try:
            headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
            async with self.session.request(
                request.method,
                backend.url + request.raw_path,
                data=request.content if request.can_read_body else None,
                headers=headers,
                allow_redirects=False,
            ) as response:
                result = web.StreamResponse(
                    status=response.status,
                    headers={k: v for k, v in response.headers.items() if k.lower() not in HOP_HEADERS},
                )
                await result.prepare(request)
                async for chunk in response.content.iter_any():
                    await result.write(chunk)
                return result
        except aiohttp.ClientConnectionError as error:
            raise web.HTTPBadGateway() from error
        finally:
            backend.requests -= 1

    def app(self):
        app = web.Application(handler_args={"auto_decompress": False})
        app.cleanup_ctx.append(self.lifetime)
        app.router.add_get("/weight_version", self.status)
        app.router.add_get("/pool_metrics", self.metrics)
        for path in (
            "/health",
            "/readiness",
            "/liveness",
            "/v1/{tail:.*}",
            "/inference/v1/{tail:.*}",
            "/finish_session",
        ):
            app.router.add_route("*", path, self.forward)
        return app


def serve(config: RouterConfig, pools: str):
    logging.basicConfig(level=logging.INFO)
    router = ElasticRouter(config, dict(item.split("=", 1) for item in pools.split(",")))
    web.run_app(router.app(), host=config.host, port=config.port, access_log=None, handler_cancellation=True)
