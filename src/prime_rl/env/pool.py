"""Env worker pool: a ROUTER broker over N worker processes.

A lone `EnvWorker` runs every rollout as an `asyncio.Task` on one event loop, so
CPU-bound work (renderer tokenization, scoring) competes for that loop; the pool
spreads that work across processes.

A broker binds the client-facing ROUTER, starts one worker process and scales up to
`max_workers` on demand — each an ordinary `EnvWorker` bound to its own ipc address —
load-balancing requests to the least-busy worker over a `DEALER` per worker. The
worker's `client_id` (its reply identity) is the broker's DEALER identity; the broker
holds the real client identity in `pending` and routes the reply back by `request_id`.
`health` is answered inline (no worker needed); a `BROADCAST` request goes to every
worker and the client gets their merged reply; everything else goes to one worker.

Elastic pools grow when in-flight requests reach 90% of current capacity
(`workers * multiplex`) and retire idle workers. Workers are spawned `spawn`-style
(own env, own loop) and monitor a death pipe so an orphaned worker self-exits if the
broker dies. The broker fails the requests of a worker that exits and starts another in
its place; the pool stops with an error if a worker exits while starting up and no other
one is ready.
"""

import asyncio
import contextlib
import multiprocessing as mp
import os
import signal
import tempfile
import threading
import time
from collections.abc import Callable

import msgpack
import zmq
import zmq.asyncio
from verifiers.v1.utils.loaders import resolve_env_config

from prime_rl.configs.components.env_worker_pool import ElasticPoolConfig, PoolConfig, StaticPoolConfig
from prime_rl.env.types import BaseResponse, CancelResponse, HealthRequest, HealthResponse
from prime_rl.env.worker import LATE_CANCEL_SECONDS, EnvWorker
from prime_rl.utils.logger import get_logger
from prime_rl.utils.process import set_proc_title

_CANCEL_MISS = msgpack.packb(CancelResponse(cancelled=False).model_dump(mode="json"), use_bin_type=True)

WORKER_CHECK_INTERVAL_S = 1.0
"""Seconds between checks for exited and idle workers."""

WORKER_STOP_TIMEOUT_S = 10.0
"""Time for a worker to close its environment and tunnels after the broker closes its pipe."""

DRAIN_TIMEOUT_MS = 100
"""How long an exited worker's socket must stay silent before the worker counts as drained."""

BROADCAST = (b"save", b"release")
"""Requests every worker answers for its own rollouts (`merge_replies`)."""


def merge_replies(replies: list[bytes]) -> bytes:
    """One reply from the workers' replies to a `BROADCAST` request: dicts merge, lists
    join, counts add up, and it fails if any worker failed."""
    merged: dict = {"success": True, "error": None}
    for reply in (msgpack.unpackb(data, raw=False) for data in replies):
        for key, value in reply.items():
            if key == "success":
                merged["success"] = merged["success"] and value
            elif key == "error":
                if value:
                    merged["error"] = "; ".join(filter(None, [merged["error"], value]))
            elif isinstance(value, dict):
                merged.setdefault(key, {}).update(value)
            elif isinstance(value, list):
                merged.setdefault(key, []).extend(value)
            else:
                merged[key] = merged.get(key, 0) + value
    return msgpack.packb(merged, use_bin_type=True)


def _idle_worker(pool: PoolConfig, workers: list[dict], in_flight: int, now: float) -> dict | None:
    """Pick the longest-idle worker if the smaller pool could still serve the load without growing."""
    if not isinstance(pool, ElasticPoolConfig) or not pool.idle_timeout_s or len(workers) <= 1:
        return None
    if pool.should_grow(len(workers) - 1, in_flight) or not all(w["ready"] for w in workers):
        return None
    cutoff = now - max(pool.idle_timeout_s, LATE_CANCEL_SECONDS)
    idle = (w for w in workers if not w["active"] and w["last_reply"] <= cutoff)
    return min(idle, key=lambda w: w["last_reply"], default=None)


def _arm_teardown(death_pipe=None) -> None:
    """Arm a broker or worker process for clean
    teardown: it inherits no signal handlers, so by default SIGTERM kills it abruptly, skipping
    asyncio.run()'s serving() cleanup and orphaning host tunnels (and sandboxes).

    - SIGTERM -> KeyboardInterrupt so the event loop runs its finallys (run_env_worker_pool swallows it);
    - with `death_pipe`, a worker self-SIGTERMs when the broker dies (pipe EOF, even on
      SIGKILL) so the worker is not orphaned."""

    def on_sigterm(*_) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)
    if death_pipe is None:
        return

    def _watch() -> None:
        with contextlib.suppress(Exception):
            death_pipe.recv()
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_watch, daemon=True).start()


class EnvWorkerPool:
    """One source's pool replica: a ROUTER broker with least-busy worker dispatch.

    An elastic pool starts with a single worker and spawns another whenever in-flight
    requests reach 90% of current capacity (`workers * multiplex`), up to `max_workers`.
    It retires idle workers as demand falls. A static pool keeps `num_workers` workers."""

    def __init__(
        self,
        pool: ElasticPoolConfig | StaticPoolConfig,
        address: str,
        config_data: dict,
        max_concurrent: int | None,
        worker_setup: Callable[[], None] | None,
        owner: str | None = None,
    ) -> None:
        self.health = msgpack.packb(HealthResponse(owner=owner).model_dump(mode="json"), use_bin_type=True)
        self.pool = pool
        self.elastic = isinstance(pool, ElasticPoolConfig)
        self.max_workers = pool.max_workers if self.elastic else pool.num_workers
        self.config_data = config_data
        self.max_concurrent = max_concurrent
        self.worker_setup = worker_setup
        self._ipc_dir = tempfile.mkdtemp(prefix="prl-env-pool-", dir="/tmp")
        self.workers: list[dict] = []
        self._retiring: list[tuple[float, mp.Process]] = []
        self._num_spawned = 0
        self._mpctx = mp.get_context("spawn")
        self._poller: zmq.asyncio.Poller | None = None

        self.ctx = zmq.asyncio.Context()
        self.frontend = self.ctx.socket(zmq.ROUTER)
        self.frontend.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.frontend.setsockopt(zmq.SNDHWM, 0)
        self.frontend.setsockopt(zmq.RCVHWM, 0)
        self.frontend.setsockopt(zmq.LINGER, 0)
        self.frontend.bind(address)
        self.address = self.frontend.getsockopt_string(zmq.LAST_ENDPOINT)

    def _worker_path(self, i: int) -> str:
        return f"{self._ipc_dir}/{i}"

    def _spawn_worker(self) -> None:
        i = self._num_spawned  # a replaced worker's index is not used again
        self._num_spawned += 1
        address = f"ipc://{self._worker_path(i)}"
        parent_conn, child_conn = self._mpctx.Pipe()
        proc = self._mpctx.Process(
            target=run_env_worker,
            kwargs=dict(
                address=address,
                config_data=self.config_data,
                max_concurrent=self.max_concurrent,
                death_pipe=child_conn,
                worker_setup=self.worker_setup,
            ),
            daemon=False,
        )
        proc.start()
        child_conn.close()  # parent keeps the write end (its close signals death)
        dealer = self.ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(address)  # connect before bind is fine — ZMQ queues
        # Answered once the worker is up; the empty request id leaves the reply untracked.
        dealer.send_multipart([b"", b"health", msgpack.packb(HealthRequest().model_dump(mode="json"))])
        self.workers.append(
            {
                "process": proc,
                "dealer": dealer,
                "pipe": parent_conn,
                "active": 0,
                "index": i,
                "ready": False,
                "last_reply": time.monotonic(),
            }
        )
        if self._poller is not None:
            self._poller.register(dealer, zmq.POLLIN)

    def _maybe_scale_up(self, in_flight: int) -> None:
        """Spawn one more worker when in-flight rollout slots reach 90% of capacity.

        A new worker starts at `active=0`, so least-busy dispatch funnels the backlog to
        it as it comes online (a few seconds to load the env) — fine, since we only scale
        up once already saturated. `max_workers=None` scales without a cap."""
        if self.max_workers is not None and len(self.workers) + len(self._retiring) >= self.max_workers:
            return
        if self.pool.should_grow(len(self.workers), in_flight):
            self._spawn_worker()
            get_logger().info(
                f"Grew env worker pool to {len(self.workers)} worker(s) max_workers={self._cap_str} in_flight={in_flight}"
            )

    def _detach_worker(self, worker: dict) -> None:
        self.workers.remove(worker)
        self._poller.unregister(worker["dealer"])
        worker["dealer"].close()
        worker["pipe"].close()
        with contextlib.suppress(OSError):
            os.unlink(self._worker_path(worker["index"]))

    def _retire_worker(self, worker: dict, in_flight: int, now: float) -> None:
        # Closing the pipe runs the worker's serving teardown. Keep it out of routing
        # and crash replacement while it exits, without blocking other workers' replies.
        self._detach_worker(worker)
        self._retiring.append((now, worker["process"]))
        get_logger().info(
            f"Retired idle env worker {worker['index']} after {now - worker['last_reply']:.1f}s "
            f"workers={len(self.workers)} in_flight={in_flight}"
        )

    def _reap_retired(self, now: float, in_flight: int) -> None:
        for started, process in self._retiring.copy():
            if not process.is_alive():
                process.join()
                self._retiring.remove((started, process))
                # A burst during teardown may have hit max_workers. Recheck each
                # freed slot against current demand even if no more requests arrive.
                if self.max_workers is not None:
                    self._maybe_scale_up(in_flight)
            elif now - started >= WORKER_STOP_TIMEOUT_S:
                get_logger().warning(f"Idle env worker pid={process.pid} did not exit in time, killing it")
                process.kill()

    def _replace_exited(self, worker: dict) -> str:
        """Start a new worker in place of one that exited. Returns the error for the requests it held."""
        index = worker["index"]
        error = f"env worker {index} exited (exit code {worker['process'].exitcode})"
        self._detach_worker(worker)
        self._spawn_worker()
        get_logger().error(f"{error}: failed its {worker['active']} request(s) and started another worker")
        return error

    @property
    def _cap_str(self) -> str:
        return "inf" if self.max_workers is None else str(self.max_workers)

    async def run(self) -> None:
        self._poller = zmq.asyncio.Poller()
        self._poller.register(self.frontend, zmq.POLLIN)
        # Elastic: start with one and scale up on demand. Static: pre-spawn the lot.
        for _ in range(1 if self.elastic else self.max_workers):
            self._spawn_worker()
        # request_id -> {client_id, worker}
        pending: dict[bytes, dict] = {}
        # request_id -> (replied_at, worker), oldest first: a late cancel still reaches
        # the worker that may hold the run's kept arrays (`LATE_CANCEL_SECONDS`).
        replied: dict[bytes, tuple[float, dict]] = {}
        # `BROADCAST` request_id -> {client_id, method, pending, replies}; each worker's part
        # carries `<request_id>/<worker index>`.
        broadcasts: dict[bytes, dict] = {}
        sizing = (
            f"max_workers={self._cap_str} multiplex={self.pool.multiplex}"
            if self.elastic
            else f"num_workers={self.max_workers}"
        )
        get_logger().info(
            f"Started env worker pool address={self.address} pool={self.pool.type} workers={len(self.workers)} {sizing}"
        )
        try:
            in_flight = 0
            next_check = time.monotonic() + WORKER_CHECK_INTERVAL_S
            while True:
                events = dict(await self._poller.poll(timeout=1000 * WORKER_CHECK_INTERVAL_S))
                if self.frontend in events:
                    frames = await self.frontend.recv_multipart()
                    # Drop malformed requests without skipping ready worker replies.
                    if len(frames) != 4:
                        get_logger().warning(f"Dropped malformed request frames={len(frames)} expected=4")
                    else:
                        client_id, request_id, method, payload = frames
                        if method == b"health":
                            await self.frontend.send_multipart([client_id, request_id, b"reply", self.health])
                        elif method == b"cancel":
                            # Route the cancel to the worker holding the target run,
                            # or to the one that replied to it within
                            # `LATE_CANCEL_SECONDS` (it may hold the run's kept
                            # arrays); any other target (or an unparseable payload
                            # — one bad frame must not tear down the broker) is
                            # answered inline
                            try:
                                body = msgpack.unpackb(payload, raw=False)
                                target = str(body.get("request_id", "")).encode()
                            except Exception:  # noqa: BLE001 - one bad frame must not kill the broker
                                target = b""
                            target_entry = pending.get(target)
                            late = replied.get(target)
                            if target_entry is not None:
                                worker = target_entry["worker"]
                            elif late is not None and time.monotonic() - late[0] < LATE_CANCEL_SECONDS:
                                worker = late[1]
                            else:
                                worker = None
                            if worker is None:
                                await self.frontend.send_multipart([client_id, request_id, b"reply", _CANCEL_MISS])
                            else:
                                worker["active"] += 1
                                pending[request_id] = {
                                    "client_id": client_id,
                                    "worker": worker,
                                }
                                in_flight += 1
                                await worker["dealer"].send_multipart([request_id, method, payload])
                        elif method in BROADCAST:
                            live = [w for w in self.workers if w["process"].is_alive()]
                            if not live:
                                error = msgpack.packb(
                                    {"success": False, "error": "no live env workers"}, use_bin_type=True
                                )
                                await self.frontend.send_multipart([client_id, request_id, b"reply", error])
                            else:
                                broadcasts[request_id] = {
                                    "client_id": client_id,
                                    "method": method,
                                    "pending": {w["index"] for w in live},
                                    "replies": [],
                                }
                                for w in live:
                                    part = request_id + b"/" + str(w["index"]).encode()
                                    await w["dealer"].send_multipart([part, method, payload])
                        else:
                            live = [w for w in self.workers if w["process"].is_alive()]
                            worker = min(live or self.workers, key=lambda w: w["active"])
                            worker["active"] += 1
                            pending[request_id] = {
                                "client_id": client_id,
                                "worker": worker,
                            }
                            in_flight += 1
                            # forward without client_id — the DEALER identity is the worker's
                            # `client_id`; we hold the real one in `pending`.
                            await worker["dealer"].send_multipart([request_id, method, payload])
                            if self.elastic:
                                self._maybe_scale_up(in_flight)
                for w in self.workers:
                    if w["dealer"] in events:
                        request_id, kind, data = await w["dealer"].recv_multipart(copy=False)
                        w["ready"] = True
                        parent = request_id.bytes.rpartition(b"/")[0]
                        if kind.bytes == b"reply" and parent in broadcasts:
                            broadcast = broadcasts[parent]
                            if w["index"] in broadcast["pending"]:
                                broadcast["pending"].discard(w["index"])
                                broadcast["replies"].append(data.bytes)
                            if not broadcast["pending"]:
                                del broadcasts[parent]
                                with contextlib.suppress(zmq.ZMQError):
                                    await self.frontend.send_multipart(
                                        [broadcast["client_id"], parent, b"reply", merge_replies(broadcast["replies"])]
                                    )
                            continue
                        # Copy only the routing key; relay the Frames unchanged. A
                        # `delta` is one of many for its request — only the `reply`
                        # closes the request out.
                        if kind.bytes == b"reply":
                            now = time.monotonic()
                            w["last_reply"] = now
                            entry = pending.pop(request_id.bytes, None)
                            if entry is None:
                                continue
                            entry["worker"]["active"] -= 1
                            in_flight -= 1
                            replied[request_id.bytes] = (now, entry["worker"])
                        else:
                            entry = pending.get(request_id.bytes)
                            if entry is None:
                                continue
                        try:
                            await self.frontend.send_multipart([entry["client_id"], request_id, kind, data], copy=False)
                        except zmq.ZMQError:
                            # The client cannot take this episode. Free it at the worker;
                            # the empty request id leaves the cancel reply untracked.
                            with contextlib.suppress(UnicodeDecodeError):
                                await w["dealer"].send_multipart(
                                    [
                                        b"",
                                        b"cancel",
                                        msgpack.packb(
                                            {"request_id": request_id.bytes.decode()},
                                            use_bin_type=True,
                                        ),
                                    ]
                                )
                now = time.monotonic()
                if now < next_check:
                    continue
                next_check = now + WORKER_CHECK_INTERVAL_S
                for old, (replied_at, _) in list(replied.items()):
                    if now - replied_at < LATE_CANCEL_SECONDS:
                        break
                    del replied[old]
                self._reap_retired(now, in_flight)
                exited = [w for w in self.workers if not w["process"].is_alive()]
                if not exited:
                    # Save and release parts are tracked outside the workers' active counts.
                    if not broadcasts and (idle := _idle_worker(self.pool, self.workers, in_flight, now)) is not None:
                        self._retire_worker(idle, in_flight, now)
                    continue
                # A worker with a reply left to relay waits for a later check.
                exited = [w for w in exited if not await w["dealer"].poll(DRAIN_TIMEOUT_MS)]
                if exited and not any(w["ready"] for w in self.workers):
                    raise RuntimeError(
                        f"env worker {exited[0]['index']} exited (exit code {exited[0]['process'].exitcode}) while "
                        "starting up, and no other worker is ready"
                    )
                for w in exited:
                    index = w["index"]
                    error = BaseResponse(success=False, error=self._replace_exited(w)).model_dump(mode="json")
                    for req_id, entry in list(pending.items()):
                        if entry["worker"] is not w:
                            continue
                        del pending[req_id]
                        in_flight -= 1
                        with contextlib.suppress(zmq.ZMQError):
                            await self.frontend.send_multipart(
                                [entry["client_id"], req_id, b"reply", msgpack.packb(error, use_bin_type=True)]
                            )
                    replied = {req_id: late for req_id, late in replied.items() if late[1] is not w}
                    for req_id, broadcast in list(broadcasts.items()):
                        if index not in broadcast["pending"]:
                            continue
                        broadcast["pending"].discard(index)
                        # The dead worker's rollouts are gone with it; the others'
                        # replies, and the snapshots their restores own, still count.
                        part: dict = {"success": True, "error": None}
                        if broadcast["method"] == b"save":
                            part["skipped"] = [f"env worker {index} exited during the save"]
                        broadcast["replies"].append(msgpack.packb(part, use_bin_type=True))
                        if not broadcast["pending"]:
                            del broadcasts[req_id]
                            with contextlib.suppress(zmq.ZMQError):
                                await self.frontend.send_multipart(
                                    [broadcast["client_id"], req_id, b"reply", merge_replies(broadcast["replies"])]
                                )
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        for w in self.workers:
            with contextlib.suppress(Exception):
                w["pipe"].close()
            with contextlib.suppress(Exception):
                w["process"].terminate()
        for process in [w["process"] for w in self.workers] + [p for _, p in self._retiring]:
            with contextlib.suppress(Exception):
                process.join(timeout=WORKER_STOP_TIMEOUT_S)
            if process.is_alive():
                with contextlib.suppress(Exception):
                    process.kill()
                    process.join(timeout=WORKER_STOP_TIMEOUT_S)
        for w in self.workers:
            with contextlib.suppress(Exception):
                w["dealer"].close()
            with contextlib.suppress(OSError):
                os.unlink(self._worker_path(w["index"]))
        with contextlib.suppress(OSError):
            os.rmdir(self._ipc_dir)
        self.frontend.close()
        self.ctx.term()
        get_logger().info(f"Stopped env worker pool address={self.address}")


def run_env_worker(
    *,
    address: str,
    config_data: dict,
    max_concurrent: int | None,
    death_pipe,
    worker_setup: Callable[[], None] | None,
) -> None:
    """A pool worker process: one `EnvWorker` on its ipc address. It self-terminates if
    the broker dies — see `_arm_teardown`."""
    set_proc_title("EnvWorker")
    _arm_teardown(death_pipe)
    if worker_setup is not None:
        worker_setup()
    try:
        asyncio.run(EnvWorker(resolve_env_config(config_data), address, max_concurrent).run())
    except KeyboardInterrupt:
        pass
    except Exception:
        get_logger().opt(exception=True).error("Failed to run env worker")
        raise


def run_env_worker_pool(
    *,
    pool: PoolConfig,
    address: str,
    config_data: dict,
    max_concurrent: int | None,
    eval_only: bool = False,
    owner: str | None = None,
    worker_setup: Callable[[], None] | None = None,
) -> None:
    """Run one source's pool replica: a ZMQ broker over env worker processes.

    `config_data` is the env config as plain data (`model_dump(mode="json")`), since a
    dynamically-narrowed config type can't be pickled into spawned workers.

    `worker_setup` (a picklable callable) runs in this process and every spawned worker —
    without it a spawned worker inherits no log handlers and its logs are silently dropped."""
    # Graceful SIGTERM (run asyncio teardown). The re-raised KeyboardInterrupt is swallowed
    # below for a clean exit (no spurious traceback).
    # One eval worker already speaks the client-facing protocol. With no
    # routing or checkpoint broadcasts to coordinate it can bind directly.
    workers = pool.max_workers if isinstance(pool, ElasticPoolConfig) else pool.num_workers
    direct = eval_only and workers == 1
    set_proc_title("EnvWorker" if direct else "EnvBroker")
    _arm_teardown()
    if worker_setup is not None:
        worker_setup()
    try:
        server = (
            EnvWorker(resolve_env_config(config_data), address, max_concurrent, owner=owner)
            if direct
            else EnvWorkerPool(pool, address, config_data, max_concurrent, worker_setup, owner=owner)
        )
        asyncio.run(server.run())
    except KeyboardInterrupt:
        pass
    except Exception:
        get_logger().opt(exception=True).error("Failed to run env worker pool")
        raise
