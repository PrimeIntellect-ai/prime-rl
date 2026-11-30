from __future__ import annotations

import asyncio
import json
import math
import os
import pickle
import tempfile
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import msgpack
import numpy as np
import zmq
import zmq.asyncio
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.env import EnvConfig
from verifiers.v1.delta import DeltaStreamer
from verifiers.v1.env import RunSlot
from verifiers.v1.episode import Episode, GroupInfo
from verifiers.v1.restore import LIVE, arm_hold_watchdogs, release_all, restore_entry, save_all
from verifiers.v1.runtimes import PrimeBackend, Snapshot
from verifiers.v1.task import Task
from verifiers.v1.trace import Error, RunInfo
from verifiers.v1.types import decode_ndarray
from verifiers.v1.utils.loaders import load_environment

from prime_rl.env.encoding import pack
from prime_rl.env.heads import episode_head
from prime_rl.env.sample_server import ScoreClient
from prime_rl.env.types import (
    SKIP_CLOSED,
    SKIP_FINISHED,
    SKIP_NOT_READY,
    BaseResponse,
    CancelRequest,
    CancelResponse,
    CloseSaveRequest,
    DiscardRequest,
    DiscardResponse,
    HealthResponse,
    RestoreRef,
    RunRequest,
    RunResponse,
    SampleToScore,
    SaveRequest,
    SaveResponse,
    ScoreRequest,
)
from prime_rl.monitors.file.traces.index import index_record
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.transports.batch.types import PAYLOAD_INFO_KEY
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import confined, is_file_name

if TYPE_CHECKING:
    from verifiers.v1.rollout import Rollout

    from prime_rl.configs.algorithm import ActionLossType
    from prime_rl.orchestrator.algo import Algorithm


class EpisodeHook(Protocol):
    """Takes finished train episodes' training samples (per-token columns, routing rows,
    sampling masks, top-k heads) before the episodes leave the worker."""

    def keep(self, episode: Episode, action_loss_type: ActionLossType) -> None:
        """Keep the episode's samples, their action tokens routed into `action_loss_type`;
        may leave references to them in `trace.info`. Runs off the event loop, before the
        episode's final flush."""

    def discard(self, episode: Episode) -> None:
        """Free what `keep` kept for an episode that was not delivered."""


_episode_hook: EpisodeHook | None = None
_sample_server: str | None = None

LATE_CANCEL_SECONDS = 10.0
"""How long a delivered episode stays discardable: a client whose caller cancels the run
after the reply left drops the reply and sends a cancel right away."""

_SHUTDOWN_DRAIN_SECONDS = 5.0
"""Leave time for shared-resource teardown before the pool's 10-second kill deadline."""

SAVES_IN_FLIGHT = 250
"""Memory checkpoints a listed save takes at once. The ones waiting for their turn start
none after the save closes."""

SAVE_RETRY_SECONDS = 10.0
"""How often a listed save tries again a rollout that cannot take a memory checkpoint yet."""

CLOSED_SAVES_KEPT = 64
"""Closes of listed saves a worker had not received yet that it remembers, for a save that
arrives after its close."""

NOT_BOOTED = "it has not booted its box yet"
NOT_RUNNING = "its harness program is not running (setup or scoring)"
TRANSIENT_SKIPS = frozenset({NOT_BOOTED, NOT_RUNNING})
"""Why a running rollout cannot take a memory checkpoint yet, but may later
(`Rollout.save_skipped`)."""

FINISHING = "it is finishing"
"""Why a rollout that ends takes no memory checkpoint (`Rollout.save_skipped`)."""

MULTI_TRACE = "its episode has more than one trace, or it ended during the save"


@dataclass
class SaveWindow:
    """A listed save with a cutoff for unlabeled prefixes and a final close."""

    closed: asyncio.Event = field(default_factory=asyncio.Event)
    closed_at: float = math.inf
    """Wall time of the close, on the clock a checkpoint's `time.start` uses."""
    labeled_after: float = math.inf
    max_labeled_version: int | None = None

    def close(self, max_labeled_version: int | None = None) -> None:
        if self.closed.is_set():
            return
        if max_labeled_version is None:
            self.closed_at = time.time()
            self.closed.set()
        elif self.max_labeled_version is None:
            self.labeled_after = time.time()
            self.max_labeled_version = max_labeled_version

    def accepts(self, point: dict) -> bool:
        entry = restore_entry(point)
        started = entry["time"]["start"]
        if started >= self.closed_at:
            return False
        if started < self.labeled_after:
            return True
        return labeled_prefix(point, entry["node"], self.max_labeled_version)


def labeled_prefix(point: dict, last_node: int | None, max_version: int | None) -> bool:
    """Require complete engine version spans over the sampled tokens the box will restore."""
    if last_node is None or max_version is None:
        return False
    saw_sample = False
    for node in point["nodes"][: last_node + 1]:
        if not node["sampled"]:
            continue
        mask = node["mask"]
        sampled = np.count_nonzero(decode_ndarray(mask) if isinstance(mask, dict) else mask)
        end = 0
        for span in node.get("weight_versions") or []:
            version = span["version"]
            if not version.isdecimal() or int(version) > max_version or span["start"] != end or span["end"] <= end:
                return False
            end = span["end"]
        if end == 0 or end != sampled:
            return False
        saw_sample = True
    return saw_sample


def set_sample_server(address: str | None) -> None:
    """The address of the replica's sample server, which scores the samples the episode
    hook keeps (`prime_rl.env.sample_server`)."""
    global _sample_server
    _sample_server = address


def set_episode_hook(hook: EpisodeHook | None) -> None:
    """Install a hook that keeps finished train episodes' training samples. Streamed nodes
    never carry their training arrays, so the hook is the only way they leave the worker. Every episode it
    keeps is either delivered in its run's reply or handed back to `discard`, and so is
    a delivered one whose client cancels the run within `LATE_CANCEL_SECONDS`."""
    global _episode_hook
    _episode_hook = hook


def progress_delta(delta: dict) -> dict | None:
    """What a trace delta tells about the trace's progress: its phase, its model calls'
    usage and sub-agent sessions, its errors; None if nothing."""
    progress: dict = {"trace": delta["trace"]}
    if delta.get("discard"):
        progress["discard"] = True
    if "open" in delta:
        progress["open"] = {}
    if calls := delta.get("calls"):
        progress["calls"] = [
            {
                "usage": call.get("usage"),
                **({"acp": {"agent_session_id": acp.get("agent_session_id")}} if (acp := call.get("acp")) else {}),
            }
            for call in calls
        ]
    if changed := {key: value for key, value in (delta.get("set") or {}).items() if key in ("errors", "timing")}:
        progress["set"] = changed
    return progress if len(progress) > 1 else None


def stamp_dispatch(episode: Episode, run: RunInfo | None, env_name: str | None, group_id: str | None) -> None:
    """Stamp what the dispatch knows of an episode, before its head and record are built: its
    identity as the orchestrator knows it, the run, each trace's kind and dispatch. A timed-out
    train trace fails: training keeps it out of the batch like any other failure, while eval
    keeps it as a scored outcome."""
    if env_name is not None:
        episode.env.name = env_name
    if group_id is not None:
        episode.group = GroupInfo(id=group_id)
    if run is None:
        return
    episode.record_run(run)
    for trace in episode.traces:
        trace.info["kind"] = run.work.type
        trace.info["dispatch"] = {"step": run.work.step, "time": trace.timing.start}
        if run.work.type == "train" and trace.is_timeout and not trace.has_error:
            trace.errors.append(Error(type="Timeout", message=f"Trace stopped by {trace.stop_condition}"))
            trace.ok = False
            episode.ok = False


class _Keeping:
    """One episode's `keep`, run off the event loop. A failed or abandoned `keep` hands
    the episode to `discard` exactly once, and only after `keep` has returned: in the
    thread when `keep` finishes last, else in `abandon`."""

    def __init__(self, hook: EpisodeHook, episode: Episode) -> None:
        self.hook = hook
        self.episode = episode
        self._lock = threading.Lock()
        self._kept = False
        self._abandoned = False

    def run(self, action_loss_type: ActionLossType) -> None:
        try:
            self.hook.keep(self.episode, action_loss_type)
        except BaseException:
            self.hook.discard(self.episode)
            raise
        with self._lock:
            self._kept = True
            discard = self._abandoned
        if discard:
            self.hook.discard(self.episode)

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            discard = self._kept
        if discard:
            self.hook.discard(self.episode)


def write_restores(directory: Path, restores: list[tuple[str, dict]]) -> list[Path]:
    """Write each `(episode id, saved trace)` to `<directory>/<trace id>.restore`. A
    reader never sees a partial file."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for episode_id, trace in restores:
        path = directory / f"{trace['id']}.restore"
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump({"episode_id": episode_id, "trace": trace}, f, protocol=5)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        paths.append(path)
    return paths


def read_restore(path: str) -> tuple[str, dict] | None:
    """The episode id and saved trace `write_restores` wrote to `path`; None if the
    file cannot be read or is outside the run directory."""
    try:
        with open(confined(path), "rb") as f:
            saved = pickle.load(f)
        return saved["episode_id"], saved["trace"]
    except Exception as e:  # noqa: BLE001 - the rollout starts over instead
        get_logger().warning(f"Could not read restore file {path}, so its rollout starts over - {e!r}")
        return None


class EnvWorker:
    """Execute episodes through one Verifiers env and stream their traces over ZMQ."""

    def __init__(
        self,
        config: EnvConfig,
        address: str,
        max_concurrent: int | None,
    ) -> None:
        self.address = address
        self.taskset_id = config.taskset.id
        self.env = load_environment(config)
        self.task_cls = type(self.env.taskset).task_type()
        self.data_cls = self.task_cls.data_type()
        # A dispatched task is its client-side model_dump(): a field excluded from
        # serialization would vanish on the wire and rebuild silently defaulted, so
        # refuse to serve such a taskset.
        excluded = [name for name, field in self.data_cls.model_fields.items() if field.exclude]
        if excluded:
            raise ValueError(
                f"{self.data_cls.__name__} excludes {excluded} from serialization — "
                "a served task must survive the wire whole (drop exclude=True)"
            )
        # This worker's episode bound (`serve.max_concurrent`), spanning requests.
        self._gate = asyncio.Semaphore(max_concurrent) if max_concurrent else None
        # In-flight run tasks by wire request_id, so a `cancel` can abort them
        self._running: dict[str, asyncio.Task] = {}
        self._warned_skips: set[str] = set()
        # The slot of each run in flight by wire request_id, so a `save` can tell which
        # run a restore point continues.
        self._slots: dict[str, RunSlot] = {}
        # The listed saves running, by save id.
        self._windows: dict[str, SaveWindow] = {}
        # Listed saves closed before they arrived (or after they answered), newest last.
        self._closed_saves: deque[tuple[str, SaveWindow]] = deque(maxlen=CLOSED_SAVES_KEPT)
        self._save_gate = asyncio.Semaphore(SAVES_IN_FLIGHT)
        self._save_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        # Episodes the hook kept, by run request, until their reply is sent.
        self._kept: dict[bytes, tuple[EpisodeHook, Episode]] = {}
        # Train sources' algorithms by config, for their rollout-local work on episodes.
        self._algorithms: dict[str, Algorithm] = {}
        self._scorer = ScoreClient(_sample_server) if _sample_server is not None else None
        self._delivered: dict[str, tuple[float, EpisodeHook, Episode]] = {}
        """Recently delivered kept episodes, oldest first, for a cancel that arrives late."""
        self.ctx = zmq.asyncio.Context()
        self.frontend = self.ctx.socket(zmq.ROUTER)
        self.frontend.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.frontend.setsockopt(zmq.SNDHWM, 0)
        self.frontend.setsockopt(zmq.RCVHWM, 0)
        self.frontend.setsockopt(zmq.LINGER, 0)
        self.frontend.bind(self.address)
        # Resolve the concrete endpoint — when bound to an OS-assigned port
        # (address ending in `:0`), this is how we learn the actual port.
        self.address = self.frontend.getsockopt_string(zmq.LAST_ENDPOINT)

    def _build_task(self, task_data: dict) -> Task:
        """Rebuild a request's task from its wire data: validate into the taskset's
        declared `TaskData` type and wrap it in the declared `Task` with the config's
        task subtree — the same construction the taskset's own `load()` performs. The
        client owns the taskset; this worker never `load()`s data, so pool workers
        don't each pull the dataset."""
        data = self.data_cls.model_validate(task_data)
        return self.task_cls(data, self.env.config.taskset.task)

    def _algorithm(self, req: RunRequest) -> Algorithm:
        """The train source's algorithm, built once per config."""
        from pydantic import TypeAdapter

        from prime_rl.configs.algorithm import AlgoConfig
        from prime_rl.orchestrator.algo import build_algorithm

        key = json.dumps(req.train.algo, sort_keys=True)
        if key not in self._algorithms:
            config = TypeAdapter(AlgoConfig).validate_python(req.train.algo)
            self._algorithms[key] = build_algorithm(config, clients=None)
        return self._algorithms[key]

    async def _score(self, req: RunRequest, algorithm: Algorithm, episode: Episode) -> None:
        """Have the replica's sample server score the samples kept for the episode."""
        if self._scorer is None:
            raise RuntimeError(
                f"{type(algorithm).__name__} scores samples in the replica's sample server: "
                "serve the env with prime-rl's `env-worker-pool` entrypoint"
            )
        samples = [
            SampleToScore(key=reference["id"], context=algorithm.sample_context(episode, trace))
            for _, trace in iter_trainable_traces([episode])
            for reference in trace.info[PAYLOAD_INFO_KEY]["branches"].values()
        ]
        if samples:
            request = ScoreRequest(train=req.train, client=req.client, model=req.model, samples=samples)
            await self._scorer.score(request)

    async def _run(self, req: RunRequest, client_id: bytes, request_id: bytes) -> RunResponse:
        # No client is built or cached here — each rollout constructs its own from
        # `req.client` and closes it, so a training run's changing model leaves nothing behind.
        ctx = ModelContext(client=req.client, model=req.model, sampling=req.sampling)
        task = self._build_task(req.task_data)
        restored = await asyncio.to_thread(read_restore, req.restore) if req.restore is not None else None
        if restored is not None:
            episode_id, trace = restored
            slot = RunSlot(task, id=episode_id, restore=trace)
        else:
            (slot,) = self.env.slots(task)

        async def send_delta(delta: dict) -> None:
            if not req.live and (delta := progress_delta(delta)) is None:
                return
            await self.frontend.send_multipart([client_id, request_id, b"delta", pack(delta)], copy=False)

        # The gate spans requests: it bounds this worker's episodes in flight. The
        # streamer ships each trace as it changes; the reply below carries only its head.
        hook = _episode_hook
        self._slots[request_id.decode()] = slot
        try:
            async with DeltaStreamer(lambda: slot.traces, send_delta) as streamer:
                episode = await self.env.run_slot(slot, ctx, self._gate, on_trace=streamer.watch)
                if hook is not None and req.train is not None:
                    algorithm = self._algorithm(req)
                    # Rollout-local work on the trace graph (observation weights) annotates the
                    # nodes the hook keeps.
                    await algorithm.finalize_episode(episode)
                    # Before the final flush, so what the hook writes to the traces streams.
                    keeping = _Keeping(hook, episode)
                    try:
                        # The thread runs to the end even when this await is cancelled.
                        await asyncio.shield(asyncio.to_thread(keeping.run, algorithm.action_loss_type))
                    except asyncio.CancelledError:
                        keeping.abandon()
                        raise
                    # From here, a failed or cancelled run discards what the hook kept.
                    self._kept[request_id] = (hook, episode)
                    if algorithm.scores_samples:
                        await self._score(req, algorithm, episode)
        finally:
            self._slots.pop(request_id.decode(), None)
        stamp_dispatch(episode, req.run, req.env_name, req.group_id)

        def reply() -> RunResponse:
            response = RunResponse(head=episode_head(episode).model_dump(mode="json"))
            if req.record is not None:
                response.record = episode.to_json(float_decimals=req.record.float_decimals)
                response.index = index_record(episode)
            return response

        # A long episode's head and record take a while to build: off the loop.
        return await asyncio.to_thread(reply)

    async def _save(self, req: SaveRequest) -> SaveResponse:
        if req.request_ids is not None:
            return await self._save_listed(req)
        try:
            return await self._save_held(req)
        finally:
            # The holds end by themselves only from here: saving thousands of rollouts
            # and writing their files takes minutes, and a rollout must not go on
            # before the client has its restore point.
            arm_hold_watchdogs()

    async def _save_held(self, req: SaveRequest) -> SaveResponse:
        """Take a memory checkpoint of every running rollout and write the restore point
        of each run with a single trace. Every other snapshot taken is deleted here: a
        multi-trace episode cannot continue from one trace, and a run that ended while
        the checkpoints were taken has nothing left to continue."""
        reasons: dict[str, int] = {}
        # Held at their restore points until the client's `release`: a saved rollout
        # must still run when the client records what is in flight.
        traces = await save_all(reasons, hold=True, watchdog=False, timeout=req.timeout)
        slots = {
            slot.traces[0].id: (request_id, slot) for request_id, slot in self._slots.items() if len(slot.traces) == 1
        }
        saved: list[tuple[str, str, dict]] = []
        unused: list[tuple[Rollout | None, dict]] = []
        for trace in traces:
            if trace["id"] in slots and is_file_name(trace["id"]):
                request_id, slot = slots[trace["id"]]
                saved.append((request_id, slot.id, trace))
            else:
                unused.append((None, trace))
                reasons[MULTI_TRACE] = reasons.get(MULTI_TRACE, 0) + 1
        return await self._write_restores(req.dir, saved, unused, reasons)

    async def _save_listed(self, req: SaveRequest) -> SaveResponse:
        """Take a memory checkpoint of each listed run this worker holds, each rollout
        held only while its own is taken, and write their restore points. A rollout that
        cannot take one yet is tried again until the save closes. A capture that starts
        after the first publish needs a fully labeled prefix. The final close ends all captures."""
        assert req.save_id is not None and req.request_ids is not None
        window = next((window for save_id, window in self._closed_saves if save_id == req.save_id), SaveWindow())
        self._windows[req.save_id] = window
        listed = [(rid, slot) for rid in req.request_ids if (slot := self._slots.get(rid)) is not None]
        try:
            outcomes = await asyncio.gather(
                *(self._save_run(request_id, slot, req.timeout, self._save_gate, window) for request_id, slot in listed)
            )
        finally:
            del self._windows[req.save_id]
        reasons: dict[str, int] = {}
        saved: list[tuple[str, str, dict]] = []
        unused: list[tuple[Rollout | None, dict]] = []
        for (request_id, slot), (rollout, point, reason) in zip(listed, outcomes):
            if point is not None and not window.accepts(point):
                unused.append((rollout, point))
                point, reason = None, SKIP_CLOSED
            elif point is not None and (len(slot.traces) != 1 or slot.traces[0].id != point["id"]):
                unused.append((rollout, point))
                point, reason = None, MULTI_TRACE
            elif point is not None and not is_file_name(point["id"]):
                unused.append((rollout, point))
                point, reason = None, "its trace id is no file name"
            if point is None:
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                saved.append((request_id, slot.id, point))
        return await self._write_restores(req.dir, saved, unused, reasons)

    async def _save_run(
        self, request_id: str, slot: RunSlot, timeout: float | None, gate: asyncio.Semaphore, window: SaveWindow
    ) -> tuple[Rollout | None, dict | None, str]:
        """Save the rollout of one listed run, trying again while it cannot take a memory
        checkpoint yet and the save is open. Returns the rollout, its saved trace, and
        why it has none."""
        while True:
            rollout, point, reason = await self._try_save(request_id, slot, timeout, gate, window)
            if point is not None or reason not in TRANSIENT_SKIPS:
                break
            try:
                await asyncio.wait_for(window.closed.wait(), SAVE_RETRY_SECONDS)
            except TimeoutError:
                continue
            break
        if point is None and reason in TRANSIENT_SKIPS:
            reason = f"{SKIP_NOT_READY} ({reason})"
        return rollout, point, reason

    async def _try_save(
        self, request_id: str, slot: RunSlot, timeout: float | None, gate: asyncio.Semaphore, window: SaveWindow
    ) -> tuple[Rollout | None, dict | None, str]:
        async with self._save_locks.setdefault(request_id, asyncio.Lock()), gate:
            if window.closed.is_set():
                return None, None, SKIP_CLOSED
            if self._slots.get(request_id) is not slot:
                return None, None, SKIP_FINISHED
            if len(slot.traces) > 1:
                return None, None, "its episode has more than one trace"
            rollout = next((r for r in LIVE if slot.traces and r.trace.id == slot.traces[0].id), None)
            if rollout is None:
                return None, None, SKIP_CLOSED if window.max_labeled_version is not None else NOT_BOOTED
            if window.max_labeled_version is not None and not any(
                node.weight_versions for node in rollout.trace.nodes if node.sampled
            ):
                return None, None, SKIP_CLOSED
            try:
                # Held while the checkpoint is taken: a recent periodic one does without a
                # new snapshot. A save that raises, is cancelled (the timeout) or returns
                # None gives the hold back itself, and one that returns a point arms its
                # hold watchdog.
                point = await asyncio.wait_for(rollout.save(hold=True), timeout)
            except TimeoutError:
                return rollout, None, f"its save took longer than {timeout:g}s"
            except Exception:  # noqa: BLE001 - the rollout goes on without a restore point
                get_logger().opt(exception=True).warning(f"Saving rollout {rollout.trace.id} failed")
                return rollout, None, "its save raised an error"
            if point is None:
                reason = rollout.save_skipped or "its save returned nothing"
                return rollout, None, SKIP_FINISHED if reason == FINISHING else reason
            rollout.release()
            return rollout, point, ""

    def _close_save(self, save_id: str, max_labeled_version: int | None = None) -> None:
        window = self._windows.get(save_id)
        if window is None:
            window = next((window for closed_id, window in self._closed_saves if closed_id == save_id), None)
            if window is None:
                window = SaveWindow()
                self._closed_saves.append((save_id, window))
        window.close(max_labeled_version)

    async def _write_restores(
        self,
        directory: str,
        saved: list[tuple[str, str, dict]],
        unused: list[tuple[Rollout | None, dict]],
        reasons: dict[str, int],
    ) -> SaveResponse:
        """Write the restore point of each `(request id, episode id, saved trace)` in
        `saved`, and give up the snapshots of `unused`: a rollout still running takes
        its snapshot back, the others' are deleted."""
        try:
            paths = await asyncio.to_thread(
                write_restores, confined(directory), [(episode_id, trace) for _, episode_id, trace in saved]
            )
        except (OSError, ValueError) as e:
            # Without their files nothing restores these rollouts: they start over.
            get_logger().warning(f"Failed to write {len(saved)} restore files to {directory} - {e!r}")
            unused += [(None, trace) for _, _, trace in saved]
            reasons["its restore file could not be written"] = len(saved)
            saved, paths = [], []
        orphans: list[dict] = []
        for rollout, trace in unused:
            if rollout is not None and rollout in LIVE:
                rollout.disown(trace)
            else:
                orphans.append(restore_entry(trace)["snapshot"])
        if orphans:
            try:
                deleted = set(await PrimeBackend.discard([Snapshot.model_validate(snapshot) for snapshot in orphans]))
                orphans = [snapshot for snapshot in orphans if snapshot["id"] not in deleted]
            except Exception as e:  # noqa: BLE001 - the restore points written must still be reported
                get_logger().warning(f"Failed to delete {len(orphans)} unused snapshots {orphans} - {e!r}")
        for reason, count in reasons.items():
            # Once per reason: a config that rules restore points out does so at every save.
            if reason not in self._warned_skips:
                self._warned_skips.add(reason)
                get_logger().warning(
                    f"{count} running rollout(s) of {self.taskset_id} took no restore point and start over on "
                    f"resume: {reason}"
                )
        return SaveResponse(
            orphans=orphans,
            skipped=[reason for reason, count in reasons.items() for _ in range(count)],
            restores={
                request_id: RestoreRef(trace_id=trace["id"], path=str(path), snapshot=restore_entry(trace)["snapshot"])
                for (request_id, _, trace), path in zip(saved, paths)
            },
        )

    async def _handle(self, client_id: bytes, request_id: bytes, method: bytes, payload: bytes) -> None:
        try:
            route = method.decode()
            raw = msgpack.unpackb(payload, raw=False)
            if route == "health":
                response: BaseResponse = HealthResponse()
            elif route == "run":
                # Registered in the dispatch loop, before this task first runs
                try:
                    response = await self._run(RunRequest.model_validate(raw), client_id, request_id)
                finally:
                    self._running.pop(request_id.decode(), None)
            elif route == "cancel":
                target = CancelRequest.model_validate(raw).request_id
                running = self._running.get(target)
                if running is not None:
                    running.cancel()
                    get_logger().info(f"Cancelled run on client request request_id={target}")
                # The client dropped the reply, or will: nothing will take the arrays.
                self._expire_delivered()
                kept = self._kept.pop(target.encode(), None)
                if kept is None and (late := self._delivered.pop(target, None)):
                    kept = late[1:]
                if kept is not None:
                    hook, episode = kept
                    hook.discard(episode)
                response = CancelResponse(cancelled=running is not None)
            elif route == "save":
                response = await self._save(SaveRequest.model_validate(raw))
            elif route == "release":
                release_all()
                response = BaseResponse()
            elif route == "close_save":
                close = CloseSaveRequest.model_validate(raw)
                self._close_save(close.save_id, close.max_labeled_version)
                response = BaseResponse()
            elif route == "discard":
                snapshots = DiscardRequest.model_validate(raw).snapshots
                deleted = await PrimeBackend.discard([Snapshot.model_validate(snapshot) for snapshot in snapshots])
                response = DiscardResponse(deleted=deleted)
            else:
                response = BaseResponse(success=False, error=f"unknown method {route!r}")
        except asyncio.CancelledError:
            # An aborted run still replies so broker/client accounting stays
            # exact; the requesting client has already given up on the result
            response = BaseResponse(success=False, error="Cancelled: rollout aborted")
        except Exception as e:  # a failed request is data, not a crash — report and keep serving
            get_logger().opt(exception=True).warning(
                f"Failed request method={method.decode(errors='replace')} - {type(e).__name__}: {e}"
            )
            response = BaseResponse(success=False, error=f"{type(e).__name__}: {e}")
        try:
            data = pack(response.model_dump(mode="python"))
        except Exception as e:
            # Encoding failures must also reply so clients don't wait indefinitely.
            get_logger().opt(exception=True).warning(f"Failed to encode response - {type(e).__name__}: {e}")
            response = BaseResponse(success=False, error=f"{type(e).__name__}: {e}")
            data = msgpack.packb(response.model_dump(), use_bin_type=True)
        delivered = False
        try:
            await self.frontend.send_multipart([client_id, request_id, b"reply", data], copy=False)
            delivered = response.success
        except zmq.ZMQError as e:
            get_logger().warning(f"Failed to send response - {type(e).__name__}: {e}")
        finally:
            # Also on a cancel (shutdown) while the reply is sending.
            kept = self._kept.pop(request_id, None)
            if kept is not None:
                hook, episode = kept
                if delivered:
                    self._remember_delivered(request_id.decode(), hook, episode)
                else:
                    hook.discard(episode)

    def _remember_delivered(self, request_id: str, hook: EpisodeHook, episode: Episode) -> None:
        self._delivered[request_id] = (time.monotonic(), hook, episode)
        asyncio.get_running_loop().call_later(LATE_CANCEL_SECONDS, self._expire_delivered)

    def _expire_delivered(self) -> None:
        now = time.monotonic()
        for request_id, (delivered_at, _, _) in list(self._delivered.items()):
            if now - delivered_at < LATE_CANCEL_SECONDS:
                break
            del self._delivered[request_id]

    async def run(self) -> None:
        get_logger().info(f"Started env worker taskset={self.taskset_id} address={self.address}")
        poller = zmq.asyncio.Poller()
        poller.register(self.frontend, zmq.POLLIN)
        tasks: set[asyncio.Task] = set()
        # Shared servers and the interception live across requests in this worker.
        async with self.env.serving():
            try:
                while True:
                    events = dict(await poller.poll(timeout=100))
                    if self.frontend not in events:
                        continue
                    frames = await self.frontend.recv_multipart()
                    if len(frames) != 4:
                        get_logger().warning(f"Dropped malformed request frames={len(frames)} expected=4")
                        continue
                    client_id, request_id, method, payload = frames
                    task = asyncio.create_task(self._handle(client_id, request_id, method, payload))
                    if method == b"run":
                        # Register at dispatch, not handler start: a cancel
                        # processed ahead of the run's handler task must still
                        # find its target (ZMQ preserves per-client frame
                        # order, so the run always arrives first)
                        self._running[request_id.decode()] = task
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
            except (asyncio.CancelledError, KeyboardInterrupt):
                pass
            finally:
                pending = tuple(tasks)
                try:
                    for task in pending:
                        # asyncio.run may already be cancelling these on SIGTERM.
                        if not task.cancelling():
                            task.cancel()
                    # Request finalizers still need the socket and serving resources.
                    if pending:
                        done, unfinished = await asyncio.wait(pending, timeout=_SHUTDOWN_DRAIN_SECONDS)
                        await asyncio.gather(*done, return_exceptions=True)
                        if unfinished:
                            get_logger().warning(f"Timed out draining env worker requests pending={len(unfinished)}")
                finally:
                    self.frontend.close()
                    self.ctx.term()
                get_logger().info(f"Stopped env worker taskset={self.taskset_id} address={self.address}")
