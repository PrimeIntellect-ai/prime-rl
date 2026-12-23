from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import msgpack
import zmq
import zmq.asyncio
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.env import EnvConfig
from verifiers.v1.delta import DeltaStreamer
from verifiers.v1.env import RunSlot
from verifiers.v1.episode import Episode, GroupInfo
from verifiers.v1.restore import (
    arm_hold_watchdogs,
    episode_restore_point,
    release_all,
    restorable,
    restore_entry,
    save_all,
)
from verifiers.v1.runtimes import PrimeBackend, Snapshot
from verifiers.v1.task import Task
from verifiers.v1.trace import Error, RunInfo
from verifiers.v1.utils.loaders import load_environment

from prime_rl.env.encoding import pack, unpack
from prime_rl.env.fork import (
    FORK_DEPTH_KEY,
    FORK_POINTS_KEY,
    FORK_PREFIX_NODES_KEY,
    ForkPoint,
    mask_prefix_nodes,
)
from prime_rl.env.heads import episode_head
from prime_rl.env.sample_server import ScoreClient
from prime_rl.env.types import (
    BaseResponse,
    CancelRequest,
    CancelResponse,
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
from prime_rl.utils.pathing import confined, is_file_name, save_root

if TYPE_CHECKING:
    from prime_rl.configs.blocks.algorithm import ActionLossType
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


def _discard_handle(hook: EpisodeHook, episode: Episode) -> Callable[[], None]:
    """Build a lightweight discard closure without pinning the Episode or its DeltaStreamer."""
    discard_keys = getattr(hook, "discard_keys", None)
    if callable(discard_keys):
        keys = [
            reference["id"]
            for trace in episode.traces
            for reference in (trace.info.get(PAYLOAD_INFO_KEY) or {}).get("branches", {}).values()
        ]
        return lambda: discard_keys(keys)
    return lambda: hook.discard(episode)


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


def checkpoint_snapshots(trace: dict) -> list[dict]:
    """The snapshots the checkpoint a saved trace continues from holds: the box's and
    those of the VMs stopped with it."""
    entry = restore_entry(trace)
    # TODO(0.15.0): remove the fallback and `legacy_point` in its test. It reads traces
    # saved by verifiers without `Checkpoint.snapshots`.
    if "snapshots" not in entry:
        return [entry["snapshot"]]
    return list(entry["snapshots"].values())


def write_restores(directory: Path, restores: list[tuple[str, dict]]) -> list[Path | None]:
    """Write each `(episode id, restore point)` to `<directory>/<episode id>.restore`. A
    reader never sees a partial file. An entry whose restore point cannot be encoded is
    skipped (None) rather than aborting the rest."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path | None] = []
    for episode_id, point in restores:
        try:
            data = pack({"episode_id": episode_id, "restore": point})
        except Exception as e:  # noqa: BLE001 - drop only this episode so the rest still save
            get_logger().warning(f"Failed to encode restore point for {episode_id} - {e!r}")
            paths.append(None)
            continue
        path = directory / f"{episode_id}.restore"
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        paths.append(path)
    return paths


def read_restore(path: str) -> tuple[str, dict] | None:
    """The episode id and restore point `write_restores` wrote to `path`; None if the
    file cannot be read or is outside the run directory."""
    try:
        saved = unpack(confined(path).read_bytes())
        return saved["episode_id"], saved["restore"]
    except Exception as e:  # noqa: BLE001 - the episode starts over instead
        get_logger().warning(f"Could not read restore file {path}, so its episode starts over - {e!r}")
        return None


def spill_fork_restores(episode: Episode) -> list[Path]:
    """Spill fork-point restore payloads on ``episode`` to ``<run_dir>/prefix_replay/``
    so ``EpisodeHead`` stays small over ZMQ while preserving all snapshot refs for GC.

    Handles both:
    - durable pinned checkpoints on ``trace.checkpoints`` carrying ``session["fork_tag"]``
      (e.g. Verifiers' ``end_of_rollout`` checkpoint), serialized via ``restorable()``; and
    - inline ``ForkPoint.restore`` dicts emitted by custom envs in ``trace.info[FORK_POINTS_KEY]``.

    Failures on optional prefix-replay data are isolated per entry and logged so they never
    discard a completed rollout, leave partial files behind, or drop snapshot GC metadata.
    """
    root = save_root()
    if root is None:
        return []
    spill_dir = root / "prefix_replay"
    written: list[Path] = []

    def _write_one(payload: dict) -> Path | None:
        paths = write_restores(spill_dir, [(uuid.uuid4().hex, payload)])
        return paths[0] if paths else None

    for trace in episode.traces:
        # 1. Durable pinned checkpoints with a fork_tag (e.g. end_of_rollout).
        for ckpt in trace.checkpoints:
            if (
                not ckpt.pinned
                or ckpt.deleted
                or ckpt.restored
                or not ckpt.time.end
                or not isinstance(ckpt.session, dict)
                or not isinstance(ckpt.session.get("fork_tag"), str)
            ):
                continue
            tag = ckpt.session["fork_tag"]
            prefix_nodes = (ckpt.node + 1) if ckpt.node is not None else len(trace.nodes)
            all_snaps = [snap.model_dump(mode="json") for snap in ckpt.snapshots.values()]
            entry: dict = {"tag": tag, "prefix_nodes": prefix_nodes}
            if all_snaps:
                entry["snapshots"] = all_snaps
            try:
                payload = restorable(trace, ckpt)
                path = _write_one(payload)
            except Exception as exc:  # noqa: BLE001 - never fail a completed rollout on spill I/O error
                get_logger().warning(f"Failed to spill checkpoint fork point {ckpt.id} on trace {trace.id}: {exc!r}")
                if all_snaps:
                    trace.info.setdefault(FORK_POINTS_KEY, []).append(entry)
                continue
            if path is not None:
                entry["restore_path"] = str(path)
                written.append(path)
                trace.info.setdefault(FORK_POINTS_KEY, []).append(entry)
            elif all_snaps:
                trace.info.setdefault(FORK_POINTS_KEY, []).append(entry)

        # 2. Inline ForkPoint.restore payloads (or pre-written restore_path entries) emitted directly by custom envs.
        raw = trace.info.get(FORK_POINTS_KEY)
        if not isinstance(raw, list):
            continue
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("restore"), dict) and not entry.get("restore_path"):
                try:
                    fp = ForkPoint.model_validate(entry)
                except Exception as exc:  # noqa: BLE001 - never fail a completed rollout on bad fork metadata
                    get_logger().warning(f"Skipping malformed inline fork point on trace {trace.id}: {exc!r}")
                    entry.pop("restore", None)
                    continue
                payload = entry.pop("restore")
                all_snaps = fp.all_snapshots()
                if all_snaps:
                    entry["snapshots"] = all_snaps
                    entry.pop("snapshot", None)
                try:
                    path = _write_one(payload)
                except Exception as exc:  # noqa: BLE001 - never fail a completed rollout on spill I/O error
                    get_logger().warning(f"Failed to spill prefix-replay restore point under {spill_dir}: {exc!r}")
                    continue
                if path is not None:
                    entry["restore_path"] = str(path)
                    written.append(path)
            elif isinstance(entry.get("restore_path"), str) and entry.get("restore_path"):
                # Populate snapshot refs from pre-written .restore files so remote orchestrators
                # keep box and tool snapshots live without needing direct filesystem access.
                try:
                    fp = ForkPoint.model_validate(entry)
                    all_snaps = fp.all_snapshots()
                except Exception:  # noqa: BLE001 - best-effort enrichment
                    continue
                if all_snaps:
                    entry["snapshots"] = all_snaps
                    entry.pop("snapshot", None)
    return written


def _prepare_forked_trace(
    trace_dict: dict,
    *,
    prefix_nodes: int | None = None,
    user_message: str | None = None,
) -> tuple[dict, str, int]:
    """Prepare one restored trace dict for a forked sibling rollout:
    - mint a fresh ``trace["id"]`` so siblings never collide;
    - strip inherited ``FORK_POINTS_KEY`` and stamp ``FORK_PREFIX_NODES_KEY`` on both
      ``trace["info"]`` and every checkpoint's ``session["info"]`` (which ``Trace.rewind``
      copies back onto ``trace.info``);
    - when ``user_message`` is set, attach ``session["resume_messages"]`` onto every
      checkpoint session so idle/end-of-rollout restores resume with that user turn.
    """
    trace = dict(trace_dict)
    new_trace_id = uuid.uuid4().hex
    trace["id"] = new_trace_id
    count = prefix_nodes if prefix_nodes is not None else len(trace.get("nodes") or [])

    info = dict(trace["info"]) if isinstance(trace.get("info"), dict) else {}
    info.pop(FORK_POINTS_KEY, None)
    info[FORK_PREFIX_NODES_KEY] = count
    trace["info"] = info

    raw_ckpts = trace.get("checkpoints")
    if isinstance(raw_ckpts, list) and raw_ckpts:
        updated_ckpts: list = []
        for ckpt in raw_ckpts:
            if isinstance(ckpt, dict) and isinstance(ckpt.get("session"), dict):
                ckpt_copy = dict(ckpt)
                session = dict(ckpt["session"])
                sess_info = dict(session["info"]) if isinstance(session.get("info"), dict) else {}
                sess_info.pop(FORK_POINTS_KEY, None)
                sess_info[FORK_PREFIX_NODES_KEY] = count
                session["info"] = sess_info
                session.pop("fork_tag", None)
                if user_message is not None:
                    live = session.get("live")
                    if not (isinstance(live, dict) and live.get("program") is not None):
                        session["resume_messages"] = [{"role": "user", "content": user_message}]
                ckpt_copy["session"] = session
                updated_ckpts.append(ckpt_copy)
            else:
                updated_ckpts.append(ckpt)
        trace["checkpoints"] = updated_ckpts

    return trace, new_trace_id, count


def strip_inline_fork_restores(episode: Episode) -> None:
    """Drop heavy inline ``ForkPoint.restore`` blobs on non-train (eval) rollouts without writing files."""
    for trace in episode.traces:
        raw = trace.info.get(FORK_POINTS_KEY)
        if not isinstance(raw, list):
            continue
        for entry in raw:
            if isinstance(entry, dict):
                entry.pop("restore", None)


class EnvWorker:
    """Execute episodes through one Verifiers env and stream their traces over ZMQ."""

    def __init__(
        self,
        config: EnvConfig,
        address: str,
        max_concurrent: int | None,
        owner: str | None = None,
    ) -> None:
        self.address = address
        self.owner = owner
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
        # Discard callbacks for episodes the hook kept (and spilled restore files), by run request, until sent.
        self._kept: dict[bytes, Callable[[], None]] = {}
        # Train sources' algorithms by config, for their rollout-local work on episodes.
        self._algorithms: dict[str, Algorithm] = {}
        self._scorer = ScoreClient(_sample_server) if _sample_server is not None else None
        self._delivered: dict[str, tuple[float, Callable[[], None]]] = {}
        """Recently delivered kept episodes' discard callbacks, oldest first, for a cancel that arrives late."""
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

        from prime_rl.configs.blocks.algorithm import AlgoConfig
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
        fork_point = ForkPoint.model_validate(req.fork_point) if req.fork_point is not None else None
        is_checkpoint_resume = req.restore is not None
        restore_path = (
            req.restore if is_checkpoint_resume else (fork_point.restore_path if fork_point is not None else None)
        )
        restored = await asyncio.to_thread(read_restore, restore_path) if restore_path is not None else None
        if not is_checkpoint_resume and restored is None and fork_point is not None and fork_point.restore is not None:
            restored = (fork_point.restore.get("episode_id") or uuid.uuid4().hex, fork_point.restore)
        if not is_checkpoint_resume and restored is None and fork_point is not None:
            if fork_point.restore_path:
                raise FileNotFoundError(
                    f"Prefix-replay restore file {fork_point.restore_path!r} is not readable on this worker"
                )
            raise ValueError("Prefix-replay fork point requires a restore_path or restore payload")
        restored_prefix_nodes: dict[str, int] = {}
        resumed_trace_ids: set[str] = set()
        if restored is not None:
            episode_id, point = restored
            if fork_point is not None and not is_checkpoint_resume:
                # Prefix-replay forks share a restore point across a group, so each rollout needs
                # both a fresh episode ID and fresh trace IDs to avoid collisions across siblings.
                # Also strip inherited fork points so a forked rollout only emits new post-fork points,
                # record original prefix node counts so rollout-checkpoint resume masks only them,
                # and stamp any configured follow-up user_message onto idle checkpoint sessions.
                if isinstance(point, dict) and "episode_point" in point:
                    forked_calls: list[dict] = []
                    restored_trace_dicts: dict[str, dict] = {}
                    for entry in point.get("calls") or ():
                        entry = dict(entry)
                        if "trace" in entry and isinstance(entry["trace"], dict):
                            trace, new_trace_id, count = _prepare_forked_trace(
                                entry["trace"],
                                user_message=fork_point.user_message,
                            )
                            entry["trace"] = trace
                            restored_prefix_nodes[new_trace_id] = count
                            restored_trace_dicts[new_trace_id] = trace
                        forked_calls.append(entry)
                    if fork_point.prefix_nodes is not None and len(restored_prefix_nodes) == 1:
                        only_id = next(iter(restored_prefix_nodes))
                        restored_prefix_nodes[only_id] = fork_point.prefix_nodes
                        only_trace = restored_trace_dicts[only_id]
                        only_trace["info"][FORK_PREFIX_NODES_KEY] = fork_point.prefix_nodes
                        for ckpt in only_trace.get("checkpoints") or ():
                            if isinstance(ckpt, dict) and isinstance(ckpt.get("session"), dict):
                                ckpt["session"]["info"][FORK_PREFIX_NODES_KEY] = fork_point.prefix_nodes
                    forked_point = {**point, "calls": forked_calls}
                    slot = RunSlot(task, restore=forked_point)
                    forked_point["episode_id"] = slot.id
                else:
                    trace, restored_trace_id, count = _prepare_forked_trace(
                        point,
                        prefix_nodes=fork_point.prefix_nodes,
                        user_message=fork_point.user_message,
                    )
                    slot = RunSlot(task, restore=trace)
                    restored_prefix_nodes[restored_trace_id] = count
            else:
                slot = RunSlot(task, id=episode_id, restore=point)
                if fork_point is not None and isinstance(point, dict):
                    if "episode_point" in point:
                        for entry in point.get("calls") or ():
                            if (
                                isinstance(entry, dict)
                                and entry.get("state") != "fresh"
                                and isinstance(entry.get("trace"), dict)
                            ):
                                tid = entry["trace"].get("id")
                                if isinstance(tid, str) and tid:
                                    resumed_trace_ids.add(tid)
                    else:
                        tid = point.get("id")
                        if isinstance(tid, str) and tid:
                            resumed_trace_ids.add(tid)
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
                if fork_point is not None:
                    fork_depth = max(1, int(fork_point.depth))
                    if (
                        is_checkpoint_resume
                        and restored is not None
                        and any(trace.id in resumed_trace_ids for trace in episode.traces)
                    ):
                        # Checkpoint continuation of an already-forked episode: preserve identity
                        # and post-fork pre-checkpoint tokens, mask only original pre-fork prefix
                        # nodes (checkpoints save before post-run_slot masking), and keep fork depth.
                        masked_any = False
                        for trace in episode.traces:
                            saved_prefix = trace.info.get(FORK_PREFIX_NODES_KEY)
                            if isinstance(saved_prefix, int) and saved_prefix > 0:
                                mask_prefix_nodes(episode, saved_prefix, trace_id=trace.id)
                                masked_any = True
                        if not masked_any and fork_point.prefix_nodes and fork_point.prefix_nodes > 0:
                            mask_prefix_nodes(episode, fork_point.prefix_nodes)
                        for trace in episode.traces:
                            trace.info[FORK_DEPTH_KEY] = fork_depth
                    elif not is_checkpoint_resume and any(
                        trace.id in restored_prefix_nodes for trace in episode.traces
                    ):
                        # If run_slot retried or diverged and restarted fresh, restored trace IDs
                        # will no longer appear in episode.traces; do not falsely mask or stamp depth.
                        for trace_id, count in restored_prefix_nodes.items():
                            if count > 0:
                                mask_prefix_nodes(episode, count, trace_id=trace_id)
                        for trace in episode.traces:
                            trace.info[FORK_DEPTH_KEY] = fork_depth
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
                    self._kept[request_id] = _discard_handle(hook, episode)
                    if algorithm.scores_samples:
                        await self._score(req, algorithm, episode)
        finally:
            self._slots.pop(request_id.decode(), None)
        stamp_dispatch(episode, req.run, req.env_name, req.group_id)

        spill_lock = threading.Lock()
        spill_abandoned = False
        spilled_paths: list[Path] = []

        def reply() -> RunResponse:
            if req.train is not None:
                paths = spill_fork_restores(episode)
                if paths:
                    with spill_lock:
                        if spill_abandoned:
                            for path in paths:
                                path.unlink(missing_ok=True)
                        else:
                            spilled_paths.extend(paths)
            else:
                strip_inline_fork_restores(episode)
            response = RunResponse(head=episode_head(episode).model_dump(mode="json"))
            if req.record is not None:
                response.record = episode.to_json(float_decimals=req.record.float_decimals)
                response.index = index_record(episode)
            return response

        # A long episode's head and record take a while to build: off the loop.
        try:
            response = await asyncio.to_thread(reply)
        except BaseException:
            with spill_lock:
                spill_abandoned = True
                to_unlink, spilled_paths[:] = list(spilled_paths), []
            for path in to_unlink:
                path.unlink(missing_ok=True)
            raise
        if spilled_paths and hasattr(self, "_kept"):
            prev_discard = self._kept.get(request_id)

            def _discard_with_spilled(
                prev: Callable[[], None] | None = prev_discard,
                paths: tuple[Path, ...] = tuple(spilled_paths),
            ) -> None:
                if prev is not None:
                    prev()
                for path in paths:
                    path.unlink(missing_ok=True)

            self._kept[request_id] = _discard_with_spilled
        return response

    async def _save(self, req: SaveRequest) -> SaveResponse:
        try:
            return await self._save_and_write(req)
        finally:
            # The holds end by themselves only from here: saving thousands of rollouts
            # and writing their files takes minutes, and a rollout must not go on
            # before the client has its restore point.
            arm_hold_watchdogs()

    async def _save_and_write(self, req: SaveRequest) -> SaveResponse:
        """Take a memory checkpoint of every running rollout and write the restore point
        of each running episode (`episode_restore_point`). Every snapshot no restore
        point uses is deleted here: one of an episode that cannot be continued, or of a
        rollout that ended while the checkpoints were taken."""
        reasons: dict[str, int] = {}
        # Held at their restore points until the client's `release`: a saved rollout
        # must still run when the client records what is in flight.
        traces = await save_all(hold=True, watchdog=False, timeout=req.timeout)
        saved: list[tuple[str, RunSlot, dict]] = []
        for request_id, slot in self._slots.items():
            point, why = episode_restore_point(slot, traces)
            if point is None:
                # The reason without the call it names, so the warnings add up.
                reason = (why or "it has not started").split(": ", 1)[-1]
                reasons[reason] = reasons.get(reason, 0) + 1
            elif point["calls"] and is_file_name(slot.id):
                saved.append((request_id, slot, point))
        try:
            paths = await asyncio.to_thread(
                write_restores, confined(req.dir), [(slot.id, point) for _, slot, point in saved]
            )
        except (OSError, ValueError) as e:
            # Without their files nothing restores these episodes: they start over.
            get_logger().warning(f"Failed to write {len(saved)} restore files to {req.dir} - {e!r}")
            reasons["its restore file could not be written"] = len(saved)
            saved, paths = [], []
        else:
            dropped = sum(path is None for path in paths)
            if dropped:
                reasons["its restore file could not be written"] = (
                    reasons.get("its restore file could not be written", 0) + dropped
                )
                kept = [(entry, path) for entry, path in zip(saved, paths) if path is not None]
                saved = [entry for entry, _ in kept]
                paths = [path for _, path in kept]
        used = {snapshot["id"] for _, _, point in saved for snapshot in point["snapshots"]}
        orphans = [snapshot for trace in traces for snapshot in checkpoint_snapshots(trace)]
        orphans = [snapshot for snapshot in orphans if snapshot["id"] not in used]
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
                    f"{count} running episode(s) of {self.taskset_id} took no restore point and start over on "
                    f"resume: {reason}"
                )
        return SaveResponse(
            orphans=orphans,
            skipped=[reason for reason, count in reasons.items() for _ in range(count)],
            restores={
                request_id: RestoreRef(episode_id=slot.id, path=str(path), snapshots=point["snapshots"])
                for (request_id, slot, point), path in zip(saved, paths)
            },
        )

    async def _handle(self, client_id: bytes, request_id: bytes, method: bytes, payload: bytes) -> None:
        try:
            route = method.decode()
            raw = msgpack.unpackb(payload, raw=False)
            if route == "health":
                response: BaseResponse = HealthResponse(owner=self.owner)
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
                discard = self._kept.pop(target.encode(), None)
                if discard is None and (late := self._delivered.pop(target, None)):
                    discard = late[1]
                if discard is not None:
                    discard()
                response = CancelResponse(cancelled=running is not None)
            elif route == "save":
                response = await self._save(SaveRequest.model_validate(raw))
            elif route == "release":
                release_all()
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
            discard = self._kept.pop(request_id, None)
            if discard is not None:
                if delivered:
                    self._remember_delivered(request_id.decode(), discard)
                else:
                    discard()

    def _remember_delivered(self, request_id: str, discard: Callable[[], None]) -> None:
        self._delivered[request_id] = (time.monotonic(), discard)
        asyncio.get_running_loop().call_later(LATE_CANCEL_SECONDS, self._expire_delivered)

    def _expire_delivered(self) -> None:
        now = time.monotonic()
        for request_id, (delivered_at, _) in list(self._delivered.items()):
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
