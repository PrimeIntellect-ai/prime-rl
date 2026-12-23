"""Dispatcher: schedules rollouts under a shared permit counter.

- Capacity (``max_inflight``) is shared across train + eval. One permit is
  one episode: one ``run`` request against an env worker pool. The cap is dynamic —
  the concurrency controller moves it via ``set_limit``. Training smooths
  refills across several windows. A dedicated eval fills its cap immediately.
- Optional rate limiting via ``AsyncLimiter(dispatch_per_minute, 60)``, one token per episode.
- A finished train rollout of a complete group keeps its permit until the
  trainer takes it, past a buffer of ``BUFFERED_BATCHES`` batches
  (``held_permits``), so the finished backlog cannot grow until its tokens age
  past ``max_staleness``. While the
  trainer is the bottleneck, train episodes in flight are also held to what
  keeps it fed (``trainer_target``). Both only block opening train groups; eval
  and open groups schedule as before, and the concurrency controller sees only
  the episodes in flight.
- Every dispatched attempt reaches ``out_q`` exactly once: as the head of the
  episode the environment returned (its env worker keeps the episode), as a
  ``DispatchFailure`` when no episode was produced, or under the group's
  ``GroupCancellation`` when the orchestrator abandons it.
- ``DispatcherMode.PREFER_TRAIN`` / ``PREFER_EVAL`` controls which kind to
  schedule next. Transitions are level-triggered (driven by the eval
  source's emptiness), so in-flight episodes of the opposite kind drain
  naturally on either side of an eval boundary.
- Without ``strict_staleness``, staleness never cancels a rollout: tokens past
  ``max_staleness`` are masked by the sink's queue sweep. With ``strict_staleness`` (the default),
  ``on_version_pending`` drops the train groups whose dispatch version can no
  longer train (``min_version``). Eval episodes are measurements for the
  policy version they started with. Online evals may explicitly cancel them
  when a newer checkpoint is ready.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import traceback
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Literal

import verifiers.v1 as vf
from aiolimiter import AsyncLimiter
from verifiers.v1.semantic import routing_session_id

from prime_rl import monitors
from prime_rl.env.heads import EpisodeHead
from prime_rl.env.types import RestoreRef
from prime_rl.orchestrator import live
from prime_rl.orchestrator.clients import InferenceClient
from prime_rl.orchestrator.envs import EvalEnvs, TrainEnvs
from prime_rl.orchestrator.eval_source import EvalSource
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import (
    CancelReason,
    DispatchFailure,
    DispatchResult,
    GroupCancellation,
    GroupState,
    InflightEpisode,
    OpenEpisode,
    Policy,
    Progress,
    WorkKind,
)
from prime_rl.transports.payload import delete_payloads, trace_payload_urls
from prime_rl.utils.async_utils import safe_cancel, safe_cancel_all
from prime_rl.utils.logger import get_logger

LIVE_INTERVAL_S = 0.5
LIVE_EVENT_CAP = 20_000
"""Buffered live deltas before the oldest updates are dropped, excluding lifecycle events."""

REFILL_INTERVAL_S = 0.005
"""Give dedicated evals a chance to refill during a burst of completions."""

BUFFERED_BATCHES = 1
"""Batches of finished train rollouts that free their permits while they wait for the trainer: enough that the
trainer finds its next batch ready."""

TRAINER_MARGIN = 0.1
"""Train episodes in flight beyond what a bottlenecked trainer consumes over a generation lifetime: rollouts made
faster than it takes them only wait, while the held permits drain any surplus."""

EVAL_QUEUE_BYTES = 64 << 20
"""Backpressure a slow eval writer after this much queued record data. A single
record can cross the threshold, including a record larger than the budget."""

GENERATION_EWMA = 0.05
"""Weight of each finished train episode in the generation lifetime average."""


class DispatcherMode(Enum):
    """Which kind of work the dispatcher schedules next."""

    PREFER_TRAIN = auto()
    PREFER_EVAL = auto()


class _EvalQueue(asyncio.Queue):
    """The same FIFO and waiter handling as asyncio.Queue, also bounded by bytes."""

    def __init__(self, maxsize: int) -> None:
        super().__init__(maxsize=maxsize)
        self.record_bytes = 0
        self.put_wait_s = 0.0

    def full(self) -> bool:
        return self.record_bytes >= EVAL_QUEUE_BYTES or super().full()

    async def put(self, item: DispatchResult) -> None:
        if not self.full():
            self.put_nowait(item)
            return
        start = time.monotonic()
        try:
            await super().put(item)
        finally:
            self.put_wait_s += time.monotonic() - start

    def _put(self, item: DispatchResult) -> None:
        super()._put(item)
        if isinstance(item, EpisodeHead):
            self.record_bytes += item.record_bytes

    def _get(self) -> DispatchResult:
        item = super()._get()
        if isinstance(item, EpisodeHead):
            self.record_bytes -= item.record_bytes
        return item


@dataclass
class DispatcherMetrics:
    """Per-tick drain counters for the orchestrator's periodic log.
    ``drained()`` returns the current values and clears them; point-in-time
    gauges live on ``Dispatcher.gauges`` instead."""

    cancelled_by_kind_env: dict[tuple[Literal["train", "eval"], str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    errored_by_kind_env: dict[tuple[Literal["train", "eval"], str], int] = field(
        default_factory=lambda: defaultdict(int)
    )

    def record_cancellation(self, *, kind: Literal["train", "eval"], env_name: str, n: int = 1) -> None:
        self.cancelled_by_kind_env[(kind, env_name)] += n

    def record_error(self, *, kind: Literal["train", "eval"], env_name: str) -> None:
        self.errored_by_kind_env[(kind, env_name)] += 1

    def drained(self, *, train_envs: set[str], eval_envs: set[str]) -> dict[str, float]:
        """Return per-tick counters and clear them. Emits the full pre-
        registered key set every tick (zero when no activity) so the
        time-keyed series stay dense on every monitor."""
        out: dict[str, float] = {}
        for kind in ("train", "eval"):
            envs = train_envs if kind == "train" else eval_envs
            cancelled_total = sum(self.cancelled_by_kind_env.get((kind, e), 0) for e in envs)
            errored_total = sum(self.errored_by_kind_env.get((kind, e), 0) for e in envs)
            out[f"dispatcher/cancelled/{kind}"] = float(cancelled_total)
            out[f"dispatcher/errored/{kind}"] = float(errored_total)
        for env in train_envs | eval_envs:
            out[f"dispatcher/cancelled/{env}"] = float(
                self.cancelled_by_kind_env.get(("train", env), 0) + self.cancelled_by_kind_env.get(("eval", env), 0)
            )
            out[f"dispatcher/errored/{env}"] = float(
                self.errored_by_kind_env.get(("train", env), 0) + self.errored_by_kind_env.get(("eval", env), 0)
            )
        self.cancelled_by_kind_env.clear()
        self.errored_by_kind_env.clear()
        return out


def _validate_episode_task(episode: EpisodeHead, task: vf.Task) -> None:
    expected = (task.key, task.hash)
    actual = (episode.task.key, episode.task.hash)
    if actual != expected:
        raise ValueError(f"Episode task provenance {actual} does not match dispatched task {expected}")


class Dispatcher:
    """``await dispatcher.start()`` runs the dispatch loop until ``stop()``.
    Pulls examples from ``TrainSource`` / ``EvalSource``, schedules episodes
    under shared capacity, and emits native verifier episodes to ``out_q``.
    The watcher drives ``on_version_pending`` around weight updates; the
    orchestrator triggers eval epochs."""

    def __init__(
        self,
        *,
        train_envs: TrainEnvs | None,
        eval_envs: EvalEnvs | None,
        train_source: TrainSource | None,
        eval_source: EvalSource | None,
        policy_clients: InferenceClient,
        policy: Policy,
        progress: Progress | None,
        initial_max_inflight: int,
        max_inflight_ceiling: int | None,
        dispatch_per_minute: float | None,
        run_id: str,
        run_name: str | None,
        policy_weights_change: bool = True,
        on_episode_complete: Callable[[int, int], None] | None = None,
        on_call: Callable[[int, int], None] | None = None,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        unconsumed_train_rollouts: Callable[[], int] | None = None,
        batch_size: Callable[[], int] | None = None,
        trainer_rate: Callable[[], float | None] | None = None,
        min_version: Callable[[], int | None] | None = None,
    ) -> None:
        self.policy = policy
        self.policy_weights_change = policy_weights_change
        self.progress = progress
        self.train_envs = train_envs
        self.eval_envs = eval_envs
        # Train rollouts go to the env's generation source; eval always
        # evaluates the policy.
        self.policy_clients = policy_clients
        self.train_source = train_source
        self.eval_source = eval_source
        self.run_id = run_id
        self.run_name = run_name
        # Called with ``total_tokens`` and the model calls per completed episode
        self.on_episode_complete = on_episode_complete
        # Called with the context of each live model call that extends its trace's history, and the call's number
        # within the episode
        self.on_call = on_call
        # Called around each weight update: the engines pause after ``on_pause`` and are live again at ``on_resume``
        self.on_pause = on_pause
        self.on_resume = on_resume
        # The consumer's finished train rollouts of complete groups not taken yet (``out_q`` excluded), the live
        # batch size, and the rollouts per second the trainer takes while it is the bottleneck (else None); all
        # unset without a trainer
        self.unconsumed_train_rollouts = unconsumed_train_rollouts
        self.batch_size = batch_size
        self.trainer_rate = trainer_rate
        # The oldest dispatch version a train group may have and still train, or None when staleness never
        # cancels a rollout
        self.min_version = min_version
        # Rollouts of the train episodes waiting in ``out_q``, and of every train episode finished so far
        self.queued_train_rollouts = 0
        self.finished_train_rollouts = 0
        # Average seconds from dispatch to completion of a train episode
        self.generation_s: float | None = None

        # Starting value of the dynamic cap (the concurrency controller moves
        # it); ``max_inflight_ceiling`` is the configured hard maximum, used to
        # bound ``out_q``
        self.max_inflight = initial_max_inflight
        self.current_inflight = 0
        self.rate_limiter: AsyncLimiter | None = (
            AsyncLimiter(dispatch_per_minute, time_period=60) if dispatch_per_minute else None
        )
        # Training admission smoothing: the pool may only GROW by ``burst_cap`` per
        # window. Replacing a completed episode is always free (each natural
        # completion refunds one admission); only net expansion is metered.
        # This keeps a raised cap or post-drain refill from landing a wall of
        # prefills at once, without rate-limiting fast-turning workloads at
        # steady state.
        self.admission_window_s = 5.0
        self.admission_window_start = time.monotonic()
        self.admissions_in_window = 0

        self.inflight: dict[asyncio.Task, InflightEpisode] = {}
        self._completed: deque[asyncio.Task] = deque()
        self._wakeup = asyncio.Event()
        self.live_events: list[dict[str, Any]] = []
        self.live_dropped = False
        self._live_deltas = 0
        self.live_task: asyncio.Task | None = None
        self._live_write: asyncio.Task[None] | None = None
        self.groups: dict[uuid.UUID, GroupState] = {}
        self.resumed: deque[OpenEpisode] = deque()
        self.foreign: set[str] = set()
        """Ids of the snapshots another run owns that dispatched restore points hold. A
        later restore point of the episode can carry them over: this run never deletes
        them."""
        """Episodes that were in flight in the checkpoint this run resumed from. They
        dispatch before any other train work (``resume_open_work``)."""
        self.emitting: list[DispatchResult] = []
        """Results on their way into a full ``out_q``: no longer in flight, not yet
        queued (``queued_results``)."""
        # Policy versions repeat after a resume, with weights that can differ from the
        # previous attempt's, and engines or a KV offload pool may outlive that attempt.
        self.cache_salt_prefix = uuid.uuid4().hex[:8]

        # Standalone and SFT evals also bound the bytes waiting on a slow writer.
        # A count limit keeps results without records bounded as well.
        maxsize = max(8, max_inflight_ceiling) if max_inflight_ceiling is not None else 0
        self.out_q: asyncio.Queue[DispatchResult] = (
            _EvalQueue(maxsize=maxsize or 4096) if train_envs is None else asyncio.Queue(maxsize=maxsize)
        )

        self.mode: DispatcherMode = DispatcherMode.PREFER_TRAIN
        # Set by the orchestrator after the final train step; pipeline then
        # winds down without scheduling new train rollouts
        self.train_scheduling_disabled: bool = False
        self.metrics = DispatcherMetrics()

        # Orchestrator-owned gate. When clear, ``fill_inflight`` returns
        # without scheduling new groups. The dispatcher itself doesn't know
        # *why* — the orchestrator toggles this based on step / policy lead.
        self.dispatch_allowed = asyncio.Event()
        self.dispatch_allowed.set()
        self.policy_update_pending = False
        self.scheduling_lock = asyncio.Lock()

        self.stopped = asyncio.Event()
        self.task: asyncio.Task | None = None

    def _train_generation_for(self, env_name: str) -> tuple[InferenceClient, str, bool]:
        """``(clients, model_name, is_live)`` for *train* rollouts of this env —
        eval always uses the policy."""
        assert self.train_envs is not None  # train groups only exist when train is configured
        env = self.train_envs.get(env_name)
        if env.uses_live_policy:
            return env.clients, self.policy.model_name, True
        return env.clients, env.clients.model_name, False

    @property
    def inflight_train_count(self) -> int:
        return sum(1 for m in self.inflight.values() if m.kind == "train")

    @property
    def inflight_eval_count(self) -> int:
        return sum(1 for m in self.inflight.values() if m.kind == "eval")

    @property
    def available_permits(self) -> int:
        return self.max_inflight - self.current_inflight

    @property
    def held_permits(self) -> int:
        """Permits still held by finished train rollouts of complete groups: those beyond ``BUFFERED_BATCHES``
        batches that the trainer has not taken yet."""
        if self.unconsumed_train_rollouts is None or self.batch_size is None:
            return 0
        waiting = self.queued_train_rollouts + self.unconsumed_train_rollouts()
        return max(0, waiting - BUFFERED_BATCHES * self.batch_size())

    @property
    def trainer_target(self) -> float | None:
        """Train episodes in flight that keep a bottlenecked trainer fed, by Little's law: the rollouts per second it
        takes times the generation lifetime, plus ``TRAINER_MARGIN``. None while the trainer is not the bottleneck."""
        rate = self.trainer_rate() if self.trainer_rate is not None else None
        if rate is None or self.generation_s is None:
            return None
        return (1 + TRAINER_MARGIN) * rate * self.generation_s

    def train_admission_open(self) -> bool:
        """Whether a train group may open: held permits count against the cap and against the trainer target."""
        held = self.held_permits
        if self.current_inflight + held >= self.max_inflight:
            return False
        target = self.trainer_target
        return target is None or self.inflight_train_count + held < target

    def set_limit(self, max_inflight: int) -> None:
        """Move the in-flight cap (concurrency controller hook). A cap below
        the current in-flight count sheds nothing — admissions just stay
        blocked until enough episodes finish."""
        self.max_inflight = max_inflight
        self._wakeup.set()

    def cancel_inflight(self, n: int) -> None:
        """Cancel roughly ``n`` in-flight train episodes, youngest groups
        first (least inference spend so far). Called on an overload cut so
        the working set shrinks immediately instead of waiting for the
        over-admitted episodes to finish at thrashed throughput."""
        asyncio.create_task(self._cancel_inflight(n))

    async def _cancel_inflight(self, n: int) -> None:
        # A group's age is its OLDEST member's start: max() would make a
        # long-running group look young the moment it schedules another
        # member, cancelling the most sunk cost instead of the least
        group_age: dict[uuid.UUID, float] = {}
        for meta in self.inflight.values():
            if meta.kind != "train":
                continue
            age = group_age.get(meta.group_id)
            group_age[meta.group_id] = meta.started_at if age is None else min(age, meta.started_at)
        shed = 0
        for group_id in sorted(group_age, key=lambda gid: group_age[gid], reverse=True):
            if shed >= n:
                break
            # Count only live cancellations toward the excess: drop_group's
            # return includes never-dispatched episodes, which free no permits
            live = sum(1 for meta in self.inflight.values() if meta.group_id == group_id)
            await self.drop_group(group_id, reason="overload")
            shed += live
        if shed:
            get_logger().warning(f"Cancelled {shed} youngest in-flight episodes after overload cut")

    def admission_budget(self) -> int:
        """Admissions still allowed in the current burst window."""
        if self.train_envs is None:
            # A finite eval can finish before a training ramp reaches its cap.
            return self.available_permits
        now = time.monotonic()
        if now - self.admission_window_start >= self.admission_window_s:
            self.admission_window_start = now
            self.admissions_in_window = 0
        min_burst = max((env.config.group_size for env in self.train_envs or ()), default=8)
        burst_cap = max(min_burst, self.max_inflight // 10)
        return burst_cap - self.admissions_in_window

    @property
    def inflight_by_env(self) -> dict[tuple[WorkKind, str], int]:
        counts: dict[tuple[WorkKind, str], int] = defaultdict(int)
        for meta in self.inflight.values():
            counts[(meta.kind, meta.env_name)] += 1
        return dict(counts)

    @property
    def queued_eval_examples(self) -> int:
        return len(self.eval_source) if self.eval_source is not None else 0

    @property
    def eval_has_work(self) -> bool:
        """Eval has work while its source queue is non-empty OR any opened eval group still has
        rollouts to schedule. An example leaves ``eval_source`` when its group opens
        (``next_fresh_group``), but its ``group_size`` rollouts dispatch one at a time across
        ``fill_inflight`` passes — so the queue can be empty while a group is still mid-schedule."""
        return bool(self.eval_source) or any(
            g.kind == "eval" and g.episodes_to_schedule > 0 for g in self.groups.values()
        )

    @property
    def is_idle(self) -> bool:
        """True once nothing is in flight, no eval work remains (queued *or* a partly-scheduled eval
        group), and ``out_q`` is empty — the pipeline has fully drained."""
        return not self.inflight and not self.eval_has_work and self.out_q.empty()

    def disable_train_scheduling(self) -> None:
        """Stop scheduling new train rollouts; in-flight train + any
        triggered eval drain naturally."""
        self.train_scheduling_disabled = True

    # ── lifecycle ──────────────────────────────────────────────────────────

    def _completed_request(self, task: asyncio.Task) -> None:
        if task in self.inflight:
            self._completed.append(task)
        # A dropped group has already claimed its tasks and freed their permits.
        # Wake the refill loop even when no result needs to be delivered.
        self._wakeup.set()

    async def start(self) -> None:
        """Drain completion callbacks and refill without polling every in-flight task."""
        self.task = asyncio.current_task()
        self.live_task = asyncio.create_task(self.publish_live())
        try:
            while not self.stopped.is_set():
                self._wakeup.clear()
                refill_at = time.monotonic() + REFILL_INTERVAL_S
                while self._completed:
                    await self.handle_completed_request(self._completed.popleft())
                    if self.train_envs is None and time.monotonic() >= refill_at:
                        break
                await self.fill_inflight()
                if self._completed:
                    await asyncio.sleep(0)
                    continue
                # The trainer gate and time-based admission budgets can change without a callback.
                try:
                    async with asyncio.timeout(0.1 if self.rate_limiter is not None or not self.inflight else 0.5):
                        await self._wakeup.wait()
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            return

    async def stop(self) -> None:
        self.stopped.set()
        await self.cancel_inflight_episodes()
        if self.live_task is not None:
            await safe_cancel(self.live_task)
            self.live_task = None
            await self.flush_live()
        if self.task is not None:
            await safe_cancel(self.task)
            self.task = None

    def retire(self, meta: InflightEpisode) -> None:
        """An episode left the in-flight set (finished, cancelled, dropped): its live
        traces are over, and so is its pending placeholder if no trace ever streamed."""
        if not meta.stream_live:
            return
        if not meta.live:
            self.live_events.append(live.dispatched_event(meta))
        self.live_events.extend({"done": trace_id} for trace_id in meta.live)

    def queue_live(self, event: dict[str, Any]) -> None:
        """Buffer a delta for the next flush. The buffer is bounded: past the cap the
        oldest deltas go (the live view of those traces misses a turn), never the
        bookkeeping events that create or remove files."""
        self.live_events.append(event)
        if event["delta"].get("discard"):
            return
        self._live_deltas += 1
        if self._live_deltas <= LIVE_EVENT_CAP:
            return

        # Moving a retained delta past its done event recreates a finished file.
        drop = self._live_deltas - LIVE_EVENT_CAP // 2
        kept = []
        for entry in self.live_events:
            if drop and "delta" in entry and not entry["delta"].get("discard"):
                drop -= 1
            else:
                kept.append(entry)
        self.live_events = kept
        self._live_deltas = LIVE_EVENT_CAP // 2
        if not self.live_dropped:
            self.live_dropped = True
            get_logger().warning(f"Live trace buffer over {LIVE_EVENT_CAP} deltas - dropping the oldest deltas")

    async def flush_live(self) -> None:
        while (active := self._live_write) is not None:
            try:
                await asyncio.shield(active)
            except Exception:
                pass
            if self._live_write is active and active.done():
                self._live_write = None
        if not self.live_events:
            return
        events, self.live_events = self.live_events, []
        self._live_deltas = 0
        # Cancelling the publisher cannot stop an active file writer thread.
        # Keep the task on the dispatcher so stop()'s final flush always joins it.
        write = asyncio.create_task(monitors.log_live(events))
        self._live_write = write
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(write)
            except Exception:
                pass
            raise
        finally:
            if self._live_write is write and write.done():
                self._live_write = None

    async def publish_live(self) -> None:
        """Publish queued trace updates in batches."""
        # Clear stale files even when no group is sampled. Once stop() returns,
        # a new run may already be using this directory.
        clear = asyncio.create_task(monitors.log_live([]))
        try:
            await asyncio.shield(clear)
        except asyncio.CancelledError:
            await clear
            raise
        while True:
            await asyncio.sleep(LIVE_INTERVAL_S)
            await self.flush_live()

    async def on_version_pending(self, step: int) -> None:
        """Block train scheduling across the weight update, and drop the
        train groups that can no longer train (``drop_stale_groups``).

        Runs *before* the inference engines pause for the weight update, so
        the aborts settle while the engines still step (see
        ``WeightWatcher``)."""
        self.policy_update_pending = True
        if self.on_pause is not None:
            self.on_pause()
        # Wait for a scheduling call that started before the pending update.
        # No rollout can cross the inference weight swap after this barrier.
        async with self.scheduling_lock:
            pass
        await self.drop_stale_groups()

    async def drop_stale_groups(self) -> None:
        """Drop the live-policy train groups dispatched before ``min_version``.
        Every KV of a group's episodes is at most as old as its dispatch
        version, so the group ships at earliest in the batch being collected,
        already past ``max_staleness``. The sink's queue sweep guarantees the
        bound; this cut saves the inference the group would still spend."""
        min_version = self.min_version() if self.min_version is not None else None
        if min_version is None or self.train_envs is None:
            return
        stale = [
            group_id
            for group_id, group in self.groups.items()
            if group.kind == "train"
            and self.train_envs.get(group.env_name).uses_live_policy
            and group.policy_version_at_start < min_version
        ]
        cancelled = 0
        for group_id in stale:
            cancelled += await self.drop_group(group_id, reason="stale")
        if cancelled:
            get_logger().warning(
                f"Cancelled {cancelled} train episodes dispatched before policy v{min_version} (strict_staleness)"
            )

    async def on_new_version(self, step: int) -> None:
        """Resume rollout scheduling after inference applies the new policy."""
        self.policy_update_pending = False
        self._wakeup.set()
        if self.on_resume is not None:
            self.on_resume()

    async def fill_inflight(self) -> None:
        """Schedule new rollouts up to ``max_inflight``, honoring
        ``self.mode``. Eval scheduling ignores the orchestrator's dispatch
        gate (evals are version-pinned measurements); only train scheduling
        respects it. When ``PREFER_EVAL``'s source exhausts we flip back to
        ``PREFER_TRAIN`` so the eval tail drains alongside fresh train."""
        admitted = 0
        while not self.stopped.is_set():
            if self.policy_update_pending:
                return
            if self.available_permits <= 0 or self.admission_budget() <= 0:
                return
            # Leave the scheduling lock available for checkpoint changes while throttled.
            if self.train_envs is None and self.rate_limiter is not None and not self.rate_limiter.has_capacity():
                return

            async with self.scheduling_lock:
                if self.policy_update_pending:
                    return
                if self.mode == DispatcherMode.PREFER_EVAL:
                    # PREFER_EVAL is only entered when the orchestrator triggers
                    # eval, which requires ``eval_source`` to be configured
                    assert self.eval_source is not None
                    if not self.eval_has_work:
                        # Eval source + all eval groups fully dispatched. Flip
                        # to PREFER_TRAIN so any remaining permits go to train
                        # while the in-flight eval tail completes naturally
                        self.switch_mode(DispatcherMode.PREFER_TRAIN, reason="the eval queue drained")
                        continue
                    scheduled = await self.try_schedule("eval")
                    if not scheduled:
                        return
                else:  # PREFER_TRAIN — respects the orchestrator's dispatch gate
                    if not self.dispatch_allowed.is_set():
                        return
                    scheduled = await self.try_schedule("train")
                    if not scheduled:
                        return
            admitted += 1
            if self.train_envs is None and admitted % 32 == 0:
                # Start the pending requests and give control updates a chance to run.
                await asyncio.sleep(0)

    def switch_mode(self, new_mode: DispatcherMode, *, reason: str) -> None:
        if new_mode == self.mode:
            return
        prefer = "eval" if new_mode == DispatcherMode.PREFER_EVAL else "train"
        get_logger().info(f"Switching dispatcher mode to prefer {prefer} episodes because {reason}")
        self.mode = new_mode
        self._wakeup.set()

    async def try_schedule(self, kind: WorkKind) -> bool:
        """Schedule one rollout of ``kind``: prefer continuing an existing
        group (keeps prefix-cache hits); otherwise open a fresh group from
        the corresponding source. Returns False if nothing could be
        scheduled."""
        if kind == "train" and self.train_scheduling_disabled:
            return False
        envs = self.train_envs if kind == "train" else self.eval_envs
        if envs is None:
            return False

        while kind == "train" and self.resumed:
            group_id = self.resumed[0].group_id
            if group_id in self.groups:
                return await self.schedule_group_episode(group_id, self.groups[group_id], resumed=True)
            self.resumed.popleft()  # its group was dropped

        for gid, group in list(self.groups.items()):
            if group.kind != kind or group.episodes_to_schedule <= 0:
                continue
            return await self.schedule_group_episode(gid, group)

        if kind == "train" and not self.train_admission_open():
            return False
        fresh = self.next_fresh_group(kind, envs)
        if fresh is None:
            return False
        gid = fresh.group_id or uuid.uuid4()
        self.groups[gid] = fresh
        return await self.schedule_group_episode(gid, fresh)

    def next_fresh_group(self, kind: WorkKind, envs) -> GroupState | None:
        """Pop the next task from the corresponding source and wrap it in
        a ``GroupState``. Returns ``None`` if the source is empty."""
        if kind == "train":
            assert self.train_source is not None
            if self.progress is None:
                raise RuntimeError("Train dispatch requires progress state")
            request = self.train_source.next_task(step=self.progress.step)
        else:
            assert self.eval_source is not None
            request = self.eval_source.next_task()
        if request is None:
            return None

        env_name = request.env_name
        rollouts = request.rollouts if request.rollouts is not None else envs.get(env_name).config.group_size

        return GroupState(
            kind=kind,
            env_name=env_name,
            task=request.task,
            step=request.step,
            episodes_to_schedule=rollouts,
            target_episodes=rollouts,
            policy_version_at_start=self.policy.version,
            group_id=uuid.UUID(request.group_id) if request.group_id else None,
        )

    async def schedule_group_episode(self, group_id: uuid.UUID, group: GroupState, resumed: bool = False) -> bool:
        """Dispatch one ``run`` task for this group. With ``resumed`` it is the group's
        episode at the head of ``self.resumed``, which continues from its restore point
        if it has one.

        Returns False only if we couldn't even schedule one rollout (no clients
        ready, no permits). Returns True after issuing one task — the caller
        loops to keep scheduling.
        """
        # Train rollouts use the env's generation source via the
        # renderer/token train client. Eval always evaluates the policy and
        # goes through the eval client (chat-completions) so eval scores stay
        # comparable.
        if group.kind == "eval":
            clients, model_name = self.policy_clients, self.policy.model_name
            live_sourced = True
        else:
            clients, model_name, live_sourced = self._train_generation_for(group.env_name)

        client = clients.eval_client if group.kind == "eval" else clients.train_client

        env_collection = self.train_envs if group.kind == "train" else self.eval_envs
        if env_collection is None:
            return False
        env = env_collection.get(group.env_name)
        # Only endpoints receiving policy weight updates need a cache salt.
        if live_sourced and self.policy_weights_change:
            cache_salt = f"{self.cache_salt_prefix}-{group.policy_version_at_start}"
        else:
            cache_salt = None

        # A group samples with the settings of the step it was opened at, also across a live update.
        sampling = env.sampling_at(group.step)
        run = self._run_info(group)
        record = monitors.record_request(group.kind, str(group_id))
        live_traces = monitors.wants_live(group.kind, str(group_id))
        group.episodes_to_schedule -= 1
        await self.acquire()
        self.admissions_in_window += 1
        # Taken only now that the permit is held: until then a checkpoint still saves it.
        resumed_episode = self.resumed.popleft() if resumed else None
        restore = resumed_episode.restore if resumed_episode is not None else None
        if resumed_episode is not None and restore is not None:
            self.foreign.update(resumed_episode.foreign)
            if not resumed_episode.owned:
                self.foreign.update(s["id"] for s in restore.snapshots)
        meta = InflightEpisode(
            kind=group.kind,
            env_name=group.env_name,
            group_id=group_id,
            task=group.task,
            policy_version=group.policy_version_at_start,
            step=group.step,
            client_config=client,
            stream_live=live_traces,
            started_at=time.monotonic(),
        )

        session_ids: set[str] = set()

        def on_delta(delta: dict) -> None:
            session_ids.add(delta["trace"])
            # A recursive harness's sub-agents are routed as sessions of their own.
            for call in delta.get("calls", ()):
                if (acp := call.get("acp")) is not None:
                    session_ids.add(routing_session_id(delta["trace"], acp.get("agent_session_id")))
            first = not meta.live
            for context, call in live.apply(meta, delta):
                if context and self.on_call is not None:
                    self.on_call(context, call)
            if not live_traces:
                return
            self.queue_live({"delta": delta, "dispatch": live.dispatch_info(meta)})
            # after the delta, and only once a trace streams: a reader never sees the
            # episode in neither place (a discard as the first delta streams nothing)
            if first and meta.live:
                self.live_events.append(live.dispatched_event(meta))

        async def run_episode() -> EpisodeHead:
            episode = None
            try:
                episode = await env.run(
                    client=client,
                    model_name=model_name,
                    sampling=sampling,
                    cache_salt=cache_salt,
                    task_data=group.task.data.model_dump(mode="json"),
                    on_delta=on_delta,
                    run=run,
                    record=record,
                    live=live_traces,
                    group_id=str(group_id),
                    restore=restore.path if restore is not None else None,
                    request_id=meta.dispatch_id,
                )
                session_ids.update(trace.id for trace in episode.traces)
                return episode
            finally:
                cleanup = asyncio.create_task(clients.finish_sessions(sorted(session_ids)))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    if episode is not None:
                        # Returned, but cancelled before it could be emitted.
                        self._release_episodes([episode])
                    await cleanup
                    raise

        task = asyncio.create_task(run_episode())
        task.add_done_callback(self._completed_request)
        self.inflight[task] = meta
        if live_traces:
            self.live_events.append(live.pending_event(meta))
        return True

    def _live_policy(self, kind: WorkKind, env_name: str) -> bool:
        """Whether the episodes of this kind of work sample from the live policy."""
        if kind == "eval":
            return True
        assert self.train_envs is not None
        return self.train_envs.get(env_name).uses_live_policy

    def _run_info(self, group: GroupState) -> vf.TrainRunInfo:
        """The run identity of a group's episodes at dispatch; ``emit_episode`` closes the
        policy span on the version current when the episode lands."""
        start = group.policy_version_at_start
        policy = vf.PolicySpan(start=start, end=start) if self._live_policy(group.kind, group.env_name) else None
        work: vf.WorkInfo = (
            vf.EvalWorkInfo(step=group.step, policy=policy)
            if group.kind == "eval"
            else vf.TrainWorkInfo(step=group.step, policy=policy)
        )
        return vf.TrainRunInfo(id=self.run_id, name=self.run_name, work=work)

    def open_work(self, restores: dict[str, RestoreRef]) -> tuple[list[GroupState], list[OpenEpisode]]:
        """The train work still owed, for a rollout checkpoint: copies of the open
        groups, counting only their never-dispatched episodes, and the episodes in
        flight. ``restores`` holds the restore points a ``save`` just took, by the
        ``request_id`` of their run; each one that continues an in-flight episode is
        taken out and goes with that episode. An episode without one starts over."""
        groups = {
            group_id: dataclasses.replace(group, group_id=group_id)
            for group_id, group in self.groups.items()
            if group.kind == "train"
        }
        episodes: list[OpenEpisode] = []
        for episode in self.resumed:
            if episode.group_id in groups:
                # Counted as still to schedule since ``resume_open_work``.
                groups[episode.group_id].episodes_to_schedule -= 1
                # A copy: writing the checkpoint moves or drops its restore point,
                # which must not change the episode still waiting here.
                restore = episode.restore.model_copy() if episode.restore is not None else None
                episodes.append(dataclasses.replace(episode, restore=restore))
        for meta in self.inflight.values():
            if meta.kind == "train" and meta.group_id in groups:
                restore = restores.pop(meta.dispatch_id, None)
                ids = {s["id"] for s in restore.snapshots} if restore is not None else set()
                episodes.append(
                    OpenEpisode(group_id=meta.group_id, restore=restore, foreign=frozenset(ids & self.foreign))
                )
        return list(groups.values()), episodes

    def resume_open_work(self, groups: list[GroupState], episodes: list[OpenEpisode]) -> None:
        """Take over a checkpoint's ``open_work``, before the dispatch loop starts: its
        groups stay open, and the episodes that were in flight dispatch first."""
        for group in groups:
            assert group.group_id is not None
            self.groups[group.group_id] = group
        for episode in episodes:
            if episode.group_id in self.groups:
                self.groups[episode.group_id].episodes_to_schedule += 1
                self.resumed.append(episode)

    async def emit(self, result: DispatchResult) -> None:
        """Queue ``result`` for the orchestrator; a full ``out_q`` waits."""
        self.emitting.append(result)
        try:
            await self.out_q.put(result)
        finally:
            self.emitting.remove(result)

    def queued_results(self) -> list[DispatchResult]:
        """The results waiting for the orchestrator, oldest first, without taking them:
        those in ``out_q`` and those on their way in."""
        return [*self.out_q._queue, *self.emitting]

    def _release_episodes(self, episodes: Iterable[EpisodeHead]) -> None:
        """Delete the training arrays env workers kept for episodes no sink will see."""
        delete_payloads(url for episode in episodes for trace in episode.traces for url in trace_payload_urls(trace))

    async def _cancel_claimed(self, tasks: list[asyncio.Task]) -> None:
        """Cancel claimed episode tasks. A task that had already returned its episode
        before the claim is never emitted, so its arrays are deleted here."""
        try:
            await safe_cancel_all(tasks)
        finally:
            # A second cancellation can interrupt this wait after ownership has transferred.
            self._release_episodes(
                task.result() for task in tasks if task.done() and not task.cancelled() and task.exception() is None
            )

    async def acquire(self) -> None:
        """Reserve one permit + rate-limit it. Caller must precheck
        ``available_permits >= 1``; this is not a blocking acquire."""
        if self.rate_limiter is not None:
            await self.rate_limiter.acquire()
        self.current_inflight += 1

    def release(self, *, refund_admission: bool = False) -> None:
        """Free one permit. ``refund_admission`` only on natural completions:
        refunding cancelled episodes would hand a mass shed's worth of burst
        budget to the refill while the overload is still draining."""
        self.current_inflight -= 1
        if refund_admission:
            self.admissions_in_window = max(0, self.admissions_in_window - 1)

    async def handle_completed_request(self, task: asyncio.Task) -> None:
        """Emit the terminal result of one dispatched environment request."""
        meta = self.inflight.pop(task, None)
        if meta is None:
            return  # already handled by drop_group / cancel_inflight_episodes
        self.retire(meta)
        self.release(refund_admission=True)
        group = self.groups.get(meta.group_id)
        if meta.kind == "train" and not task.cancelled():
            seconds = time.monotonic() - meta.started_at
            self.generation_s = (
                seconds
                if self.generation_s is None
                else self.generation_s + GENERATION_EWMA * (seconds - self.generation_s)
            )

        if task.cancelled():
            return
        # Read the exception rather than re-raise it with ``task.result()``: re-raising adds this
        # frame, which holds ``task``, to the exception's traceback, a reference cycle that keeps
        # the env request's frames (and its partial episode) alive until a full garbage collection,
        # which the orchestrator only runs every few hours.
        exc = task.exception()
        if isinstance(exc, Exception):
            get_logger().warning(f"Environment request failed in group {meta.group_id} ({meta.env_name}): {exc!r}")
            self.metrics.record_error(kind=meta.kind, env_name=meta.env_name)
            policy_version = self.complete_group_member(meta, group)
            await self.emit(
                DispatchFailure(
                    kind=meta.kind,
                    env_name=meta.env_name,
                    group_id=str(meta.group_id),
                    step=meta.step,
                    policy_version=policy_version,
                    task_type=type(meta.task).__name__,
                    task_key=meta.task.key,
                    task_hash=meta.task.hash,
                    error=vf.Error(
                        type=type(exc).__name__,
                        message=str(exc),
                        traceback="".join(traceback.format_exception(exc)),
                    ),
                )
            )
            return
        episode: EpisodeHead = task.result()

        # The env worker failed timed-out train traces before building the head and the record.
        for trace in episode.traces:
            if trace.is_dropped:
                get_logger().info(f"Trace dropped in group {meta.group_id} ({meta.env_name}) — {trace.dropped}")
            if trace.has_error:
                self.metrics.record_error(kind=meta.kind, env_name=meta.env_name)
                if trace.last_error is not None:
                    get_logger().warning(
                        f"Trace failed in group {meta.group_id} ({meta.env_name}) — "
                        f"{trace.last_error.type}: {trace.last_error.message}"
                    )
        if not episode.ok:
            if not any(trace.has_error for trace in episode.traces):
                self.metrics.record_error(kind=meta.kind, env_name=meta.env_name)
            error = episode.last_error
            get_logger().warning(
                f"Episode failed in group {meta.group_id} ({meta.env_name})"
                + (f" — {error.type}: {error.message}" if error is not None else "")
            )
        if self.on_episode_complete is not None and meta.started_at > 0:
            self.on_episode_complete(episode.num_total_tokens, meta.calls)
        await self.emit_episode(meta, group, episode)

    def complete_group_member(self, meta: InflightEpisode, group: GroupState | None) -> int:
        """Advance group accounting and return the attempt's pinned policy version."""
        policy_version = meta.policy_version
        if group is not None:
            policy_version = group.policy_version_at_start
            group.emitted += 1
            if group.emitted >= group.target_episodes:
                self.groups.pop(meta.group_id, None)
        return policy_version

    async def emit_episode(
        self,
        meta: InflightEpisode,
        group: GroupState | None,
        episode: EpisodeHead,
    ) -> None:
        """Stamp one completed episode with its dispatch provenance and emit it."""
        _validate_episode_task(episode, meta.task)
        policy_version = self.complete_group_member(meta, group)

        episode.env.name = meta.env_name
        episode.group = vf.GroupInfo(id=str(meta.group_id))
        live_policy = self._live_policy(meta.kind, meta.env_name)
        policy = vf.PolicySpan(start=policy_version, end=self.policy.version) if live_policy else None
        work: vf.WorkInfo = (
            vf.EvalWorkInfo(step=meta.step, policy=policy)
            if meta.kind == "eval"
            else vf.TrainWorkInfo(step=meta.step, policy=policy)
        )
        run = vf.TrainRunInfo(id=self.run_id, name=self.run_name, work=work)
        episode.record_run(run)
        if meta.kind == "train":
            self.queued_train_rollouts += len(episode.traces)
            self.finished_train_rollouts += len(episode.traces)
        await self.emit(episode)

    async def get(self) -> DispatchResult:
        """Take the next terminal result off ``out_q``."""
        item = await self.out_q.get()
        if not isinstance(item, (DispatchFailure, GroupCancellation)) and item.run.work.type == "train":
            self.queued_train_rollouts -= len(item.traces)
        return item

    def _claim_group(
        self, group_id: uuid.UUID, *, reason: CancelReason
    ) -> tuple[GroupCancellation | None, list[asyncio.Task]]:
        """Synchronously claim a group's unscheduled and in-flight episodes."""
        group = self.groups.pop(group_id, None)
        # Sync claim phase: pop matching tasks from ``self.inflight`` and
        # release their permits in one non-yielding sweep. After this loop
        # the dropped tasks are no longer reachable from ``self.inflight``,
        # so ``handle_completed_request``'s existing None-guard makes the
        # subsequent async emit phase race-free.
        claimed: list[tuple[asyncio.Task, InflightEpisode]] = []
        for task, meta in list(self.inflight.items()):
            if meta.group_id != group_id:
                continue
            del self.inflight[task]
            self.release()
            self.retire(meta)
            claimed.append((task, meta))

        inflight_cancelled = len(claimed)
        unscheduled_cancelled = group.episodes_to_schedule if group is not None else 0
        cancelled = inflight_cancelled + unscheduled_cancelled
        if cancelled <= 0:
            return None, []

        # ``group`` can be ``None`` only if every episode was already
        # emitted — then nothing is in flight or unscheduled, so kind/env
        # always resolve from the group or a claimed meta.
        kind = group.kind if group is not None else claimed[-1][1].kind
        env_name = group.env_name if group is not None else claimed[-1][1].env_name
        step = group.step if group is not None else claimed[-1][1].step
        self.metrics.record_cancellation(kind=kind, env_name=env_name, n=cancelled)
        get_logger().debug(
            f"Dropped {kind} group | group={str(group_id)[:8]} env={env_name} reason={reason} | "
            f"cancelled={cancelled} (inflight={inflight_cancelled} unscheduled={unscheduled_cancelled})"
        )
        cancellation = GroupCancellation(
            kind=kind,
            env_name=env_name,
            group_id=str(group_id),
            step=step,
            count=cancelled,
            reason=reason,
        )
        return cancellation, [task for task, _ in claimed]

    async def drop_group(self, group_id: uuid.UUID, *, reason: CancelReason) -> int:
        """Cancel this group's remaining in-flight tasks and emit one
        ``GroupCancellation`` covering every episode it still owes the sink (both
        in-flight and never-dispatched), so count-to-``group_size``
        finalization still fires. Returns the owed count for metrics."""
        cancellation, claimed = self._claim_group(group_id, reason=reason)
        if cancellation is not None:
            await self.emit(cancellation)
        if claimed:
            await self._cancel_claimed(claimed)
        return cancellation.count if cancellation is not None else 0

    async def cancel_inflight_episodes(self) -> None:
        """Cancel all in-flight episodes. Used on shutdown — doesn't emit
        markers since the sinks are being torn down anyway."""
        for meta in self.inflight.values():
            self.metrics.record_cancellation(kind=meta.kind, env_name=meta.env_name)
            self.release()
            self.retire(meta)
        tasks = list(self.inflight.keys())
        self.inflight.clear()
        self.groups.clear()
        self._completed.clear()
        if tasks:
            await self._cancel_claimed(tasks)

    async def cancel_inflight_train_episodes(self) -> list[GroupCancellation]:
        """Cancel in-flight train episodes, leaving eval alone. Used by the
        orchestrator at ``max_steps`` so triggered eval can still complete
        through the pipeline while wasted train inference is short-circuited.
        Return terminal markers directly to the consumer, which cannot enqueue
        them onto its own bounded result queue while it is draining."""
        self.disable_train_scheduling()
        # Include admissions already waiting on the rate limiter in the snapshot.
        async with self.scheduling_lock:
            pass
        train_tasks: list[asyncio.Task] = []
        cancelled_by_group: dict[uuid.UUID, GroupCancellation] = {}
        for gid, group in list(self.groups.items()):
            if group.kind != "train":
                continue
            self.groups.pop(gid)
            cancelled_by_group[gid] = GroupCancellation(
                kind="train",
                env_name=group.env_name,
                group_id=str(gid),
                step=group.step,
                count=group.episodes_to_schedule,
                reason="shutdown",
            )
            self.metrics.record_cancellation(kind="train", env_name=group.env_name, n=group.episodes_to_schedule)
        for task, meta in list(self.inflight.items()):
            if meta.kind != "train":
                continue
            self.inflight.pop(task, None)
            self.release()
            self.retire(meta)
            self.metrics.record_cancellation(kind="train", env_name=meta.env_name)
            train_tasks.append(task)
            if meta.group_id not in cancelled_by_group:
                cancelled_by_group[meta.group_id] = GroupCancellation(
                    kind="train",
                    env_name=meta.env_name,
                    group_id=str(meta.group_id),
                    step=meta.step,
                    count=0,
                    reason="shutdown",
                )
            cancelled_by_group[meta.group_id].count += 1
        if train_tasks:
            await self._cancel_claimed(train_tasks)
        return [cancellation for cancellation in cancelled_by_group.values() if cancellation.count]

    async def cancel_eval_step(self, step: int) -> int:
        """Cancel queued and active eval groups for a superseded checkpoint.

        Scheduling remains paused until ``on_new_version`` runs after the
        replacement weights are live.
        """
        if self.eval_source is None or self.eval_envs is None:
            return 0

        self.policy_update_pending = True
        async with self.scheduling_lock:
            queued = self.eval_source.cancel_step(step)
            group_ids = [gid for gid, group in self.groups.items() if group.kind == "eval" and group.step == step]

        cancelled = 0
        for group_id in group_ids:
            cancelled += await self.drop_group(group_id, reason="superseded")

        for request in queued:
            count = (
                request.rollouts
                if request.rollouts is not None
                else self.eval_envs.get(request.env_name).config.group_size
            )
            cancelled += count
            self.metrics.record_cancellation(kind="eval", env_name=request.env_name, n=count)
            await self.emit(
                GroupCancellation(
                    kind="eval",
                    env_name=request.env_name,
                    group_id=request.group_id or str(uuid.uuid4()),
                    step=request.step,
                    count=count,
                    reason="superseded",
                )
            )
        return cancelled

    async def cancel_eval_env_step(self, env_name: str, step: int, *, reason: CancelReason = "early_stop") -> int:
        """Cancel queued and active eval groups for a single ``(env_name, step)`` epoch
        without pausing other environments."""
        if self.eval_source is None or self.eval_envs is None:
            return 0

        cancellations: list[GroupCancellation] = []
        claimed_tasks: list[asyncio.Task] = []
        async with self.scheduling_lock:
            queued = self.eval_source.cancel_env_step(env_name, step)
            group_ids = {
                gid
                for gid, group in self.groups.items()
                if group.kind == "eval" and group.env_name == env_name and group.step == step
            }
            group_ids.update(
                meta.group_id
                for meta in self.inflight.values()
                if meta.kind == "eval" and meta.env_name == env_name and meta.step == step
            )
            for gid in group_ids:
                cancellation, claimed = self._claim_group(gid, reason=reason)
                if cancellation is not None:
                    cancellations.append(cancellation)
                claimed_tasks.extend(claimed)

        for request in queued:
            count = (
                request.rollouts
                if request.rollouts is not None
                else self.eval_envs.get(request.env_name).config.group_size
            )
            self.metrics.record_cancellation(kind="eval", env_name=request.env_name, n=count)
            cancellations.append(
                GroupCancellation(
                    kind="eval",
                    env_name=request.env_name,
                    group_id=request.group_id or str(uuid.uuid4()),
                    step=request.step,
                    count=count,
                    reason=reason,
                )
            )

        if claimed_tasks:
            await self._cancel_claimed(claimed_tasks)
        for cancellation in cancellations:
            await self.emit(cancellation)
        return sum(cancellation.count for cancellation in cancellations)

    async def drop_eval_group(self, group_id: str, *, reason: CancelReason = "pass_at_k_early_stop") -> int:
        """Cancel any remaining queued, unscheduled, or in-flight rollouts for one eval group."""
        if self.eval_envs is None:
            return 0

        cancellations: list[GroupCancellation] = []
        claimed_tasks: list[asyncio.Task] = []
        gid = uuid.UUID(group_id)
        async with self.scheduling_lock:
            queued = self.eval_source.cancel_group(group_id) if self.eval_source is not None else []
            cancellation, claimed = self._claim_group(gid, reason=reason)
            if cancellation is not None:
                cancellations.append(cancellation)
            claimed_tasks.extend(claimed)

        for request in queued:
            count = (
                request.rollouts
                if request.rollouts is not None
                else self.eval_envs.get(request.env_name).config.group_size
            )
            self.metrics.record_cancellation(kind="eval", env_name=request.env_name, n=count)
            cancellations.append(
                GroupCancellation(
                    kind="eval",
                    env_name=request.env_name,
                    group_id=group_id,
                    step=request.step,
                    count=count,
                    reason=reason,
                )
            )

        if claimed_tasks:
            await self._cancel_claimed(claimed_tasks)
        for cancellation in cancellations:
            await self.emit(cancellation)
        return sum(cancellation.count for cancellation in cancellations)

    # ── metrics ────────────────────────────────────────────────────────────

    def gauges(self) -> dict[str, float]:
        """Instantaneous, read-only gauges sampled by the periodic logger."""
        gauges = {
            "dispatcher/inflight/train": float(self.inflight_train_count),
            "dispatcher/inflight/eval": float(self.inflight_eval_count),
            "dispatcher/held_permits": float(self.held_permits),
            "dispatcher/trainer_target": self.trainer_target or 0.0,
            "dispatcher/queued/eval": float(self.queued_eval_examples),
            "dispatcher/mode": float(self.mode == DispatcherMode.PREFER_EVAL),
        }
        if isinstance(self.out_q, _EvalQueue):
            gauges.update(
                {
                    "dispatcher/results/queued": float(self.out_q.qsize()),
                    "dispatcher/results/record_bytes": float(self.out_q.record_bytes),
                    "dispatcher/results/put_wait_s": self.out_q.put_wait_s,
                }
            )
        return gauges
