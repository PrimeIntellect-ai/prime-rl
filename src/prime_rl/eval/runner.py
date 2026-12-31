"""EvalRunner: the eval engine shared by ``eval`` (one epoch against the served weights)
and ``online-eval`` (an epoch per weight broadcast).

Scheduling reuses the orchestrator pipeline unchanged: an eval-only ``Dispatcher``
admits episodes under the adaptive ``ConcurrencyController``, fed by the
``InferenceMetricsCollector``'s ``/metrics`` polls. Eval episodes are version-pinned
measurements and are never cancelled on load - a controller cut only blocks admission
until the pool drains.

Env worker pools belong to the launcher (``eval``, ``sft``), like the orchestrator's belong to
``rl``: a source without an explicit ``serve.address`` is reached at its pool's port on each
host of the pool in ``PRL_HOSTS``; one with an address is reached directly."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import verifiers.v1 as vf

from prime_rl import monitors
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.control.server import serve
from prime_rl.env.heads import EpisodeHead, episode_head, recorded_head
from prime_rl.eval import resume
from prime_rl.eval.control import create_app
from prime_rl.eval.straggler import StragglerWatchdog
from prime_rl.orchestrator import live
from prime_rl.orchestrator.annotations import log_arrival, stamp_effective_traces
from prime_rl.orchestrator.clients import AdminPlane, InferenceClient
from prime_rl.orchestrator.concurrency import ConcurrencyController
from prime_rl.orchestrator.dispatcher import Dispatcher, DispatcherMode
from prime_rl.orchestrator.envs import EvalEnvs, env_worker_pool_addresses
from prime_rl.orchestrator.eval_sink import EvalSink
from prime_rl.orchestrator.eval_source import EvalSource
from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector
from prime_rl.orchestrator.periodic_logger import PeriodicLogger
from prime_rl.orchestrator.types import DispatchFailure, DispatchResult, EvalBatch, GroupCancellation, Policy
from prime_rl.orchestrator.utils import (
    episode_env_name,
    eval_work,
    intercept_vf_logging,
    set_default_executor,
    trim_process_memory,
)
from prime_rl.utils.async_utils import safe_cancel, safe_cancel_all
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.wiring import Wiring

# How often ``run_epoch`` re-checks for a superseding checkpoint while it waits for episodes.
POLL_INTERVAL_S = 2.0


RESULT_BATCH_SIZE = 32
RESULT_BATCH_BYTES = 16 << 20


def drain_ready(first: DispatchResult, queue: asyncio.Queue[DispatchResult]) -> list[DispatchResult]:
    """Batch only results ready now. The record crossing the byte limit stays whole."""
    batch = [first]
    size = first.record_bytes if isinstance(first, EpisodeHead) else 0
    while len(batch) < RESULT_BATCH_SIZE and size < RESULT_BATCH_BYTES and not queue.empty():
        item = queue.get_nowait()
        if isinstance(item, EpisodeHead):
            size += item.record_bytes
        batch.append(item)
    return batch


def restored_head(episode: vf.Episode) -> EpisodeHead:
    """The head of an episode a resumed run restored, holding its record as an env worker
    would return it: only when a monitor persists it, rounded as the file monitor writes."""
    group_id = episode.group.id if episode.group is not None else None
    request = monitors.record_request("eval", group_id)
    if request is None:
        return episode_head(episode)
    return recorded_head(episode, float_decimals=request.float_decimals)


class EvalRunner:
    def __init__(self, config: EvalConfig | SFTOnlineEvalConfig, *, run_dir: Path, run_name: str | None) -> None:
        self.config = config
        self.run_dir = run_dir
        self.run_name = run_name
        self.defer_workers = isinstance(config, EvalConfig) and config.resume is not None
        intercept_vf_logging(logger="verifiers.v1", level=config.log.level)

        self.eval_triggered_at: dict[tuple[str, int], float] = {}
        self.dispatcher_task: asyncio.Task | None = None
        self.control_task: asyncio.Task | None = None
        self.straggler_watchdog: StragglerWatchdog | None = (
            StragglerWatchdog(config.straggler_cap) if config.straggler_cap.enabled else None
        )

        # Assigned in setup(); None-initialized so stop() can tear down a
        # partially completed setup with plain attribute checks.
        self.clients: InferenceClient | None = None
        self.admin_plane: AdminPlane | None = None
        self.dispatcher: Dispatcher | None = None
        self.inference_metrics: InferenceMetricsCollector | None = None
        self.periodic_logger: PeriodicLogger | None = None
        self.heart: Heartbeat | None = None

    async def setup(self, *, skip_first_step: bool = False, is_resumed: bool = False) -> None:
        config = self.config
        set_default_executor()

        # The heartbeat is beaten only by landed episodes — the first episode is its
        # first beat. No startup ping on purpose: the run-start to first-episode gap
        # (pool boot, env worker pools, the first episode's full duration) would otherwise
        # sit inside the ping stream as an abnormally long silence and flip a healthy
        # run stale. Until then the heartbeat has simply never been pinged.
        if config.heartbeat is not None:
            self.heart = Heartbeat(config.heartbeat)

        # The launcher-set $PRL_RUN_ID is the run identity; standalone runs mint a local one.
        self.run_id = os.environ.get("PRL_RUN_ID") or uuid.uuid4().hex

        get_logger().info(f"Initializing inference pool (base_url={config.client.base_url}, model={config.model})")
        self.clients = InferenceClient(
            config.client, model_name=config.model, release_sessions=isinstance(config, SFTOnlineEvalConfig)
        )
        self.admin_plane = AdminPlane(config.client)

        get_logger().info("Loading eval environment(s)")
        self.eval_envs = EvalEnvs(
            config.source,
            env_worker_pool_addresses(config.env_addresses, config.env_worker_pool_ports, Wiring.from_env()),
            owner=config.env_worker_pool_owner,
        )
        if self.defer_workers:
            for env in self.eval_envs:
                env.defer_worker = True
        await self.eval_envs.start()
        get_logger().info(f"Eval environment(s) ready ({', '.join(self.eval_envs.names)})")

        if not self.defer_workers:
            get_logger().info("Waiting for inference pool to be ready")
            await self.admin_plane.wait_for_ready(config.model)
            get_logger().info("Inference pool ready")

        intervals = config.intervals if isinstance(config, SFTOnlineEvalConfig) else None
        self.eval_source = EvalSource(
            self.eval_envs,
            intervals=intervals,
            skip_first_step=skip_first_step,
            is_resumed=is_resumed,
            track_occurrences=isinstance(config, EvalConfig) and config.straggler_cap.enabled,
        )
        self.eval_sink = EvalSink(
            eval_envs=self.eval_envs,
            straggler_cap_enabled=config.straggler_cap.enabled,
        )
        self.policy = Policy(version=0, model_name=config.model)

        # Pessimistic per-episode token cost for the controller's starting cap,
        # only used when the engine doesn't report its max context length.
        fallback_cost = max((source.sampling.max_tokens or 0) for source in config.source) or 8192
        self.concurrency = ConcurrencyController(config.concurrency, fallback_cost=fallback_cost)
        self.dispatcher = Dispatcher(
            train_envs=None,
            eval_envs=self.eval_envs,
            train_source=None,
            eval_source=self.eval_source,
            policy_clients=self.clients,
            policy=self.policy,
            policy_weights_change=isinstance(config, SFTOnlineEvalConfig),
            progress=None,
            initial_max_inflight=self.concurrency.max_inflight,
            max_inflight_ceiling=config.concurrency.max_inflight,
            dispatch_per_minute=config.dispatch_per_minute,
            run_id=self.run_id,
            run_name=self.run_name,
            on_episode_complete=self.concurrency.record_episode,
            on_call=self.concurrency.record_call,
            on_pause=self.concurrency.pause,
            on_resume=self.concurrency.resume,
        )
        # No ``on_overload``: eval episodes are measurements and are never
        # cancelled — a cut only blocks admission until the pool drains.
        self.concurrency.bind(
            set_limit=self.dispatcher.set_limit,
            get_inflight=lambda: self.dispatcher.current_inflight,
        )
        if not self.defer_workers:
            await self._start_metrics()

        self._setup_periodic_logger()

    async def connect_for_resume(self, needed: set[str]) -> None:
        """A replay with no work left can run entirely from the recorded traces."""
        if not needed:
            return
        await asyncio.gather(self.eval_envs.connect_loaded(needed), self.admin_plane.wait_for_ready(self.config.model))
        await self._start_metrics()

    async def _start_metrics(self) -> None:
        config = self.config
        # The collector always polls — it feeds the concurrency controller;
        # metrics fan out to every registered monitor.
        self.inference_metrics = InferenceMetricsCollector(
            self.admin_plane,
            on_load=self.concurrency.observe,
        )
        # A pinned cap needs no load signal. Its first scrape can run in the background
        # without waiting through the probe retries on endpoints with no /metrics.
        if (
            config.concurrency.min_inflight != config.concurrency.max_inflight
            and not await self.inference_metrics.probe()
        ):
            raise ValueError(
                f"No engine metrics at {self.admin_plane.client.base_url} - adaptive concurrency has no load signal. "
                "The endpoint does not expose vLLM /metrics (e.g. an external inference API); "
                "pin the concurrency with `-c N` (concurrency.min_inflight = max_inflight = N)."
            )
        await self.inference_metrics.start()

    def _setup_periodic_logger(self) -> None:
        config = self.config
        self.periodic_logger = PeriodicLogger(
            name="Eval",
            collect=self.collect_pipeline_view,
            interval=config.log.interval,
        )

    @staticmethod
    def _restore_batches(restored: list[resume.SavedEpisode]) -> Iterator[list[DispatchResult]]:
        durations = {
            (entry.env.name or entry.env.id, entry.id): entry.elapsed_s
            for entry in restored
            if isinstance(entry, resume.ArchivedEpisode) and entry.elapsed_s is not None
        }
        # Amortize thread handoffs and monitor writes for small traces.
        # A large or unsized record ends the batch.
        batch = []
        size = 0
        for episode, length in resume.restored_episodes(restored):
            if isinstance(episode, GroupCancellation):
                batch.append(episode)
            else:
                head = restored_head(episode)
                head._elapsed_s = durations.get((episode.env.name or episode.env.id, episode.id))
                batch.append(head)
            size += length or 0
            if length is None or size >= 1 << 20 or len(batch) == 32:
                yield batch
                batch = []
                size = 0
        if batch:
            yield batch

    async def start(self) -> None:
        self.dispatcher_task = asyncio.create_task(self.dispatcher.start(), name="dispatcher")
        if self.config.control is not None:
            app = create_app(self.concurrency)
            self.control_task = asyncio.create_task(serve(app, self.config.control), name="control")
        await self.periodic_logger.start()

    async def run_epoch(
        self,
        fired: list[str],
        step: int,
        *,
        restored: Sequence[resume.SavedEpisode] = (),
        superseding_step: Callable[[], int | None] | None = None,
    ) -> None:
        """Run the epoch ``EvalSource.trigger`` queued for ``step`` in the fired envs and
        finalize each env's batch as it completes. ``restored`` episodes of this epoch
        rejoin in plan order alongside new arrivals. When ``superseding_step`` returns
        a newer checkpoint, the unfinished episodes of this epoch are cancelled so the
        caller can move on to it."""
        for env_name in fired:
            await monitors.log_eval_plan(env_name, step, self.eval_sink.batch_size_for(env_name))

        now = time.perf_counter()
        for env_name in fired:
            self.eval_triggered_at[(env_name, step)] = now
        total_rollouts = sum(
            request.rollouts or 0
            for request in self.eval_source.queue
            if request.step == step and request.env_name in fired
        )
        restored_part = f", {len(restored)} restored" if restored else ""
        get_logger().info(
            f"Starting evals in {', '.join(fired)} at step {step} ({total_rollouts} total rollouts{restored_part})"
        )
        self.dispatcher.switch_mode(DispatcherMode.PREFER_EVAL, reason=f"eval was triggered at step {step}")

        pending = {env_name for env_name in fired if self.eval_sink.batch_size_for(env_name) > 0}
        pages = self._restore_batches(restored if isinstance(restored, list) else list(restored)) if restored else None
        arrivals = 0
        del restored
        cancellation_task: asyncio.Task[int] | None = None
        newer_step: int | None = None
        straggler_tasks: set[asyncio.Task[bool]] = set()
        capping_tasks: set[asyncio.Task] = set()
        watch_poll = superseding_step is not None or self.straggler_watchdog is not None
        next_watchdog_at = time.monotonic() + POLL_INTERVAL_S

        try:
            while pending:
                for done in [task for task in straggler_tasks if task.done()]:
                    straggler_tasks.discard(done)
                    done.result()

                if (
                    cancellation_task is None
                    and superseding_step is not None
                    and (newer_step := superseding_step()) is not None
                ):
                    get_logger().warning(
                        f"Checkpoint {newer_step} is ready - cancelling unfinished eval episodes for step {step}"
                    )
                    cancellation_task = asyncio.create_task(
                        self.dispatcher.cancel_eval_step(step), name=f"cancel-eval-step-{step}"
                    )

                if (
                    self.straggler_watchdog is not None
                    and cancellation_task is None
                    and pages is None
                    and self.dispatcher.out_q.empty()
                    and (poll_now := time.monotonic()) >= next_watchdog_at
                ):
                    self._check_stragglers(step, capping_tasks, straggler_tasks)
                    next_watchdog_at = poll_now + POLL_INTERVAL_S

                # Bound both sides during partial replay. The same consumer handles
                # fresh results, failures and cancellations without waiting on an empty queue.
                if pages is not None and (not arrivals or self.dispatcher.out_q.empty()):
                    page = await asyncio.to_thread(next, pages, None)
                    if page is None:
                        pages = None
                    else:
                        await self.land_ready(page, step, pending)
                        del page
                        arrivals = min(32, self.dispatcher.out_q.qsize())
                        if not arrivals or not pending:
                            continue
                if pages is not None:
                    arrivals -= 1

                try:
                    if watch_poll:
                        timeout = (
                            max(0.0, min(POLL_INTERVAL_S, next_watchdog_at - time.monotonic()))
                            if self.straggler_watchdog is not None and cancellation_task is None and pages is None
                            else POLL_INTERVAL_S
                        )
                        # An overdue poll must still consume a ready result. wait_for(..., 0)
                        # cancels the get before it can read even a nonempty queue.
                        async with asyncio.timeout(timeout):
                            item = await self.dispatcher.out_q.get()
                    else:
                        item = await self.dispatcher.out_q.get()
                except asyncio.TimeoutError:
                    if cancellation_task is not None and cancellation_task.done():
                        cancellation_task.result()
                    continue

                batch = drain_ready(item, self.dispatcher.out_q)
                if self.heart is not None:
                    for result in batch:
                        if isinstance(result, EpisodeHead):
                            self.heart.beat()
                await self.land_ready(batch, step, pending)
                del batch, item

                if (
                    pending
                    and self.straggler_watchdog is not None
                    and cancellation_task is None
                    and pages is None
                    and self.dispatcher.out_q.empty()
                    and (poll_now := time.monotonic()) >= next_watchdog_at
                ):
                    self._check_stragglers(step, capping_tasks, straggler_tasks)
                    next_watchdog_at = poll_now + POLL_INTERVAL_S
        except BaseException:
            if straggler_tasks:
                await safe_cancel_all(list(straggler_tasks))
            raise

        if straggler_tasks:
            await asyncio.gather(*straggler_tasks)

        if cancellation_task is not None:
            cancelled = await cancellation_task
            get_logger().warning(
                f"Cancelled {cancelled} unfinished eval episodes for step {step}; advancing to checkpoint {newer_step}"
            )

    def _check_stragglers(
        self,
        step: int,
        capping_tasks: set[asyncio.Task],
        straggler_tasks: set[asyncio.Task[bool]],
    ) -> None:
        """Check in-flight eval rollouts against their causal duration caps and cancel stragglers."""
        if self.straggler_watchdog is None or self.dispatcher is None:
            return
        exceeded = self.straggler_watchdog.check_inflight(
            list(self.dispatcher.inflight.items()),
            step=step,
            now=time.monotonic(),
        )
        for task, meta, decision in exceeded:
            if task in capping_tasks:
                continue
            capping_tasks.add(task)
            get_logger().info(
                f"Capping straggler eval rollout | env={meta.env_name} step={meta.step} "
                f"task={meta.task.key} group={str(meta.group_id)[:8]} "
                f"elapsed={decision.elapsed_s:.1f}s cap={decision.threshold_s:.1f}s ({decision.source})"
            )
            cancel_task = asyncio.create_task(
                self.dispatcher.cancel_episode(
                    task,
                    reason="capped_early",
                    cap_threshold_s=decision.threshold_s,
                    elapsed_s=decision.elapsed_s,
                ),
                name=f"cap-straggler-{meta.dispatch_id[:8]}",
            )
            straggler_tasks.add(cancel_task)
            cancel_task.add_done_callback(lambda _done, ep_task=task: capping_tasks.discard(ep_task))

    async def land(self, episode: EpisodeHead, pending: set[str]) -> None:
        await self.land_ready([episode], eval_work(episode).step, pending)

    async def land_ready(self, items: list[DispatchResult], step: int, pending: set[str]) -> None:
        """Log the ready records together, then account for each result in queue order."""
        if self.straggler_watchdog is not None and isinstance(self.config, EvalConfig):
            records = []
            for item in items:
                if isinstance(item, EpisodeHead):
                    occurrence = self.eval_source.occurrences.get(item.group.id) if item.group is not None else None
                    records.append(
                        resume.WatchdogRecord(
                            episode_env_name(item), item.id, occurrence=occurrence, elapsed_s=item._elapsed_s
                        )
                    )
                elif isinstance(item, GroupCancellation) and item.reason == "capped_early":
                    if item.dispatch_id is None or item.task_hash is None:
                        raise ValueError("Capped rollout has no dispatch identity or task hash")
                    records.append(
                        resume.WatchdogRecord(
                            item.env_name,
                            f"cap:{item.dispatch_id}",
                            occurrence=self.eval_source.occurrences.get(item.group_id),
                            cap=item,
                        )
                    )
            if records:
                await asyncio.to_thread(resume.save_watchdog, self.run_dir, records)
        await log_arrival([item for item in items if isinstance(item, EpisodeHead)], "eval", step)
        for item in items:
            if isinstance(item, GroupCancellation):
                eval_batch = self.eval_sink.cancel(item)
            elif isinstance(item, DispatchFailure):
                eval_batch = self.eval_sink.fail(item)
            else:
                if self.straggler_watchdog is not None:
                    self.straggler_watchdog.observe_episode(
                        item,
                        env_name=episode_env_name(item),
                        step=eval_work(item).step,
                    )
                eval_batch = self.eval_sink.add(item)
            if eval_batch is not None:
                await self.finalize_eval_batch(eval_batch)
                pending.discard(eval_batch.env_name)

    async def finalize_eval_batch(self, batch: EvalBatch) -> None:
        """Persist + log one completed eval epoch through the monitors, mirroring the
        orchestrator: effective trace annotations plus the ``eval/{env}/...`` metric dict.
        Aggregation runs in worker threads."""
        if self.straggler_watchdog is not None:
            self.straggler_watchdog.clear_epoch(batch.env_name, batch.step)
        acc = batch.accumulator
        if acc.total_attempts == 0:
            get_logger().warning(f"Eval @ step={batch.step} env={batch.env_name}: no attempts returned, skipping log")
            return

        if acc.effective_trace_ids:
            await monitors.log_annotations(stamp_effective_traces(acc.effective_trace_ids, batch.step))
        await monitors.log_eval_epoch(batch.env_name, batch.step, acc.prime_summary())

        def epoch_metrics() -> dict[str, float]:
            metrics = acc.to_wandb()
            metrics[f"eval/{batch.env_name}/policy_version"] = float(batch.step)
            metrics["step"] = float(batch.step)
            return metrics

        await monitors.log(await asyncio.to_thread(epoch_metrics), step=batch.step)

        triggered_at = self.eval_triggered_at.pop((batch.env_name, batch.step), None)
        elapsed = (time.perf_counter() - triggered_at) if triggered_at is not None else 0.0
        await asyncio.to_thread(self.log_eval_batch, batch, elapsed=elapsed)
        await asyncio.to_thread(trim_process_memory)

    def log_eval_batch(self, batch: EvalBatch, *, elapsed: float) -> None:
        acc = batch.accumulator
        s = acc.summary_means()
        straggler_part = ""
        if acc.has_straggler_metrics:
            hybrid_part = f" | Hybrid {s['reward_hybrid']:.4f}" if "reward_hybrid" in s else ""
            straggler_part = (
                f"{hybrid_part} | Capped {acc.capped_early}/{acc.total_attempts} ({s['straggler_capped_rate']:.1%})"
            )
        if acc.cancelled:
            get_logger().warning(
                f"Partially evaluated {batch.env_name} (Step {batch.step}) | "
                f"{format_time(elapsed):>7} | Reward {s['reward']:.4f} | "
                f"Error {s['error']:.1%} | "
                f"Completed {acc.num_episodes}/{acc.total_attempts} | Cancelled {acc.cancelled}/{acc.total_attempts}"
                f"{straggler_part}"
            )
            return
        get_logger().success(
            f"Evaluated {batch.env_name} (Step {batch.step}) | "
            f"{format_time(elapsed):>7} | Reward {s['reward']:.4f} | "
            f"Turns {s['turns']:.1f} | Branches {s['branches']:.1f} | "
            f"Error {s['error']:.1%} | Truncation {s['truncation']:.1%} | "
            f"Timeout {s['timeout']:.1%}{straggler_part}"
        )

    def collect_pipeline_view(self) -> tuple[str, dict[str, float]]:
        """Pipeline view for the ``PeriodicLogger``: per-env epoch progress plus the
        in-flight pool against the controller's current cap."""
        disp_gauges = self.dispatcher.gauges()
        disp_drain = self.dispatcher.metrics.drained(train_envs=set(), eval_envs={env.name for env in self.eval_envs})

        parts = []
        for env_name, _step, arrived, expected in sorted(self.eval_sink.batch_progress()):
            parts.append(f"{env_name} {arrived}/{expected} ({arrived / expected:.1%})" if expected else env_name)
        # The sink only opens a batch when its first result arrives.
        progress_part = " | ".join(parts) if parts else ("Idle" if self.dispatcher.is_idle else "Awaiting results")

        stages = live.stage_counts(self.dispatcher.inflight.values())
        body = (
            f"{progress_part}; {disp_gauges['dispatcher/inflight/eval']:.0f} inflight episodes "
            f"(cap {self.dispatcher.max_inflight}, queued share {self.concurrency.queued_share:.2f})"
            + (f" - {stages}" if stages else "")
        )
        payload = {**disp_gauges, **disp_drain, **self.concurrency.gauges()}
        return body, payload

    async def drain(self) -> None:
        """Stop the background loggers so nothing logs after the monitors finalize."""
        await self.periodic_logger.stop()
        if self.inference_metrics is not None:
            await self.inference_metrics.stop()

    async def stop(self) -> None:
        """Best-effort teardown; tolerates a partially completed ``setup()``."""
        if self.control_task is not None:
            await safe_cancel(self.control_task)
        if self.periodic_logger is not None:
            await self.periodic_logger.stop()
        if self.inference_metrics is not None:
            await self.inference_metrics.stop()
        if self.dispatcher is not None:
            await self.dispatcher.stop()
        if self.clients is not None:
            await self.clients.aclose()
        if self.admin_plane is not None:
            await self.admin_plane.aclose()
