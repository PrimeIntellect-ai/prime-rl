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
import json
import os
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import verifiers.v1 as vf

from prime_rl import monitors
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.control.server import serve
from prime_rl.env.heads import EpisodeHead, episode_head, recorded_head
from prime_rl.eval import resume
from prime_rl.eval.control import create_app
from prime_rl.eval.gatekeeper import BaselineLoader, PairedGatekeeper, TaskBaseline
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
    eval_work,
    intercept_vf_logging,
    set_default_executor,
    trim_process_memory,
)
from prime_rl.utils.async_utils import safe_cancel
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import get_file_monitor_dir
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


def load_champion_baselines(baseline_dir: Path, env_names: Sequence[str]) -> dict[str, dict[str, TaskBaseline]]:
    """Load per-env Champion baselines from ``baseline_dir``, matching by env name.

    Falls back to the sole baseline env only when both the baseline and current run
    have a single environment (e.g. an env renamed across runs); never merges across
    multiple environments.
    """
    by_env = BaselineLoader.load_by_env(baseline_dir)
    if len(by_env) == 1 and len(env_names) == 1:
        sole = next(iter(by_env.values()))
        return {env_names[0]: by_env.get(env_names[0], sole)}
    return {env_name: by_env.get(env_name, {}) for env_name in env_names}


class EvalRunner:
    def __init__(self, config: EvalConfig | SFTOnlineEvalConfig, *, run_dir: Path, run_name: str | None) -> None:
        self.config = config
        self.early_stop = config.early_stop
        self.run_dir = run_dir
        self.run_name = run_name
        self.defer_workers = isinstance(config, EvalConfig) and config.resume is not None
        intercept_vf_logging(logger="verifiers.v1", level=config.log.level)

        self.eval_triggered_at: dict[tuple[str, int], float] = {}
        self.champion_baselines: dict[str, dict[str, TaskBaseline]] = {}
        self.dispatcher_task: asyncio.Task | None = None
        self.control_task: asyncio.Task | None = None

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
        self.clients = InferenceClient(config.client, model_name=config.model)
        self.admin_plane = AdminPlane(config.client, roles=config.inference_metrics_roles)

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
            self.eval_envs, intervals=intervals, skip_first_step=skip_first_step, is_resumed=is_resumed
        )
        self.eval_sink = EvalSink(eval_envs=self.eval_envs, early_stop=config.early_stop)
        if isinstance(config, EvalConfig) and config.early_stop is not None and config.early_stop.method != "none":
            if config.early_stop.baseline_dir is not None:
                self.champion_baselines = await asyncio.to_thread(
                    load_champion_baselines, config.early_stop.baseline_dir, self.eval_envs.names
                )
                for env_name in self.eval_envs.names:
                    n_base = len(self.champion_baselines.get(env_name, {}))
                    if n_base == 0:
                        get_logger().warning(
                            f"Early-stop baseline at {config.early_stop.baseline_dir} had 0 matching tasks for "
                            f"{env_name} - sequential early stopping disabled for this env"
                        )
                    else:
                        get_logger().info(
                            f"Loaded {n_base} Champion baseline task(s) for {env_name} "
                            f"from {config.early_stop.baseline_dir} (method={config.early_stop.method})"
                        )
            else:
                get_logger().warning(
                    f"early_stop.method={config.early_stop.method!r} set without baseline_dir in standalone eval "
                    "- sequential early stopping disabled"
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
            self.admin_plane.clients,
            roles=config.inference_metrics_roles,
            on_load=self.concurrency.observe,
        )
        # A pinned cap needs no load signal. Its first scrape can run in the background
        # without waiting through the probe retries on endpoints with no /metrics.
        if (
            config.concurrency.min_inflight != config.concurrency.max_inflight
            and not await self.inference_metrics.probe()
        ):
            urls = ", ".join(str(client.base_url) for client in self.admin_plane.clients)
            raise ValueError(
                f"No engine metrics at {urls} - adaptive concurrency has no load signal. "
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
    def _restore_batches(restored: list[vf.Episode | resume.ArchivedEpisode]) -> Iterator[list[EpisodeHead]]:
        # Amortize thread handoffs and monitor writes for small traces.
        # A large or unsized record ends the batch.
        batch = []
        size = 0
        for episode, length in resume.restored_episodes(restored):
            batch.append(restored_head(episode))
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

    def _spawn_sink_actions(self, pending: set[str], cancel_tasks: set[asyncio.Task[int]]) -> None:
        """Launch non-blocking cancellation tasks requested by ``EvalSink``."""
        for done_task in [task for task in cancel_tasks if task.done()]:
            cancel_tasks.discard(done_task)
            done_task.result()

        for group_id in self.eval_sink.drain_pass_at_k_cancellations():
            task = asyncio.create_task(
                self.dispatcher.drop_eval_group(group_id, reason="pass_at_k_early_stop"),
                name=f"pass-at-k-cancel-{group_id[:8]}",
            )
            cancel_tasks.add(task)

        for env_name, stop_step, _result in self.eval_sink.drain_early_stops():
            if env_name not in pending:
                continue
            task = asyncio.create_task(
                self.dispatcher.cancel_eval_env_step(env_name, stop_step, reason="early_stop"),
                name=f"early-stop-{env_name}-step-{stop_step}",
            )
            cancel_tasks.add(task)

    async def run_epoch(
        self,
        fired: list[str],
        step: int,
        *,
        restored: Sequence[vf.Episode | resume.ArchivedEpisode] = (),
        superseding_step: Callable[[], int | None] | None = None,
        champion_baselines: Mapping[str, Mapping[str, TaskBaseline]] | None = None,
    ) -> list[EvalBatch]:
        """Run the epoch ``EvalSource.trigger`` queued for ``step`` in the fired envs and
        finalize each env's batch as it completes. ``restored`` episodes of this epoch
        rejoin in plan order alongside new arrivals. When ``superseding_step`` returns
        a newer checkpoint, the unfinished episodes of this epoch are cancelled so the
        caller can move on to it."""
        if self.early_stop is not None:
            baselines = champion_baselines if champion_baselines is not None else self.champion_baselines
            for env_name in fired:
                planned_groups = self.eval_source.planned_groups.get((env_name, step), [])
                if not planned_groups:
                    continue
                gatekeeper: PairedGatekeeper | None = None
                if self.early_stop.method != "none" and (champ := baselines.get(env_name)):
                    use_pass_at_k = self.early_stop.pass_at_k_early_stop and self.eval_sink.group_size_for(env_name) > 1
                    gatekeeper = PairedGatekeeper(
                        self.early_stop,
                        champ,
                        population_size=len(planned_groups),
                        use_pass_at_k_score=use_pass_at_k,
                    )
                self.eval_sink.register_epoch(env_name, step, planned_groups=planned_groups, gatekeeper=gatekeeper)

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
        cancel_tasks: set[asyncio.Task[int]] = set()
        finalized_batches: list[EvalBatch] = []
        newer_step: int | None = None

        while pending:
            if (
                cancellation_task is None
                and superseding_step is not None
                and (newer_step := superseding_step()) is not None
            ):
                get_logger().warning(
                    f"Checkpoint {newer_step} is ready - cancelling unfinished eval episodes for step {step}"
                )
                self.eval_sink.disable_early_stop_for_step(step)
                cancellation_task = asyncio.create_task(
                    self.dispatcher.cancel_eval_step(step), name=f"cancel-eval-step-{step}"
                )

            # Bound both sides during partial replay. The same consumer handles
            # fresh results, failures and cancellations without waiting on an empty queue.
            if pages is not None and (not arrivals or self.dispatcher.out_q.empty()):
                page = await asyncio.to_thread(next, pages, None)
                if page is None:
                    pages = None
                else:
                    # Write the page once, then account for each episode in order.
                    await log_arrival(page, "eval", step)
                    page.reverse()
                    while page:
                        if (eval_batch := self.eval_sink.add(page.pop())) is not None:
                            await self.finalize_eval_batch(eval_batch)
                            finalized_batches.append(eval_batch)
                            pending.discard(eval_batch.env_name)
                        self._spawn_sink_actions(pending, cancel_tasks)
                    arrivals = min(32, self.dispatcher.out_q.qsize())
                    if not arrivals or not pending:
                        continue
            if pages is not None:
                arrivals -= 1

            try:
                if superseding_step is not None:
                    item = await asyncio.wait_for(self.dispatcher.out_q.get(), timeout=POLL_INTERVAL_S)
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
            await self.land_ready(batch, step, pending, cancel_tasks=cancel_tasks, finalized=finalized_batches)
            del batch, item

        if cancel_tasks:
            await asyncio.gather(*cancel_tasks)

        if cancellation_task is not None:
            cancelled = await cancellation_task
            get_logger().warning(
                f"Cancelled {cancelled} unfinished eval episodes for step {step}; advancing to checkpoint {newer_step}"
            )

        for env_name in fired:
            self.eval_source.planned_groups.pop((env_name, step), None)

        return finalized_batches

    async def land(self, episode: EpisodeHead, pending: set[str]) -> None:
        await self.land_ready([episode], eval_work(episode).step, pending)

    async def land_ready(
        self,
        items: list[DispatchResult],
        step: int,
        pending: set[str],
        *,
        cancel_tasks: set[asyncio.Task[int]] | None = None,
        finalized: list[EvalBatch] | None = None,
    ) -> None:
        """Log the ready records together, then account for each result in queue order."""
        await log_arrival([item for item in items if isinstance(item, EpisodeHead)], "eval", step)
        for item in items:
            if isinstance(item, GroupCancellation):
                eval_batch = self.eval_sink.cancel(item)
            elif isinstance(item, DispatchFailure):
                eval_batch = self.eval_sink.fail(item)
            else:
                eval_batch = self.eval_sink.add(item)
            if eval_batch is not None:
                await self.finalize_eval_batch(eval_batch)
                if finalized is not None:
                    finalized.append(eval_batch)
                pending.discard(eval_batch.env_name)
            if cancel_tasks is not None:
                self._spawn_sink_actions(pending, cancel_tasks)

    def _write_promotion_marker(self, batch: EvalBatch) -> Path:
        directory = get_file_monitor_dir(self.run_dir)
        directory.mkdir(parents=True, exist_ok=True)
        marker_path = directory / "promotion.json"
        existing: dict[str, Any] = {}
        if marker_path.is_file():
            existing = json.loads(marker_path.read_text())
        existing[batch.env_name] = {
            "env_name": batch.env_name,
            "step": batch.step,
            "method": self.early_stop.method if self.early_stop is not None else "none",
            "promoted": True,
            "paired_delta": batch.paired_delta,
            "paired_se": batch.paired_se,
            "tasks_evaluated": batch.tasks_evaluated,
            "tasks_total": batch.tasks_total,
            "baseline_dir": str(self.early_stop.baseline_dir)
            if self.early_stop is not None and self.early_stop.baseline_dir is not None
            else None,
        }
        marker_path.write_text(json.dumps(existing, indent=2) + "\n")
        return marker_path

    async def finalize_eval_batch(self, batch: EvalBatch) -> None:
        """Persist + log one completed eval epoch through the monitors, mirroring the
        orchestrator: effective trace annotations plus the ``eval/{env}/...`` metric dict.
        Aggregation runs in worker threads."""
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
            if self.early_stop is not None and (
                batch.early_stopped or batch.paired_delta is not None or batch.tasks_total is not None
            ):
                prefix = f"eval/{batch.env_name}/early_stop"
                metrics[f"{prefix}/stopped"] = 1.0 if batch.early_stopped else 0.0
                metrics[f"{prefix}/promoted"] = 1.0 if batch.promoted else 0.0
                if batch.paired_delta is not None:
                    metrics[f"{prefix}/paired_delta"] = float(batch.paired_delta)
                if batch.paired_se is not None:
                    metrics[f"{prefix}/paired_se"] = float(batch.paired_se)
                if batch.tasks_evaluated is not None:
                    metrics[f"{prefix}/tasks_evaluated"] = float(batch.tasks_evaluated)
                if batch.tasks_total is not None:
                    metrics[f"{prefix}/tasks_total"] = float(batch.tasks_total)
            metrics["step"] = float(batch.step)
            return metrics

        await monitors.log(await asyncio.to_thread(epoch_metrics), step=batch.step)

        if isinstance(self.config, EvalConfig) and batch.promoted:
            marker_path = await asyncio.to_thread(self._write_promotion_marker, batch)
            get_logger().success(
                f"Promoted {batch.env_name} (Step {batch.step}) over Champion baseline "
                f"(delta={batch.paired_delta:+.4f}, tasks={batch.tasks_evaluated}/{batch.tasks_total}) "
                f"- wrote promotion marker to {marker_path}"
            )

        triggered_at = self.eval_triggered_at.pop((batch.env_name, batch.step), None)
        elapsed = (time.perf_counter() - triggered_at) if triggered_at is not None else 0.0
        await asyncio.to_thread(self.log_eval_batch, batch, elapsed=elapsed)
        await asyncio.to_thread(trim_process_memory)

    def log_eval_batch(self, batch: EvalBatch, *, elapsed: float) -> None:
        acc = batch.accumulator
        s = acc.summary_means()
        if batch.early_stopped:
            delta_str = (
                f"{batch.paired_delta:+.4f} +/- {batch.paired_se:.4f}"
                if batch.paired_delta is not None and batch.paired_se is not None
                else "n/a"
            )
            tasks_str = (
                f"{batch.tasks_evaluated}/{batch.tasks_total}"
                if batch.tasks_evaluated is not None and batch.tasks_total is not None
                else f"{acc.num_episodes}/{acc.total_attempts}"
            )
            get_logger().info(
                f"Early-stopped {batch.env_name} (Step {batch.step}) | "
                f"{format_time(elapsed):>7} | Reason {batch.stop_reason} | "
                f"Delta {delta_str} | Tasks {tasks_str} | Reward {s['reward']:.4f} | "
                f"Completed {acc.num_episodes}/{acc.total_attempts} | Cancelled {acc.cancelled}/{acc.total_attempts}"
            )
            return
        if acc.cancelled - acc.pass_at_k_cancelled > 0:
            get_logger().warning(
                f"Partially evaluated {batch.env_name} (Step {batch.step}) | "
                f"{format_time(elapsed):>7} | Reward {s['reward']:.4f} | "
                f"Error {s['error']:.1%} | "
                f"Completed {acc.num_episodes}/{acc.total_attempts} | Cancelled {acc.cancelled}/{acc.total_attempts}"
            )
            return
        suffix = ""
        if batch.promoted and batch.paired_delta is not None:
            suffix += f" | Promoted (delta={batch.paired_delta:+.4f})"
        if acc.pass_at_k_cancelled:
            suffix += f" | pass@k skipped {acc.pass_at_k_cancelled}/{acc.total_attempts}"
        get_logger().success(
            f"Evaluated {batch.env_name} (Step {batch.step}) | "
            f"{format_time(elapsed):>7} | Reward {s['reward']:.4f} | "
            f"Turns {s['turns']:.1f} | Branches {s['branches']:.1f} | "
            f"Error {s['error']:.1%} | Truncation {s['truncation']:.1%} | "
            f"Timeout {s['timeout']:.1%}{suffix}"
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
