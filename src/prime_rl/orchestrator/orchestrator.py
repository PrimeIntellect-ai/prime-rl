"""Async-pipelined RL orchestrator.

``Orchestrator`` owns the shared state (policy, progress, ckpt, monitor)
and drives the pipeline. Components are single-purpose:

- ``Dispatcher`` schedules environment runs and emits completed episodes.
- ``TrainSink`` ingests train rollouts (score → admission → sample compilation)
  and returns a ``TrainBatch`` when the threshold is met. Completed groups
  contribute scalar metrics to finite rollout windows regardless of admission.
- ``EvalSink`` ingests eval rollouts and returns an ``EvalBatch`` (the full
  returned cohort) on epoch completion.
- ``TrainEpisodes`` / ``EvalEpisodes`` preserve episode boundaries and build per-step metrics.
- ``WeightWatcher`` advances ``Policy`` and notifies observers.
- ``PeriodicLogger`` polls the components on a shared interval for the
  pipeline log, a time-keyed row through the monitors.

Components don't reference the orchestrator. The orchestrator wires them
in ``setup()`` and drives them from ``main_loop()``, the step loop, which is
always in one ``Phase`` of its ``StepLoop`` (``step_loop.py``).
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from pydantic import ValidationError
from verifiers.v1.runtimes import set_base_sandbox_labels

if TYPE_CHECKING:
    from transformers.tokenization_utils import PreTrainedTokenizer

    from prime_rl.env.types import RestoreRef
    from prime_rl.orchestrator.ckpt import CheckpointManager
import prime_rl._compat  # noqa: F401
from prime_rl import monitors
from prime_rl.configs.diff import ConfigChange, diff_config, merge_resumed_config
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.control.controller import Controller, validate_update
from prime_rl.control.server import ControlServer
from prime_rl.control.types import ConfigUpdate, InvalidConfigError, Reconfigurable
from prime_rl.env.sandbox_owners import reap_previous_sandbox_pools
from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.annotations import log_arrival, stamp_batch
from prime_rl.orchestrator.ckpt import (
    ROLLOUTS_DIR,
    build_state,
    carry_restores,
    count_open_work,
    directory_size,
    is_train_result,
    owned_snapshots,
    payload_refs,
    persist_arrays,
    pin_arrays,
    result_env_name,
    setup_ckpt_manager,
    unpin_arrays,
    wait_for_writer,
)
from prime_rl.orchestrator.clients import AdminPlane, InferenceClient, setup_admin_plane
from prime_rl.orchestrator.concurrency import ConcurrencyController
from prime_rl.orchestrator.dispatcher import Dispatcher, DispatcherMode
from prime_rl.orchestrator.draft import DraftLoader
from prime_rl.orchestrator.envs import Env, EvalEnvs, ListedSave, TrainEnvs
from prime_rl.orchestrator.eval_sink import EvalSink
from prime_rl.orchestrator.eval_source import EvalSource
from prime_rl.orchestrator.gc import GarbageCollector
from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector
from prime_rl.orchestrator.metrics import TrainEpisodes, dispatch_failure_metrics
from prime_rl.orchestrator.periodic_logger import PeriodicLogger
from prime_rl.orchestrator.step_loop import Phase, StepLoop
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.trainer_capacity import TrainerCapacity
from prime_rl.orchestrator.types import (
    DispatchFailure,
    DispatchResult,
    EvalBatch,
    GroupCancellation,
    Policy,
    Progress,
    TrainBatch,
)
from prime_rl.orchestrator.utils import (
    eval_work,
    intercept_vf_logging,
    max_rollout_staleness,
    min_fresh_version,
    release_and_trim,
    rollout_staleness,
    set_default_executor,
    trim_process_memory,
)
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.trainer.model import setup_tokenizer
from prime_rl.transports.batch import BatchSender, StepBatch
from prime_rl.transports.weights import WeightReceiver, setup_weight_receiver
from prime_rl.utils.async_utils import EventLoopLagMonitor, EventLoopLagStats, safe_cancel
from prime_rl.utils.config import dump_resolved_config
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import format_time, get_logger, setup_logger
from prime_rl.utils.pathing import (
    get_all_ckpt_steps,
    get_broadcast_dir,
    get_config_dir,
    kept_rl_ckpt_steps,
    resolve_latest_ckpt_step,
    write_resolved_config,
)
from prime_rl.utils.specdec import check_draft_swap, local_draft_dir
from prime_rl.utils.utils import clean_exit

# Wall-clock budget for post-training cleanup; force-exit if graceful
# shutdown wedges (env-worker-pool ZMQ recv, vLLM admin aclose, etc)
SHUTDOWN_TIMEOUT_S = 300

# Maximum shipped batches that inference has not applied the policy for yet. The
# dispatcher is paused via ``update_dispatch_gate`` once this is exceeded; resumed
# when the watcher advances ``policy.version``. Shipping itself is paced by the
# trainer: a batch goes out only once every trainer rank requested it.
TARGET_LAG = 1

# A send that waited at least this long for the trainer's request means the trainer is the bottleneck.
TRAINER_BOUND_WAIT_S = 0.5


@dataclass
class RolloutCheckpoint:
    task: asyncio.Task | None = None
    saves: dict[Env, ListedSave] = field(default_factory=dict)
    closed: asyncio.Event = field(default_factory=asyncio.Event)
    close_requested: bool = False
    max_labeled_version: int | None = None
    limiting: asyncio.Future | None = None
    closing: asyncio.Future | None = None


class Orchestrator:
    # Set in ``__init__``
    config: OrchestratorConfig
    progress: Progress
    policy: Policy
    step_loop: StepLoop
    last_batch_at: float | None
    eval_triggered_at: dict[tuple[str, int], float]
    ckpt_manager: CheckpointManager
    controller: Controller | None
    shipped_state: tuple[int, dict] | None
    component_tasks: list[asyncio.Task]

    # Always set by ``setup()``
    tokenizer: PreTrainedTokenizer
    clients: InferenceClient | None
    admin_plane: AdminPlane | None
    sender: BatchSender | None
    train_envs: TrainEnvs
    train_source: TrainSource
    train_sink: TrainSink
    dispatcher: Dispatcher
    concurrency: ConcurrencyController
    watcher: WeightWatcher
    lag_monitor: EventLoopLagMonitor
    gc: GarbageCollector | None
    periodic_logger: PeriodicLogger
    reconfigurables: list[Reconfigurable]
    """Components that apply live config updates."""

    # Set by ``setup()`` only when relevant config is present
    heart: Heartbeat | None
    inference_metrics: InferenceMetricsCollector | None
    eval_envs: EvalEnvs | None
    eval_sink: EvalSink | None
    eval_source: EvalSource | None
    receiver: WeightReceiver
    resume_step: int | None
    lag_task: asyncio.Task | None

    def __init__(self, config: OrchestratorConfig) -> None:
        write_resolved_config(config.output_dir, config, "orchestrator")
        setup_logger(config.log.level, json_logging=config.log.json_logging)
        # Route the in-process v1 library logging through our handler. The env
        # worker pool runs in a child process and sets up its own at the same level.
        intercept_vf_logging(logger="verifiers.v1", level=config.log.level)
        get_logger().info("Starting orchestrator")

        self.progress = Progress()
        self.ckpt_manager = setup_ckpt_manager(config.output_dir, config.ckpt)
        # The launch config, before live updates, which checkpoints record as the merge base.
        self.launch_config = dump_resolved_config(config)
        # The draft the engines launch with, before live updates are restored.
        self.launch_draft = config.speculative_decoding.draft if config.speculative_decoding is not None else None
        self.config_revision = 0
        self.resume_step = resolve_resume_step(config, self.ckpt_manager)
        # Components read the config when built, so a resumed run restores live updates first.
        self.config = self.restore_live_config(config) if self.resume_step is not None else config
        self.controller = None
        self.control_requested = asyncio.Event()
        # The state as of shipping the last step, which a pause at that step saves.
        self.shipped_state = None
        # Held by the step loop while it moves between phases, and by a rollout checkpoint
        # while it reads the pipeline.
        self.sink_lock = asyncio.Lock()
        self.step_loop = StepLoop()
        # Results the step loop takes before ``out_q``'s: those a resumed checkpoint
        # held, and the one result on its way from ``out_q`` into the sink.
        self.staged: deque[DispatchResult] = deque()
        # The newest policy version whose publish barrier a rollout checkpoint has seen.
        self.barrier_step = self.resume_step or 0
        # Steps a pause or checkpoint saves at their barrier.
        self.control_steps: set[int] = set()
        self.rollout_checkpoints: dict[int, RolloutCheckpoint] = {}
        # The open-work writers share this process's memory until they exit.
        self.writers: set[asyncio.Task] = set()
        self.closing_tasks: set[asyncio.Task] = set()
        # Set once teardown starts: a save starting then closes at once.
        self.stopping = False
        self.policy = Policy(version=0, model_name="")
        self.gc = GarbageCollector(config.gc.interval) if config.gc else None
        # Previous ``TrainBatch`` arrival timestamp; reset every ship so
        # ``step_time`` in the success log is real sink-to-sink cycle time
        self.last_batch_at = None
        # Trigger timestamps so eval success logs can report epoch duration
        self.eval_triggered_at = {}
        # Pulsed after inference applies a policy, waking wait_for_version.
        self.version_advanced = asyncio.Event()
        self.eval_triggered_steps: set[int] = set()
        self.component_tasks = []
        self.release_future: asyncio.Future | None = None
        # Batches shipped by this process, when the last one shipped, and the rollouts per second the trainer took
        # over the step before it if that batch waited for the trainer (the trainer is the bottleneck), else None
        self.ships = 0
        self.shipped_at: float | None = None
        self.trainer_rate: float | None = None
        self.trainer_capacity = TrainerCapacity()

        # Always assigned by ``setup()``; None-initialized so teardown can run
        # on a partially completed setup with plain attribute checks
        self.clients = None
        self.admin_plane = None
        self.draft_loader = None

        # Optional attributes — ``setup()`` populates them when the relevant
        # config is present
        self.heart = None
        self.inference_metrics = None
        self.eval_envs = None
        self.eval_sink = None
        self.eval_source = None
        self.lag_task = None

    # ── lifecycle ──────────────────────────────────────────────────────────

    async def setup(self) -> None:
        """Install envs, load models/pools, resume from checkpoint, and
        construct the pipeline components."""
        config = self.config
        set_default_executor()

        get_logger().info(f"Initializing tokenizer ({config.tokenizer})")
        t0 = time.perf_counter()
        self.tokenizer = setup_tokenizer(config.tokenizer, config.model.name)
        get_logger().debug(f"Initialized tokenizer in {format_time(time.perf_counter() - t0)}")

        # The one model prime-rl hosts: the live policy. Frozen model
        # references are external endpoints — each env's Algorithm builds its
        # own pools in ``setup()`` below.
        get_logger().info(f"Initializing policy inference pool ({config.model})")
        self.clients = InferenceClient(
            config.model.client,
            model_name=config.model.name,
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=config.renderer,
        )
        self.admin_plane = setup_admin_plane(
            config.model.client, config.model.name, roles=config.inference_metrics_roles
        )
        if config.speculative_decoding is not None:
            # A draft restored from live updates loads with the startup policy.
            self.draft_loader = DraftLoader(self.admin_plane, self.launch_draft, config.speculative_decoding.draft)
            self.admin_plane.after_transfer = self.draft_loader.sync

        await monitors.setup(
            producer="orchestrator",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.output_dir,
            run_config=config,
            train_env_names=[env.resolved_name for env in config.train.source],
            eval_env_names=[source.resolved_name for source in config.eval.source] if config.eval is not None else [],
        )
        # The launcher-set $PRL_RUN_ID is the run identity; a hosted launch sets only the
        # platform's $RUN_ID, and standalone runs mint a local one.
        self.run_id = os.environ.get("PRL_RUN_ID") or os.environ.get("RUN_ID") or uuid.uuid4().hex
        # Base labels for sandboxes created in this process; env-worker-pool processes read
        # the same launcher-set env var themselves.
        self.run_name = os.environ.get("PRL_RUN_NAME")
        if self.run_name:
            set_base_sandbox_labels([self.run_name])

        if config.heartbeat is not None:
            self.heart = Heartbeat(config.heartbeat)

        config_dir = get_config_dir(config.output_dir)
        if config.resume is not None and config.resume.dir is None:
            await reap_previous_sandbox_pools(config_dir)
        self.train_envs = TrainEnvs(
            config.train.source,
            config.env_addresses,
            config_dir,
            clients=self.clients,
            renderer_config=config.renderer,
            replicas=config.env_worker_pool_replicas,
        )
        if config.eval is not None:
            self.eval_envs = EvalEnvs(
                config.eval.source, config.env_addresses, config_dir, replicas=config.env_worker_pool_replicas
            )

        # Resume below may bump ``policy.version`` and the LoRA model name
        self.policy.model_name = self.clients.model_name

        # The checkpoint finished step ``resume_step``; resume at the next step. Derive the step
        # from ``resume_step`` (not the loaded progress.step) so it stays coordinated with the
        # trainer. The curricula themselves are restored below, once the envs are loaded.
        if self.resume_step is not None:
            self.progress.step = self.resume_step + 1
            get_logger().info(f"Resuming from step {self.resume_step}")
        else:
            get_logger().info("Starting from scratch")

        # Transports are local setup — initialize them before the env and inference waits.
        get_logger().info(f"Initializing batch sender ({config.rollout_transport})")
        self.sender = BatchSender(config.output_dir, self.progress.step, config.rollout_transport)

        # Wait phase: envs, then inference, then the trainer's startup broadcast —
        # the last things before the main loop starts.
        get_logger().info(f"Loading train environments ({', '.join(self.train_envs.names)})")
        t0 = time.perf_counter()
        await self.train_envs.start()
        get_logger().success(f"Train environments ready in {format_time(time.perf_counter() - t0)}")

        if self.eval_envs is not None:
            get_logger().info(f"Loading eval environments ({', '.join(self.eval_envs.names)})")
            t0 = time.perf_counter()
            await self.eval_envs.start()
            get_logger().success(f"Eval environments ready in {format_time(time.perf_counter() - t0)}")

        if config.resume is not None and config.resume.dir is None:
            ledger = self.ckpt_manager.snapshots
            for step in list(ledger.steps):
                if not (self.ckpt_manager.get_ckpt_path(step) / "progress.pt").is_file():
                    ledger.record(step, [])
            await self.sweep_snapshots()
        self.train_source = TrainSource(self.train_envs)
        open_work = None
        if self.resume_step is not None:
            open_work = self.ckpt_manager.load(
                self.progress, self.train_source, step=self.resume_step, path=resume_path(self.config)
            )
            self.progress.step = self.resume_step + 1

        get_logger().info("Waiting for policy inference pool to be ready")
        t0 = time.perf_counter()
        await self.admin_plane.wait_for_ready(config.model.name)
        get_logger().success(f"Policy inference pool ready after {format_time(time.perf_counter() - t0)}")
        # Build + ready pools for each env's frozen generation source and the
        # algorithm's frozen reference model
        await asyncio.gather(*(env.setup() for env in self.train_envs))

        get_logger().info(f"Initializing weight broadcast ({config.weight_broadcast})")
        t0 = time.perf_counter()
        # A LoRA run's adapter is registered under the model name clients send;
        # the inference server serves the base model as ``<model>-base``.
        self.receiver = setup_weight_receiver(
            get_broadcast_dir(config.output_dir),
            config.weight_broadcast,
            admin_plane=self.admin_plane,
            model_name=config.model.name,
        )
        await self.receiver.initialize()
        get_logger().debug(f"Initialized weight broadcast in {format_time(time.perf_counter() - t0)}")

        # Sync inference to the incoming policy before the first step, rendezvousing
        # with the trainer's startup broadcast (v{resume_step} on resume, v0 from
        # scratch). The startup broadcast is always coming, so wait for it rather
        # than failing immediately when it is not there yet.
        sync_version = self.resume_step if self.resume_step is not None else 0

        self.eval_source: EvalSource | None = (
            EvalSource(
                self.eval_envs,
                intervals=config.eval.intervals,
                skip_first_step=config.eval.skip_first_step,
                is_resumed=self.resume_step is not None,
            )
            if config.eval is not None and self.eval_envs is not None
            else None
        )

        log_interval = config.log.interval

        self.train_sink = TrainSink(
            config,
            tokenizer=self.tokenizer,
            train_envs=self.train_envs,
            progress=self.progress,
            batch_size=config.batch_size,
            on_result=self.train_source.on_result,
            on_groups_closed=self.train_source.close_groups,
            group_size=self.train_source.group_size,
        )
        self.concurrency = ConcurrencyController(config.concurrency, fallback_cost=config.seq_len)
        if open_work is not None:
            self.concurrency.restore(open_work["max_inflight"])
        self.dispatcher = Dispatcher(
            train_envs=self.train_envs,
            eval_envs=self.eval_envs,
            train_source=self.train_source,
            eval_source=self.eval_source,
            policy_clients=self.clients,
            policy=self.policy,
            progress=self.progress,
            initial_max_inflight=self.concurrency.max_inflight,
            max_inflight_ceiling=config.concurrency.max_inflight,
            dispatch_per_minute=config.dispatch_per_minute,
            run_id=self.run_id,
            run_name=self.run_name,
            on_episode_complete=self.concurrency.record_episode,
            on_call=self.concurrency.record_call,
            on_pause=self.concurrency.pause,
            on_resume=self.concurrency.resume,
            unconsumed_train_rollouts=lambda: self.train_sink.batchable_rollouts() + self.step_loop.unshipped_rollouts,
            batch_size=lambda: self.train_sink.batch_size,
            trainer_rate=lambda: self.trainer_rate,
        )
        self.concurrency.bind(
            set_limit=self.dispatcher.set_limit,
            get_inflight=lambda: self.dispatcher.current_inflight,
            on_overload=self.dispatcher.cancel_inflight,
            get_train_finished=lambda: self.dispatcher.finished_train_rollouts,
            trainer=self.trainer_capacity,
        )
        # The collector always polls — it feeds the concurrency controller;
        # metrics fan out to every registered monitor when collection is on.
        self.inference_metrics = InferenceMetricsCollector(
            self.admin_plane.clients,
            roles=config.inference_metrics_roles,
            on_load=self.concurrency.observe,
            log_metrics=config.collect_inference_metrics,
        )
        await self.inference_metrics.start()
        # One awaited scrape so the concurrency controller derives (and logs) its
        # initial limit before the loop-start line; failures are tolerated.
        await self.inference_metrics.probe()

        if open_work is not None:
            self.resume_open_work(open_work)

        self.eval_sink = EvalSink(eval_envs=self.eval_envs) if self.eval_envs is not None else None
        self.watcher = WeightWatcher(
            self.receiver,
            policy=self.policy,
            observers=[self.dispatcher],
            ckpt_step=sync_version,
        )
        if self.eval_source is not None:
            self.watcher.on_update(self.trigger_eval)
        self.watcher.on_update(self.on_policy_update)
        self.watcher.on_pending(self.checkpoint_rollouts)
        # Single periodic logger for the whole pipeline. It's the only
        # consumer of ``dispatcher.metrics.drained()`` (which clears on read)
        self.lag_monitor = EventLoopLagMonitor()
        self.periodic_logger = PeriodicLogger(
            name="Pipeline",
            collect=self.collect_pipeline_view,
            interval=log_interval,
        )

        self.reconfigurables = [self.concurrency, self.train_envs, self.train_source, self.train_sink]
        if self.eval_source is not None:
            self.reconfigurables.append(self.eval_source)
        if self.draft_loader is not None:
            self.reconfigurables.append(self.draft_loader)

        get_logger().info(f"Syncing inference to the trainer's startup broadcast (v{sync_version})")
        t0 = time.perf_counter()
        await self.watcher.sync_startup(sync_version, timeout=config.weight_broadcast.timeout)
        get_logger().debug(f"Synced inference to policy v{sync_version} in {format_time(time.perf_counter() - t0)}")

    async def start(self) -> None:
        """Run the orchestrator until shutdown. Drives setup, spawns the
        background tasks, runs the main loop in this task, then cleans up."""
        await self.setup()
        config = self.config
        get_logger().info(f"Starting orchestrator loop (max_steps={config.max_steps or 'infinite'})")
        start_time = time.perf_counter()

        # Spawn background loops (dispatcher schedules, watcher polls). The
        # pipeline ``main_loop`` runs inline in this task; the single
        # ``PeriodicLogger`` polls dispatcher / watcher / sinks / lag
        # monitor each ``log.interval`` seconds for the pipeline-view log
        self.lag_task = asyncio.create_task(self.lag_monitor.run(), name="event_loop_lag")
        if self.gc is not None:
            self.gc.start()
        await self.periodic_logger.start()
        self.component_tasks = [
            asyncio.create_task(self.dispatcher.start(), name="dispatcher"),
            asyncio.create_task(self.watcher.start(), name="watcher"),
        ]
        if config.control is not None:
            loop = asyncio.get_running_loop()
            self.controller = Controller(
                requires_step=True,
                on_submit=lambda: loop.call_soon_threadsafe(self.control_requested.set),
                read_config=lambda: (self.config_revision, self.config),
                check_config=self.check_config,
            )
            ControlServer(self.controller, config.control).start()
            self.component_tasks.append(asyncio.create_task(self.serve_control(), name="control"))
        # A failed component (e.g. the watcher after a weight update fails) cancels the step loop
        # wherever it waits, instead of relying on the loop to poll for it.
        main_task = asyncio.current_task()

        def on_component_done(task: asyncio.Task) -> None:
            self._on_component_done(task, main_task)

        for task in self.component_tasks:
            task.add_done_callback(on_component_done)

        # Anchor step-time clock so the first step measures startup → first batch
        self.last_batch_at = time.perf_counter()

        # ``clean_exit`` stays False if ``main_loop`` raises (signal-driven
        # CancelledError, KeyboardInterrupt, or a real error), so the teardown
        # logs a forced-cleanup warning instead of a clean-exit success.
        clean_exit = False
        try:
            await self.main_loop()
            await self.wait_for_final_broadcast()
            clean_exit = True
        except asyncio.CancelledError:
            self._raise_if_component_stopped()
            raise
        finally:
            # Teardown stops the components itself; one failing now must not cancel the teardown.
            for task in self.component_tasks:
                task.remove_done_callback(on_component_done)
            elapsed = format_time(time.perf_counter() - start_time)
            # ``progress.step`` points at the next (unshipped) step; the last finished step is
            # ``progress.step - 1``. Checkpoint it as ``step_{progress.step - 1}`` (no-op before the
            # first ship). Saved before finalize, which tells the launcher the run is done. Only once the
            # step loop stopped (the last step is fully shipped); a crash mid-loop leaves no consistent
            # state for that step, and the trainer has no checkpoint for it.
            stopped = self.step_loop.phase is Phase.STOPPED
            if stopped and self.config.ckpt is not None and self.progress.step > 1:
                if await self.finish_rollout_checkpoints(timeout=SHUTDOWN_TIMEOUT_S):
                    self.progress.step -= 1
                    get_logger().info(f"Saving final checkpoint at step {self.progress.step}")
                    self.ckpt_manager.save(
                        self.progress, self.train_source, self.config_state(), step=self.progress.step
                    )
                else:
                    get_logger().warning("Skipping the final checkpoint while an earlier rollout checkpoint is pending")
            if clean_exit:
                get_logger().success(f"Orchestrator step loop done in {elapsed}")
                # The background loggers write through the monitors, so they must
                # stop before finalize marks the run finished
                if self.inference_metrics is not None:
                    await self.inference_metrics.stop()
                if self.periodic_logger is not None:
                    await self.periodic_logger.stop()
                # Finalize only on a clean exit — a crashed run must not be marked
                # completed; the platform run's atexit hook marks it failed instead.
                await monitors.finalize()
            else:
                get_logger().warning(f"Orchestrator interrupted after {elapsed} — forcing cleanup (not a clean exit)")
            await self.stop(clean_exit)
            if clean_exit:
                get_logger().success("Orchestrator finished")
            else:
                get_logger().warning("Orchestrator cleanup complete (forced)")
            await asyncio.to_thread(trim_process_memory)

    async def wait_for_version(self, version: int, reason: str) -> None:
        """Bounded wait until the watcher has applied v{version}."""
        if self.policy.version >= version:
            return
        get_logger().info(f"Waiting for inference to apply policy v{version} {reason}")

        async def wait() -> None:
            while self.policy.version < version:
                self.version_advanced.clear()
                if self.policy.version >= version:
                    return
                # A dead watcher can never deliver the broadcast — fail out
                # instead of idling until the timeout.
                self._raise_if_component_stopped()
                try:
                    await asyncio.wait_for(self.version_advanced.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass

        timeout = self.config.weight_broadcast.timeout
        try:
            await asyncio.wait_for(wait(), timeout=timeout)
        except asyncio.TimeoutError:
            get_logger().warning(f"Inference did not apply policy v{version} within {timeout}s — proceeding anyway")

    async def wait_for_final_broadcast(self) -> None:
        """Stay alive for the trainer's last broadcast. Every broadcast is a
        blocking rendezvous — tearing down the watcher before it would strand
        the trainer inside the handshake."""
        if self.config.max_steps is None:
            return
        await self.wait_for_version(self.config.max_steps, reason="before shutdown")

    async def main_loop(self) -> None:
        """Run the step loop until it stops. Each phase waits for one thing, then moves on
        (``step_loop.py``)."""
        while self.step_loop.phase is not Phase.STOPPED:
            self._raise_if_component_stopped()
            match self.step_loop.phase:
                case Phase.COLLECTING | Phase.DRAINING:
                    await self.collect()
                case Phase.SHIPPING:
                    await self.ship(self.step_loop.batch)
                case Phase.FINISHING:
                    await self.finish()
                case phase:
                    raise RuntimeError(f"The step loop stalled in {phase}")

    async def collect(self) -> None:
        """``COLLECTING`` / ``DRAINING``: take the next result in, those a resumed checkpoint
        held first. Native episodes are persisted as verifier artifacts; dispatch failures and
        group cancellations remain internal accounting events. A draining loop stops once
        nothing is left."""
        if self.step_loop.phase is Phase.DRAINING and self.dispatcher.is_idle and not self.staged:
            get_logger().info("Pipeline drained, exiting main loop")
            self.step_loop.move(Phase.STOPPED)
            return
        if not self.staged:
            try:
                # Staged until the sink lock is held: a rollout checkpoint written
                # before then still saves the result.
                self.staged.append(await asyncio.wait_for(self.dispatcher.get(), timeout=0.5))
            except asyncio.TimeoutError:
                return
        async with self.sink_lock:
            await self.ingest(self.staged.popleft())

    async def ingest(self, item: DispatchResult) -> None:
        """Route one dispatcher result to its sink."""
        if isinstance(item, GroupCancellation):
            assert item.kind == "train"  # eval groups are never dropped
            train_batch = await self.train_sink.cancel(item)
            await self.handle_train_result(train_batch)
            return
        if isinstance(item, DispatchFailure):
            if item.kind == "eval":
                assert self.eval_sink is not None
                eval_batch = self.eval_sink.fail(item)
                if eval_batch is not None:
                    await self.finalize_eval_batch(eval_batch)
            else:
                train_batch = await self.train_sink.fail(item)
                await self.handle_train_result(train_batch)
            return
        episode = item

        # Every completed rollout — errored, rejected, or never batched — lands in the
        # trace stream the moment it arrives, so it survives crashes and drains.
        # Train rollouts belong to the batch window currently collecting (``progress.step``),
        # eval rollouts to the step whose eval triggered them. The record is the episode as
        # its env worker serialized it; the orchestrator holds it only until it is logged.
        if episode.run is None:
            raise ValueError("Dispatched episode is missing run identity")
        if not isinstance(episode.run, vf.TrainRunInfo):
            raise ValueError("Orchestrated episode is missing training-run provenance")
        kind = episode.run.work.type
        step = episode.run.work.step if kind == "eval" else self.progress.step
        await log_arrival(episode, kind, step)

        if kind == "eval":
            assert self.eval_sink is not None  # eval rollouts only emitted when eval is configured
            eval_batch = self.eval_sink.add(episode)
            if eval_batch is not None:
                await self.finalize_eval_batch(eval_batch)
            return

        train_batch = await self.train_sink.add(episode)
        await self.handle_train_result(train_batch)

    async def handle_train_result(self, batch: TrainBatch | None) -> None:
        """Ship the batch a train sink cut, unless the loop drains: then it never ships."""
        if self.heart is not None:
            self.heart.beat()
        if self.step_loop.draining:
            self.discard(batch)
        elif batch is not None:
            self.step_loop.move(Phase.SHIPPING, batch)

    def discard(self, batch: TrainBatch | None) -> None:
        """Release a batch and the traces queued for later ones, which never ship."""
        if batch is not None:
            self.train_sink.rollout_window.metrics.count("rollout/queued/cancelled", float(batch.cohort.num_traces))
            self.train_sink.release_samples(batch.samples)
        self.train_sink.discard_queued()

    async def take_queued_batch(self) -> None:
        """Ship the next batch the sink has queued for the current step, or collect one."""
        batch = await self.train_sink.take_batch()
        if batch is not None:
            self.step_loop.move(Phase.SHIPPING, batch)
        elif self.step_loop.phase is not Phase.COLLECTING:
            self.step_loop.move(Phase.COLLECTING)

    def take_rollout_metrics(self) -> dict[str, float]:
        window = self.train_sink.take_rollout_window(force=True)
        if window is None:
            return {}
        self.progress.rollout_window += 1
        self.progress.total_tokens += window.tokens
        self.progress.total_samples += window.traces
        self.progress.total_problems += window.groups
        metrics = {
            "staleness/rollout/dropped": 0.0,
            "rollout/queued/pruned": 0.0,
            "rollout/queued/cancelled": 0.0,
        } | window.metrics.to_dict()
        metrics |= {
            "rollout/attempts": window.attempts,
            "rollout/discarded": window.discarded,
            "rollout/stale": window.stale,
            "rollout/errored": window.errored,
            "rollout/cancelled": window.cancelled,
            "rollout/no_signal": window.discarded - window.stale - window.errored - window.cancelled,
            "progress/tokens": window.tokens,
            "progress/rollouts": window.traces,
            "progress/tasks": window.groups,
            "progress/total_tokens": self.progress.total_tokens,
            "progress/total_rollouts": self.progress.total_samples,
            "progress/total_tasks": self.progress.total_problems,
        }
        if window.attempts and window.discarded / window.attempts > 0.5:
            get_logger().warning(
                f"Discarded {window.discarded}/{window.attempts} episodes "
                f"({window.discarded / window.attempts:.1%}): stale={window.stale}, "
                f"errored={window.errored}, cancelled={window.cancelled}, "
                f"no_signal={window.discarded - window.stale - window.errored - window.cancelled}. "
                "Review max_staleness, episode errors, and reward signal."
            )
        return metrics

    def _on_component_done(self, task: asyncio.Task, main_task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is None or main_task.done():
            return
        get_logger().opt(exception=task.exception()).error(f"Orchestrator component {task.get_name()} failed")
        main_task.cancel()

    def _raise_if_component_stopped(self) -> None:
        """Propagate unexpected background-component termination to the run."""
        for task in self.component_tasks:
            if not task.done():
                continue
            if task.cancelled():
                raise RuntimeError(f"{task.get_name()} stopped unexpectedly")
            error = task.exception()
            if error is not None:
                raise error
            raise RuntimeError(f"{task.get_name()} exited unexpectedly")

    async def ship(self, batch: TrainBatch) -> None:
        """``SHIPPING``: hand the cut batch to the trainer. Once it took the batch, the loop moves
        on and does the step's I/O (ckpt, monitors.log, metrics, heartbeat, control) as part of the
        move. The sink has already done all data-transformation work."""
        config = self.config
        step = self.progress.step
        async with self.sink_lock:
            # A resume can start past the end (checkpoint written at the final
            # step, or a lowered ``max_steps``): never ship beyond the budget.
            if config.max_steps is not None and step > config.max_steps:
                await self.start_draining(f"Step {step} exceeds max_steps={config.max_steps}")
                self.discard(batch)
                return

            if not batch.samples:
                get_logger().warning(f"Step {step}: skipping empty train batch after zero-advantage pruning")
                await self.take_queued_batch()
                return
            # Sink-to-sink cycle time — the actual time between batches, not
            # including the orchestrator's ship I/O (overlapped with the
            # dispatcher producing the next batch)
            now = time.perf_counter()
            step_time = (now - self.last_batch_at) if self.last_batch_at is not None else 0.0
            self.last_batch_at = now

            effective = batch.cohort.effective
            n_trainable = await asyncio.to_thread(
                lambda: sum(is_trainable(record.trace) for record in effective.records)
            )
            if effective.num_traces and n_trainable / effective.num_traces <= 0.1:
                get_logger().warning(
                    f"Only {n_trainable}/{effective.num_traces} effective traces are trainable "
                    f"({n_trainable / effective.num_traces:.1%}) — consider reviewing task difficulty"
                )

            # Update arrival totals before checkpointing; publish all and effective
            # statistics together in one scalar record for this training batch.
            rollout_metrics = self.take_rollout_metrics()

            # The effective (clean, trained-on) subset is logged at ship time as annotation
            # records against each trace's arrival record - membership, advantage, the step
            # it shipped at - never a second episode copy.
            effective_episodes = await asyncio.to_thread(lambda: effective.trimmed_episodes)
            annotations = stamp_batch(effective_episodes, step)
            await monitors.log_annotations(annotations)

            # Every trainer rank plans the step's micro batches from the same samples.
            step_batch = StepBatch(
                samples=batch.samples,
                trained_version=step - 1,
                min_version=min_fresh_version(step, config.max_staleness),
            )

        # Sending blocks until every trainer rank requested the batch, so the wait is the time
        # the orchestrator spent waiting on the trainer for the next policy. The trainer requests
        # it only after the orchestrator applied the previous policy, so a rollout checkpoint
        # written before that finds the batch here, unshipped.
        send_start_time = time.perf_counter()
        send_batch_time = await self.sender.send(step_batch)
        shipped_at = time.perf_counter()
        # The trainer's first step in a process includes its warmup, so its pace counts from the second one
        self.ships += 1
        trainer_bound = self.ships > 2 and self.sender.last_wait_s >= TRAINER_BOUND_WAIT_S
        self.trainer_rate = batch.cohort.num_traces / (shipped_at - self.shipped_at) if trainer_bound else None
        self.shipped_at = shipped_at
        self.trainer_capacity.shipped(batch.cohort.num_traces, self.sender.last_requested_at)
        self.concurrency.trainer_shipped()
        wait_for_policy_time = shipped_at - send_start_time - send_batch_time
        # No await since the trainer took the batch: a rollout checkpoint finds the
        # batch either unshipped or shipped.
        self.train_sink.shipped(batch)
        self.progress.step += 1
        final = config.max_steps is not None and step >= config.max_steps
        self.step_loop.move(Phase.FINISHING if final else Phase.COLLECTING)

        async with self.sink_lock:
            self.update_dispatch_gate()
            self.revert_rejected_draft()
            if self.controller is not None:
                self.apply_config_update()
                self.shipped_state = (step, build_state(self.progress, self.train_source, self.config_state()))
                self.apply_control()
            # Checkpoint the step we just shipped (resume point: continue at step + 1).
            save_ckpt_time = await self.maybe_save_ckpt(step)

            def shipped_metrics() -> dict[str, float]:
                metrics = effective.metrics.to_wandb(prefix="train/agg", subset="effective")
                for env_name, env_pool in effective.by_env().items():
                    metrics |= env_pool.metrics.to_wandb(prefix=f"train/{env_name}", subset="effective")
                num_input = sum(record.trace.num_input_tokens for record in effective.records)
                num_output = sum(record.trace.num_output_tokens for record in effective.records)
                metrics |= {
                    "progress/input_tokens": num_input,
                    "progress/output_tokens": num_output,
                    "time/step": step_time,
                    "time/save_ckpt": save_ckpt_time,
                    "time/send_batch": send_batch_time,
                    "step": step,
                }
                # Token and rollout staleness of the shipped cohort. Queue drops and
                # masked tokens are reported with rollout windows.
                staleness = [s for episode in effective if (s := rollout_staleness(episode, step)) is not None]
                if staleness:
                    rollouts = [s.rollout for s in staleness]
                    in_flight = [s.in_flight for s in staleness]
                    in_queue = [s.in_queue for s in staleness]
                    metrics |= {
                        "staleness/rollout/mean": sum(rollouts) / len(rollouts),
                        "staleness/rollout/max": float(max(rollouts)),
                        "staleness/rollout/in_flight/mean": sum(in_flight) / len(in_flight),
                        "staleness/rollout/in_flight/max": float(max(in_flight)),
                        "staleness/rollout/in_queue/mean": sum(in_queue) / len(in_queue),
                        "staleness/rollout/in_queue/max": float(max(in_queue)),
                    }
                    if num_tokens := sum(s.token_count for s in staleness):
                        metrics["staleness/token/mean"] = sum(s.token_sum for s in staleness) / num_tokens
                        metrics["staleness/token/ahead"] = sum(s.token_ahead for s in staleness) / num_tokens
                for env_name, env_pool in effective.by_env().items():
                    metrics[f"batch/{env_name}"] = env_pool.num_traces / effective.num_traces
                return metrics

            source_metrics = self.train_source.metrics()
            metrics = await asyncio.to_thread(shipped_metrics)
            metrics = rollout_metrics | metrics | source_metrics
            metrics["time/wait_for_policy"] = wait_for_policy_time
            await monitors.log(metrics, step=step)

            active_step_time = max(step_time - wait_for_policy_time, 0.0)
            if step_time > 0 and wait_for_policy_time >= active_step_time:
                get_logger().warning(
                    f"Orchestrator waited {format_time(wait_for_policy_time)} for policy updates, at least as long "
                    f"as its {format_time(active_step_time)} active step time. Train-inference compute is "
                    "imbalanced; add more trainer nodes."
                )

            if self.heart is not None:
                self.heart.beat()

            await asyncio.to_thread(self.log_train_batch, batch, step=step, step_time=step_time)

            # Shielded so cancelling the loop does not cancel the release, which teardown still awaits.
            if self.release_future is not None:
                await asyncio.shield(self.release_future)
            # A full collection writes to every object, which would copy the memory this
            # process shares with a checkpoint writer.
            if self.gc is not None and not self.writers:
                self.gc.run(step)
            payload = (batch.samples, batch.cohort.episodes, effective_episodes)
            self.release_future = asyncio.get_running_loop().run_in_executor(None, release_and_trim, *payload)

            if not final:
                await self.take_queued_batch()

    async def finish(self) -> None:
        """``FINISHING``: wait for inference to apply the policy the trainer trains on the
        final step, which triggers the final evals, then drain right away. Waiting for a further
        batch to fill would burn inference on data that can never train — and with a tight
        ``max_staleness`` it never fills at all (the versions it would need are never
        broadcast)."""
        await self.wait_for_version(self.progress.step - 1, reason="before shutdown")
        async with self.sink_lock:
            await self.start_draining("Shipped the final batch")

    async def start_draining(self, reason: str) -> None:
        """Stop scheduling train work and let the pipeline empty; triggered
        eval epochs still run to completion."""
        self.step_loop.move(Phase.DRAINING)
        self.train_sink.discard_queued()
        self.dispatcher.disable_train_scheduling()
        cancellations = await self.dispatcher.cancel_inflight_train_episodes()
        for cancellation in cancellations:
            await self.handle_train_result(await self.train_sink.cancel(cancellation))
        n_cancelled = sum(cancellation.count for cancellation in cancellations)
        get_logger().info(
            f"{reason} — draining pipeline (cancelled {n_cancelled} outstanding "
            f"train episode(s); any in-flight evals will complete)"
        )

    async def trigger_eval(self, step: int) -> None:
        """Fire eligible eval epochs and flip to ``PREFER_EVAL`` if anything
        fires. No-op when eval is not configured."""
        if self.eval_source is None or step in self.eval_triggered_steps:
            return
        if self.resume_step == step and self.config.eval is not None and not self.config.eval.retrigger_on_resume:
            return
        is_final = self.config.max_steps is not None and step >= self.config.max_steps
        fired, _ = self.eval_source.trigger(step, force=is_final)
        if not fired:
            return
        self.eval_triggered_steps.add(step)
        reason = f"eval was triggered at step {step}"
        self.dispatcher.switch_mode(DispatcherMode.PREFER_EVAL, reason=reason)
        now = time.perf_counter()
        for env_name in fired:
            self.eval_triggered_at[(env_name, step)] = now
        assert self.eval_envs is not None
        census = {
            env_name: self.eval_envs.get(env_name).config.group_size * len(self.eval_envs.get(env_name).examples)
            for env_name in fired
        }
        for env_name, expected in census.items():
            await monitors.log_eval_plan(env_name, step, expected)
        get_logger().info(f"Starting evals in {', '.join(fired)} ({sum(census.values())} total rollouts)")

    def collect_pipeline_view(self) -> tuple[str, dict[str, float]]:
        """Pipeline view for the orchestrator's ``PeriodicLogger``. Returns
        ``(console_body, payload)``. Per-env ``(env=N, …)``
        breakdowns inline only when there's more than one train / eval env;
        the eval halves drop entirely when nothing is accumulating."""
        disp_gauges = self.dispatcher.gauges()
        disp_drain = self.dispatcher.metrics.drained(
            train_envs={e.name for e in self.train_envs},
            eval_envs={e.name for e in self.eval_envs} if self.eval_envs is not None else set(),
        )
        watcher_gauges = self.watcher.gauges()
        lag_stats = EventLoopLagStats.from_monitor(self.lag_monitor)

        inflight_by_env = self.dispatcher.inflight_by_env
        inflight_train = self.dispatcher.inflight_train_count
        inflight_eval = self.dispatcher.inflight_eval_count
        train_batch, train_target = self.train_sink.batch_progress()
        train_buffered = self.train_sink.buffered_count()
        train_batch_by_env = self.train_sink.pending_batch_by_env()
        eval_batches = self.eval_sink.batch_progress() if self.eval_sink is not None else []
        multi_train = len(self.train_envs) > 1
        multi_eval = self.eval_envs is not None and len(self.eval_envs) > 1

        # Train batch: finalized-group survivors only (0→target). Partial-group
        # arrivals are surfaced as a separate ``(+N buffered)`` addendum
        train_pct = train_batch / train_target if train_target else 0.0
        train_batch_part = f"Train batch {train_batch}/{train_target} ({train_pct:.1%})"
        if multi_train:
            pairs = [(e.name, train_batch_by_env.get(e.name, 0)) for e in self.train_envs]
            train_batch_part += " (" + ", ".join(f"{n}={v}" for n, v in pairs) + ")"
        if train_buffered:
            train_batch_part += f" (+{train_buffered} buffered)"

        eval_batch_part = ""
        for env, _step, eb, exp in eval_batches:
            eval_pct = eb / exp if exp else 0.0
            eval_batch_part += f" | {env} {eb}/{exp} ({eval_pct:.1%})"

        # Unified inflight tail: total, then train/eval split, then per-env
        # (only when more than one env of a kind makes the split ambiguous)
        inflight_part = (
            f"{inflight_train + inflight_eval} inflight episodes (train={inflight_train}, eval={inflight_eval}"
        )
        if multi_train or multi_eval:
            env_pairs = [(e.name, inflight_by_env.get(("train", e.name), 0)) for e in self.train_envs]
            if self.eval_envs is not None:
                env_pairs += [(e.name, inflight_by_env.get(("eval", e.name), 0)) for e in self.eval_envs]
            inflight_part += " | " + ", ".join(f"{n}={v}" for n, v in env_pairs)
        inflight_part += ")"

        phase_part = (
            f"Step {self.progress.step} {self.step_loop.phase} for "
            f"{format_time(time.perf_counter() - self.step_loop.since)}"
        )
        body = phase_part + " | " + train_batch_part + eval_batch_part + "; " + inflight_part

        payload: dict[str, float] = {
            **disp_gauges,
            **disp_drain,
            **watcher_gauges,
            **self.concurrency.gauges(),
            **self.trainer_capacity.gauges(),
            **self.clients.session_release_gauges(),
            **self.ckpt_manager.gauges(),
        }
        if self.draft_loader is not None:
            payload |= self.draft_loader.gauges()
        if self.gc is not None:
            payload |= self.gc.gauges()
        if lag_stats.n > 0:
            payload["event_loop_lag/min"] = lag_stats.min
            payload["event_loop_lag/mean"] = lag_stats.mean
            payload["event_loop_lag/median"] = lag_stats.median
            payload["event_loop_lag/p90"] = lag_stats.p90
            payload["event_loop_lag/p99"] = lag_stats.p99
            payload["event_loop_lag/max"] = lag_stats.max
            payload["event_loop_lag/n"] = float(lag_stats.n)
        return body, payload

    def log_train_batch(self, batch: TrainBatch, *, step: int, step_time: float) -> None:
        """Quality and environment share of exactly the traces shipped this step."""
        effective = batch.cohort.effective
        eff = effective.metrics
        n_effective = effective.num_traces
        n_trainable = sum(is_trainable(record.trace) for record in effective.records)
        trainable_rate = (n_trainable / n_effective) if n_effective else 0.0
        max_staleness = max_rollout_staleness(effective, step)

        head = (
            f"Step {step} | {format_time(step_time):>7} | Reward {eff.reward.mean():.4f} | "
            f"Trainable {n_trainable}/{n_effective} ({trainable_rate:.1%}) | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {eff.num_branches.mean():.1f} | "
            f"Max Staleness {max_staleness} | "
            f"Truncation {eff.is_truncated.mean():.1%} | Timeout {eff.is_timeout.mean():.1%}"
        )
        if len(self.train_envs) <= 1:
            get_logger().success(head)
            return

        shipped_by_env = effective.by_env()
        env_names = sorted(shipped_by_env)
        name_width = max((len(name) for name in env_names), default=0)
        lines = [head]
        for env_name in env_names:
            env_eff_pool = shipped_by_env.get(env_name, TrainEpisodes())
            env_eff = env_eff_pool.metrics
            ratio = env_eff_pool.num_traces / n_effective if n_effective else 0.0
            lines.append(
                f"╰─ {env_name:<{name_width}} | Ratio {ratio:.1%} | Reward {env_eff.reward.mean():.4f} | "
                f"Turns {env_eff.num_turns.mean():.1f} | Branches {env_eff.num_branches.mean():.1f} | "
                f"Max Staleness {max_rollout_staleness(env_eff_pool, step)} | "
                f"Truncation {env_eff.is_truncated.mean():.1%} | Timeout {env_eff.is_timeout.mean():.1%}"
            )
        get_logger().success("\n\t\t ".join(lines))

    async def finalize_eval_batch(self, batch: EvalBatch) -> None:
        """Persist + log one completed eval epoch through the monitors. Aggregating an epoch
        walks every trace's node graph, which takes seconds for a large epoch, so it runs in
        worker threads."""
        if not batch.episodes and not batch.failures:
            get_logger().warning(f"Eval @ step={batch.step} env={batch.env_name}: no attempts returned, skipping log")
            return

        # The non-errored subset is logged on epoch completion (multiple eval envs share the
        # step's trace file — each epoch appends its cohort once, and every record carries
        # ``env_name``); the full returned cohort already streamed into ``all`` on arrival.
        episodes = batch.episodes
        effective = episodes.effective
        effective_episodes = await asyncio.to_thread(lambda: effective.trimmed_episodes)
        if effective_episodes:
            await monitors.log_annotations(stamp_batch(effective_episodes, batch.step))
        policy_spans = [eval_work(episode).policy for episode in episodes]
        if any(span is None for span in policy_spans):
            raise ValueError(f"Eval {batch.env_name} step {batch.step} is missing policy provenance")
        policy_versions = {span.start for span in policy_spans if span is not None}
        policy_versions.update(failure.policy_version for failure in batch.failures)
        policy_version = min(policy_versions)

        def epoch_metrics() -> dict[str, float]:
            # Episode metrics over {all,effective} (eval batches are per-env, so no `agg` axis).
            # ``effective`` = non-errored; pass@k / pass^k only over the effective set.
            metrics: dict[str, float] = {}
            for subset, pool in (("all", episodes), ("effective", effective)):
                metrics |= pool.metrics.to_wandb(prefix=f"eval/{batch.env_name}", subset=subset)
            total_attempts = len(episodes) + len(batch.failures)
            metrics |= dispatch_failure_metrics(
                batch.failures,
                prefix=f"eval/{batch.env_name}/all",
                total_attempts=total_attempts,
            )
            metrics[f"eval/{batch.env_name}/policy_version"] = float(policy_version)
            metrics["step"] = float(batch.step)
            return metrics

        await monitors.log(await asyncio.to_thread(epoch_metrics), step=batch.step)

        triggered_at = self.eval_triggered_at.pop((batch.env_name, batch.step), None)
        elapsed = (time.perf_counter() - triggered_at) if triggered_at is not None else 0.0
        await asyncio.to_thread(self.log_eval_batch, batch, policy_version=policy_version, elapsed=elapsed)

    def log_eval_batch(self, batch: EvalBatch, *, policy_version: int, elapsed: float) -> None:
        """Success line — quality metrics over the effective set, error rate over the full returned
        cohort. ``Stat.mean()`` is 0.0 for an empty set."""
        eff, full = batch.episodes.effective.metrics, batch.episodes.metrics
        get_logger().success(
            f"Evaluated {batch.env_name} | "
            f"Policy v{policy_version} | {format_time(elapsed):>7} | Reward {eff.reward.mean():.4f} | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {eff.num_branches.mean():.1f} | "
            f"Error {full.has_error.mean():.1%} | Truncation {eff.is_truncated.mean():.1%} | "
            f"Timeout {full.is_timeout.mean():.1%}"
        )

    async def maybe_save_ckpt(self, step: int) -> float:
        """Checkpoint the step just shipped if it's an interval boundary. Returns
        elapsed time (0.0 when no save happened)."""
        if self.config.ckpt is None or not self.config.ckpt.interval:
            return 0.0
        # With its rollouts, a step is saved when its weights are published (``checkpoint_rollouts``).
        if self.saves_rollouts:
            return 0.0
        # The final step's checkpoint is written once in ``start()``'s teardown; skip it here so
        # we don't double-save. This mirrors the trainer (its is_last_step skips the in-loop save).
        if self.config.max_steps is not None and step >= self.config.max_steps:
            return 0.0
        if step % self.config.ckpt.interval != 0:
            return 0.0
        get_logger().info(f"Saving checkpoint at step {step}")
        t = time.perf_counter()
        # Synchronous on purpose: the payload is tiny, and snapshotting on the
        # event loop keeps the dispatcher from mutating TrainSource mid-save
        self.ckpt_manager.save(self.progress, self.train_source, self.config_state(), step)
        return time.perf_counter() - t

    def apply_control(self) -> None:
        """Save the state as of shipping the last step if a pause or checkpoint is due at it. A
        trainer paused there never requests the next step, so this stays the last shipped step. A
        checkpoint must arrive before the trainer finishes the step and requests the next one.

        With ``ckpt.rollouts`` the step is saved with its rollouts at the publish barrier of its
        weights (``checkpoint_rollouts``). A request that arrives after that barrier saves the
        state as of shipping, without rollouts, unless the barrier already saved the step. One
        that arrives while that checkpoint is being completed closes the save of its restore
        points and is saved once the checkpoint is complete."""
        if self.shipped_state is None:
            return
        step, state = self.shipped_state
        action_type = self.controller.update(step)
        if action_type is None:
            return
        is_final = self.config.max_steps is not None and step >= self.config.max_steps
        if self.saves_rollouts and step > self.barrier_step and not is_final:
            self.control_steps.add(step)
            get_logger().info(f"A {action_type} saves step {step} with its rollouts once its weights are published")
            return
        if (checkpoint := self.rollout_checkpoints.get(step)) is not None:
            if checkpoint.task is None or not checkpoint.task.done():
                self.control_steps.add(step)
                # A paused trainer publishes no further weights, so the save of the
                # restore points closes now instead of at the next barrier.
                task = asyncio.create_task(self.close_rollout_save(checkpoint))
                self.closing_tasks.add(task)
                task.add_done_callback(self.closing_tasks.discard)
                return
            if checkpoint.task.exception() is None:
                self.controller.mark_saved(step)
                return
        self.ckpt_manager.save_state(state, step)
        self.controller.mark_saved(step)
        get_logger().info(f"Saved the state of step {step} for a {action_type}")

    @property
    def saves_rollouts(self) -> bool:
        return self.config.ckpt is not None and self.config.ckpt.rollouts

    def rollout_ckpt_due(self, step: int) -> bool:
        """Whether the publish barrier of v{step} saves ``step``. The final step never
        does: its checkpoint is written once the pipeline has drained."""
        if self.step_loop.draining or (self.config.max_steps is not None and step >= self.config.max_steps):
            return False
        interval = self.config.ckpt.interval
        return bool(interval and step % interval == 0) or step in self.control_steps

    async def checkpoint_rollouts(self, step: int) -> None:
        """Watcher hook at the publish barrier of v{step}: close the save of the
        checkpoint before, then save ``step`` with the pipeline as it is now. Nothing is
        dispatched during the barrier and the trainer waits in its broadcast, so every
        token sampled so far used v{step - 1} or older, and a run that resumes from
        ``step`` continues exactly this pipeline with v{step}.

        The hook cuts the open work at one instant and pins the training arrays it
        references, so that neither the trainer nor the sink frees them before they are
        written (``write_rollout_ckpt``). Then it returns, and the broadcast completes.
        Each rollout in flight at the cut takes its memory checkpoint afterwards, held
        only while it is taken. The next barrier ends captures of unlabeled prefixes.
        Fully labeled prefixes can include v{step + 1} and have until the following
        barrier, within the configured staleness budget. A rollout without a point
        starts over on resume.

        A step that a pause or checkpoint request saves keeps today's order, while the
        trainer waits: every running rollout takes its memory checkpoint and waits at
        it, then the open work is cut, then they go on (``save_inflight``)."""
        if not self.saves_rollouts:
            return
        await asyncio.gather(
            *(
                self.close_rollout_save(
                    checkpoint, max_labeled_version=step if step == previous + 1 and self.config.max_staleness else None
                )
                for previous, checkpoint in self.rollout_checkpoints.items()
            )
        )
        if self.controller is not None:
            self.apply_control()
        if not self.rollout_ckpt_due(step):
            self.barrier_step = step
            return
        held = step in self.control_steps
        for previous, checkpoint in list(self.rollout_checkpoints.items()):
            assert checkpoint.task is not None
            if held:
                await self.close_rollout_save(checkpoint)
            if previous + 1 < step or held or checkpoint.task.done():
                await checkpoint.task
                self.rollout_checkpoints.pop(previous, None)
        # A control request can arrive while an older checkpoint finishes.
        if not held and step in self.control_steps:
            held = True
            for previous, checkpoint in list(self.rollout_checkpoints.items()):
                await self.close_rollout_save(checkpoint)
                await checkpoint.task
                self.rollout_checkpoints.pop(previous, None)
        self.barrier_step = step
        checkpoint = self.rollout_checkpoints[step] = RolloutCheckpoint()
        get_logger().info(f"Saving checkpoint at step {step} with its rollouts")
        rollouts = (self.ckpt_manager.get_ckpt_path(step) / ROLLOUTS_DIR).resolve()
        start = time.perf_counter()
        await asyncio.to_thread(self.ckpt_manager.clear, step)

        try:
            restores = await self.save_inflight(rollouts) if held else {}
            seconds = {"save": time.perf_counter() - start} if held else {}
            if held:
                # In the ledger from the moment this run owns them: if the orchestrator
                # dies before the checkpoint is complete, this step has no progress.pt,
                # and a resume deletes its snapshots.
                self.ckpt_manager.snapshots.record(step, [restore.snapshot for restore in restores.values()])
            cut, returned = asyncio.get_running_loop().create_future(), asyncio.get_running_loop().create_future()
            checkpoint.task = asyncio.create_task(
                self.write_rollout_ckpt(step, rollouts, restores, held, start, seconds, cut, returned),
                name="rollout_ckpt",
            )
            try:
                await asyncio.shield(cut)
            finally:
                returned.set_result(None)
        except BaseException:
            if held:
                await asyncio.shield(
                    asyncio.gather(*(env.release() for env in self.train_envs), return_exceptions=True)
                )
            raise

    async def write_rollout_ckpt(
        self,
        step: int,
        rollouts: Path,
        restores: dict[str, RestoreRef],
        held: bool,
        start: float,
        seconds: dict[str, float],
        cut: asyncio.Future[None],
        returned: asyncio.Future[None],
    ) -> None:
        """Cut the open work of ``step``'s rollout checkpoint, pin its training arrays,
        and set ``cut``. With the sink still locked, fork the writer of the open work once
        the hook has ``returned``: the barrier does not wait for the fork, and the
        episodes change once the sink takes results again. Then write the arrays, take
        the restore points unless the rollouts waited at theirs (``held``), and complete
        the checkpoint."""
        pin = f"step_{step}_{uuid.uuid4().hex[:8]}"
        refs: dict[str, set[str]] = {}
        try:
            async with self.sink_lock:
                locked = time.perf_counter()
                work = self.open_work(restores)
                state = build_state(self.progress, self.train_source, self.config_state())
                snapshotted = time.perf_counter()
                if held:
                    # The saved rollouts wait at their restore points until here: each
                    # one is either in the open work with its restore point, or finished
                    # before.
                    await asyncio.gather(*(env.release() for env in self.train_envs))
                # Before the trainer takes the cut batch, whose arrays it frees once it
                # fetched them, and before the sink deletes any other.
                refs = payload_refs(work)
                pinned = await pin_arrays(refs, pin)
                await carry_restores(work, rollouts)
                barrier = time.perf_counter()
                cut.set_result(None)
                await returned
                pid = self.ckpt_manager.fork_writer(work, step, freeze=self.gc is None and not self.writers)
        except BaseException as error:
            if not cut.done():
                cut.set_exception(error)
            await asyncio.shield(unpin_arrays(refs, pin))
            raise
        seconds |= {"barrier": barrier - start, "snapshot": snapshotted - locked, "pin": barrier - snapshotted}
        writer = asyncio.create_task(self.finish_writer(pid), name="rollout_ckpt_writer")
        self.writers.add(writer)
        writer.add_done_callback(self.writer_done)
        persisting = asyncio.create_task(self.persist_pinned(refs, rollouts, pin), name="rollout_ckpt_arrays")
        saved: dict[str, RestoreRef] = {}
        coverage: dict[str, float] = {}
        skipped = sum((env.save_skipped for env in self.train_envs), Counter()) if held else Counter()
        try:
            if not held:
                saved, coverage, skipped = await self.save_listed(step, rollouts, work, pin)
        finally:
            (needed, persisted, seconds["persist"]), (seconds["write"], seconds["write_cpu"]) = await asyncio.gather(
                persisting, writer
            )
        if pinned < needed:
            get_logger().warning(f"{needed - pinned} of {needed} training arrays of step {step} could not be pinned")
        if persisted < needed:
            get_logger().warning(
                f"{needed - persisted} of {needed} training arrays of the unshipped episodes were not written "
                f"to the checkpoint of step {step}; their samples are left out of the loss after a resume"
            )
        attached: dict[str, RestoreRef] = {}
        for episode in work["episodes"]:
            if episode.dispatch_id is not None and (restore := saved.pop(episode.dispatch_id, None)) is not None:
                episode.restore = attached[episode.dispatch_id] = restore
        previous_writes = [
            checkpoint.task
            for previous, checkpoint in self.rollout_checkpoints.items()
            if previous < step and checkpoint.task is not None
        ]
        if previous_writes:
            # Publish in step order so retention can prune a superseded checkpoint.
            await asyncio.gather(*previous_writes)
        await asyncio.to_thread(self.ckpt_manager.complete, state, attached, step)
        # What is left continues no episode in flight: those finished meanwhile.
        unused = [*restores.values(), *saved.values()]
        await self.finish_rollout_ckpt(step, work, unused, seconds, coverage, skipped)

    async def finish_writer(self, pid: int) -> tuple[float, float]:
        """Wait for the writer of a rollout checkpoint's open work. Returns its wall and
        CPU seconds."""
        start = time.perf_counter()
        cpu = await wait_for_writer(pid)
        return time.perf_counter() - start, cpu

    def writer_done(self, writer: asyncio.Task) -> None:
        self.writers.discard(writer)
        if self.gc is None and not self.writers:
            gc.unfreeze()

    async def persist_pinned(self, refs: dict[str, set[str]], rollouts: Path, pin: str) -> tuple[int, int, float]:
        """Write the training arrays a rollout checkpoint pinned, then unpin them. Returns
        how many it needs, how many were written, and the seconds it took."""
        start = time.perf_counter()
        try:
            persisted = await persist_arrays(refs, rollouts, pin)
        finally:
            await asyncio.shield(unpin_arrays(refs, pin))
        return sum(map(len, refs.values())), persisted, time.perf_counter() - start

    async def save_inflight(self, directory: Path) -> dict[str, RestoreRef]:
        """Have the env workers of every train env take a memory checkpoint of their
        running rollouts, written as restore files to ``directory``, each rollout held at
        its restore point until ``release``. Returns the restore points by the
        ``request_id`` of their run. Bounded by ``ckpt.rollouts_save_timeout`` (the
        trainer waits in its broadcast meanwhile); a rollout whose env worker failed or
        was too slow has none and starts over."""
        if not self.dispatcher.inflight_train_count:
            return {}
        timeout = self.config.ckpt.rollouts_save_timeout
        replies = await asyncio.gather(*(env.save(str(directory), timeout) for env in self.train_envs))
        for env in self.train_envs:
            self.ckpt_manager.snapshots.orphan(env.orphan_snapshots)
            env.orphan_snapshots.clear()
        return {request_id: restore for reply in replies for request_id, restore in reply.items()}

    async def save_listed(
        self, step: int, rollouts: Path, work: dict, save_id: str
    ) -> tuple[dict[str, RestoreRef], dict[str, float], Counter[str]]:
        """Have the env workers take a memory checkpoint of each episode in flight at the
        cut of ``step``'s checkpoint (``Env.start_save``), written as restore files to
        ``rollouts``, until every replica answered or the save is closed
        at a publish barrier. Returns the restore points
        by the ``dispatch_id`` of their episode, and the coverage counts: the episodes
        listed, the restore points taken, the ones missed by why, and the seconds the
        save was open, and the reasons skipped."""
        env_names = {group.group_id: group.env_name for group in work["groups"]}
        listed: dict[str, list[str]] = defaultdict(list)
        for episode in work["episodes"]:
            if episode.dispatch_id is not None and episode.restore is None:
                listed[env_names[episode.group_id]].append(episode.dispatch_id)
        envs = [env for env in self.train_envs if listed.get(env.name)]
        if not envs:
            return {}, {}, Counter()
        checkpoint = self.rollout_checkpoints[step]
        opened = time.perf_counter()
        timeout = self.config.ckpt.rollouts_save_timeout
        checkpoint.saves = {env: env.start_save(str(rollouts), save_id, listed[env.name], timeout) for env in envs}
        if self.stopping or step in self.control_steps or checkpoint.close_requested:
            await self.close_rollout_save(checkpoint)
        elif checkpoint.max_labeled_version is not None:
            await self.close_rollout_save(checkpoint, max_labeled_version=checkpoint.max_labeled_version)
        waiting = {task for save in checkpoint.saves.values() for task in save.tasks if task is not None}
        closed = asyncio.create_task(checkpoint.closed.wait())
        try:
            while waiting and not closed.done():
                _, waiting = await asyncio.wait({*waiting, closed}, return_when=asyncio.FIRST_COMPLETED)
                waiting.discard(closed)
        finally:
            closed.cancel()
            # Closed, or nothing is left to close: every replica answered.
            checkpoint.closed.set()
        window = time.perf_counter() - opened
        replies = await asyncio.gather(*(env.finish_save(save) for env, save in checkpoint.saves.items()))
        restores = {request_id: restore for reply in replies for request_id, restore in reply.items()}
        self.ckpt_manager.snapshots.record(step, [restore.snapshot for restore in restores.values()])
        for env in envs:
            self.ckpt_manager.snapshots.orphan(env.orphan_snapshots)
            env.orphan_snapshots.clear()
        missed = sum((save.missed for save in checkpoint.saves.values()), Counter())
        skipped = sum((save.skipped for save in checkpoint.saves.values()), Counter())
        coverage = {
            "listed": float(sum(map(len, listed.values()))),
            "restored": float(len(restores)),
            **{f"missed/{category}": float(count) for category, count in sorted(missed.items())},
            "window": window,
        }
        return restores, coverage, skipped

    async def close_rollout_save(
        self, checkpoint: RolloutCheckpoint, *, max_labeled_version: int | None = None
    ) -> None:
        """Install the cutoff or close the save, even if the request precedes its start."""
        if max_labeled_version is None:
            checkpoint.close_requested = True
        else:
            checkpoint.max_labeled_version = max_labeled_version
        if not checkpoint.saves or checkpoint.closed.is_set():
            return
        if checkpoint.close_requested:
            if checkpoint.closing is None:
                checkpoint.closing = asyncio.gather(*(env.close_save(save) for env, save in checkpoint.saves.items()))
            await asyncio.shield(checkpoint.closing)
            checkpoint.closed.set()
        else:
            if checkpoint.limiting is None:
                checkpoint.limiting = asyncio.gather(
                    *(env.close_save(save, max_labeled_version) for env, save in checkpoint.saves.items())
                )
            await asyncio.shield(checkpoint.limiting)

    def open_work(self, restores: dict[str, RestoreRef]) -> dict:
        """The train pipeline as it is now, for a rollout checkpoint: the finished
        episodes that have not shipped (in the sink, in the results not yet consumed,
        and in a batch that was cut but not taken by the trainer), the open groups, and
        the episodes in flight, each with the restore point that ``restores`` holds for
        it. Call with the sink locked. The containers are copies, the episodes are not:
        write it from a fork."""
        groups, episodes = self.dispatcher.open_work(restores)
        results = [*self.staged, *self.dispatcher.queued_results()]
        return {
            "sink": self.train_sink.state_dict(),
            "results": [result for result in results if is_train_result(result)],
            "batch": self.step_loop.batch,
            "groups": groups,
            "episodes": episodes,
            "open_groups": dict(self.train_source.open_groups),
            "reopened": [(env_name, task.key, size) for env_name, task, size in self.train_source.reopened],
            "max_inflight": int(self.concurrency.max_inflight),
        }

    def resume_open_work(self, work: dict) -> None:
        """Take a checkpoint's ``open_work`` back, before the dispatcher starts: the
        unshipped batch ships first, then the saved results reach the sink in their
        order, and the episodes that were in flight dispatch before any new work. What
        belongs to an env this run does not train on is dropped."""
        names = set(self.train_envs.names)
        self.train_sink.load_state_dict(work["sink"])
        self.train_source.adopt_open_groups(work["open_groups"], work["reopened"])
        self.dispatcher.resume_open_work(
            [group for group in work["groups"] if group.env_name in names], work["episodes"]
        )
        self.staged.extend(result for result in work["results"] if result_env_name(result) in names)
        batch: TrainBatch | None = work["batch"]
        if batch is not None:
            cohort = batch.cohort
            episodes = [episode for episode in cohort.episodes if episode.env.name in names]
            resumed = TrainBatch(
                cohort=TrainEpisodes(episodes, cohort.sampled_trace_ids, cohort.admitted, cohort.cancelled),
                samples=[sample for sample in batch.samples if sample.env_name in names],
            )
            self.step_loop.move(Phase.SHIPPING, resumed)
        counts = count_open_work(work)
        get_logger().info(
            f"Resumed the rollouts of step {self.resume_step}: {counts['in_queue']} in-queue episodes, "
            f"{counts['restorable']} in-flight continue from a restore point, {counts['restart']} in-flight start over"
        )

    async def finish_rollout_ckpt(
        self,
        step: int,
        work: dict,
        unused: list[RestoreRef],
        seconds: dict[str, float],
        coverage: dict[str, float],
        skipped: Counter[str],
    ) -> None:
        """Report ``step``'s completed rollout checkpoint, then delete the snapshots
        nothing restores from anymore. ``unused`` are restore points the checkpoint does
        not reference; ``coverage`` counts what the save of its restore points took and
        missed (``save_listed``)."""
        # The snapshots of ``unused`` were recorded for this step at the save; recording
        # only those the checkpoint references orphans them.
        self.ckpt_manager.snapshots.record(step, owned_snapshots(work))
        counts = count_open_work(work)
        rollouts = self.ckpt_manager.get_ckpt_path(step) / ROLLOUTS_DIR
        for restore in unused:
            Path(restore.path).unlink(missing_ok=True)
        size = await asyncio.to_thread(directory_size, rollouts)
        window = coverage.pop("window", None)
        if window is not None:
            seconds = seconds | {"window": window}
        if step >= self.ckpt_manager.rollout_stats.get("step", -1):
            self.ckpt_manager.rollout_stats = {
                "step": float(step),
                **{name: float(count) for name, count in counts.items()},
                **coverage,
                **{f"time/{name}": value for name, value in seconds.items()},
                "bytes": float(size),
            }
        get_logger().info(
            f"Saved checkpoint at step {step} with {counts['in_queue']} in-queue episodes, "
            f"{counts['restorable']} in-flight with a restore point, {counts['restart']} in-flight starting over | "
            + " ".join(f"{name}={format_time(value)}" for name, value in seconds.items())
            + f" | {size / 2**20:.1f} MiB"
        )
        if coverage:
            missed = {name.removeprefix("missed/"): int(count) for name, count in coverage.items() if "/" in name}
            get_logger().info(
                f"Restore points of step {step}: {int(coverage['restored'])} of {int(coverage['listed'])} rollouts "
                f"in flight at the cut, in a save open for {format_time(window or 0.0)}; missed "
                + (", ".join(f"{name}={count}" for name, count in missed.items() if count) or "none")
            )
        if counts["restart"]:
            reasons = "; ".join(f"{count}x {reason}" for reason, count in skipped.most_common())
            get_logger().warning(
                f"{counts['restart']} in-flight rollouts of step {step} have no restore point and start over on "
                f"resume: {reasons or 'they finished before their memory checkpoint, or their worker did not reply'}"
            )
        if step in self.control_steps:
            self.controller.mark_saved(step)
        await self.sweep_snapshots()

    async def sweep_snapshots(self, final: bool = False) -> None:
        """Delete the box snapshots this run owns that nothing restores from anymore
        (``SnapshotLedger.sweep``). Best effort: what an env worker did not delete stays
        in the ledger for the next sweep. ``final`` is the sweep of a run that ends: no
        later sweep sees the step directories the trainer removes after its last
        checkpoint, so the snapshots of those steps go now."""
        ledger = self.ckpt_manager.snapshots
        kept = None
        if final and self.config.ckpt is not None:
            ckpt = self.config.ckpt
            steps = get_all_ckpt_steps(self.ckpt_manager.ckpt_dir)

            def kept(recorded: list[int]) -> set[int]:
                return kept_rl_ckpt_steps(
                    sorted({*steps, *recorded}), self.ckpt_manager.ckpt_dir, ckpt.keep_last, ckpt.keep_interval
                )

        for env in self.train_envs:
            late, env.late_restores = env.late_restores, []
            ledger.orphan([*env.orphan_snapshots, *(restore.snapshot for restore in late)])
            env.orphan_snapshots.clear()
            for restore in late:
                Path(restore.path).unlink(missing_ok=True)
        try:
            deleted = await ledger.sweep(self.ckpt_manager.ckpt_dir, next(iter(self.train_envs)).discard, kept)
        except Exception as error:  # noqa: BLE001 - the snapshots stay in the ledger
            get_logger().warning(f"Deleting unused rollout snapshots failed: {error!r}")
            return
        if deleted:
            get_logger().debug(f"Deleted {deleted} rollout snapshots that no checkpoint restores from")

    def apply_config_update(self) -> None:
        """Apply a queued config update from the step about to be collected. Runs right after
        shipping, before anything is dispatched for that step; running episodes keep their
        settings and nothing is cancelled."""
        self.controller.apply_update(self.progress.step, self.apply_config)

    def check_config(self, raw: dict) -> tuple[OrchestratorConfig, list[ConfigChange]]:
        """Validate a submitted config; a new draft must be able to replace the served one in place."""
        config, changes = validate_update(self.config, raw)
        if (
            self.draft_loader is not None
            and config.speculative_decoding.draft != self.config.speculative_decoding.draft
        ):
            try:
                check_draft_swap(
                    local_draft_dir(str(self.launch_draft)), local_draft_dir(str(config.speculative_decoding.draft))
                )
            except (OSError, ValueError) as error:
                raise InvalidConfigError(f"The draft cannot replace the served draft: {error}") from error
        return config, changes

    def revert_rejected_draft(self) -> None:
        """Revert a draft that failed to load as a new config revision, so the live config, its records
        and checkpoints name the draft the engines serve."""
        rejected = self.draft_loader.take_rejected() if self.draft_loader is not None else None
        if rejected is None or self.config.speculative_decoding.draft != rejected:
            return
        config = self.config.model_copy(deep=True)
        config.speculative_decoding.draft = self.draft_loader.good
        change = ConfigChange(path="speculative_decoding.draft", old=str(rejected), new=str(self.draft_loader.good))
        if self.controller is None:
            self.apply_config(config, [change])
            return
        with self.controller.lock:
            self.apply_config(config, [change])

    def apply_config(self, config: OrchestratorConfig, changes: list[ConfigChange]) -> None:
        self.config_revision += 1
        update = ConfigUpdate(
            revision=self.config_revision, step=self.progress.step, config=config, changes=tuple(changes)
        )
        self.config = config
        for component in self.reconfigurables:
            component.reconfigure(update)
        logged = ", ".join(f"{change.path}: {change.old!r} -> {change.new!r}" for change in changes) or "no changes"
        get_logger().info(f"Applied config revision {update.revision} from step {update.step}: {logged}")
        self.write_config_record(update.step, changes)

    def restore_live_config(self, launch: OrchestratorConfig) -> OrchestratorConfig:
        """Resume the live updates checkpointed at the resume step: each value the launch config
        left as the checkpointed run was launched with resumes from the checkpoint, and every
        value it changed wins. Checkpoints without configs resume with the launch config."""
        state = self.ckpt_manager.read_config_state(self.resume_step, resume_path(launch))
        if state is None:
            return launch
        merged = merge_resumed_config(state["base"], state["applied"], self.launch_config)
        try:
            config = OrchestratorConfig.model_validate(merged)
        except ValidationError as error:
            raise ValueError(
                f"The launch config merged with the live updates checkpointed at step {self.resume_step} "
                f"is invalid; change the launch config to resolve it:\n{error}"
            ) from error
        self.config_revision = state["revision"]
        changes = diff_config(launch, config).changes
        if changes:
            restored = ", ".join(f"{change.path}: {change.old!r} -> {change.new!r}" for change in changes)
            get_logger().info(f"Restored live config updates (revision {self.config_revision}): {restored}")
            self.write_config_record(self.resume_step + 1, changes, config)
        return config

    def write_config_record(
        self, step: int, changes: list[ConfigChange], config: OrchestratorConfig | None = None
    ) -> None:
        """Record the config in effect from ``step`` and how it differs from the one before."""
        config = config or self.config
        updates_dir = get_config_dir(config.output_dir) / "updates"
        updates_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "revision": self.config_revision,
            "step": step,
            "changes": [change.model_dump(mode="json") for change in changes],
            "config": dump_resolved_config(config),
        }
        (updates_dir / f"rev_{self.config_revision}.json").write_text(json.dumps(record, indent=2))

    def config_state(self) -> dict:
        """The configs a checkpoint records. Saved after shipping step S, it holds the config
        that applies from S + 1, the step a resume from S continues at."""
        return {
            "base": self.launch_config,
            "applied": dump_resolved_config(self.config),
            "revision": self.config_revision,
        }

    async def serve_control(self) -> None:
        """Apply each submitted pause or checkpoint on the event loop, also while a send blocks on
        the trainer."""
        while True:
            await self.control_requested.wait()
            self.control_requested.clear()
            self.apply_control()

    def update_dispatch_gate(self) -> None:
        """Pause/resume the dispatcher based on how far the in-flight batch runs
        ahead of ``policy.version``. ``progress.step`` is always the batch being
        collected — advanced right after shipping — so both call sites (ship time
        here, policy update in ``on_new_version``) share one lead formula. Steps
        are 1-indexed while policy versions stay 0-indexed, so the shipped-batch
        count is ``progress.step - 1``."""
        lead = (self.progress.step - 1) - self.policy.version
        gate = self.dispatcher.dispatch_allowed
        was_set = gate.is_set()
        if lead > TARGET_LAG:
            if was_set:
                get_logger().info(
                    f"Pausing dispatcher until inference applies policy v{self.progress.step - 1 - TARGET_LAG} "
                    f"(currently v{self.policy.version})"
                )
            gate.clear()
        else:
            if not was_set:
                get_logger().info(f"Resuming dispatcher (policy v{self.policy.version})")
            gate.set()

    async def on_policy_update(self, _step: int) -> None:
        """Refresh policy-dependent state after inference applies new weights."""
        self.update_dispatch_gate()
        self.version_advanced.set()

    async def finish_rollout_checkpoints(self, timeout: float | None = None) -> bool:
        """Close open captures and finish pending checkpoints before publishing the final step."""
        self.stopping = True
        checkpoints = list(self.rollout_checkpoints.items())
        await asyncio.gather(*(self.close_rollout_save(checkpoint) for _, checkpoint in checkpoints))
        tasks = {checkpoint.task: step for step, checkpoint in checkpoints if checkpoint.task is not None}
        if not tasks:
            return True
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in done:
            step = tasks[task]
            if not task.cancelled() and (error := task.exception()) is not None:
                get_logger().error(f"The rollout checkpoint of step {step} failed: {error!r}")
            self.rollout_checkpoints.pop(step, None)
        return not pending

    async def stop(self, clean_exit: bool) -> None:
        """Bounded best-effort teardown of all components. Has a global
        timeout so a wedged peer can't keep the process alive forever —
        training artifacts are already persisted before this is reached."""

        async def teardown() -> None:
            get_logger().debug("Closing batch sender")
            self.sender.close()
            await self.finish_rollout_checkpoints()
            if self.release_future is not None:
                await self.release_future
            if self.dispatcher is not None:
                get_logger().debug("Stopping dispatcher")
                await self.dispatcher.stop()
            if self.watcher is not None:
                get_logger().debug("Stopping weight watcher")
                await self.watcher.stop()
                # The stop lets a running pending hook finish, which may start a checkpoint.
                await self.finish_rollout_checkpoints()
            if clean_exit and self.saves_rollouts:
                await self.sweep_snapshots(final=True)
            if self.periodic_logger is not None:
                await self.periodic_logger.stop()
            if self.lag_task is not None:
                await safe_cancel(self.lag_task)
                self.lag_task = None
            for task in self.component_tasks:
                await safe_cancel(task)
            self.component_tasks.clear()
            if self.inference_metrics is not None:
                get_logger().debug("Stopping inference metrics collector")
                await self.inference_metrics.stop()
            if self.clients is not None:
                await self.clients.aclose()
            if self.admin_plane is not None:
                await self.admin_plane.aclose()
            if self.train_envs is not None:
                get_logger().debug("Stopping train env clients")
                for env in self.train_envs:
                    await env.aclose()

        get_logger().info("Stopping orchestrator components")
        t0 = time.perf_counter()
        task = asyncio.create_task(teardown())
        _, pending = await asyncio.wait({task}, timeout=SHUTDOWN_TIMEOUT_S)
        if pending:
            get_logger().warning(
                f"Orchestrator shutdown did not complete within {SHUTDOWN_TIMEOUT_S}s; "
                "forcing process exit. Training artifacts are already persisted."
            )
            os._exit(0 if clean_exit else 1)
        await task
        get_logger().debug(f"Stopped orchestrator components in {format_time(time.perf_counter() - t0)}")


def resolve_resume_step(config: OrchestratorConfig, ckpt_manager: CheckpointManager) -> int | None:
    """The checkpoint step a run resumes from, None to start from scratch."""
    if config.resume is None:
        return None
    if config.resume.dir is not None:
        return config.resume.dir_step
    if config.resume.step is not None:
        return config.resume.step
    return resolve_latest_ckpt_step(ckpt_manager.ckpt_dir, ckpt_manager.ckpt_dir)


def resume_path(config: OrchestratorConfig) -> Path | None:
    """An external checkpoint's orchestrator directory when forking another run, else None."""
    if config.resume is None or config.resume.dir is None:
        return None
    return config.resume.dir / "orchestrator"


@clean_exit
async def run_orchestrator(config: OrchestratorConfig) -> None:
    """Top-level entrypoint. Wrapped in ``@clean_exit`` so wandb is flushed
    on exit (success or crash); keeps that out of the class.
    """
    await Orchestrator(config).start()


def main() -> None:
    from prime_rl.utils.config import cli
    from prime_rl.utils.process import set_proc_title

    set_proc_title("Orchestrator")
    import uvloop

    uvloop.install()
    asyncio.run(run_orchestrator(cli(OrchestratorConfig)))


if __name__ == "__main__":
    main()
