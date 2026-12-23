"""Online evals: evaluate the trainer's weight broadcasts as they appear.

Started as the ``online-eval`` component of an ``sft`` run (``prime_rl.components.online_eval``)
next to the trainer. The process watches a broadcasts directory for offered weight broadcasts through a
``WeightReceiver`` (announced by their ``.sender_ready`` marker), moves the inference
server onto each of them, and runs the due eval sources against the updated weights,
sequentially per broadcast so every epoch measures exactly one policy version. Every
offered broadcast must be received, even when no eval is due — the trainer blocks inside
the handshake until the receiver acknowledges. By default, a newer checkpoint cancels
unfinished episodes from the prior version; ``cancel_on_new_checkpoint = false`` drains
every epoch instead."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from prime_rl import monitors
from prime_rl.configs.base import copy_validated, dump_resolved_config
from prime_rl.configs.blocks.weight_broadcast import FileSystemWeightBroadcastConfig
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.eval.gatekeeper import TaskBaseline
from prime_rl.eval.runner import POLL_INTERVAL_S, EvalRunner, load_champion_baselines
from prime_rl.orchestrator.clients import wire_inference_client
from prime_rl.orchestrator.types import EvalBatch
from prime_rl.scripts.resume_cleanup import resolve_online_eval_resume_step
from prime_rl.transports.weights.receiver import WeightReceiver, setup_weight_receiver
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import get_all_ckpt_steps, get_file_monitor_dir, pinned_attempt_dirs
from prime_rl.utils.utils import clean_exit
from prime_rl.utils.wiring import Wiring

# Budget for the trainer's startup broadcast: it is always coming, but only
# after the trainer has finished loading the model.
STARTUP_BROADCAST_TIMEOUT_S = 1200


@dataclass
class ChampionState:
    """In-session full-population Champion tracked per eval environment across weight broadcasts."""

    step: int | None
    mean_reward: float
    task_scores: dict[str, TaskBaseline]


class OnlineEval:
    def __init__(self, config: SFTOnlineEvalConfig) -> None:
        assert config.model is not None, "the sft launcher fills eval.model"
        self.config = config
        self.runner = EvalRunner(config, run_dir=config.output_dir, run_name=config.run_name)
        # The last weight-broadcast step already handled (evaluated or skipped).
        self.last_step = config.resume_step or 0
        self.receiver: WeightReceiver | None = None
        self.champions: dict[str, ChampionState] = {}
        self._champion_history: dict[str, list[ChampionState]] = {}
        self._deferred_pruned: dict[str, list[ChampionState]] = {}

    async def run(self) -> None:
        config = self.config
        get_logger().info(f"Initializing monitors ({config.monitors})")
        await monitors.setup(
            producer="online-eval",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.output_dir,
            run_config=config,
            eval_env_names=[source.resolved_name for source in config.source],
            overview_flavor="sft",
        )
        await self.runner.setup(skip_first_step=config.skip_first_step, is_resumed=config.resume_step is not None)
        await self._seed_champions()

        assert config.broadcasts_dir is not None  # resolved by the config validator
        # A hand-written config may omit the transport; broadcasts are then plain
        # filesystem checkpoints.
        weight_broadcast = config.weight_broadcast or FileSystemWeightBroadcastConfig()
        get_logger().info(f"Initializing weight broadcast ({weight_broadcast})")
        self.receiver = setup_weight_receiver(
            config.broadcasts_dir,
            weight_broadcast,
            admin_plane=self.runner.admin_plane,
            model_name=config.model,
        )
        await self.receiver.initialize()

        await self.runner.start()
        await self.watch()
        await self.runner.drain()
        get_logger().success("Online evals finished!")

    async def watch(self) -> None:
        """Evaluate each eligible weight broadcast as it appears."""
        config = self.config
        assert self.receiver is not None
        assert config.broadcasts_dir is not None

        # Rendezvous with the trainer's startup broadcast (v0 fresh, the checkpoint step
        # on resume) — always, for every transport: an in-memory trainer blocks inside
        # its startup broadcast until this receive, and for filesystem it guarantees the
        # served weights match the trainer's incoming policy.
        startup_step = config.resume_step or 0
        await self.receiver.sync_startup(startup_step, timeout=STARTUP_BROADCAST_TIMEOUT_S)
        self.runner.policy.version = startup_step

        if config.resume_step is None:
            # The first trigger fires every env (policy v0) unless ``skip_first_step``.
            await self.maybe_run_eval(step=0)
        elif config.retrigger_on_resume:
            # Re-fire evals at the resume step (e.g. after a crash that lost in-flight
            # evals); the startup rendezvous above already loaded its weights. The
            # final broadcast force-fires every env, exactly like the watch loop below.
            is_final = config.max_steps is not None and config.resume_step >= config.max_steps
            await self.maybe_run_eval(step=config.resume_step, force=is_final)

        get_logger().info(f"Watching {config.broadcasts_dir} for new weight broadcasts (max_steps={config.max_steps})")
        while True:
            steps = get_all_ckpt_steps(config.broadcasts_dir)
            published = {step: self.receiver.is_published(step) for step in steps}
            newest_published = max((step for step in steps if published[step]), default=None)
            # Also walk eval-due steps that are no longer on disk: broadcast cleaning
            # (the trainer keeps only the newest broadcast) can delete a step before
            # this scan sees it, and a vanished step would otherwise be skipped
            # without a trace.
            for step in sorted(set(steps) | self.deleted_due_steps(steps, newest_published)):
                if step <= self.last_step:
                    continue
                if step not in published:
                    get_logger().warning(
                        f"Weight broadcast for eval step {step} was deleted before it could be "
                        "evaluated (broadcast cleaning outpaced the evals process) - skipping its evals"
                    )
                    self.last_step = max(self.last_step, step)
                    continue
                if not published[step]:
                    # The trainer writes broadcasts in ascending order, so a marker-less
                    # step below a published one is an abandoned partial write (e.g. a
                    # crash mid-save), not one in progress — skip it instead of wedging.
                    if newest_published is None or newest_published < step:
                        break  # still being written — later steps can't be ready either
                    get_logger().warning(
                        f"Weight broadcast step {step} is not marked published but newer "
                        "broadcasts are - treating it as abandoned and skipping its evals"
                    )
                    self.last_step = max(self.last_step, step)
                    continue
                is_final = config.max_steps is not None and step >= config.max_steps
                await self.maybe_run_eval(step=step, reload_weights=True, force=is_final)
            if config.max_steps is not None and self.last_step >= config.max_steps:
                break
            await asyncio.sleep(POLL_INTERVAL_S)

    def next_published_step(self, step: int) -> int | None:
        """Return the first newer checkpoint offered by the trainer."""
        assert self.config.broadcasts_dir is not None
        assert self.receiver is not None
        return next(
            (
                candidate
                for candidate in get_all_ckpt_steps(self.config.broadcasts_dir)
                if candidate > step and self.receiver.is_published(candidate)
            ),
            None,
        )

    def deleted_due_steps(self, steps: list[int], newest_published: int | None) -> set[int]:
        """Eval-due steps up to the newest published broadcast that are missing from
        the broadcasts dir — the trainer wrote them (it broadcasts at every due step),
        so their absence means broadcast cleaning removed them before they were
        evaluated."""
        if newest_published is None:
            return set()
        due = {
            step
            for interval in self.runner.eval_source.intervals.values()
            for step in range(interval, newest_published + 1, interval)
        }
        return due - set(steps)

    def _champions_path(self) -> Path:
        return get_file_monitor_dir(self.config.output_dir) / "champions.json"

    def _record_champion(self, env_name: str, champion: ChampionState) -> None:
        self.champions[env_name] = champion
        history = [entry for entry in self._champion_history.get(env_name, []) if entry.step != champion.step]
        history.append(champion)
        self._champion_history[env_name] = history

    @staticmethod
    def _serialize_champion(champ: ChampionState) -> dict:
        return {
            "step": champ.step,
            "mean_reward": champ.mean_reward,
            "task_scores": {
                task_hash: {
                    "mean_reward": tb.mean_reward,
                    "durations": list(tb.durations),
                    "solved": tb.solved,
                }
                for task_hash, tb in champ.task_scores.items()
            },
        }

    @staticmethod
    def _deserialize_champion(entry: dict) -> ChampionState | None:
        scores = {
            task_hash: TaskBaseline(
                mean_reward=float(tb["mean_reward"]),
                durations=tuple(float(d) for d in tb.get("durations", ())),
                solved=bool(tb["solved"]) if tb.get("solved") is not None else None,
            )
            for task_hash, tb in entry.get("task_scores", {}).items()
        }
        if not scores:
            return None
        return ChampionState(step=entry.get("step"), mean_reward=float(entry["mean_reward"]), task_scores=scores)

    def _save_champions(self) -> None:
        """Persist in-session Champion history so resumed ``OnlineEval`` runs can restore
        the exact Champion active before ``resume_step`` (even when ``retrigger_on_resume``
        re-evaluates ``resume_step``)."""
        path = self._champions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, list[dict]] = {}
        for env_name in dict.fromkeys((*self._champion_history, *self._deferred_pruned)):
            entries = [
                *self._champion_history.get(env_name, ()),
                *self._deferred_pruned.get(env_name, ()),
            ]
            if entries:
                payload[env_name] = [self._serialize_champion(entry) for entry in entries]
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)

    def _load_saved_champions(self) -> None:
        path = self._champions_path()
        if not path.is_file():
            return
        raw = json.loads(path.read_text())
        resume_step = self.config.resume_step
        retrigger = self.config.retrigger_on_resume
        for env_name, raw_entries in raw.items():
            entries = raw_entries if isinstance(raw_entries, list) else [raw_entries]
            eligible: list[ChampionState] = []
            deferred: list[ChampionState] = []
            for raw_entry in entries:
                parsed = self._deserialize_champion(raw_entry)
                if parsed is None:
                    continue
                if resume_step is not None and parsed.step is not None:
                    if parsed.step > resume_step or (retrigger and parsed.step == resume_step):
                        deferred.append(parsed)
                        continue
                eligible.append(parsed)
            if deferred:
                self._deferred_pruned[env_name] = deferred
            if not eligible:
                continue
            self._champion_history[env_name] = eligible
            restored = eligible[-1]
            self.champions[env_name] = restored
            step_label = f"step {restored.step}" if restored.step is not None else "baseline_dir"
            get_logger().info(
                f"Restored Champion for {env_name} ({step_label}, "
                f"mean_reward={restored.mean_reward:.4f}, tasks={len(restored.task_scores)}) from {path}"
            )

    async def _seed_champions(self) -> None:
        """Restore persisted in-session Champions on resume, and seed any remaining envs from
        ``early_stop.baseline_dir`` when configured."""
        early_stop = self.config.early_stop
        if early_stop is None or early_stop.method == "none":
            return
        if self.config.resume_step is not None:
            await asyncio.to_thread(self._load_saved_champions)
        if early_stop.baseline_dir is None:
            return
        all_names = self.runner.eval_envs.names
        if all(name in self.champions for name in all_names):
            return
        loaded = await asyncio.to_thread(load_champion_baselines, early_stop.baseline_dir, all_names)
        use_pass_at_k = early_stop.pass_at_k_early_stop
        seeded = False
        for env_name, scores in loaded.items():
            if env_name in self.champions or not scores:
                continue
            group_size = self.runner.eval_sink.group_size_for(env_name)
            score_fn = (
                (lambda tb: tb.solved_score) if (use_pass_at_k and group_size > 1) else (lambda tb: tb.mean_reward)
            )
            mean_reward = sum(score_fn(tb) for tb in scores.values()) / len(scores)
            self._record_champion(env_name, ChampionState(step=None, mean_reward=mean_reward, task_scores=scores))
            seeded = True
            get_logger().info(
                f"Seeded initial Champion for {env_name} from {early_stop.baseline_dir} "
                f"(mean_reward={mean_reward:.4f}, tasks={len(scores)}, method={early_stop.method})"
            )
        if seeded:
            await asyncio.to_thread(self._save_champions)

    def champion_baselines_for(self, fired: list[str]) -> dict[str, dict[str, TaskBaseline]] | None:
        """Return current Champion per-task baselines for the fired environments."""
        early_stop = self.config.early_stop
        if early_stop is None or early_stop.method == "none":
            return None
        return {env_name: self.champions[env_name].task_scores for env_name in fired if env_name in self.champions}

    def update_champion(self, batch: EvalBatch) -> None:
        """Promote a full-population ``EvalBatch`` to the in-session Champion when it improves
        on the current Champion (or initializes the Champion on the first complete epoch)."""
        early_stop = self.config.early_stop
        if early_stop is None or early_stop.method == "none":
            return
        if batch.early_stopped:
            if self._deferred_pruned.pop(batch.env_name, None) is not None:
                self._save_champions()
            return
        if batch.accumulator.cancelled - batch.accumulator.pass_at_k_cancelled > 0:
            return
        pruned = self._deferred_pruned.pop(batch.env_name, None) is not None
        if not batch.task_scores:
            if pruned:
                self._save_champions()
            return

        use_pass_at_k = early_stop.pass_at_k_early_stop and batch.accumulator.group_size > 1
        score_fn = (lambda tb: tb.solved_score) if use_pass_at_k else (lambda tb: tb.mean_reward)
        mean_reward = sum(score_fn(tb) for tb in batch.task_scores.values()) / len(batch.task_scores)
        current = self.champions.get(batch.env_name)
        if current is None:
            self._record_champion(
                batch.env_name,
                ChampionState(step=batch.step, mean_reward=mean_reward, task_scores=dict(batch.task_scores)),
            )
            self._save_champions()
            get_logger().info(
                f"Initialized in-session Champion for {batch.env_name} at step {batch.step} "
                f"(mean_reward={mean_reward:.4f}, tasks={len(batch.task_scores)})"
            )
            return

        improved = batch.paired_delta > 0.0 if batch.paired_delta is not None else mean_reward > current.mean_reward
        if improved:
            delta = batch.paired_delta if batch.paired_delta is not None else mean_reward - current.mean_reward
            prev_label = f"step {current.step}" if current.step is not None else "baseline_dir"
            self._record_champion(
                batch.env_name,
                ChampionState(step=batch.step, mean_reward=mean_reward, task_scores=dict(batch.task_scores)),
            )
            self._save_champions()
            get_logger().success(
                f"Promoted step {batch.step} to new Champion for {batch.env_name} "
                f"(prev {prev_label}: {current.mean_reward:.4f} -> {mean_reward:.4f}, "
                f"delta={delta:+.4f}, tasks={len(batch.task_scores)})"
            )
        elif pruned:
            self._save_champions()

    async def maybe_run_eval(self, step: int, *, reload_weights: bool = False, force: bool = False) -> None:
        """Fire eligible envs for one checkpoint step and run the full epoch(s),
        reloading the inference weights first. No-op when no env is due — except
        that a live transport's broadcast must always be received (the trainer
        is blocked inside it), eval or no eval."""
        runner = self.runner
        if reload_weights:
            assert self.receiver is not None
            broadcast_dir = self.receiver.step_dir(step)
            if not self.receiver.is_published(step):
                get_logger().warning(f"No published weight broadcast for step {step} ({broadcast_dir}) - skipping eval")
                self.last_step = max(self.last_step, step)
                return

        # Trigger before the reload: the dispatcher only schedules eval in PREFER_EVAL,
        # so nothing dispatches until ``run_epoch`` switches modes below.
        fired, _ = runner.eval_source.trigger(step, force=force)
        self.last_step = max(self.last_step, step)

        if reload_weights:
            # Every offered version must be received: the trainer blocks inside
            # the handshake, so a failed receive fails the run loudly.
            get_logger().info(f"Updating inference weights to broadcast step {step} ({broadcast_dir})")
            await runner.dispatcher.on_version_pending(step)
            await self.receiver.receive(step)
            runner.policy.version = step
            await runner.dispatcher.on_new_version(step)
        else:
            runner.policy.version = step

        if not fired:
            return
        superseding_step = (lambda: self.next_published_step(step)) if self.config.cancel_on_new_checkpoint else None
        batches = await runner.run_epoch(
            fired,
            step,
            superseding_step=superseding_step,
            champion_baselines=self.champion_baselines_for(fired),
        )
        for batch in batches:
            self.update_champion(batch)


@clean_exit
async def run_online_eval(config: SFTOnlineEvalConfig) -> None:
    evaluation = OnlineEval(config)
    try:
        await evaluation.run()
        # Finalize only on a clean exit — a crashed run must not mark the run completed.
        await monitors.finalize()
    finally:
        await evaluation.runner.stop()


def wire_online_eval(config: SFTOnlineEvalConfig, wiring: Wiring) -> SFTOnlineEvalConfig:
    """``config`` with its client pointed at the run's inference on the hosts of ``wiring``."""
    client, roles = wire_inference_client(config.client, config.inference_metrics_roles, config.inference, wiring)
    return copy_validated(config, client=dump_resolved_config(client), inference_metrics_roles=roles)


def run(config: SFTOnlineEvalConfig) -> None:
    """Run the online evals of ``config`` in a process that ``start_component`` has set up."""
    config = wire_online_eval(config, Wiring.from_env())
    config.resume_step = resolve_online_eval_resume_step(config)
    # A launcher that mounts the configs elsewhere, read-only, pins no attempt: the evals then write no config.
    if (attempt := pinned_attempt_dirs()) is not None:
        config_dir, _ = attempt
        (config_dir / "online-eval.json").write_text(json.dumps(dump_resolved_config(config), indent=2))
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    asyncio.run(run_online_eval(config))
