"""Online evals: evaluate the trainer's weight broadcasts as they appear.

Spawned by the ``sft`` launcher (``python -m prime_rl.eval.online @ online-eval.json``)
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
import os

from prime_rl import monitors
from prime_rl.configs.base import dump_resolved_config
from prime_rl.configs.blocks.weight_broadcast import FileSystemWeightBroadcastConfig
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.eval.runner import POLL_INTERVAL_S, EvalRunner
from prime_rl.scripts.resume_cleanup import resolve_online_eval_resume_step
from prime_rl.transports.weights import WeightReceiver, setup_weight_receiver
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import get_all_ckpt_steps, prepare_attempt_dirs
from prime_rl.utils.process import set_proc_title
from prime_rl.utils.utils import clean_exit

# Budget for the trainer's startup broadcast: it is always coming, but only
# after the trainer has finished loading the model.
STARTUP_BROADCAST_TIMEOUT_S = 1200


class OnlineEval:
    def __init__(self, config: SFTOnlineEvalConfig) -> None:
        assert config.model is not None, "the sft launcher fills eval.model"
        self.config = config
        self.runner = EvalRunner(config, run_dir=config.output_dir)
        # The last weight-broadcast step already handled (evaluated or skipped).
        self.last_step = config.resume_step or 0
        self.receiver: WeightReceiver | None = None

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

    async def maybe_run_eval(self, step: int, *, reload_weights: bool = False, force: bool = False) -> None:
        """Fire eligible envs for one checkpoint step and run the full epoch(s),
        reloading the inference weights first. No-op when no env is due — except
        that a live transport's broadcast must always be received (the trainer
        is blocked inside it), eval or no eval."""
        runner = self.runner
        if self.receiver is not None and self.receiver.engines_pull:
            # The engines switch on their own: every eval holds them, the startup one included
            await self.run_eval_on_pulled_weights(step, force=force)
            return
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
        await runner.run_epoch(fired, step, superseding_step=superseding_step)

    async def run_eval_on_pulled_weights(self, step: int, *, force: bool = False) -> None:
        """The engines pull every version the trainer publishes, and the trainer never waits for the evals: hold the
        engines on v{step} for the epoch, so that it evaluates no other version. A version the engines left before it
        could be held is skipped."""
        runner, receiver = self.runner, self.receiver
        assert receiver is not None
        self.last_step = max(self.last_step, step)
        is_final = self.config.max_steps is not None and step >= self.config.max_steps
        if not runner.eval_source.due(step, force=force):
            # Fires nothing, but counts as the first trigger
            runner.eval_source.trigger(step, force=force)
            if is_final:
                # The trainer keeps its last version until the engines serve it
                await receiver.receive(step)
            return
        await runner.dispatcher.on_version_pending(step)
        try:
            held = await receiver.hold(step)
        finally:
            await runner.dispatcher.on_new_version(step)
        if not held:
            get_logger().warning(f"The engines moved past policy v{step} before its evals could start - skipping them")
            return
        renew = asyncio.create_task(receiver.renew(step))
        try:
            fired, _ = runner.eval_source.trigger(step, force=force)
            runner.policy.version = step
            receiver.mark_installed(step)
            superseding_step = (
                (lambda: self.next_published_step(step)) if self.config.cancel_on_new_checkpoint else None
            )
            if fired:
                await runner.run_epoch(fired, step, superseding_step=superseding_step)
        finally:
            renew.cancel()
            await receiver.release()


@clean_exit
async def run_online_eval(config: SFTOnlineEvalConfig) -> None:
    evaluation = OnlineEval(config)
    try:
        await evaluation.run()
        # Finalize only on a clean exit — a crashed run must not mark the run completed.
        await monitors.finalize()
    finally:
        await evaluation.runner.stop()


def main():
    set_proc_title("OnlineEvals")
    config = cli(SFTOnlineEvalConfig)
    config.resume_step = resolve_online_eval_resume_step(config)
    config_dir, log_dir = prepare_attempt_dirs(config.output_dir)
    os.environ["PRL_ATTEMPT_CONFIG_DIR"] = str(config_dir)
    os.environ["PRL_ATTEMPT_LOG_DIR"] = str(log_dir)
    (config_dir / "online-eval.json").write_text(json.dumps(dump_resolved_config(config), indent=2))
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    asyncio.run(run_online_eval(config))


if __name__ == "__main__":
    main()
