"""Evals: one epoch of every configured eval source against the weights the inference
server currently serves.

Every episode streams through the monitors as it arrives; a finished epoch also goes to
the platform when ``monitors.prime`` is set. An interrupted run resumes with
``--resume`` from its trace stream: the landed episodes rejoin the epoch and only the
rollouts still owed run (``prime_rl.eval.resume``)."""

from __future__ import annotations

from prime_rl import monitors
from prime_rl.configs.base import dump_resolved_config
from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.eval import resume
from prime_rl.eval.runner import EvalRunner
from prime_rl.orchestrator.envs import PoolLauncher
from prime_rl.utils.logger import get_logger
from prime_rl.utils.utils import clean_exit


class Eval:
    def __init__(self, config: EvalConfig) -> None:
        self.config = config
        self.runner = EvalRunner(config, run_dir=config.run_dir, run_name=config.run.name)

    async def run(self, *, start_pools: PoolLauncher | None = None) -> None:
        config = self.config
        landed: list[resume.ArchivedEpisode] = []
        if config.resume:
            # read and set aside before the monitors start: the resumed attempt writes a fresh stream
            landed = resume.take_landed(config.run_dir, config)
        get_logger().info(f"Initializing monitors ({config.monitors})")
        await monitors.setup(
            producer="eval",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.run_dir,
            run_config=config,
            eval_env_names=[source.resolved_name for source in config.source],
            overview_flavor="eval",
        )
        resume.stamp_config(config.run_dir, dump_resolved_config(config))
        await self.runner.setup()
        fired, restored = self.runner.eval_source.trigger(0, completed=landed)
        del landed
        if config.resume:
            total_restored = len(restored) + self.runner.eval_source.total_restored_count()
            get_logger().info(
                f"Resuming from the trace stream: {total_restored} episodes restored, "
                f"{self.runner.eval_source.total_queued_rollouts()} rollouts owed"
            )

        if self.runner.defer_workers:
            needed = self.runner.eval_source.queued_sources()
            if start_pools is not None:
                start_pools(needed)
            await self.runner.connect_for_resume(needed)

        await self.runner.start()
        await self.runner.run_epoch(fired, 0, restored=restored)
        await self.runner.drain()


@clean_exit
async def run_eval(config: EvalConfig, *, start_pools: PoolLauncher | None = None) -> None:
    evaluation = Eval(config)
    try:
        await evaluation.run(start_pools=start_pools)
        # Finalize only on a clean exit — a crashed run must not mark itself completed.
        await monitors.finalize()
    finally:
        await evaluation.runner.stop()
