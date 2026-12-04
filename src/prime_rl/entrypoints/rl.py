import json
import os
import sys
from pathlib import Path

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.entrypoints.dashboard import ensure_dashboard, log_run_links, run_links
from prime_rl.entrypoints.node_agent import DONE_DIR, NodePlan, local_agent
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, node_map, submit_sbatch
from prime_rl.scripts.resume_cleanup import clean_resume_state, resolve_resume_step
from prime_rl.utils.config import check_mode, cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    env_worker_pool_names,
    format_config_message,
    format_log_message,
    get_ckpt_dir,
    get_launcher_dir,
    get_launcher_log_dir,
    prepare_attempt_dirs,
    prepare_run,
    write_component_configs,
    write_config,
    write_launch_artifacts,
)
from prime_rl.utils.process import (
    set_proc_title,
)

RL_CONFIG = "rl.json"
RL_SBATCH = "rl.sbatch"

SPLITS = ("train", "eval")


def write_configs(config: RLConfig, config_dir: Path) -> list[str]:
    """Write the resolved RL config and the config of every component it launches. Return the component keys."""
    write_config(config_dir / RL_CONFIG, config)
    components = config.components()
    write_component_configs(config_dir, components)
    return list(components)


def rl_local(config: RLConfig):
    assert config.deployment.type == "single_node"

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )

    config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
    write_launch_artifacts(config_dir, "rl")
    keys = write_configs(config, config_dir)
    components = [("rl", config_dir / RL_CONFIG), *component_config_entries(config_dir, keys)]
    logger.info(f"Configs:\n{format_config_message(config_dir, 'rl', components)}")

    if config.dry_run:
        logger.success("Dry run complete. To start an RL run locally, remove --dry-run from your command.")
        return

    logger.info(
        format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=True,
            inference=config.inference is not None,
            env_names={split: env_worker_pool_names(keys, split) for split in SPLITS},
        )
    )
    dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

    plan = NodePlan.local(
        config.placement(),
        config_dir=config_dir,
        log_dir=log_dir,
        done_dir=get_launcher_dir(config.run_dir) / DONE_DIR,
        processes=config.processes(),
    )
    environ = {**os.environ, "WANDB_PROGRAM": "uv run rl", "WANDB_ARGS": json.dumps(sys.argv)}
    with local_agent(plan, environ) as agent:
        logger.success("Launcher complete")
        log_run_links(dashboard_url, run_links(config.run_dir, log_dir, config.monitors, agent.failed))
        if code := agent.wait():
            raise SystemExit(code)
    logger.success("Training finished!")


def write_slurm_script(config: RLConfig, config_dir: Path, log_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    assert config.slurm is not None
    template = load_slurm_template(config.slurm)

    if config.deployment.type == "single_node":
        script = template.render(
            **config.slurm.template_vars,
            config_path=config_dir / RL_CONFIG,
            config_dir=config_dir,
            log_dir=log_dir,
            output_dir=config.run_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            gpus_per_node=config.deployment.gpus_per_node,
        )
    else:
        placement = config.placement()
        plan = NodePlan(
            config_dir=config_dir,
            log_dir=log_dir,
            done_dir=get_launcher_dir(config.run_dir) / DONE_DIR,
            processes=config.processes(),
            placement=placement,
            node_map=node_map(
                placement, config.deployment.num_infer_replicas, config.deployment.orchestrator_on_inference
            ),
            ckpt_dir=get_ckpt_dir(config.ckpt.output_dir or config.run_dir) if config.ckpt else None,
            grace_period=config.slurm.cleanup_grace_period,
        )
        script = template.render(
            **config.slurm.template_vars,
            **node_agent_template_vars(plan, config.inference),
            run_name=config.run.name,
            config_dir=config_dir,
            log_dir=log_dir,
            output_dir=config.run_dir,
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes,
            gpus_per_node=config.deployment.gpus_per_node,
        )

    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.run_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def rl_slurm(config: RLConfig):
    assert config.slurm is not None

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"), json_logging=config.log.json_logging
    )

    config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
    write_launch_artifacts(config_dir, "rl")

    if config.deployment.type == "single_node":
        # The job runs this config locally: `rl @ rl.json --slurm None`.
        write_config(config_dir / RL_CONFIG, config)
        logger.info(f"Configs:\n{format_config_message(config_dir, 'rl', [('rl', config_dir / RL_CONFIG)])}")
        keys = list(config.components())

        log_message = format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=True,
            inference=True,
            env_names={split: env_worker_pool_names(keys, split) for split in SPLITS},
        )
    else:
        # The job's run owner registers the Prime run with rl.json; the processes run the component configs.
        keys = write_configs(config, config_dir)
        components = [("rl", config_dir / RL_CONFIG), *component_config_entries(config_dir, keys)]
        logger.info(f"Configs:\n{format_config_message(config_dir, 'rl', components)}")

        has_infer = config.deployment.infer_nodes_per_replica > 0
        log_message = format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=has_infer,
            inference=has_infer,
            env_names={split: env_worker_pool_names(keys, split) for split in SPLITS},
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes if has_infer else 0,
        )

    script_path = get_launcher_dir(config.run_dir) / RL_SBATCH
    write_slurm_script(config, config_dir, log_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

    submit_sbatch(script_path, log_message)
    log_run_links(dashboard_url)


def rl(config: RLConfig):
    ckpt_output_dir = config.ckpt.output_dir if config.ckpt else None
    prepare_run(config, ckpt_output_dir)

    # Clean stale rollouts and broadcasts. When resuming, anything past the resume
    # step is stale. When training from scratch, every existing step directory is
    # stale — without this, a fresh run in a dirty run dir would pick up rollouts
    # from a previous run and the orchestrator would see a negative async level.
    get_logger().info("Starting RL run")
    ckpt_base = ckpt_output_dir if ckpt_output_dir is not None else config.run_dir

    ckpt_dir = get_ckpt_dir(ckpt_base)
    step = resolve_resume_step(config.resume, ckpt_dir, orchestrator_ckpt_dir=ckpt_dir)
    if config.resume is not None and config.resume.dir is None and config.resume.step is None:
        validate_remote_resume(config.trainer_config().ckpt, step)
    if step is not None:
        get_logger().info(f"Resuming from step {step}, cleaning future rollouts and broadcasts")
    else:
        get_logger().info("Training from scratch, cleaning any stale rollouts and broadcasts")
    clean_resume_state(config.run_dir, step)

    if not config.dry_run:
        from prime_rl.utils.hf import pre_download_model

        pre_download_model(config.trainer.model.name, skip_weights=config.trainer.model.init.type == "scratch")

    from prime_rl.monitors.prime import launch_run

    # On SLURM the job registers the run: the in-job `rl` (single node) or the
    # batch script's run owner (multi node), so that a live process owns its status.
    if config.slurm is not None:
        rl_slurm(config)
        return
    with launch_run(config, None if config.dry_run else config.monitors.prime):
        rl_local(config)


def validate_remote_resume(ckpt: TrainerCheckpointConfig | None, resume_step: int | None) -> None:
    """The orchestrator checkpoint is only on disk, so a trainer resuming from a later step in its remote would
    wait for an orchestrator that started from the disk's step."""
    if ckpt is None or ckpt.remote is None:
        return
    from obstore.store import from_url

    from prime_rl.trainer.ckpt_sync import get_remote_steps

    _, committed = get_remote_steps(from_url(ckpt.remote.dir))
    remote_step = max(committed, default=None)
    if remote_step is not None and (resume_step is None or remote_step > resume_step):
        raise ValueError(
            f"The trainer's 'ckpt.remote.dir' ({ckpt.remote.dir}) has step {remote_step}, but the latest checkpoint"
            f" in the run directory is {resume_step}. RL resumes from the run directory, since the orchestrator"
            " checkpoint is not uploaded: restore it there, or pass '--resume.step' with a step on disk."
        )


def main():
    set_proc_title("Launcher")
    check_mode("rl")
    rl(cli(RLConfig))


if __name__ == "__main__":
    main()
