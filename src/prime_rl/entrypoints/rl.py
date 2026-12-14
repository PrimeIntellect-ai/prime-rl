import json
import os
import sys
from pathlib import Path

from prime_rl.components.mooncake import require_mooncake_store
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.dashboard import ensure_dashboard, log_run_links, run_links
from prime_rl.entrypoints.node_agent import local_agent
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, submit_sbatch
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
    get_log_dir,
    prepare_attempt_dirs,
    prepare_run,
    write_config,
    write_launch_artifacts,
)
from prime_rl.utils.process import set_proc_title

RL_CONFIG = "rl.json"
RL_SBATCH = "rl.sbatch"

SPLITS = ("train", "eval")


def rl_local(config: RLConfig):
    assert config.deployment.type == "single_node"

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )

    keys = list(config.components())
    config_dir, log_dir = start_attempt(config, write_bundle(config, config.run_dir), not config.dry_run)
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

    environ = {**os.environ, "WANDB_PROGRAM": "uv run rl", "WANDB_ARGS": json.dumps(sys.argv)}
    with local_agent(config_dir, environ) as agent:
        logger.success("Launcher complete")
        log_run_links(dashboard_url, run_links(config.run_dir, log_dir, config.monitors, agent.failed))
        if code := agent.wait():
            raise SystemExit(code)
    logger.success("Training finished!")


def write_slurm_script(config: RLConfig) -> tuple[Path, Path]:
    """Write the SLURM script of ``config`` and the files its job reads. Return the script and the job's log dir."""
    assert config.slurm is not None
    logger = get_logger()
    template = load_slurm_template(config.slurm)
    common = dict(
        **config.slurm.template_vars,
        output_dir=config.run_dir,
        launcher_log_dir=get_launcher_log_dir(config.run_dir),
        gpus_per_node=config.deployment.gpus_per_node,
    )
    if config.deployment.type == "single_node":
        # The job runs this config locally, in the attempt allocated here: `rl @ rl.json --slurm None`.
        config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
        write_launch_artifacts(config_dir, "rl")
        write_config(config_dir / RL_CONFIG, config)
        logger.info(f"Configs:\n{format_config_message(config_dir, 'rl', [('rl', config_dir / RL_CONFIG)])}")
        script = template.render(
            **common,
            config_path=config_dir / RL_CONFIG,
            config_dir=config_dir,
            log_dir=log_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
        )
    else:
        # The job allocates its attempt from the launch files (prepare-attempt), so a requeued job gets a new one.
        bundle = write_bundle(config, config.run_dir)
        components = [("rl", bundle / RL_CONFIG), *component_config_entries(bundle, list(config.components()))]
        logger.info(f"Launch files:\n{format_config_message(bundle, 'rl', components)}")
        num_nodes = config.deployment.num_train_nodes + config.deployment.total_infer_nodes
        ckpt_dir = get_ckpt_dir(config.ckpt.output_dir or config.run_dir) if config.ckpt else None
        script = template.render(
            **common,
            **node_agent_template_vars(bundle, num_nodes, ckpt_dir, config.slurm.cleanup_grace_period),
            run_name=config.run.name,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes,
        )
        log_dir = get_log_dir(config.run_dir) / "latest"

    script_path = get_launcher_dir(config.run_dir) / RL_SBATCH
    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.run_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)
    logger.info(f"Wrote SLURM script to {script_path}")
    return script_path, log_dir


def rl_slurm(config: RLConfig):
    assert config.slurm is not None

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"), json_logging=config.log.json_logging
    )
    script_path, log_dir = write_slurm_script(config)
    keys = list(config.components())
    env_names = {split: env_worker_pool_names(keys, split) for split in SPLITS}
    if config.deployment.type == "single_node":
        log_message = format_log_message(
            log_dir=log_dir, trainer=True, orchestrator=True, inference=True, env_names=env_names
        )
    else:
        has_infer = config.deployment.infer_nodes_per_replica > 0
        log_message = format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=has_infer,
            inference=has_infer,
            env_names=env_names,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes if has_infer else 0,
        )

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

    submit_sbatch(script_path, log_message)
    log_run_links(dashboard_url)


def prepare_attempt(config: RLConfig) -> None:
    """Prepare the run dir for an attempt of ``config``: drop the rollouts and broadcasts past the resume step, and
    download the model.

    When resuming, anything past the resume step is stale. When training from scratch, every existing step
    directory is stale: a fresh run in a dirty run dir would pick up rollouts from a previous run, and the
    orchestrator would see a negative async level."""
    ckpt_dir = get_ckpt_dir(config.ckpt.output_dir if config.ckpt and config.ckpt.output_dir else config.run_dir)
    require_orchestrator = not config.rollout_transport.retain and not config.trainer.data.fake
    if config.resume is not None and config.resume.dir is None and config.resume.step is None:
        step = resolve_remote_rl_resume(
            config.trainer_config().ckpt, ckpt_dir, require_orchestrator=require_orchestrator
        )
    else:
        step = resolve_resume_step(
            config.resume, ckpt_dir, orchestrator_ckpt_dir=ckpt_dir if require_orchestrator else None
        )
    if step is not None:
        get_logger().info(f"Resuming from step {step}, cleaning future rollouts and broadcasts")
    else:
        get_logger().info("Training from scratch, cleaning any stale rollouts and broadcasts")
    clean_resume_state(config.run_dir, step)

    from prime_rl.utils.hf import pre_download_model

    pre_download_model(config.trainer.model.name, skip_weights=config.trainer.model.init.type == "scratch")


def rl(config: RLConfig):
    require_mooncake_store(config.inference, slurm=config.slurm)
    prepare_run(config, config.ckpt.output_dir if config.ckpt else None)
    get_logger().info("Starting RL run")

    from prime_rl.monitors.prime import launch_run

    # On SLURM the job registers the run: the in-job `rl` (single node) or the
    # batch script's run owner (multi node), so that a live process owns its status.
    if config.slurm is not None:
        rl_slurm(config)
        return
    with launch_run(config, None if config.dry_run else config.monitors.prime):
        rl_local(config)


def resolve_remote_rl_resume(
    ckpt: TrainerCheckpointConfig | None,
    ckpt_dir: Path,
    *,
    require_orchestrator: bool = True,
) -> int | None:
    """Resolve the latest resumable RL step across disk and ``ckpt.remote``."""
    from prime_rl.utils.ckpt_store import RemoteSteps, list_remote_steps, resolve_latest_step

    remote_steps = RemoteSteps()
    remote_dir = None
    if ckpt is not None and ckpt.remote is not None:
        from obstore.store import from_url

        remote_dir = ckpt.remote.dir
        remote_steps = list_remote_steps(from_url(remote_dir))
    return resolve_latest_step(ckpt_dir, remote_steps, require_orchestrator=require_orchestrator, remote_dir=remote_dir)


def main():
    set_proc_title("Launcher")
    check_mode("rl")
    rl(cli(RLConfig))


if __name__ == "__main__":
    main()
