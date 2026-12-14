import json
import os
import sys
from pathlib import Path

from prime_rl.components.mooncake import require_mooncake_store
from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.configs.components.trainer.data import BaseValConfig
from prime_rl.configs.entrypoints._supervised import SupervisedConfig
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.dashboard import ensure_dashboard, log_run_links, run_links
from prime_rl.entrypoints.node_agent import local_agent
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, submit_sbatch
from prime_rl.scripts.resume_cleanup import clean_resume_state, resolve_resume_step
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


def write_slurm_script(config: SupervisedConfig) -> tuple[Path, Path]:
    """Write the SLURM script of ``config`` and the files its job reads. Return the script and the job's log dir."""
    assert config.slurm is not None
    entrypoint = config.entrypoint
    logger = get_logger()
    template = load_slurm_template(config.slurm)
    common = dict(
        **config.slurm.template_vars,
        output_dir=config.run_dir,
        launcher_log_dir=get_launcher_log_dir(config.run_dir),
        gpus_per_node=config.deployment.gpus_per_node,
        entrypoint=entrypoint,
    )
    if config.deployment.type == "multi_node":
        # The job allocates its attempt from the launch files (prepare-attempt), so a requeued job gets a new one.
        bundle = write_bundle(config, config.run_dir)
        keys = list(config.components())
        components = [(entrypoint, bundle / f"{entrypoint}.json"), *component_config_entries(bundle, keys)]
        logger.info(f"Launch files:\n{format_config_message(bundle, entrypoint, components)}")
        num_infer_nodes = config.deployment.num_infer_nodes if config.eval is not None else 0
        ckpt_dir = get_ckpt_dir(ckpt_output_dir(config.run_dir, config.ckpt)) if config.ckpt else None
        script = template.render(
            **common,
            **node_agent_template_vars(
                bundle,
                config.deployment.num_train_nodes + num_infer_nodes,
                ckpt_dir,
                config.slurm.cleanup_grace_period,
            ),
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=num_infer_nodes,
            prl_run_id=os.environ["PRL_RUN_ID"],
            run_name=config.run.name,
        )
        log_dir = get_log_dir(config.run_dir) / "latest"
    else:
        # The job runs this config locally, in the attempt allocated here: `<entrypoint> @ <entrypoint>.json
        # --slurm None`.
        config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
        write_launch_artifacts(config_dir, entrypoint)
        config_path = write_config(config_dir / f"{entrypoint}.json", config)
        logger.info(f"Configs:\n{format_config_message(config_dir, entrypoint, [(entrypoint, config_path)])}")
        script = template.render(
            **common,
            config_path=config_path,
            config_dir=config_dir,
            log_dir=log_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
        )

    script_path = get_launcher_dir(config.run_dir) / f"{entrypoint}.sbatch"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.run_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)
    logger.info(f"Wrote SLURM script to {script_path}")
    return script_path, log_dir


def launch_slurm(config: SupervisedConfig):
    """Run SFT training and its online-eval deployment in one SLURM allocation."""
    assert config.slurm is not None

    logger = setup_logger(config.log.level or "info", json_logging=config.log.json_logging)
    logger.info(f"Starting {config.entrypoint} run")
    script_path, log_dir = write_slurm_script(config)

    online_eval = config.deployment.type == "multi_node" and config.eval is not None
    keys = list(config.components())
    num_nodes = config.deployment.num_train_nodes if config.deployment.type == "multi_node" else 1
    log_message = format_log_message(
        log_dir=log_dir,
        trainer=True,
        num_train_nodes=num_nodes,
        online_eval=online_eval,
        inference=online_eval,
        env_names={"eval": env_worker_pool_names(keys, "eval")} if online_eval else None,
        num_infer_nodes=config.deployment.num_infer_nodes if online_eval else 0,
    )

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

    submit_sbatch(script_path, log_message)
    log_run_links(dashboard_url)


def launch_local(config: SupervisedConfig):
    """Run SFT training locally with process monitoring and cleanup."""
    assert config.deployment.type == "single_node"
    entrypoint = config.entrypoint

    logger = setup_logger(config.log.level or "info", json_logging=config.log.json_logging)
    logger.info(f"Starting {entrypoint} run")
    keys = list(config.components())
    config_dir, log_dir = start_attempt(config, write_bundle(config, config.run_dir), not config.dry_run)
    components = [(entrypoint, config_dir / f"{entrypoint}.json"), *component_config_entries(config_dir, keys)]
    logger.info(f"Configs:\n{format_config_message(config_dir, entrypoint, components)}")
    if config.dry_run:
        logger.success("Dry run complete. To start the run locally, remove --dry-run from your command.")
        return

    logger.info(
        format_log_message(
            log_dir=log_dir,
            trainer=True,
            online_eval=config.eval is not None,
            inference=config.inference is not None,
            env_names={"eval": env_worker_pool_names(keys, "eval")},
        )
    )
    dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

    environ = {**os.environ, "WANDB_PROGRAM": f"uv run {entrypoint}", "WANDB_ARGS": json.dumps(sys.argv)}
    with local_agent(config_dir, environ) as agent:
        logger.success("Launcher complete")
        log_run_links(dashboard_url, run_links(config.run_dir, log_dir, config.monitors, agent.failed))
        if code := agent.wait():
            raise SystemExit(code)
    logger.success("Training finished!")


def clean_stale_eval_artifacts(config: SupervisedConfig) -> None:
    """Remove eval artifacts a previous run left behind: weight broadcasts and rollout
    trace dirs — everything on a fresh start, steps past the resume step on resume.
    Without this the online-eval process would replay stale broadcasts (and then skip the
    re-trained ones at the same steps), and the append-only trace files would mix two
    policies' rollouts under one step."""
    logger = setup_logger(config.log.level or "info")
    if os.environ.get("NEVER_CLEAN"):
        logger.warning("NEVER_CLEAN is set - keeping stale weight broadcasts; the online-eval process may replay them")
        return
    step = resolve_resume_step(config.resume, get_ckpt_dir(ckpt_output_dir(config.run_dir, config.ckpt)))
    clean_resume_state(config.run_dir, step)


def prepare_attempt(config: SupervisedConfig) -> None:
    """Prepare the run dir for an attempt of ``config``: drop stale eval artifacts, and download the model and
    data."""
    if config.eval is not None:
        clean_stale_eval_artifacts(config)

    from prime_rl.utils.hf import pre_download_data, pre_download_model

    pre_download_model(config.model.name, skip_weights=config.model.init.type == "scratch")
    pre_download_data(config.data, config.env_vars)
    if isinstance(config.val, BaseValConfig):
        pre_download_data(config.val.data, config.env_vars)


def launch(config: SupervisedConfig):
    require_mooncake_store(config.inference, slurm=config.slurm)
    prepare_run(config, config.ckpt.output_dir if config.ckpt else None)

    from prime_rl.monitors.prime import launch_run

    # On SLURM the job registers the run: the in-job entrypoint (single node) or the
    # batch script's run owner (multi node), so that a live process owns its status.
    if config.slurm is not None:
        launch_slurm(config)
        return
    with launch_run(config, None if config.dry_run else config.monitors.prime):
        launch_local(config)
