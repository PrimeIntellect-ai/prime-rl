import json
import os
import sys
from pathlib import Path

from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.configs.components.trainer.data import BaseValConfig
from prime_rl.configs.entrypoints._supervised import SupervisedConfig
from prime_rl.entrypoints.dashboard import ensure_dashboard, log_run_links, run_links
from prime_rl.entrypoints.node_agent import DONE_DIR, NodePlan, local_agent
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, node_map, submit_sbatch
from prime_rl.scripts.resume_cleanup import clean_resume_state, resolve_resume_step
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    component_config_path,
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


def write_configs(config: SupervisedConfig, config_dir: Path, entrypoint: str) -> list[str]:
    """Write the resolved entrypoint config and the config of every component it launches. Return the component
    keys."""
    write_config(config_dir / f"{entrypoint}.json", config)
    components = config.components()
    write_component_configs(config_dir, components)
    return list(components)


def write_slurm_script(
    config: SupervisedConfig,
    config_path: Path,
    run_config_path: Path,
    log_dir: Path,
    script_path: Path,
    prl_run_id: str,
    entrypoint: str,
) -> None:
    """Write the SLURM script to disk. A single-node job runs ``config_path``; a multi-node
    job's processes run the component configs next to it, and its run owner registers the
    Prime run from ``run_config_path``."""
    assert config.slurm is not None
    template = load_slurm_template(config.slurm)

    if config.deployment.type == "single_node":
        script = template.render(
            **config.slurm.template_vars,
            config_path=config_path,
            config_dir=config_path.parent,
            log_dir=log_dir,
            output_dir=config.run_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            gpus_per_node=config.deployment.gpus_per_node,
            entrypoint=entrypoint,
        )
    else:
        placement = config.placement()
        plan = NodePlan(
            config_dir=config_path.parent,
            log_dir=log_dir,
            done_dir=get_launcher_dir(config.run_dir) / DONE_DIR,
            processes=config.processes(),
            placement=placement,
            node_map=node_map(placement),
            ckpt_dir=get_ckpt_dir(ckpt_output_dir(config.run_dir, config.ckpt)) if config.ckpt else None,
            grace_period=config.slurm.cleanup_grace_period,
        )
        script = template.render(
            **config.slurm.template_vars,
            **node_agent_template_vars(plan, config.inference if config.eval is not None else None),
            run_config_path=run_config_path,
            config_dir=config_path.parent,
            log_dir=log_dir,
            output_dir=config.run_dir,
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.num_infer_nodes if config.eval is not None else 0,
            gpus_per_node=config.deployment.gpus_per_node,
            prl_run_id=prl_run_id,
            run_name=config.run.name,
            entrypoint=entrypoint,
        )

    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.run_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def launch_slurm(config: SupervisedConfig, entrypoint: str):
    """Run SFT training and its online-eval deployment in one SLURM allocation."""
    assert config.slurm is not None

    logger = setup_logger(config.log.level or "info", json_logging=config.log.json_logging)

    online_eval = config.deployment.type == "multi_node" and config.eval is not None

    logger.info(f"Starting {entrypoint} run")
    config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
    write_launch_artifacts(config_dir, entrypoint)
    config_path = config_dir / f"{entrypoint}.json"
    if config.deployment.type == "multi_node":
        # The job's run owner registers the Prime run with the entrypoint config; the processes run the
        # component configs.
        keys = write_configs(config, config_dir, entrypoint)
        trainer_config_path = component_config_path(config_dir, "trainer")
        components = [(entrypoint, config_path), *component_config_entries(config_dir, keys)]
    else:
        # The job runs this config locally: `<entrypoint> @ <entrypoint>.json --slurm None`.
        write_config(config_path, config)
        trainer_config_path = config_path
        keys = list(config.components())
        components = [(entrypoint, config_path)]

    launcher_dir = get_launcher_dir(config.run_dir)
    logger.info(f"Configs:\n{format_config_message(config_dir, entrypoint, components)}")
    script_path = launcher_dir / f"{entrypoint}.sbatch"
    write_slurm_script(
        config,
        trainer_config_path,
        config_path,
        log_dir,
        script_path,
        os.environ["PRL_RUN_ID"],
        entrypoint,
    )
    logger.info(f"Wrote SLURM script to {script_path}")

    num_nodes = config.deployment.num_train_nodes if config.deployment.type == "multi_node" else 1
    log_message = format_log_message(
        log_dir=log_dir,
        trainer=True,
        num_train_nodes=num_nodes,
        eval=online_eval,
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


def launch_local(config: SupervisedConfig, entrypoint: str):
    """Run SFT training locally with process monitoring and cleanup."""
    assert config.deployment.type == "single_node"

    logger = setup_logger(config.log.level or "info", json_logging=config.log.json_logging)

    logger.info(f"Starting {entrypoint} run")
    config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
    write_launch_artifacts(config_dir, entrypoint)
    keys = write_configs(config, config_dir, entrypoint)
    components = [(entrypoint, config_dir / f"{entrypoint}.json"), *component_config_entries(config_dir, keys)]
    logger.info(f"Configs:\n{format_config_message(config_dir, entrypoint, components)}")

    if config.dry_run:
        logger.success("Dry run complete. To start the run locally, remove --dry-run from your command.")
        return

    logger.info(
        format_log_message(
            log_dir=log_dir,
            trainer=True,
            eval=config.eval is not None,
            inference=config.inference is not None,
            env_names={"eval": env_worker_pool_names(keys, "eval")},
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
    environ = {**os.environ, "WANDB_PROGRAM": f"uv run {entrypoint}", "WANDB_ARGS": json.dumps(sys.argv)}
    with local_agent(plan, environ) as agent:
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


def launch(config: SupervisedConfig, entrypoint: str):
    prepare_run(config, config.ckpt.output_dir if config.ckpt else None)

    if config.eval is not None and not config.dry_run:
        clean_stale_eval_artifacts(config)

    if not config.dry_run:
        from prime_rl.utils.hf import pre_download_data, pre_download_model

        pre_download_model(config.model.name, skip_weights=config.model.init.type == "scratch")
        pre_download_data(config.data, config.env_vars)
        if isinstance(config.val, BaseValConfig):
            pre_download_data(config.val.data, config.env_vars)

    from prime_rl.monitors.prime import launch_run

    # On SLURM the job registers the run: the in-job entrypoint (single node) or the
    # batch script's run owner (multi node), so that a live process owns its status.
    if config.slurm is not None:
        launch_slurm(config, entrypoint)
        return
    with launch_run(config, None if config.dry_run else config.monitors.prime):
        launch_local(config, entrypoint)
