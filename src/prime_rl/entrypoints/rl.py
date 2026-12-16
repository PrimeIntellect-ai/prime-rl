import json
import os
import sys
from pathlib import Path

from prime_rl.components.mooncake import require_mooncake_store
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.entrypoints.dashboard import ensure_dashboard, log_run_links, run_links
from prime_rl.entrypoints.inference import (
    mooncake_offloads,
)
from prime_rl.entrypoints.modelexpress_server import launch_modelexpress_server
from prime_rl.entrypoints.slurm import load_slurm_template, modelexpress_template_vars, submit_sbatch
from prime_rl.scripts.resume_cleanup import clean_resume_state, resolve_resume_step
from prime_rl.utils.admin_token import AdminTokenUses, TokenUse
from prime_rl.utils.config import check_mode, cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    component_config_path,
    env_worker_pool_command,
    env_worker_pool_names,
    format_config_message,
    format_log_message,
    get_ckpt_dir,
    get_launcher_dir,
    get_launcher_log_dir,
    launcher_attempt_env,
    prepare_attempt_dirs,
    prepare_run,
    write_component_configs,
    write_config,
    write_launch_artifacts,
)
from prime_rl.utils.process import (
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    DEFAULT_TRAINER_ENV_VARS,
    ProcessGroup,
    partition_gpus,
    set_proc_title,
    torchrun_cmd,
)

RL_CONFIG = "rl.json"
RL_SBATCH = "rl.sbatch"

SPLITS = ("train", "eval")


def admin_token_uses(config: RLConfig) -> AdminTokenUses:
    """The orchestrator calls the engines' admin routes, so it gets the token; the inference
    server and the control APIs only check it, so they get its digest. When the engines pull
    their weights on several nodes, the first rank of each DP group moves the group's ranks
    onto each version through their admin routes, so it gets the token."""
    token_var = config.inference.server.admin_token_var if config.inference else None
    group_pull = config.weight_pull and config.deployment.type != "single_node"
    return AdminTokenUses(
        {
            "inference": TokenUse(checks=token_var, sends=token_var if group_pull else None),
            "orchestrator": TokenUse(
                sends=config.orchestrator.model.client.admin_token_var,
                checks=config.orchestrator.control.admin_token_var if config.orchestrator.control else None,
            ),
            "trainer": TokenUse(checks=config.trainer.control.admin_token_var if config.trainer.control else None),
        }
    )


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

    num_infer_gpus = config.deployment.num_infer_gpus if config.inference is not None else 0
    infer_gpu_ids, trainer_gpu_ids = partition_gpus(num_infer_gpus, config.deployment.num_train_gpus)
    logger.info(f"Using local->physical GPU mapping: {dict(enumerate(infer_gpu_ids + trainer_gpu_ids))}")

    start_command = sys.argv
    logger.debug(f"RL start command: {' '.join(start_command)}")

    # Build shared W&B env vars for subprocesses. Shared mode is always on for
    # the rl entrypoint — trainer and orchestrator log to a single W&B run whose
    # id ($WANDB_RUN_ID) equals $PRL_RUN_ID. The monitor short-circuits when
    # WANDB_MODE=disabled/offline is also set.
    wandb_shared_env: dict[str, str] = {
        "WANDB_SHARED_MODE": "1",
        "WANDB_RUN_ID": os.environ["PRL_RUN_ID"],
    }
    attempt_env = launcher_attempt_env(config_dir, log_dir)
    base_env, admin_envs = admin_token_uses(config).split(os.environ)

    with ProcessGroup() as processes:
        modelexpress = config.modelexpress_server_config()
        if modelexpress is not None:
            logger.info(f"Starting ModelExpress server on port {modelexpress.port}")
            launch_modelexpress_server(
                processes,
                component_config_path(config_dir, "modelexpress-server"),
                modelexpress.port,
                log_dir,
                base_env,
            )

        if config.inference:
            logger.info(f"Starting inference on GPU(s) {' '.join(map(str, infer_gpu_ids))}")
            processes.start(
                "inference",
                ["engine", "@", component_config_path(config_dir, "engine").as_posix()],
                env={
                    **base_env,
                    **DEFAULT_COMMON_ENV_VARS,
                    **DEFAULT_INFERENCE_ENV_VARS,
                    **config.env_vars,
                    **config.resolved_inference().env_vars,
                    **admin_envs.get("inference", {}),
                    "CUDA_VISIBLE_DEVICES": ",".join(map(str, infer_gpu_ids)),
                },
                log_path=log_dir / "inference.log",
            )
            processes.start(
                "router",
                ["router", "@", component_config_path(config_dir, "router").as_posix()],
                env={**base_env, **DEFAULT_COMMON_ENV_VARS, **config.env_vars},
                log_path=log_dir / "router.log",
            )

        # Start one env worker pool per source. The orchestrator waits for each broker's
        # published address and polls until it answers, so the pools and the
        # orchestrator start in parallel.
        for split in SPLITS:
            for name in env_worker_pool_names(keys, split):
                logger.info(f"Starting {name} env worker pool")
                processes.start(
                    f"{split} env worker pool {name}",
                    env_worker_pool_command(config_dir, split, name),
                    env={
                        **base_env,
                        **DEFAULT_COMMON_ENV_VARS,
                        **config.env_vars,
                        **config.orchestrator.env_vars,
                        **attempt_env,
                    },
                    log_path=log_dir / "envs" / split / f"{name}.log",
                )

        logger.info("Starting orchestrator")
        processes.start(
            "orchestrator",
            ["orchestrator", "@", component_config_path(config_dir, "orchestrator").as_posix()],
            env={
                **base_env,
                **DEFAULT_COMMON_ENV_VARS,
                "LOGURU_FORCE_COLORS": "1",
                "WANDB_PROGRAM": "uv run rl",
                "WANDB_ARGS": json.dumps(start_command),
                **config.env_vars,
                **config.orchestrator.env_vars,
                **admin_envs.get("orchestrator", {}),
                **wandb_shared_env,
                **attempt_env,
                "WANDB_SHARED_LABEL": "orchestrator",
            },
            log_path=log_dir / "orchestrator.log",
        )

        logger.info(f"Starting trainer on GPU(s) {' '.join(map(str, trainer_gpu_ids))}")
        processes.start(
            "trainer",
            torchrun_cmd(
                "prime_rl.trainer.rl.train",
                component_config_path(config_dir, "trainer"),
                len(trainer_gpu_ids),
                log_dir,
                config.trainer.log.ranks_filter,
            ),
            env={
                **base_env,
                **DEFAULT_COMMON_ENV_VARS,
                **DEFAULT_TRAINER_ENV_VARS,
                "LOGURU_FORCE_COLORS": "1",
                "WANDB_PROGRAM": "uv run rl",
                "WANDB_ARGS": json.dumps(start_command),
                **config.env_vars,
                **config.trainer.env_vars,
                **admin_envs.get("trainer", {}),
                **wandb_shared_env,
                **attempt_env,
                "WANDB_SHARED_LABEL": "trainer",
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, trainer_gpu_ids)),
            },
            log_path=log_dir / "trainer.log",
        )

        logger.success("Launcher complete")
        links = run_links(config.run_dir, log_dir, config.monitors, lambda: bool(processes.error_queue))
        log_run_links(dashboard_url, links)

        # Trainer and orchestrator completion is the successful stop condition.
        processes.wait("trainer", "orchestrator")
        logger.success("Training finished!")


def write_slurm_script(config: RLConfig, config_dir: Path, log_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    assert config.slurm is not None
    template = load_slurm_template(config.slurm)

    mooncake_vars = dict(mooncake_offloads=mooncake_offloads(config.inference))

    # Per-component env vars: launcher defaults (shared + multi-node-specific) with the
    # user's config merged on top. Runtime wiring stays in the template.
    trainer_env_vars = {
        **DEFAULT_COMMON_ENV_VARS,
        **DEFAULT_TRAINER_ENV_VARS,
        **config.env_vars,
        **config.trainer.env_vars,
    }
    orchestrator_env_vars = {**DEFAULT_COMMON_ENV_VARS, **config.env_vars, **config.orchestrator.env_vars}
    inference_env_vars = (
        {
            **DEFAULT_COMMON_ENV_VARS,
            **DEFAULT_INFERENCE_ENV_VARS,
            **config.env_vars,
            **config.resolved_inference().env_vars,
        }
        if config.inference
        else {}
    )

    # Env worker pools launch on every inference node, one replica per launcher-managed train/eval source.
    keys = list(config.components())
    train_env_names = env_worker_pool_names(keys, "train")
    eval_env_names = env_worker_pool_names(keys, "eval")

    modelexpress_vars = modelexpress_template_vars(config.weight_broadcast, config.slurm.launch_modelexpress)

    ckpt_dir = get_ckpt_dir(config.ckpt.output_dir or config.run_dir) if config.ckpt else None

    if config.deployment.type == "single_node":
        script = template.render(
            **config.slurm.template_vars,
            **modelexpress_vars,
            config_path=config_dir / RL_CONFIG,
            config_dir=config_dir,
            log_dir=log_dir,
            output_dir=config.run_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            gpus_per_node=config.deployment.gpus_per_node,
        )
    elif config.inference is not None and config.inference.deployment.type == "disaggregated":
        infer_deploy = config.inference.deployment

        script = template.render(
            **config.slurm.template_vars,
            is_disaggregated=True,
            run_name=config.run.name,
            config_dir=config_dir,
            log_dir=log_dir,
            output_dir=config.run_dir,
            ckpt_dir=ckpt_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=infer_deploy.num_nodes * config.deployment.num_infer_replicas,
            nodes_per_infer_replica=infer_deploy.num_nodes,
            num_infer_replicas=config.deployment.num_infer_replicas,
            num_prefill_nodes=infer_deploy.num_prefill_nodes,
            num_decode_nodes=infer_deploy.num_decode_nodes,
            prefill_nodes_per_replica=infer_deploy.prefill_nodes_per_replica,
            decode_nodes_per_replica=infer_deploy.decode_nodes_per_replica,
            gpus_per_node=config.deployment.gpus_per_node,
            router_port=config.inference.server.port,
            prefill_port=infer_deploy.prefill_port,
            decode_port=infer_deploy.decode_port,
            inference_tp=config.inference.vllm.tensor_parallel_size,
            inference_enable_expert_parallel=config.inference.vllm.enable_expert_parallel,
            inference_data_parallel_rpc_port=config.inference.vllm.data_parallel_rpc_port,
            trainer_env_vars=trainer_env_vars,
            orchestrator_env_vars=orchestrator_env_vars,
            inference_env_vars=inference_env_vars,
            nixl_nic_affinity=infer_deploy.nixl_nic_affinity,
            dp_per_node=config.deployment.gpus_per_node // config.inference.vllm.tensor_parallel_size,
            **mooncake_vars,
            use_nccl_broadcast=config.weight_broadcast is not None and config.weight_broadcast.type == "nccl",
            ranks_filter=",".join(map(str, config.trainer.log.ranks_filter)),
            orchestrator_on_inference=config.deployment.orchestrator_on_inference,
            train_env_names=train_env_names,
            eval_env_names=eval_env_names,
            admin_token=admin_token_uses(config),
            weight_pull=config.weight_pull,
            **modelexpress_vars,
        )
    else:
        script = template.render(
            **config.slurm.template_vars,
            is_disaggregated=False,
            run_name=config.run.name,
            config_dir=config_dir,  # TODO: should prob have each subconfig path separately
            log_dir=log_dir,
            output_dir=config.run_dir,
            ckpt_dir=ckpt_dir,
            launcher_dir=get_launcher_dir(config.run_dir),
            launcher_log_dir=get_launcher_log_dir(config.run_dir),
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes,
            nodes_per_infer_replica=config.deployment.infer_nodes_per_replica,
            num_infer_replicas=config.deployment.num_infer_replicas,
            gpus_per_node=config.deployment.gpus_per_node,
            router_port=config.inference.server.port if config.inference else 8000,
            backend_port=config.inference.backend_port if config.inference else 8100,
            inference_tp=config.inference.vllm.tensor_parallel_size if config.inference else 1,
            inference_enable_expert_parallel=config.inference.vllm.enable_expert_parallel
            if config.inference
            else False,
            inference_data_parallel_rpc_port=config.inference.vllm.data_parallel_rpc_port
            if config.inference
            else 29600,
            dp_per_node=(config.deployment.gpus_per_node // config.inference.vllm.tensor_parallel_size)
            if config.inference
            else 1,
            **mooncake_vars,
            use_nccl_broadcast=config.weight_broadcast is not None and config.weight_broadcast.type == "nccl",
            ranks_filter=",".join(map(str, config.trainer.log.ranks_filter)),
            orchestrator_on_inference=config.deployment.orchestrator_on_inference,
            trainer_env_vars=trainer_env_vars,
            orchestrator_env_vars=orchestrator_env_vars,
            inference_env_vars=inference_env_vars,
            train_env_names=train_env_names,
            eval_env_names=eval_env_names,
            admin_token=admin_token_uses(config),
            weight_pull=config.weight_pull,
            **modelexpress_vars,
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
    require_mooncake_store(config.inference, slurm=config.slurm)
    ckpt_output_dir = config.ckpt.output_dir if config.ckpt else None
    prepare_run(config, ckpt_output_dir)

    # Clean stale rollouts and broadcasts. When resuming, anything past the resume
    # step is stale. When training from scratch, every existing step directory is
    # stale — without this, a fresh run in a dirty run dir would pick up rollouts
    # from a previous run and the orchestrator would see a negative async level.
    get_logger().info("Starting RL run")
    ckpt_base = ckpt_output_dir if ckpt_output_dir is not None else config.run_dir

    ckpt_dir = get_ckpt_dir(ckpt_base)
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
