from pathlib import Path

from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.node_agent import local_agent
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, submit_sbatch
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    format_config_message,
    format_log_message,
    get_launcher_dir,
    get_launcher_log_dir,
    get_log_dir,
)
from prime_rl.utils.process import (
    set_proc_title,
)

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


def job_nodes(config: InferenceConfig) -> int:
    """The nodes of the job: the nodes of every engine replica."""
    return sum(where.replicas * where.nodes for where in config.placement().values() if not where.colocate)


def write_slurm_script(config: InferenceConfig) -> Path:
    """Write the SLURM script of ``config`` and the launch files its job reads. Return the script."""
    assert config.slurm is not None
    # The job allocates its attempt from the launch files (prepare-attempt), so a requeued job gets a new one.
    bundle = write_bundle(config, config.output_dir)
    components = [
        ("inference", bundle / INFERENCE_CONFIG),
        *component_config_entries(bundle, list(config.components())),
    ]
    get_logger().info(f"Launch files:\n{format_config_message(bundle, 'inference', components)}")
    num_nodes = job_nodes(config)
    template = load_slurm_template(config.slurm)
    script = template.render(
        **config.slurm.template_vars,
        **node_agent_template_vars(bundle, num_nodes),
        output_dir=config.output_dir,
        launcher_log_dir=get_launcher_log_dir(config.output_dir),
        gpus_per_node=config.deployment.gpus_per_node,
        num_nodes=num_nodes,
        port=config.server.port,
    )
    script_path = get_launcher_dir(config.output_dir) / INFERENCE_SBATCH
    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.output_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)
    get_logger().info(f"Wrote SLURM script to {script_path}")
    return script_path


def inference_slurm(config: InferenceConfig):
    """Run inference via SLURM."""
    assert config.slurm is not None

    setup_logger(config.log.level, json_logging=config.log.json_logging)
    script_path = write_slurm_script(config)
    log_dir = get_log_dir(config.output_dir) / "latest"
    log_message = format_log_message(log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=job_nodes(config))

    if config.dry_run:
        get_logger().success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    submit_sbatch(script_path, log_message)


def inference_local(config: InferenceConfig):
    """Serve locally: the engine and its router, started by the node agent like every other run."""
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)
    config_dir, log_dir = start_attempt(config, write_bundle(config, config.output_dir), not config.dry_run)
    if config.dry_run:
        logger.success("Dry run complete. To start inference locally, remove --dry-run from your command.")
        return
    router = config.components()["router"]
    logger.info(format_log_message(log_dir=log_dir, inference=True))
    host = "localhost" if router.host == "0.0.0.0" else router.host
    logger.info(f"Serving on http://{host}:{router.port}/v1")
    with local_agent(config_dir) as agent:
        if code := agent.wait():
            raise SystemExit(code)


def inference(config: InferenceConfig):
    if config.slurm is not None:
        inference_slurm(config)
    else:
        inference_local(config)


def main():
    set_proc_title("Inference")
    inference(cli(InferenceConfig))


if __name__ == "__main__":
    main()
