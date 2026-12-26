from pathlib import Path

from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints import slurm
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.node_agent import local_agent
from prime_rl.entrypoints.slurm import submit_sbatch
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    format_log_message,
    get_log_dir,
)
from prime_rl.utils.process import (
    set_proc_title,
)


def write_slurm_script(config: InferenceConfig) -> Path:
    """Write the SLURM script of ``config`` and the launch files its job reads. Return the script."""
    return slurm.write_slurm_script(config, config.output_dir, serves_clients=True, router_port=config.server.port)


def inference_slurm(config: InferenceConfig):
    """Run inference via SLURM."""
    assert config.slurm is not None

    setup_logger(config.log.level, json_logging=config.log.json_logging)
    script_path = write_slurm_script(config)
    log_dir = get_log_dir(config.output_dir) / "latest"
    log_message = format_log_message(
        log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=slurm.job_nodes(config)
    )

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
    components = config.components()
    endpoint = components.get("router") or components["engine"]
    ep_host = endpoint.host if hasattr(endpoint, "host") else endpoint.server.host
    ep_port = endpoint.port if hasattr(endpoint, "port") else endpoint.server.port
    logger.info(format_log_message(log_dir=log_dir, inference=True))
    host = "localhost" if ep_host == "0.0.0.0" else ep_host
    logger.info(f"Serving on http://{host}:{ep_port}/v1")
    with local_agent(config_dir) as agent:
        if code := agent.wait():
            raise SystemExit(code)


def inference(config: InferenceConfig):
    slurm.check_launcher(config)
    if config.slurm is not None:
        inference_slurm(config)
    else:
        inference_local(config)


def main():
    set_proc_title("Inference")
    inference(cli(InferenceConfig))


if __name__ == "__main__":
    main()
