import os
import subprocess
from pathlib import Path

from prime_rl.components.engine import setup_engine_process
from prime_rl.components.mooncake import mooncake_client_context
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.attempt import write_bundle
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, submit_sbatch
from prime_rl.utils.admin_token import digest_var
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    component_config_path,
    format_config_message,
    format_log_message,
    get_launcher_dir,
    get_launcher_log_dir,
    get_log_dir,
    prepare_attempt_dirs,
    write_config,
)
from prime_rl.utils.process import (
    companion,
    set_proc_title,
)
from prime_rl.utils.wiring import Wiring

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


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
    num_nodes = getattr(config.deployment, "num_nodes", 1)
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
    log_message = format_log_message(
        log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=getattr(config.deployment, "num_nodes", 1)
    )

    if config.dry_run:
        get_logger().success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    submit_sbatch(script_path, log_message)


def start_router(config_path: Path, admin_token_var: str, wiring_env: dict[str, str]) -> subprocess.Popen:
    """Start the router of the config at ``config_path``."""
    # The router never calls the engine's admin routes.
    token_vars = (admin_token_var, digest_var(admin_token_var))
    env = {key: value for key, value in os.environ.items() if key not in token_vars}
    return subprocess.Popen(["router", "@", config_path.as_posix()], env={**env, **wiring_env})


def inference_local(config: InferenceConfig):
    """Run inference locally: a router on ``server.port`` fronting the engine on ``backend_port``."""
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    if config.dry_run:
        logger.success("Dry run complete. To start inference locally, remove --dry-run from your command.")
        return

    components = config.components()
    engine, router = components["engine"], components["router"]
    with mooncake_client_context(engine.kv_cache_offload):
        setup_engine_process(engine)

        config_dir, _ = prepare_attempt_dirs(config.output_dir)
        router_path = write_config(component_config_path(config_dir, "router"), router)
        logger.info(f"Starting router on http://{router.host}:{router.port}/v1 (engine on port {engine.server.port})\n")
        wiring = Wiring.local(config.placement())
        router_process = start_router(router_path, engine.server.admin_token_var, wiring.env("router"))

        from prime_rl.inference.vllm.server import server  # pyright: ignore

        with companion(router_process, "Router"):
            server(engine)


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
