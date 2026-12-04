import os
import subprocess
from pathlib import Path

from prime_rl.components.engine import setup_engine_process
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.node_agent import DONE_DIR, NodePlan
from prime_rl.entrypoints.slurm import load_slurm_template, node_agent_template_vars, node_map, submit_sbatch
from prime_rl.utils.admin_token import digest_var
from prime_rl.utils.config import cli
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    component_config_path,
    format_config_message,
    format_log_message,
    get_launcher_dir,
    get_launcher_log_dir,
    prepare_attempt_dirs,
    write_component_configs,
    write_config,
    write_launch_artifacts,
)
from prime_rl.utils.process import (
    companion,
    set_proc_title,
)
from prime_rl.utils.wiring import Wiring

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


def write_slurm_script(config: InferenceConfig, config_dir: Path, log_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    assert config.slurm is not None
    template = load_slurm_template(config.slurm)
    placement = config.placement()
    plan = NodePlan(
        config_dir=config_dir,
        log_dir=log_dir,
        done_dir=get_launcher_dir(config.output_dir) / DONE_DIR,
        processes=config.processes(),
        placement=placement,
        node_map=node_map(placement),
    )
    script = template.render(
        **config.slurm.template_vars,
        **node_agent_template_vars(plan, config),
        config_dir=config_dir,
        log_dir=log_dir,
        output_dir=config.output_dir,
        launcher_log_dir=get_launcher_log_dir(config.output_dir),
        gpus_per_node=config.deployment.gpus_per_node,
        num_nodes=getattr(config.deployment, "num_nodes", 1),
        port=config.server.port,
    )

    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(config.output_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def inference_slurm(config: InferenceConfig):
    """Run inference via SLURM."""
    assert config.slurm is not None

    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    config_dir, log_dir = prepare_attempt_dirs(config.output_dir)
    write_launch_artifacts(config_dir, "inference")
    write_config(config_dir / INFERENCE_CONFIG, config)
    component_configs = config.components()
    write_component_configs(config_dir, component_configs)
    components = [
        ("inference", config_dir / INFERENCE_CONFIG),
        *component_config_entries(config_dir, component_configs),
    ]
    logger.info(f"Configs:\n{format_config_message(config_dir, 'inference', components)}")

    script_path = get_launcher_dir(config.output_dir) / INFERENCE_SBATCH
    write_slurm_script(config, config_dir, log_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    num_nodes = getattr(config.deployment, "num_nodes", 1)
    log_message = format_log_message(log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=num_nodes)

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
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
