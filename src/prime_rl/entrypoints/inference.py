import os
import subprocess
import sys
from pathlib import Path

from prime_rl.components.engine import setup_engine_process
from prime_rl.components.mooncake import mooncake_client_context
from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig, InferenceSection
from prime_rl.entrypoints.slurm import load_slurm_template, submit_sbatch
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
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    companion,
    set_proc_title,
)

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


def mooncake_offloads(config: InferenceSection | None) -> dict[str, MooncakeKVCacheOffloadConfig]:
    """Mooncake offload per role (``prefill``/``decode``, or ``all``), for the shared-store launch in the SLURM templates."""
    if config is None:
        return {}
    return {
        role: offload
        for role, offload in config.kv_cache_offload_by_role.items()
        if offload is not None and offload.type == "mooncake"
    }


def write_slurm_script(config: InferenceConfig, config_path: Path, log_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    assert config.slurm is not None
    template = load_slurm_template(config.slurm)

    is_disaggregated = config.deployment.type == "disaggregated"
    dp_per_node = config.deployment.gpus_per_node // config.vllm.tensor_parallel_size

    template_vars = dict(
        **config.slurm.template_vars,
        config_path=config_path,
        config_dir=config_path.parent,
        log_dir=log_dir,
        output_dir=config.output_dir,
        launcher_log_dir=get_launcher_log_dir(config.output_dir),
        gpus_per_node=config.deployment.gpus_per_node,
        dp_per_node=dp_per_node,
        num_nodes=getattr(config.deployment, "num_nodes", 1),
        port=config.server.port,
        router_port=config.server.port,
        is_disaggregated=is_disaggregated,
        mooncake_offloads=mooncake_offloads(config),
        inference_env_vars={**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars},
        is_multi_node=config.deployment.type == "multi_node",
    )

    is_multi_node = template_vars["is_multi_node"]

    if is_disaggregated:
        template_vars.update(
            num_prefill_nodes=config.deployment.num_prefill_nodes,
            num_decode_nodes=config.deployment.num_decode_nodes,
            prefill_nodes_per_replica=config.deployment.prefill_nodes_per_replica,
            decode_nodes_per_replica=config.deployment.decode_nodes_per_replica,
            prefill_port=config.deployment.prefill_port,
            decode_port=config.deployment.decode_port,
            data_parallel_rpc_port=config.vllm.data_parallel_rpc_port,
            nixl_nic_affinity=config.deployment.nixl_nic_affinity,
            enable_expert_parallel=config.vllm.enable_expert_parallel,
        )
    elif is_multi_node:
        template_vars.update(
            backend_port=config.backend_port,
            data_parallel_rpc_port=config.vllm.data_parallel_rpc_port,
            enable_expert_parallel=config.vllm.enable_expert_parallel,
        )

    script = template.render(**template_vars)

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
    write_slurm_script(config, component_config_path(config_dir, "engine"), log_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    num_nodes = getattr(config.deployment, "num_nodes", 1)
    log_message = format_log_message(log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=num_nodes)

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    submit_sbatch(script_path, log_message)


def start_router(config_path: Path, admin_token_var: str) -> subprocess.Popen:
    """Start the router of the config at ``config_path``."""
    # The router never calls the engine's admin routes.
    token_vars = (admin_token_var, digest_var(admin_token_var))
    env = {key: value for key, value in os.environ.items() if key not in token_vars}
    return subprocess.Popen(["router", "@", config_path.as_posix()], env=env)


def inference_local(config: InferenceConfig):
    """Run inference locally: a router on ``server.port`` fronting the engine on ``backend_port``."""
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    if config.dry_run:
        logger.success("Dry run complete. To start inference locally, remove --dry-run from your command.")
        return

    engine = config.engine_config(config.weight_broadcast.type)
    router = config.router_config()
    with mooncake_client_context(engine.kv_cache_offload):
        setup_engine_process(engine)

        config_dir, _ = prepare_attempt_dirs(config.output_dir)
        router_path = write_config(component_config_path(config_dir, "router"), router)
        logger.info(f"Starting router on http://{router.host}:{router.port}/v1 (engine on port {engine.server.port})\n")
        router_process = start_router(router_path, engine.server.admin_token_var)

        from prime_rl.inference.vllm.server import server  # pyright: ignore

        try:
            with companion(router_process, "Router"):
                server(engine)
        except SystemExit as exc:
            if exc.code:
                raise
    # A serving inference process never finishes on its own (vLLM traps SIGTERM/SIGINT and returns normally).
    sys.exit(1)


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
