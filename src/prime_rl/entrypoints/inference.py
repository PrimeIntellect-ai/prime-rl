import json
import os
import resource
import signal
import subprocess
from pathlib import Path
from threading import Event, Thread
from typing import Any

from prime_rl.configs.inference import (
    InferenceConfig,
    MooncakeKVCacheOffloadConfig,
    prefill_uses_deepep_high_throughput,
)
from prime_rl.entrypoints.mooncake import mooncake_offloads, setup_mooncake_client
from prime_rl.entrypoints.router import build_vllm_router_cmd
from prime_rl.entrypoints.slurm import load_slurm_template, submit_sbatch
from prime_rl.utils.admin_token import digest_var
from prime_rl.utils.config import cli, dump_pd_components, dump_resolved_config
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import (
    format_log_message,
    get_launcher_dir,
    get_launcher_log_dir,
    prepare_attempt_dirs,
    write_launch_artifacts,
)
from prime_rl.utils.process import (
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    cleanup_processes,
    set_proc_title,
)

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


def vllm_overrides_fragment(overrides: dict[str, Any]) -> str:
    """Render per-role vLLM overrides as a JSON fragment for the ROLE_EXTRA bash string.

    Returns a leading-comma fragment with quotes escaped for the double-quoted assignment
    (e.g. `, \\"max_num_seqs\\": 256`), or an empty string when there are no overrides.
    """
    if not overrides:
        return ""
    return ", " + json.dumps(overrides)[1:-1].replace('"', '\\"')


def write_config(
    config: InferenceConfig, output_dir: Path, exclude: set[str] | None = None, engine_only: bool = False
) -> Path:
    """Write resolved config to disk.

    With ``engine_only``, the router is nulled so per-rank processes run bare
    engines — the sbatch script starts the single global router.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / INFERENCE_CONFIG
    config_dict = dump_resolved_config(config, exclude=exclude)
    if engine_only:
        config_dict["router"] = None
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    return config_path


def write_pd_configs(config: InferenceConfig, output_dir: Path) -> None:
    """Write one engine config per P/D role (``inference-{role}.json``); the sbatch picks it by ``$ROLE``."""
    for role, role_config in dump_pd_components(config).items():
        (output_dir / f"inference-{role}.json").write_text(json.dumps(role_config, indent=2))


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
        router=config.router,
        router_port=config.server.port,
        is_disaggregated=is_disaggregated,
        mooncake_offloads=mooncake_offloads(config),
        inference_env_vars={**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars},
    )

    is_multi_node = config.deployment.type == "multi_node"

    if is_disaggregated:
        template_vars.update(
            num_prefill_nodes=config.deployment.num_prefill_nodes,
            num_decode_nodes=config.deployment.num_decode_nodes,
            prefill_nodes_per_replica=config.deployment.prefill_nodes_per_replica,
            decode_nodes_per_replica=config.deployment.decode_nodes_per_replica,
            num_prefill_replicas=config.deployment.num_prefill_replicas,
            num_decode_replicas=config.deployment.num_decode_replicas,
            prefill_port=config.deployment.prefill_port,
            decode_port=config.deployment.decode_port,
            data_parallel_rpc_port=config.vllm.data_parallel_rpc_port,
            use_deep_gemm=config.use_deep_gemm,
            prefill_env_vars=config.deployment.prefill_env_vars,
            decode_env_vars=config.deployment.decode_env_vars,
            prefill_vllm_extra_json=vllm_overrides_fragment(config.deployment.prefill_vllm_overrides),
            prefill_deepep_high_throughput=prefill_uses_deepep_high_throughput(
                config.deployment.prefill_vllm_overrides
            ),
            decode_vllm_extra_json=vllm_overrides_fragment(config.deployment.decode_vllm_overrides),
            pd_bidirectional=config.deployment.bidirectional_kv_transfer,
            nixl_nic_affinity=config.deployment.nixl_nic_affinity,
        )
    elif is_multi_node:
        template_vars.update(
            backend_port=config.backend_port,
            data_parallel_rpc_port=config.vllm.data_parallel_rpc_port,
            enable_expert_parallel=config.vllm.enable_expert_parallel,
            infer_nodes_per_replica=config.deployment.num_nodes,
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
    is_multi_node = config.deployment.type in ("multi_node", "disaggregated")
    exclude = {"deployment", "slurm", "dry_run"} if is_multi_node else {"slurm", "dry_run"}
    config_path = write_config(config, config_dir, exclude=exclude, engine_only=is_multi_node)
    write_pd_configs(config, config_dir)
    logger.info(f"Wrote config to {config_path}")

    script_path = get_launcher_dir(config.output_dir) / INFERENCE_SBATCH
    write_slurm_script(config, config_path, log_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    num_nodes = getattr(config.deployment, "num_nodes", 1)
    log_message = format_log_message(log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=num_nodes)

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    submit_sbatch(script_path, log_message)


def start_router(config: InferenceConfig) -> subprocess.Popen:
    """Start the vllm-router on ``server.port``, fronting the local engine at ``backend_port``."""
    host = config.server.host
    worker_host = "localhost" if host in (None, "0.0.0.0") else host
    cmd = build_vllm_router_cmd(
        router=config.router,
        host=host or "0.0.0.0",
        port=config.server.port,
        intra_node_dp=config.vllm.data_parallel_size_local or config.vllm.data_parallel_size,
        worker_urls=[f"http://{worker_host}:{config.backend_port}"],
        prometheus_port=config.server.port + 21000,
    )
    # The router never calls the engine's admin routes.
    token_vars = (config.server.admin_token_var, digest_var(config.server.admin_token_var))
    env = {key: value for key, value in os.environ.items() if key not in token_vars}
    return subprocess.Popen(cmd, env=env)


def apply_multi_node_dp_env(config: InferenceConfig) -> None:
    """Resolve hybrid-LB DP start rank and head address from PRL_DP_* env vars when a DP group spans nodes."""
    dp_local = config.vllm.data_parallel_size_local or config.vllm.data_parallel_size
    if config.vllm.data_parallel_size <= dp_local:
        return
    raw_rank = os.environ.get("PRL_DP_NODE_RANK")
    if raw_rank is None:
        return
    node_rank = int(raw_rank)
    if node_rank < 0:
        raise ValueError(f"PRL_DP_NODE_RANK must be non-negative, got {node_rank}")
    if getattr(config.vllm, "data_parallel_start_rank", None) is None:
        config.vllm.data_parallel_start_rank = node_rank * dp_local
    if getattr(config.vllm, "data_parallel_address", None) is None:
        var = "PRL_DP_BIND_HOST" if node_rank == 0 else "PRL_DP_HEAD_HOST"
        head = os.environ.get(var)
        if not head:
            raise ValueError(f"Multi-node DP node rank {node_rank} requires {var} to be set")
        config.vllm.data_parallel_address = head


def inference_local(config: InferenceConfig):
    """Run inference locally: a router on ``server.port`` fronting the engine on ``backend_port``."""
    from prime_rl.inference.server import setup_vllm_env

    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    if config.dry_run:
        logger.success("Dry run complete. To start inference locally, remove --dry-run from your command.")
        return

    apply_multi_node_dp_env(config)

    host = config.server.host or "0.0.0.0"
    port = config.server.port

    # Apply the inference env (defaults + [inference.env_vars]) in-process so a standalone
    # `uv run inference` gets the same environment the rl/SLURM launchers inject into the
    # server subprocess. config.env_vars wins over the defaults; existing os.environ loses.
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars})

    mooncake_client_proc: subprocess.Popen | None = None
    mooncake_stopping = Event()
    router_process: subprocess.Popen | None = None
    router_stopping = Event()
    try:
        if config.kv_cache_offload is not None:
            os.environ.setdefault("PYTHONHASHSEED", "0")
        if isinstance(config.kv_cache_offload, MooncakeKVCacheOffloadConfig):
            if master_host := os.environ.get("MOONCAKE_MASTER_HOST", "").strip():
                mooncake_client_proc = setup_mooncake_client(config.kv_cache_offload, master_host=master_host)
            elif not os.environ.get("MOONCAKE_CONFIG_PATH", "").strip():
                raise RuntimeError(
                    "Mooncake KV cache offload requires MOONCAKE_MASTER_HOST or MOONCAKE_CONFIG_PATH "
                    "(run via `rl` on SLURM/Kubernetes, or start `python -m prime_rl.entrypoints.mooncake` separately)"
                )
        if mooncake_client_proc is not None:

            def watch_mooncake_client():
                mooncake_client_proc.wait()
                if not mooncake_stopping.is_set():
                    logger.error(f"mooncake_client exited with code {mooncake_client_proc.returncode} - shutting down")
                    os.kill(os.getpid(), signal.SIGTERM)

            Thread(target=watch_mooncake_client, daemon=True).start()

        setup_vllm_env(config)

        # The router holds a socket per in-flight request on each side; a 1024 soft limit runs out at ~500.
        _, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard_nofile, hard_nofile))

        if config.router is not None:
            logger.info(f"Starting router on http://{host}:{port}/v1 (engine on port {config.backend_port})\n")
            router_process = start_router(config)
            # The router owns the client-facing port; the engine moves behind it.
            config.server.port = config.backend_port

            def watch_router():
                router_process.wait()
                if not router_stopping.is_set():
                    logger.error(f"Router exited with code {router_process.returncode} - shutting down")
                    os.kill(os.getpid(), signal.SIGTERM)

            Thread(target=watch_router, daemon=True).start()
        else:
            logger.info(f"Starting inference on http://{host}:{port}/v1\n")

        from prime_rl.inference.vllm.server import server  # pyright: ignore

        server(config)
    finally:
        if router_process is not None:
            router_stopping.set()
            cleanup_processes([router_process])
        if mooncake_client_proc is not None:
            mooncake_stopping.set()
            cleanup_processes([mooncake_client_proc])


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
