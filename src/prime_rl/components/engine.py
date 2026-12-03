import os
import resource
import signal
import subprocess
import sys
from threading import Event, Thread

from prime_rl.configs.components.engine import EngineConfig
from prime_rl.utils.config import cli
from prime_rl.utils.llmd import LLMD_POOL, llmd_env
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS, set_proc_title


def apply_multi_node_dp_env(config: EngineConfig) -> None:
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
    if config.vllm.data_parallel_start_rank is None:
        config.vllm.data_parallel_start_rank = node_rank * dp_local
    if config.vllm.data_parallel_address is None:
        var = "PRL_DP_BIND_HOST" if node_rank == 0 else "PRL_DP_HEAD_HOST"
        head = os.environ.get(var)
        if not head:
            raise ValueError(f"Multi-node DP node rank {node_rank} requires {var} to be set")
        config.vllm.data_parallel_address = head


def setup_engine_process(config: EngineConfig) -> None:
    """Prepare this process to serve an engine. Call it before vLLM is imported and before a router starts."""
    from prime_rl.inference.server import setup_vllm_env

    apply_multi_node_dp_env(config)

    # The launchers inject the same env into a server subprocess. config.env_vars wins over the defaults; the
    # existing os.environ loses.
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars})
    setup_vllm_env(config)

    # The router and the engine hold a socket per in-flight request; a 1024 soft limit runs out at ~500.
    _, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard_nofile, hard_nofile))


def pd_sidecar_command(config: EngineConfig) -> list[str]:
    """The llm-d pd-sidecar command line for the engine of ``config``."""
    assert config.pd_sidecar is not None
    return [
        "pd-sidecar",
        "--port",
        str(config.server.port + config.pd_sidecar.port_offset),
        "--vllm-port",
        str(config.server.port),
        "--kv-connector",
        "nixlv2",
        "--secure-proxy=false",
        "--enable-ssrf-protection=false",
        "--inference-pool",
        LLMD_POOL,
        "--data-parallel-size",
        "1",
    ]


def engine(config: EngineConfig) -> None:
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)
    setup_engine_process(config)
    sidecar: subprocess.Popen | None = None
    stopping, sidecar_failed = Event(), Event()
    if config.pd_sidecar is not None:
        cmd = pd_sidecar_command(config)
        logger.info(f"Starting pd-sidecar: {' '.join(cmd)}")
        sidecar = subprocess.Popen(cmd, env=llmd_env())

        def watch_sidecar():
            sidecar.wait()
            if not stopping.is_set():
                logger.error(f"pd-sidecar exited with code {sidecar.returncode} - shutting down")
                sidecar_failed.set()
                os.kill(os.getpid(), signal.SIGTERM)

        Thread(target=watch_sidecar, daemon=True).start()
    logger.info(f"Starting inference on http://{config.server.host or '0.0.0.0'}:{config.server.port}/v1\n")

    from prime_rl.inference.vllm.server import server  # pyright: ignore

    try:
        server(config)
    finally:
        if sidecar is not None:
            stopping.set()
            sidecar.terminate()
            sidecar.wait()
    if sidecar_failed.is_set():
        sys.exit(1)


def main():
    set_proc_title("Engine")
    engine(cli(EngineConfig))


if __name__ == "__main__":
    main()
