import contextlib
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from prime_rl.components.mooncake import mooncake_client_context
from prime_rl.configs.base import copy_validated, dump_resolved_config
from prime_rl.configs.blocks.endpoints import WILDCARD_HOSTS
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.utils.config import cli
from prime_rl.utils.llmd import LLMD_POOL, llmd_env
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.process import (
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    companion,
    get_physical_gpu_ids,
    set_proc_title,
)
from prime_rl.utils.wiring import Wiring

NIXL_SIDE_CHANNEL_BASE_PORT = 5600


@dataclass(frozen=True)
class RankServer:
    """One API server of a ``server_per_rank`` engine on this node."""

    config: EngineConfig
    gpus: list[int]
    env: dict[str, str]


def rank_servers(config: EngineConfig, wiring: Wiring, gpus: list[int]) -> list[RankServer]:
    """The API servers of a ``server_per_rank`` engine on this node, one per local data parallel rank.

    vLLM's external load balancing runs a server per rank, so the router sees every rank. An expert parallel
    engine forms one data parallel group over ``nodes_per_group`` nodes, rooted on the group's first node. Any other
    engine, also a disaggregated role, runs independent single-rank servers: vLLM rejects external data parallel
    ranks for a dense model.
    """
    vllm = config.vllm
    servers = vllm.data_parallel_size_local
    gpus_per_server = vllm.tensor_parallel_size * vllm.pipeline_parallel_size
    if len(gpus) < servers * gpus_per_server:
        raise ValueError(f"{servers} servers of {gpus_per_server} GPUs each do not fit on the GPUs {gpus}")
    group_size = vllm.data_parallel_size
    grouped = group_size > 1 and vllm.enable_expert_parallel
    nodes_per_group = group_size // servers if grouped else 1
    rank_in_group = wiring.node_rank % nodes_per_group
    head = wiring.own_ip
    if rank_in_group > 0:
        assert wiring.component is not None
        head = wiring.host(wiring.component, wiring.node_rank - rank_in_group)

    result = []
    for k in range(servers):
        server_gpus = gpus[k * gpus_per_server : (k + 1) * gpus_per_server]
        data = dump_resolved_config(config)
        data["server_per_rank"] = False
        data["server"]["port"] = config.server.port + k
        data["vllm"] |= {"data_parallel_size": 1, "data_parallel_size_local": 1, "api_server_count": 1}
        if grouped:
            data["vllm"] |= {
                "data_parallel_size": group_size,
                "data_parallel_rank": rank_in_group * servers + k,
                "data_parallel_address": head,
            }
        env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, server_gpus))}
        if config.pd_kv_transfer is not None:
            base = int(os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT", NIXL_SIDE_CHANNEL_BASE_PORT))
            env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(base + k)
            env["VLLM_NIXL_SIDE_CHANNEL_HOST"] = os.environ.get("VLLM_NIXL_SIDE_CHANNEL_HOST", wiring.own_ip)
        result.append(RankServer(EngineConfig.model_validate(data), server_gpus, env))
    return result


def nic_env(gpu: int) -> dict[str, str]:
    """Pin a single-GPU server's NIXL traffic to the RDMA port nearest its GPU, on one rail. GPUDirect RDMA
    through a NIC on the other CPU socket can stall the GPU under sustained transfer load."""
    from prime_rl.utils.rdma import nearest_rdma_port

    try:
        nic = nearest_rdma_port(str(gpu))
    except Exception as error:
        get_logger().warning(f"GPU {gpu}: no nearest RDMA port ({error}), NIXL uses every port")
        return {}
    get_logger().info(f"GPU {gpu}: NIXL uses {nic}")
    return {"UCX_NET_DEVICES": nic, "UCX_MAX_RMA_RAILS": "1"}


def serve_per_rank(config: EngineConfig) -> int:
    """Run this node's servers of a ``server_per_rank`` engine until one exits; return the run's exit code. A
    server that exits cleanly fails the node too: an engine outlives its run."""
    logger = get_logger()
    wiring = Wiring.from_env()
    gpus = get_physical_gpu_ids()
    servers = rank_servers(config, wiring, gpus)
    processes: list[subprocess.Popen] = []

    def stop(signum, frame):
        stop_servers(processes)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        for server in servers:
            # The mooncake-store lookup socket lives here, and every server is local data parallel rank 0, so the
            # directory must be unique per server.
            rpc_dir = Path(tempfile.mkdtemp(prefix=f"vllm-rpc-{server.config.server.port}-"))
            config_path = rpc_dir / "engine.json"
            config_path.write_text(server.config.model_dump_json())
            env = {**os.environ, **server.env, "VLLM_RPC_BASE_PATH": str(rpc_dir)}
            # This process runs the node's mooncake_client; the servers only read the store config it wrote.
            env.pop("MOONCAKE_MASTER_HOST", None)
            if config.pd_kv_transfer is not None and config.pd_kv_transfer.nic_affinity and len(server.gpus) == 1:
                env |= nic_env(server.gpus[0])
            logger.info(f"Starting server on port {server.config.server.port} with GPUs {server.gpus}")
            cmd = [sys.executable, "-m", "prime_rl.components.engine", "@", str(config_path)]
            # Its own process group, so a teardown also reaches the engine cores of a server that died first.
            processes.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        while True:
            for process in processes:
                if (code := process.poll()) is not None:
                    logger.error(f"Server {process.args[-1]} exited with code {code}")
                    return code or 1
            time.sleep(1)
    finally:
        stop_servers(processes)


def stop_servers(processes: list[subprocess.Popen], timeout: float = 60) -> None:
    """Stop every process group of ``processes``: SIGTERM, then SIGKILL what is left after ``timeout``."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, sig)
        deadline = time.monotonic() + timeout
        for process in processes:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=max(deadline - time.monotonic(), 0))
        if not any(group_alive(process.pid) for process in processes):
            return


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def setup_engine_process(config: EngineConfig) -> None:
    """Prepare this process to serve an engine. Call it before vLLM is imported and before a router starts."""
    from prime_rl.inference.server import setup_vllm_env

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


def wire_engine(config: EngineConfig, wiring: Wiring) -> EngineConfig:
    """``config`` bound to every interface when the run spans several machines: its peers dial its host from
    ``PRL_HOSTS``, and one config serves every node, so it cannot name one node's address."""
    if wiring.is_local or config.server.host is None or config.server.host in WILDCARD_HOSTS:
        return config
    get_logger().warning(f"Binding 0.0.0.0, not server.host={config.server.host}: the run spans several machines")
    return copy_validated(config, server=dump_resolved_config(config.server) | {"host": "0.0.0.0"})


def engine(config: EngineConfig) -> None:
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)
    with mooncake_client_context(config.kv_cache_offload):
        setup_engine_process(config)
        # Each per-rank server is an engine process of its own, which starts its own sidecar.
        if config.server_per_rank:
            sys.exit(serve_per_rank(config))
        logger.info(f"Starting inference on http://{config.server.host or '0.0.0.0'}:{config.server.port}/v1\n")

        from prime_rl.inference.vllm.server import server  # pyright: ignore

        if config.pd_sidecar is None:
            server(config)
            return
        cmd = pd_sidecar_command(config)
        logger.info(f"Starting pd-sidecar: {' '.join(cmd)}")
        with companion(subprocess.Popen(cmd, env=llmd_env()), "pd-sidecar"):
            server(config)


def main():
    set_proc_title("Engine")
    engine(wire_engine(cli(EngineConfig), Wiring.from_env()))


if __name__ == "__main__":
    main()
