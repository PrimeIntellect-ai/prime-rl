import os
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
from prime_rl.configs.components.engine import NIXL_SIDE_CHANNEL_BASE_PORT, EngineConfig
from prime_rl.utils.config import cli
from prime_rl.utils.llmd import LLMD_POOL, llmd_env
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import attempt_run_dir
from prime_rl.utils.process import (
    companion,
    get_physical_gpu_ids,
    set_proc_title,
    stop_process_groups,
)
from prime_rl.utils.rdma import rdma_net_devices
from prime_rl.utils.startup import inference_env, start_component, unset_defaults
from prime_rl.utils.wiring import Wiring, interface_of

AUTOTUNE_CACHE_VAR = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
NVSHMEM_LIB = Path("/tmp/deepep_build/nvshmem/lib")
RANK_SERVER = "--rank-server"
"""The first argument of an engine command that starts one API server of a ``server_per_rank`` engine."""
SHUTDOWN_MARGIN_S = 15
"""Rank servers are killed this long before the launcher kills the engine, so no server outlives it: each runs in a
session of its own, out of reach of the launcher's signal to the engine's process group."""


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
    stop_timeout = max(config.stop_grace_s() - SHUTDOWN_MARGIN_S, 0)

    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, stop)
    try:
        for server in servers:
            # The mooncake-store lookup socket lives here, and every server is local data parallel rank 0, so the
            # directory must be unique per server.
            rpc_dir = Path(tempfile.mkdtemp(prefix=f"vllm-rpc-{server.config.server.port}-", dir="/tmp"))
            config_path = rpc_dir / "engine.json"
            config_path.write_text(server.config.model_dump_json())
            env = {**os.environ, **server.env, "VLLM_RPC_BASE_PATH": str(rpc_dir)}
            # This process runs the node's mooncake_client; the servers only read the store config it wrote.
            env.pop("MOONCAKE_MASTER_HOST", None)
            if config.pd_kv_transfer is not None and config.pd_kv_transfer.nic_affinity and len(server.gpus) == 1:
                env |= unset_defaults(nic_env(server.gpus[0]), config)
            logger.info(f"Starting server on port {server.config.server.port} with GPUs {server.gpus}")
            cmd = [sys.executable, "-m", "prime_rl.components.engine", RANK_SERVER, "@", str(config_path)]
            # Its own process group, so a teardown also reaches the engine cores of a server that died first.
            processes.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        while True:
            for process in processes:
                if (code := process.poll()) is not None:
                    logger.error(f"Server {process.args[-1]} exited with code {code}")
                    return code or 1
            time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            stop_process_groups(processes, timeout=stop_timeout)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


def node_env(config: EngineConfig, wiring: Wiring, run_dir: Path | None) -> dict[str, str]:
    """Env defaults of an engine node that depend on its hardware and on the run's shared storage."""
    env: dict[str, str] = {}
    if config.pd_kv_transfer is not None:
        env["UCX_NET_DEVICES"] = rdma_net_devices()
    if wiring.is_local:
        return env
    # FlashInfer autotune results on shared storage, so a restart reuses them on any host. A directory per node gives
    # each file a single writer.
    base = os.environ.get(AUTOTUNE_CACHE_VAR) or (run_dir and run_dir / "flashinfer-autotune")
    if base:
        env[AUTOTUNE_CACHE_VAR] = str(Path(base) / (wiring.component or "engine") / f"node_{wiring.node_rank}")
    if config.pd_kv_transfer is not None or config.group_spans_nodes:
        # NIC names vary across clusters (bond0, eth0, ...). Without a match, gloo picks an interface itself.
        if interface := interface_of(wiring.own_ip):
            env["GLOO_SOCKET_IFNAME"] = interface
    return env


def link_nvshmem(run_dir: Path) -> None:
    """Point DeepEP's NVSHMEM rpath in /tmp at the run's copy, on a node that lacks it."""
    source = run_dir / "nvshmem" / "lib"
    if NVSHMEM_LIB.is_dir() or not source.is_dir():
        return
    NVSHMEM_LIB.parent.mkdir(parents=True, exist_ok=True)
    NVSHMEM_LIB.unlink(missing_ok=True)
    NVSHMEM_LIB.symlink_to(source)


def setup_engine_process(config: EngineConfig) -> None:
    """Prepare this process to serve an engine. Call it before vLLM is imported and before a router starts."""
    from prime_rl.inference.server import setup_vllm_env

    start_component("Engine", config, inference_env())
    run_dir = attempt_run_dir()
    node = node_env(config, Wiring.from_env(), run_dir)
    # An autotune dir that the launcher or env_vars set is only the base of the node's dir.
    autotune = node.pop(AUTOTUNE_CACHE_VAR, None)
    os.environ.update(unset_defaults(node, config))
    # An empty device list from the launcher or config is not a NIC selection.
    if "UCX_NET_DEVICES" in node and os.environ.get("UCX_NET_DEVICES") == "":
        os.environ["UCX_NET_DEVICES"] = node["UCX_NET_DEVICES"]
    if autotune is not None:
        os.environ[AUTOTUNE_CACHE_VAR] = autotune
    if config.pd_kv_transfer is not None and run_dir is not None:
        link_nvshmem(run_dir)
    setup_vllm_env(config)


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
    """Serve the engine of this node: its one API server, or a server per rank."""
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    setup_engine_process(config)
    with mooncake_client_context(config.kv_cache_offload):
        if config.server_per_rank:
            sys.exit(serve_per_rank(config))
        serve(config)


def rank_server(config: EngineConfig) -> None:
    """Serve one API server of a ``server_per_rank`` engine. The engine process of the node starts it, and has
    already set up the node and the process environment."""
    from prime_rl.inference.server import setup_vllm_env

    setup_logger(config.log.level, json_logging=config.log.json_logging)
    set_proc_title("Engine")
    setup_vllm_env(config)
    serve(config)


def serve(config: EngineConfig) -> None:
    """Serve the API server of ``config`` in this process, next to its pd-sidecar if it has one."""
    logger = get_logger()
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
    if sys.argv[1:2] == [RANK_SERVER]:
        rank_server(cli(EngineConfig, args=sys.argv[2:]))
    else:
        engine(wire_engine(cli(EngineConfig), Wiring.from_env()))


if __name__ == "__main__":
    main()
