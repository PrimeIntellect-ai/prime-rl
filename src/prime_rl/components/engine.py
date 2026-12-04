import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from prime_rl.configs.base import dump_resolved_config
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig
from prime_rl.configs.components.mooncake_master import CLIENT_PORT, MASTER_PORT, METADATA_PORT, MOONCAKE_MASTER
from prime_rl.utils.config import cli
from prime_rl.utils.llmd import LLMD_POOL, llmd_env
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import attempt_run_dir
from prime_rl.utils.process import (
    companion,
    get_physical_gpu_ids,
    set_proc_title,
    stop_process_groups,
    wait_for_port,
)
from prime_rl.utils.rdma import rdma_net_devices
from prime_rl.utils.startup import inference_env, start_component
from prime_rl.utils.wiring import Wiring, interface_of

NIXL_SIDE_CHANNEL_BASE_PORT = 5600
AUTOTUNE_CACHE_VAR = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
NVSHMEM_LIB = Path("/tmp/deepep_build/nvshmem/lib")
RANK_SERVER = "--rank-server"
"""The first argument of an engine command that starts one API server of a ``server_per_rank`` engine."""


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
        stop_process_groups(processes)
        sys.exit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, stop)
    try:
        for server in servers:
            # The mooncake-store lookup socket lives here, and every server is local data parallel rank 0, so the
            # directory must be unique per server.
            rpc_dir = Path(tempfile.mkdtemp(prefix=f"vllm-rpc-{server.config.server.port}-", dir="/tmp"))
            config_path = rpc_dir / "engine.json"
            config_path.write_text(server.config.model_dump_json())
            env = {**os.environ, **server.env, "VLLM_RPC_BASE_PATH": str(rpc_dir)}
            if config.pd_kv_transfer is not None and config.pd_kv_transfer.nic_affinity and len(server.gpus) == 1:
                env |= {key: value for key, value in nic_env(server.gpus[0]).items() if key not in config.env_vars}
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
        stop_process_groups(processes)
        signal.signal(signal.SIGTERM, previous_handler)


def node_env(config: EngineConfig, wiring: Wiring, run_dir: Path | None) -> dict[str, str]:
    """Env defaults of an engine node that depend on its hardware and on the run's shared storage."""
    env: dict[str, str] = {}
    if wiring.is_local:
        return env
    # FlashInfer autotune results on shared storage, so a restart reuses them on any host. A directory per node gives
    # each file a single writer.
    base = os.environ.get(AUTOTUNE_CACHE_VAR) or (run_dir and run_dir / "flashinfer-autotune")
    if base:
        env[AUTOTUNE_CACHE_VAR] = str(Path(base) / (wiring.component or "engine") / f"node_{wiring.node_rank}")
    if config.pd_kv_transfer is not None:
        # NIC names vary across clusters (bond0, eth0, ...). Without a match, gloo picks an interface itself.
        if interface := interface_of(wiring.own_ip):
            env["GLOO_SOCKET_IFNAME"] = interface
        env["UCX_NET_DEVICES"] = rdma_net_devices()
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
    # env_vars win over the detected NICs. An autotune dir that env_vars set is only the base of the node's dir.
    os.environ.update(
        {key: value for key, value in node.items() if key == AUTOTUNE_CACHE_VAR or key not in config.env_vars}
    )
    if config.pd_kv_transfer is not None and run_dir is not None:
        link_nvshmem(run_dir)
    setup_vllm_env(config)


def mooncake_store_config(offload: MooncakeKVCacheOffloadConfig, master: str) -> dict:
    """The ``MOONCAKE_CONFIG_PATH`` JSON of vLLM's store connector, for the store whose master runs on ``master``."""
    return {
        "mode": "standalone-store",
        "global_segment_size": 0,
        "local_buffer_size": 4 * 1024**3,
        "protocol": "rdma",
        "device_name": offload.device_name,
        "master_server_address": f"{master}:{MASTER_PORT}",
        "metadata_server": f"http://{master}:{METADATA_PORT}/metadata",
        "enable_offload": offload.disk is not None,
    }


def mooncake_client_command(offload: MooncakeKVCacheOffloadConfig, master: str, own_ip: str) -> list[str]:
    assert offload.cpu is not None
    command = [
        "mooncake_client",
        f"-host={own_ip}",
        f"-port={CLIENT_PORT}",
        f"-master_server_address={master}:{MASTER_PORT}",
        f"-metadata_server=http://{master}:{METADATA_PORT}/metadata",
        "-protocol=rdma",
        f"-global_segment_size={offload.cpu.num_bytes}",
    ]
    if offload.device_name:
        command.append(f"-device_names={offload.device_name}")
    if offload.disk is not None:
        command.append("-enable_offload=true")
    return command


@contextmanager
def mooncake_store(config: EngineConfig, wiring: Wiring) -> Iterator[None]:
    """Serve in the ``with`` block as a node of the run's Mooncake store, if the engine offloads KV to it: wait for
    the master, and start this node's store client when the node contributes DRAM to the pool."""
    offload = config.kv_cache_offload
    if not isinstance(offload, MooncakeKVCacheOffloadConfig):
        yield
        return
    assert offload.cpu is not None
    master = wiring.host(MOONCAKE_MASTER)
    for port in (MASTER_PORT, METADATA_PORT):
        wait_for_port(master, port)
    store_dir = Path(tempfile.mkdtemp(prefix="mooncake-"))
    config_path = store_dir / "config.json"
    config_path.write_text(json.dumps(mooncake_store_config(offload, master)))
    os.environ |= {"PYTHONHASHSEED": "0", "MOONCAKE_CONFIG_PATH": str(config_path)}
    if offload.cpu.num_bytes == 0:
        yield
        return
    if offload.disk is not None:
        offload.disk.path.mkdir(parents=True, exist_ok=True)
        os.environ |= {
            "MOONCAKE_OFFLOAD_FSDIR": str(offload.disk.path),
            "MOONCAKE_OFFLOAD_FILE_STORAGE_PATH": str(offload.disk.path),
            "MOONCAKE_OFFLOAD_ENABLE_EVICTION": "true",
        }
    log_dir = Path(os.environ.get("PRL_ATTEMPT_LOG_DIR", store_dir)) / "mooncake-client"
    log_path = log_dir / f"{wiring.component or 'engine'}-node_{wiring.node_rank}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = mooncake_client_command(offload, master, wiring.own_ip)
    get_logger().info(f"Starting the Mooncake store client (log: {log_path}): {' '.join(command)}")
    with open(log_path, "a") as log:
        client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    with companion(client, "mooncake_client"):
        wait_for_port(wiring.own_ip, CLIENT_PORT, timeout=60)
        yield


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
    """Serve the engine of this node: its one API server, or a server per rank."""
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    setup_engine_process(config)
    with mooncake_store(config, Wiring.from_env()):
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
        engine(cli(EngineConfig))


if __name__ == "__main__":
    main()
