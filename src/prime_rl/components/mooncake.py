import ctypes
import errno
import json
import mmap
import os
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from typing import Any

from prime_rl.configs.components.engine import EngineConfig
from prime_rl.configs.components.engine.kv_cache import (
    MOONCAKE_CLIENT_PORT,
    MOONCAKE_MAX_CLIENTS,
    KVCacheOffloadConfig,
    MooncakeKVCacheOffloadConfig,
)
from prime_rl.configs.components.mooncake import MOONCAKE_METADATA_PORT, MOONCAKE_RPC_PORT, MooncakeMasterConfig
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger
from prime_rl.utils.process import cleanup_processes, wait_for_port
from prime_rl.utils.startup import start_component
from prime_rl.utils.wiring import Wiring

MOONCAKE_LOCAL_BUFFER_SIZE = 4294967296
MOONCAKE_MASTER_WAIT_TIMEOUT_S = 3600.0
MOONCAKE_CLIENT_WAIT_TIMEOUT_S = 600.0
CACHELIB_SLAB_SIZE = 16 * 1024 * 1024
_MPOL_BIND = 2


def build_mooncake_master_cmd(config: MooncakeMasterConfig) -> list[str]:
    lease_ttl_ms = int(config.lease_ttl_s * 1000)
    cmd = [
        "mooncake_master",
        f"-rpc_port={MOONCAKE_RPC_PORT}",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        f"-http_metadata_server_port={MOONCAKE_METADATA_PORT}",
        f"-default_kv_lease_ttl={lease_ttl_ms}",
    ]
    if config.disk_path is not None:
        cmd.extend(["-enable_offload=true", f"-root_fs_dir={config.disk_path}"])
    return cmd


def run_mooncake_master(config: MooncakeMasterConfig) -> None:
    cmd = build_mooncake_master_cmd(config)
    if config.disk_path is not None:
        config.disk_path.mkdir(parents=True, exist_ok=True)
    os.execvp(cmd[0], cmd)


def build_mooncake_client_cmd(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    local_ip: str,
    master_host: str,
    device_name: str | None = None,
    port: int = MOONCAKE_CLIENT_PORT,
    global_segment_size: int | None = None,
) -> list[str]:
    assert offload.cpu is not None
    resolved_device = offload.device_name if device_name is None else device_name
    segment_bytes = offload.cpu.num_bytes if global_segment_size is None else global_segment_size
    cmd = [
        "mooncake_client",
        f"-host={local_ip}",
        f"-port={port}",
        f"-master_server_address={master_host}:{MOONCAKE_RPC_PORT}",
        f"-metadata_server=http://{master_host}:{MOONCAKE_METADATA_PORT}/metadata",
        "-protocol=rdma",
        f"-global_segment_size={segment_bytes}",
    ]
    if resolved_device:
        cmd.append(f"-device_names={resolved_device}")
    if offload.disk is not None:
        cmd.append("-enable_offload=true")
    return cmd


def build_standalone_store_config(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    master_host: str,
    device_name: str | None = None,
) -> dict[str, Any]:
    resolved_device = offload.device_name if device_name is None else device_name
    return {
        "mode": "standalone-store",
        "global_segment_size": 0,
        "local_buffer_size": MOONCAKE_LOCAL_BUFFER_SIZE,
        "protocol": "rdma",
        "device_name": resolved_device,
        "master_server_address": f"{master_host}:{MOONCAKE_RPC_PORT}",
        "metadata_server": f"http://{master_host}:{MOONCAKE_METADATA_PORT}/metadata",
        "enable_offload": bool(offload.disk),
    }


def resolve_device_name(offload: MooncakeKVCacheOffloadConfig) -> str:
    return os.environ.get("MOONCAKE_DEVICE_NAME") or offload.device_name or ""


def _mbind_permitted() -> bool:
    """Probe whether seccomp/capabilities permit ``mbind(MPOL_BIND)``."""
    try:
        libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
    except OSError:
        return True
    libnuma.mbind.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_ulong,
        ctypes.c_uint,
    ]
    libnuma.mbind.restype = ctypes.c_long
    mm = mmap.mmap(-1, 4096)
    try:
        buf = (ctypes.c_char * 1).from_buffer(mm)
        nodemask = ctypes.c_ulong(1)
        rc = libnuma.mbind(
            ctypes.addressof(buf),
            4096,
            _MPOL_BIND,
            ctypes.byref(nodemask),
            8 * ctypes.sizeof(ctypes.c_ulong),
            0,
        )
        return not (rc != 0 and ctypes.get_errno() == errno.EPERM)
    finally:
        buf = None  # release exported buffer before closing mmap
        mm.close()


def _filter_nccl_ib_hca(devices: list[str], spec: str) -> list[str]:
    spec = spec.strip()
    if not spec:
        return devices
    exclude = spec.startswith("^")
    if exclude:
        spec = spec[1:]
    exact = spec.startswith("=")
    if exact:
        spec = spec[1:]
    terms = [t.split(":", 1)[0].strip() for t in spec.split(",") if t.strip()]
    if not terms:
        return devices

    def matches(dev: str) -> bool:
        return dev in terms if exact else any(dev.startswith(t) for t in terms)

    if exclude:
        return [d for d in devices if not matches(d)]
    return [d for d in devices if matches(d)]


def _discover_active_rdma_devices(
    sysfs_ib: Path = Path("/sys/class/infiniband"),
    sysfs_verbs: Path = Path("/sys/class/infiniband_verbs"),
    dev_ib: Path = Path("/dev/infiniband"),
) -> list[str]:
    if not sysfs_ib.is_dir():
        return []
    accessible: set[str] = set()
    if sysfs_verbs.is_dir():
        for uverbs in sysfs_verbs.glob("uverbs*"):
            ibdev_file = uverbs / "ibdev"
            if ibdev_file.is_file() and os.access(dev_ib / uverbs.name, os.R_OK | os.W_OK):
                accessible.add(ibdev_file.read_text().strip())

    devices: list[str] = []
    for dev_dir in sorted(sysfs_ib.iterdir()):
        dev = dev_dir.name
        if accessible and dev not in accessible:
            continue
        ports_dir = dev_dir / "ports"
        if not ports_dir.is_dir():
            continue
        if any(
            (p / "state").is_file() and (p / "state").read_text().strip().startswith("4: ACTIVE")
            for p in ports_dir.iterdir()
        ):
            devices.append(dev)
    return _filter_nccl_ib_hca(devices, os.environ.get("NCCL_IB_HCA", ""))


def _group_devices_by_numa(
    devices: list[str],
    sysfs_ib: Path = Path("/sys/class/infiniband"),
) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for dev in devices:
        numa_file = sysfs_ib / dev / "device" / "numa_node"
        if not numa_file.is_file():
            continue
        try:
            node = int(numa_file.read_text().strip())
        except ValueError:
            continue
        if node >= 0:
            groups.setdefault(node, []).append(dev)
    return groups


def _discover_gpu_numa_nodes(sysfs_pci: Path = Path("/sys/bus/pci/devices")) -> set[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return set()
    nodes: set[int] = set()
    for line in out.splitlines():
        bus = line.strip().lower()
        if not bus:
            continue
        domain, _, rest = bus.partition(":")
        if len(domain) == 8 and domain.startswith("0000"):
            bus = f"{domain[4:]}:{rest}"
        numa_file = sysfs_pci / bus / "numa_node"
        if numa_file.is_file():
            try:
                node = int(numa_file.read_text().strip())
                if node >= 0:
                    nodes.add(node)
            except ValueError:
                pass
    return nodes


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _numa_allowed_cpus(numa_node: int, sysfs_node: Path = Path("/sys/devices/system/node")) -> set[int]:
    cpulist_file = sysfs_node / f"node{numa_node}" / "cpulist"
    if not cpulist_file.is_file():
        return set()
    cpus = _parse_cpulist(cpulist_file.read_text())
    if hasattr(os, "sched_getaffinity"):
        cpus &= os.sched_getaffinity(0)
    return cpus


def _split_segment_bytes(total_bytes: int, count: int) -> list[int]:
    if count <= 1 or total_bytes < count * CACHELIB_SLAB_SIZE:
        return [total_bytes]
    total_slabs = total_bytes // CACHELIB_SLAB_SIZE
    remainder_bytes = total_bytes % CACHELIB_SLAB_SIZE
    base_slabs, extra_slabs = divmod(total_slabs, count)
    shards = [(base_slabs + (1 if i < extra_slabs else 0)) * CACHELIB_SLAB_SIZE for i in range(count)]
    shards[0] += remainder_bytes
    return shards


def plan_mooncake_clients(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    device_name: str,
    mbind_ok: bool,
    discovered_devices: list[str],
    device_numa_groups: dict[int, list[str]],
    gpu_numa_nodes: set[int],
) -> tuple[list[tuple[int, str, int, int | None]], str]:
    """Plan ``mooncake_client`` process(es) and the vLLM ``standalone-store`` device string.

    Under containerd ``RuntimeDefault`` seccomp without ``CAP_SYS_NICE``, ``mooncake_client``
    aborts on ``mbind`` whenever a single process spans >1 RDMA NIC NUMA node. Splitting into one
    process per socket-local HCA group keeps ``GetNicNumaNodes().size() == 1`` (skipping
    ``mbind``) while pinning CPU affinity for local first-touch DRAM allocation.
    """
    assert offload.cpu is not None
    effective_device = device_name or ",".join(discovered_devices)
    if mbind_ok or len(device_numa_groups) <= 1:
        return [(MOONCAKE_CLIENT_PORT, effective_device, offload.cpu.num_bytes, None)], effective_device

    matching_nodes = sorted(device_numa_groups.keys() & gpu_numa_nodes)
    target_nodes = matching_nodes or sorted(device_numa_groups)
    if len(target_nodes) > MOONCAKE_MAX_CLIENTS:
        raise ValueError(
            f"The RDMA NICs span {len(target_nodes)} NUMA nodes, but an engine node runs at most "
            f"{MOONCAKE_MAX_CLIENTS} Mooncake clients, the ports that launch.json lists"
        )
    shards = _split_segment_bytes(offload.cpu.num_bytes, len(target_nodes))
    plans: list[tuple[int, str, int, int | None]] = [
        (MOONCAKE_CLIENT_PORT + idx, ",".join(device_numa_groups[node]), shard, node)
        for idx, (node, shard) in enumerate(zip(target_nodes, shards))
    ]
    return plans, effective_device


class MooncakeClientConfig(EngineConfig):
    """CLI config for ``mooncake-client``, pairing an ``EngineConfig`` JSON with the master host."""

    master_host: str
    """Hostname or IP of the run's Mooncake master + HTTP metadata server."""

    local_ip: str | None = None
    """Address this node's ``mooncake_client`` binds to."""

    config_path: Path | None = None
    """Where to write the vLLM ``standalone-store`` JSON (defaults to ``MOONCAKE_CONFIG_PATH``)."""


def setup_mooncake_client(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    master_host: str,
    local_ip: str | None = None,
    config_path: Path | None = None,
) -> list[subprocess.Popen]:
    """Wait for the shared Mooncake master, start local ``mooncake_client`` process(es) if this
    node contributes DRAM capacity, and write the standalone-store JSON for vLLM.
    """
    assert offload.cpu is not None
    logger = get_logger()
    logger.info(f"Waiting for Mooncake master on {master_host}:{MOONCAKE_RPC_PORT} and :{MOONCAKE_METADATA_PORT}")
    wait_for_port(
        master_host,
        MOONCAKE_RPC_PORT,
        name="mooncake_master RPC",
        timeout=MOONCAKE_MASTER_WAIT_TIMEOUT_S,
        poll_interval=1.0,
    )
    wait_for_port(
        master_host,
        MOONCAKE_METADATA_PORT,
        name="mooncake_master HTTP metadata",
        timeout=MOONCAKE_MASTER_WAIT_TIMEOUT_S,
        poll_interval=1.0,
    )

    device_name = resolve_device_name(offload)
    explicit_devices = [d.strip() for d in device_name.split(",") if d.strip()]
    discovered = explicit_devices or _discover_active_rdma_devices()
    mbind_ok = _mbind_permitted()
    numa_groups = {} if mbind_ok else _group_devices_by_numa(discovered)
    gpu_nodes = set() if (mbind_ok or len(numa_groups) <= 1) else _discover_gpu_numa_nodes()

    plans, store_device_name = plan_mooncake_clients(
        offload,
        device_name=device_name,
        mbind_ok=mbind_ok,
        discovered_devices=discovered,
        device_numa_groups=numa_groups,
        gpu_numa_nodes=gpu_nodes,
    )

    client_procs: list[subprocess.Popen] = []
    if offload.cpu.num_bytes > 0:
        resolved_local_ip = (
            local_ip
            or os.environ.get("PRL_INFERENCE_HOST")
            or os.environ.get("POD_IP")
            or socket.gethostbyname(socket.gethostname())
        )
        base_disk_dir: Path | None = None
        if offload.disk is not None:
            offload.disk.path.mkdir(parents=True, exist_ok=True)
            base_disk_dir = offload.disk.path
            os.environ["MOONCAKE_OFFLOAD_FSDIR"] = str(base_disk_dir)
            os.environ["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"] = str(base_disk_dir)
            os.environ["MOONCAKE_OFFLOAD_ENABLE_EVICTION"] = "true"

        try:
            for port, client_devices, shard_bytes, numa_node in plans:
                client_cmd = build_mooncake_client_cmd(
                    offload,
                    local_ip=resolved_local_ip,
                    master_host=master_host,
                    device_name=client_devices,
                    port=port,
                    global_segment_size=shard_bytes,
                )
                launch_cmd = client_cmd
                if numa_node is not None and (cpus := _numa_allowed_cpus(numa_node)):
                    launch_cmd = [
                        sys.executable,
                        "-c",
                        "import os, sys; os.sched_setaffinity(0, set(map(int, sys.argv[1].split(',')))); os.execvp(sys.argv[2], sys.argv[2:])",
                        ",".join(str(c) for c in sorted(cpus)),
                        *client_cmd,
                    ]
                proc_env = None
                if base_disk_dir is not None and len(plans) > 1 and numa_node is not None:
                    shard_disk = base_disk_dir / f"numa_{numa_node}"
                    shard_disk.mkdir(parents=True, exist_ok=True)
                    proc_env = {
                        **os.environ,
                        "MOONCAKE_OFFLOAD_FSDIR": str(shard_disk),
                        "MOONCAKE_OFFLOAD_FILE_STORAGE_PATH": str(shard_disk),
                    }
                logger.info(
                    f"Starting mooncake_client on {resolved_local_ip}:{port} "
                    f"(master={master_host}:{MOONCAKE_RPC_PORT}, contributed_bytes={shard_bytes}, "
                    f"devices={client_devices or 'auto'}, numa={numa_node})"
                )
                proc = subprocess.Popen(launch_cmd, env=proc_env)
                client_procs.append(proc)
                wait_for_port(
                    resolved_local_ip,
                    port,
                    name="mooncake_client",
                    timeout=MOONCAKE_CLIENT_WAIT_TIMEOUT_S,
                    process=proc,
                    poll_interval=1.0,
                )
        except Exception:
            cleanup_processes(client_procs)
            raise

    store_config = build_standalone_store_config(offload, master_host=master_host, device_name=store_device_name)
    # A dir of its own: a fixed path in /tmp may belong to another user's run on a shared node.
    resolved_config_path = config_path or Path(
        os.environ.get("MOONCAKE_CONFIG_PATH") or Path(tempfile.mkdtemp(prefix="prime-rl-mooncake-")) / "config.json"
    )
    resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=resolved_config_path.parent,
        prefix=f".{resolved_config_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(json.dumps(store_config))
        tmp_path = tmp.name
    os.replace(tmp_path, resolved_config_path)
    os.environ["MOONCAKE_CONFIG_PATH"] = str(resolved_config_path)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    logger.info(
        f"Configured Mooncake standalone-store at {resolved_config_path} "
        f"(master={master_host}:{MOONCAKE_RPC_PORT}, contributed_bytes={offload.cpu.num_bytes}, "
        f"devices={store_device_name or 'auto'})"
    )
    return client_procs


def wired_master_host() -> str | None:
    """The host of the run's Mooncake master in ``PRL_HOSTS``, or None if the launcher wired no master."""
    wiring = Wiring.from_env()
    if "mooncake" not in (wiring.hosts or {}):
        return None
    return wiring.host("mooncake")


LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def client_ip(master_host: str, wiring: Wiring) -> str | None:
    """The address this engine gives the store for its memory segment. The other clients of the store reach it
    there, so loopback serves only a store on this machine. None lets the client pick a routable address."""
    if wiring.hosts is None:
        return None
    if wiring.is_local:
        return "127.0.0.1" if master_host in LOOPBACK_HOSTS else None
    return wiring.own_ip


@contextmanager
def mooncake_client_context(kv_cache_offload: KVCacheOffloadConfig | None) -> Generator[None]:
    """Ensure ``PYTHONHASHSEED=0`` for offloaded engines and manage Kubernetes ``mooncake_client`` lifecycle."""
    if kv_cache_offload is not None:
        os.environ.setdefault("PYTHONHASHSEED", "0")
    client_procs: list[subprocess.Popen] = []
    stopping = Event()
    if isinstance(kv_cache_offload, MooncakeKVCacheOffloadConfig):
        # vLLM's store connector puts its lookup socket in this dir, /tmp by default, where a socket of another
        # user's run on a shared node would block it. A server_per_rank engine gives each server its own dir.
        os.environ.setdefault("VLLM_RPC_BASE_PATH", tempfile.mkdtemp(prefix="vllm-rpc-"))
        # A launcher that already joined this node to the store (SLURM) sets MOONCAKE_CONFIG_PATH instead.
        store_configured = bool(os.environ.get("MOONCAKE_CONFIG_PATH", "").strip())
        master_host = os.environ.get("MOONCAKE_MASTER_HOST", "").strip() or (
            None if store_configured else wired_master_host()
        )
        if master_host:
            client_procs = setup_mooncake_client(
                kv_cache_offload, master_host=master_host, local_ip=client_ip(master_host, Wiring.from_env())
            )
        elif not store_configured:
            raise RuntimeError(
                "Mooncake KV cache offload requires a mooncake host in PRL_HOSTS, MOONCAKE_MASTER_HOST or "
                "MOONCAKE_CONFIG_PATH (start the engine through `inference`, `rl` or `sft`, which start the master, or start "
                "`mooncake` yourself)"
            )
    logger = get_logger()
    for proc in client_procs:

        def watch_mooncake_client(client_proc: subprocess.Popen = proc) -> None:
            client_proc.wait()
            if not stopping.is_set():
                logger.error(f"mooncake_client exited with code {client_proc.returncode} - shutting down")
                os.kill(os.getpid(), signal.SIGTERM)

        Thread(target=watch_mooncake_client, daemon=True).start()
    try:
        yield
    finally:
        if client_procs:
            stopping.set()
            cleanup_processes(client_procs)


def run_mooncake_client(config: MooncakeClientConfig) -> None:
    if not isinstance(config.kv_cache_offload, MooncakeKVCacheOffloadConfig):
        raise ValueError("mooncake-client requires a Mooncake kv_cache_offload config.")
    client_procs = setup_mooncake_client(
        config.kv_cache_offload,
        master_host=config.master_host,
        local_ip=config.local_ip,
        config_path=config.config_path,
    )
    if not client_procs:
        return
    stopping = Event()

    def _handle_stop(_signum: int, _frame: object) -> None:
        stopping.set()
        cleanup_processes(client_procs)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    while not stopping.is_set():
        for proc in client_procs:
            rc = proc.poll()
            if rc is not None:
                if stopping.is_set():
                    return
                cleanup_processes(client_procs)
                raise SystemExit(rc or 1)
        stopping.wait(timeout=0.5)


def main() -> None:
    config = cli(MooncakeMasterConfig)
    start_component("MooncakeMaster", config)
    run_mooncake_master(config)


def client_main() -> None:
    run_mooncake_client(cli(MooncakeClientConfig))


if __name__ == "__main__":
    main()
