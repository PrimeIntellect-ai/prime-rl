import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Any

from prime_rl.configs.inference import InferenceConfig, MooncakeKVCacheOffloadConfig
from prime_rl.configs.mooncake import MooncakeMasterEntrypointConfig
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger
from prime_rl.utils.process import cleanup_processes, wait_for_port

MOONCAKE_RPC_PORT = 50051
MOONCAKE_METADATA_PORT = 8080
MOONCAKE_CLIENT_PORT = 50052
MOONCAKE_LOCAL_BUFFER_SIZE = 4294967296
MOONCAKE_MASTER_WAIT_TIMEOUT_S = 3600.0
MOONCAKE_CLIENT_WAIT_TIMEOUT_S = 600.0
DEFAULT_MOONCAKE_CONFIG_PATH = Path("/tmp/prime-rl-mooncake/config.json")


def mooncake_offloads(
    config: InferenceConfig | MooncakeMasterEntrypointConfig | None,
) -> dict[str, MooncakeKVCacheOffloadConfig]:
    """Mooncake offload per role (``prefill``/``decode``, or ``all``)."""
    if config is None:
        return {}
    if isinstance(config, MooncakeMasterEntrypointConfig) and config.role_configs:
        offloads: dict[str, MooncakeKVCacheOffloadConfig] = {}
        for role_path in config.role_configs:
            role_cfg = MooncakeMasterEntrypointConfig.model_validate_json(role_path.read_text())
            if role_cfg.kv_cache_offload is not None and role_cfg.kv_cache_offload.type == "mooncake":
                offloads[role_path.stem] = role_cfg.kv_cache_offload
        return offloads
    return {
        role: offload
        for role, offload in config.kv_cache_offload_by_role.items()
        if offload is not None and offload.type == "mooncake"
    }


def mooncake_disk_path(offloads: dict[str, MooncakeKVCacheOffloadConfig]) -> Path | None:
    disk_paths = {offload.disk.path for offload in offloads.values() if offload.disk is not None}
    if len(disk_paths) > 1:
        raise ValueError("Mooncake roles share one store master, so their disk tiers must use the same path.")
    return next(iter(disk_paths), None)


def build_mooncake_master_cmd(config: InferenceConfig | MooncakeMasterEntrypointConfig) -> list[str]:
    offloads = mooncake_offloads(config)
    if not offloads:
        raise ValueError("No Mooncake KV cache offload roles are configured.")
    lease_ttl_ms = int(max(offload.lease_ttl_s for offload in offloads.values()) * 1000)
    disk_path = mooncake_disk_path(offloads)
    cmd = [
        "mooncake_master",
        f"-rpc_port={MOONCAKE_RPC_PORT}",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        f"-http_metadata_server_port={MOONCAKE_METADATA_PORT}",
        f"-default_kv_lease_ttl={lease_ttl_ms}",
    ]
    if disk_path is not None:
        cmd.extend(["-enable_offload=true", f"-root_fs_dir={disk_path}"])
    return cmd


def build_mooncake_client_cmd(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    local_ip: str,
    master_host: str,
    device_name: str | None = None,
) -> list[str]:
    assert offload.cpu is not None
    resolved_device = offload.device_name if device_name is None else device_name
    cmd = [
        "mooncake_client",
        f"-host={local_ip}",
        f"-port={MOONCAKE_CLIENT_PORT}",
        f"-master_server_address={master_host}:{MOONCAKE_RPC_PORT}",
        f"-metadata_server=http://{master_host}:{MOONCAKE_METADATA_PORT}/metadata",
        "-protocol=rdma",
        f"-global_segment_size={offload.cpu.num_bytes}",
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


def require_mooncake_store(inference: InferenceConfig | None, *, slurm: object | None) -> None:
    """Fail fast when a local launcher run enables Mooncake offload without SLURM or an external store."""
    if slurm is not None or not mooncake_offloads(inference):
        return
    if os.environ.get("MOONCAKE_MASTER_HOST", "").strip() or os.environ.get("MOONCAKE_CONFIG_PATH", "").strip():
        return
    raise ValueError(
        "Mooncake KV cache offload requires SLURM ([slurm]) or an external Mooncake store "
        "(MOONCAKE_MASTER_HOST or MOONCAKE_CONFIG_PATH). Use type = 'native' for local runs."
    )


def setup_mooncake_client(
    offload: MooncakeKVCacheOffloadConfig,
    *,
    master_host: str,
) -> subprocess.Popen | None:
    """Wait for the shared Mooncake master, start a local ``mooncake_client`` if this node
    contributes DRAM capacity, and write the standalone-store JSON for vLLM.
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
    client_proc: subprocess.Popen | None = None
    if offload.cpu.num_bytes > 0:
        local_ip = (
            os.environ.get("PRL_INFERENCE_HOST")
            or os.environ.get("POD_IP")
            or socket.gethostbyname(socket.gethostname())
        )
        if offload.disk is not None:
            offload.disk.path.mkdir(parents=True, exist_ok=True)
            disk_dir = str(offload.disk.path)
            os.environ["MOONCAKE_OFFLOAD_FSDIR"] = disk_dir
            os.environ["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"] = disk_dir
            os.environ["MOONCAKE_OFFLOAD_ENABLE_EVICTION"] = "true"
        client_cmd = build_mooncake_client_cmd(
            offload,
            local_ip=local_ip,
            master_host=master_host,
            device_name=device_name,
        )
        logger.info(
            f"Starting mooncake_client on {local_ip}:{MOONCAKE_CLIENT_PORT} "
            f"(master={master_host}:{MOONCAKE_RPC_PORT}, contributed_bytes={offload.cpu.num_bytes})"
        )
        client_proc = subprocess.Popen(client_cmd)
        try:
            wait_for_port(
                local_ip,
                MOONCAKE_CLIENT_PORT,
                name="mooncake_client",
                timeout=MOONCAKE_CLIENT_WAIT_TIMEOUT_S,
                process=client_proc,
                poll_interval=1.0,
            )
        except Exception:
            cleanup_processes([client_proc])
            raise

    store_config = build_standalone_store_config(offload, master_host=master_host, device_name=device_name)
    config_path = Path(os.environ.get("MOONCAKE_CONFIG_PATH") or DEFAULT_MOONCAKE_CONFIG_PATH)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(store_config))
    os.environ["MOONCAKE_CONFIG_PATH"] = str(config_path)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    logger.info(
        f"Configured Mooncake standalone-store at {config_path} "
        f"(master={master_host}:{MOONCAKE_RPC_PORT}, contributed_bytes={offload.cpu.num_bytes})"
    )
    return client_proc


def main() -> None:
    config = cli(MooncakeMasterEntrypointConfig)
    cmd = build_mooncake_master_cmd(config)
    disk_path = mooncake_disk_path(mooncake_offloads(config))
    if disk_path is not None:
        disk_path.mkdir(parents=True, exist_ok=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
