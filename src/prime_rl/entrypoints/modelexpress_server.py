"""The run-scoped ModelExpress server process of ``modelexpress-server.json``."""

import os
import signal
import sys
import sysconfig
from pathlib import Path
from threading import Event

from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig
from prime_rl.utils.config import cli
from prime_rl.utils.process import ProcessGroup, wait_for_port
from prime_rl.utils.utils import get_free_port

MODELEXPRESS_READY_TIMEOUT_S = 120


def start_modelexpress(processes: ProcessGroup, port: int, log_dir: Path, base_env: dict[str, str]) -> None:
    """Start a run-scoped ModelExpress server backed by its own Valkey, both from the modelexpress-server package."""
    bin_dir = Path(sysconfig.get_path("scripts"))
    server, valkey = bin_dir / "modelexpress-server", bin_dir / "valkey-server"
    if not (server.is_file() and valkey.is_file()):
        raise FileNotFoundError(
            f"modelexpress-server and valkey-server are missing in {bin_dir}; install the `inference` extra"
        )
    state_dir = log_dir / "modelexpress"
    (state_dir / "cache").mkdir(parents=True, exist_ok=True)

    valkey_port = get_free_port()
    processes.start(
        "valkey",
        [
            str(valkey),
            "--port",
            str(valkey_port),
            "--bind",
            "127.0.0.1",
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            str(state_dir),
        ],
        env=base_env,
        log_path=state_dir / "valkey.log",
    )
    wait_for_port("127.0.0.1", valkey_port, processes, "valkey", MODELEXPRESS_READY_TIMEOUT_S)

    processes.start(
        "modelexpress",
        [
            str(server),
            "--port",
            str(port),
            "--metrics-port",
            "0",
            "--cache-directory",
            str(state_dir / "cache"),
        ],
        env={
            **base_env,
            "MX_METADATA_BACKEND": "redis",
            "REDIS_URL": f"redis://127.0.0.1:{valkey_port}",
            "MX_HEARTBEAT_TIMEOUT_SECS": "31536000",
        },
        log_path=state_dir / "server.log",
    )
    wait_for_port("127.0.0.1", port, processes, "modelexpress", MODELEXPRESS_READY_TIMEOUT_S)


def launch_modelexpress_server(
    processes: ProcessGroup, config_path: Path, port: int, log_dir: Path, env: dict[str, str]
) -> None:
    """Start the ModelExpress server of ``config_path`` as its own process, with its state under ``log_dir``, and
    wait until it listens on ``port``."""
    processes.start(
        "modelexpress-server",
        [
            sys.executable,
            "-m",
            "prime_rl.entrypoints.modelexpress_server",
            "@",
            config_path.as_posix(),
            "--log-dir",
            log_dir.as_posix(),
        ],
        env=env,
        log_path=log_dir / "modelexpress-server.log",
    )
    wait_for_port("127.0.0.1", port, processes, "modelexpress-server", MODELEXPRESS_READY_TIMEOUT_S)


def serve_modelexpress(config: ModelExpressServerConfig) -> int:
    """Run Valkey + modelexpress-server in the foreground; exit 128 + signum on SIGTERM/SIGINT, 1 if either dies."""
    shutdown = Event()
    received_sig: list[int] = []

    def _handle_stop(signum: int, frame: object) -> None:
        if not received_sig:
            received_sig.append(signum)
        shutdown.set()

    processes = ProcessGroup()
    prev_term = signal.signal(signal.SIGTERM, _handle_stop)
    prev_int = signal.signal(signal.SIGINT, _handle_stop)
    try:
        start_modelexpress(processes, config.port, config.log_dir, os.environ.copy())
        while not shutdown.is_set():
            if processes.stop_events["valkey"].is_set() or processes.stop_events["modelexpress"].is_set():
                return 1
            shutdown.wait(timeout=0.5)
        return 128 + received_sig[0] if received_sig else 1
    finally:
        processes.cleanup()
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main() -> None:
    sys.exit(serve_modelexpress(cli(ModelExpressServerConfig)))


if __name__ == "__main__":
    main()
