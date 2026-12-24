import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from subprocess import Popen
from threading import Event, Thread

import psutil
import setproctitle

from prime_rl.utils.logger import get_logger

PRIME_RL_PROC_PREFIX = "PRL"


def get_physical_gpu_ids() -> list[int | str]:
    """Return the GPUs visible to the launcher, as the tokens its subprocess masks are built from.

    CUDA reads ``CUDA_VISIBLE_DEVICES`` as GPU indices. Intel XPU reads ``ZE_AFFINITY_MASK``, whose
    tokens may be devices (``1``) or tiles (``0.0``); they are kept verbatim so each process gets the
    same selector. An unset, empty or ``default`` mask leaves every device visible. vLLM's XPU platform
    accepts device indices only, so inference GPUs need plain indices.
    """
    from prime_rl.utils.device import DEVICE_TYPE, VISIBLE_DEVICES_ENV

    raw_visible = os.environ.get(VISIBLE_DEVICES_ENV)
    if DEVICE_TYPE == "xpu":
        if raw_visible is None or raw_visible.strip().lower() in ("", "default"):
            import torch

            return list(range(torch.xpu.device_count()))
        return [token.strip() for token in raw_visible.split(",") if token.strip()]
    if raw_visible is None:
        import pynvml

        pynvml.nvmlInit()
        return list(range(pynvml.nvmlDeviceGetCount()))
    return [int(token.strip()) for token in raw_visible.split(",") if token.strip()]


NODE_GPUS_ENV = "PRL_NODE_GPUS"
"""Every GPU that the launcher gave the processes of this node, in the order it gave them."""

DEVICE_OFFSET_ENV = "PRL_DEVICE_OFFSET"
"""Index of a process's first GPU among the devices it sees. Set when it sees more GPUs than its own."""


def set_proc_title(name: str) -> None:
    """Set the process title for visibility in tools like ``ps`` and ``htop``.

    Args:
        name: A short, descriptive label (e.g. ``Trainer``, ``Orchestrator``).
              The process title is set to ``{PRIME_RL_PROC_PREFIX}::{name}``.
    """
    title = f"{PRIME_RL_PROC_PREFIX}::{name}"
    setproctitle.setproctitle(title)


def cleanup_threads(threads: list[Thread]):
    """Cleanup a list of threads"""
    for thread in threads:
        thread.join(timeout=5)


def cleanup_process(pid: int, sig: int = signal.SIGTERM):
    """Kill a process and all its descendants.

    Walks the process tree via ``psutil`` so that grandchildren spawned by
    intermediate wrappers (e.g. ``uv``, ``torchrun``) are reliably reached
    regardless of process-group boundaries.
    """
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in children:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child.pid, sig)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sig)


def cleanup_processes(processes: list[Popen]):
    """Cleanup a list of subprocesses by killing their entire process trees."""
    for process in processes:
        if process.poll() is not None:
            continue
        cleanup_process(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            cleanup_process(process.pid, signal.SIGKILL)
        get_logger().debug(f"Cleaned up process {process.pid}")


@contextlib.contextmanager
def companion(process: Popen, name: str):
    """Serve in the ``with`` block while ``process`` runs next to this process. If ``process`` exits first, this
    process gets SIGTERM, so its server shuts down, and the block ends with exit code 1. On leaving the block,
    ``process`` is stopped."""
    stopping, failed = Event(), Event()

    def watch():
        process.wait()
        if not stopping.is_set():
            get_logger().error(f"{name} exited with code {process.returncode} - shutting down")
            failed.set()
            os.kill(os.getpid(), signal.SIGTERM)

    Thread(target=watch, daemon=True).start()
    try:
        yield
    finally:
        stopping.set()
        cleanup_processes([process])
    if failed.is_set():
        sys.exit(1)


def monitor_process(process: Popen, stop_event: Event, error_queue: list, process_name: str):
    """Monitor a subprocess and signal errors via shared queue."""
    process.wait()

    if process.returncode != 0:
        err_msg = f"{process_name.capitalize()} failed with exit code {process.returncode}"
        if process.stderr:
            err_msg += f"\n{process.stderr.read().decode('utf-8')}"
        error_queue.append(RuntimeError(err_msg))
    stop_event.set()


class ProcessGroup:
    """Launcher subprocesses, each logging to its own file and watched by a monitor thread.

    As a context manager, SIGTERM, Ctrl-C, errors and normal exit all terminate every
    started process."""

    def __init__(self):
        self.processes: list[Popen] = []
        self.monitor_threads: list[Thread] = []
        self.error_queue: list[Exception] = []
        self.stop_events: dict[str, Event] = {}

    def __enter__(self) -> "ProcessGroup":
        signal.signal(signal.SIGTERM, self._sigterm_handler)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is KeyboardInterrupt:
            get_logger().warning("Received interrupt signal, terminating all processes...")
        elif isinstance(exc, Exception):
            get_logger().error(f"Error occurred: {exc}")
        self.cleanup()
        if exc_type is KeyboardInterrupt:
            sys.exit(1)

    def _sigterm_handler(self, signum, frame):
        get_logger().warning("Received SIGTERM, terminating all processes...")
        # Clean up here too: a SIGTERM during __exit__'s cleanup would otherwise leave orphans.
        self.cleanup()
        sys.exit(1)

    def cleanup(self) -> None:
        cleanup_processes(self.processes)
        cleanup_threads(self.monitor_threads)

    def start(self, name: str, cmd: list[str], env: dict[str, str], log_path: Path) -> None:
        get_logger().debug(f"{name[:1].upper() + name[1:]} command: {' '.join(cmd)}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # If we don't log stdout, the inference server hangs
        with open(log_path, "w") as log_file:
            process = Popen(cmd, env=env, stdout=log_file, stderr=log_file)
        self.processes.append(process)
        stop_event = Event()
        self.stop_events[name] = stop_event
        monitor_thread = Thread(target=monitor_process, args=(process, stop_event, self.error_queue, name), daemon=True)
        monitor_thread.start()
        self.monitor_threads.append(monitor_thread)

    def wait(self, *names: str) -> None:
        """Block until the named processes exit; exit with code 1 as soon as any started process fails."""
        events = [self.stop_events[name] for name in names]
        while True:
            pending = [event for event in events if not event.is_set()]
            if self.error_queue:
                get_logger().error(f"Error: {self.error_queue[0]}")
                get_logger().error("Terminating all processes...")
                raise SystemExit(1) from self.error_queue[0]
            if not pending:
                return
            pending[0].wait(timeout=1)


def wait_for_port(
    host: str,
    port: int,
    processes: ProcessGroup | None = None,
    name: str | None = None,
    timeout: float = 120,
    *,
    process: Popen | None = None,
    poll_interval: float = 0.5,
) -> None:
    """Block until ``host:port`` accepts TCP connections; fail early if ``name`` or ``process`` exits."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            pass
        if process is not None and (returncode := process.poll()) is not None:
            label = name or "process"
            raise RuntimeError(f"{label} exited with code {returncode} before listening on {host}:{port}")
        if processes is not None and name is not None and processes.stop_events[name].is_set():
            raise RuntimeError(f"{name} exited before listening on {host}:{port}")
        if time.monotonic() >= deadline:
            target = f"{name} did not listen on {host}:{port}" if name else f"Timed out waiting for {host}:{port}"
            raise TimeoutError(f"{target} within {timeout}s")
        time.sleep(poll_interval)


def stop_process_groups(processes: list[subprocess.Popen], timeout: float = 60) -> None:
    """Stop every process group of ``processes``: SIGTERM, then SIGKILL what is left after ``timeout``."""
    for process in processes:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    for process in processes:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(deadline - time.monotonic(), 0))
    while time.monotonic() < deadline and any(group_alive(process.pid) for process in processes):
        time.sleep(0.1)
    if not any(process.poll() is None or group_alive(process.pid) for process in processes):
        return
    for process in processes:
        if process.poll() is None or group_alive(process.pid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    for process in processes:
        process.wait()


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True
