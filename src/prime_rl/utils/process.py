import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from subprocess import Popen
from threading import Event, Thread

import psutil
import setproctitle

from prime_rl.utils.logger import get_logger

PRIME_RL_PROC_PREFIX = "PRL"


# Applied to every launched component (trainer, orchestrator, inference).
DEFAULT_COMMON_ENV_VARS: dict[str, str] = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "GIT_LFS_SKIP_SMUDGE": "1",
    # Processes sharing ~/.triton on a shared FS hang or crash. Per-user because /tmp is shared by all users.
    "TRITON_CACHE_DIR": f"/tmp/triton-{os.getuid()}",
}

DEFAULT_TRAINER_ENV_VARS: dict[str, str] = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # NCCL flight recorder: on a collective timeout every rank dumps its last 2000 collectives
    # to /tmp/nccl_trace_<uid>_rank_<rank> (read with `torchfrtrace`), showing which rank hung where.
    "TORCH_FR_BUFFER_SIZE": "2000",
    "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
    "TORCH_FR_DUMP_TEMP_FILE": f"/tmp/nccl_trace_{os.getuid()}_rank_",
}

DEFAULT_INFERENCE_ENV_VARS: dict[str, str] = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "VLLM_ENGINE_READY_TIMEOUT_S": "4200",
    "UCX_TLS": "all",
    # vLLM's AOT compile cache and FlashInfer's JIT cache default to $HOME; a partial cache shared across
    # nodes makes TP ranks load different compiled artifacts and hang.
    "VLLM_CACHE_ROOT": f"/tmp/.vllm-cache-{os.getuid()}",
    "FLASHINFER_WORKSPACE_BASE": f"/tmp/.flashinfer-cache-{os.getuid()}",
    # vLLM's API server closes idle connections after 5 s, but the router keeps them pooled far longer and
    # reuses ones the server is closing, failing requests with "error sending request".
    "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "3600",
}


def get_physical_gpu_ids() -> list[int]:
    """Return physical GPU IDs visible to the launcher."""
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_visible is None:
        import pynvml

        pynvml.nvmlInit()
        return list(range(pynvml.nvmlDeviceGetCount()))
    return [int(token.strip()) for token in raw_visible.split(",") if token.strip()]


def partition_gpus(num_infer: int, num_train: int) -> tuple[list[int], list[int]]:
    """Split the launcher's physical GPUs into inference GPUs followed by trainer GPUs."""
    physical_gpu_ids = get_physical_gpu_ids()
    if num_infer + num_train > len(physical_gpu_ids):
        raise ValueError(
            f"Requested {num_infer + num_train} GPUs via deployment settings, but only "
            f"{len(physical_gpu_ids)} physical GPU(s) are available: {physical_gpu_ids}"
        )
    return physical_gpu_ids[:num_infer], physical_gpu_ids[num_infer : num_infer + num_train]


def torchrun_cmd(
    module: str, config_path: Path, nproc_per_node: int, log_dir: Path, ranks_filter: list[int]
) -> list[str]:
    """Single-node torchrun command for a trainer module."""
    from prime_rl.utils.utils import get_free_port

    return [
        "torchrun",
        "--role=trainer",
        f"--rdzv-endpoint=localhost:{get_free_port()}",
        f"--rdzv-id={uuid.uuid4().hex}",
        # Pipe all logs to file, and only master rank logs to stdout
        f"--log-dir={log_dir / 'trainer' / 'torchrun'}",
        f"--local-ranks-filter={','.join(map(str, ranks_filter))}",
        "--redirect=3",
        "--tee=3",
        f"--nproc-per-node={nproc_per_node}",
        "-m",
        module,
        "@",
        config_path.as_posix(),
    ]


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


def monitor_process(process: Popen, stop_event: Event, error_queue: list, process_name: str, terminal: bool):
    """Wait for a subprocess and queue an error unless it is a terminal process that exited cleanly."""
    process.wait()

    if process.returncode != 0:
        err_msg = f"{process_name[:1].upper() + process_name[1:]} failed with exit code {process.returncode}"
        if process.stderr:
            err_msg += f"\n{process.stderr.read().decode('utf-8')}"
        error_queue.append(RuntimeError(err_msg))
    elif not terminal:
        error_queue.append(
            RuntimeError(f"{process_name[:1].upper() + process_name[1:]} exited before the run finished")
        )
    stop_event.set()


class ProcessGroup:
    """Launcher subprocesses, each logging to its own file and watched by a monitor thread.

    A terminal process (trainer, orchestrator, online eval) ends the run when it and the other terminal processes
    exit 0. Every other process is a service that must outlive the run: any exit of one, also with code 0, fails it.
    As a context manager, SIGTERM, Ctrl-C, errors and normal exit all terminate every started process."""

    def __init__(self):
        self.processes: list[Popen] = []
        self.monitor_threads: list[Thread] = []
        self.error_queue: list[Exception] = []
        self.stop_events: dict[str, Event] = {}
        self.terminal: list[str] = []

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

    def start(self, name: str, cmd: list[str], env: dict[str, str], log_path: Path, terminal: bool = False) -> None:
        get_logger().debug(f"{name[:1].upper() + name[1:]} command: {' '.join(cmd)}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # If we don't log stdout, the inference server hangs
        with open(log_path, "w") as log_file:
            process = Popen(cmd, env=env, stdout=log_file, stderr=log_file)
        self.processes.append(process)
        stop_event = Event()
        self.stop_events[name] = stop_event
        if terminal:
            self.terminal.append(name)
        monitor_thread = Thread(
            target=monitor_process, args=(process, stop_event, self.error_queue, name, terminal), daemon=True
        )
        monitor_thread.start()
        self.monitor_threads.append(monitor_thread)

    def wait(self) -> None:
        """Block until every terminal process exits 0; exit with code 1 as soon as any started process fails."""
        events = [self.stop_events[name] for name in self.terminal]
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
) -> None:
    """Block until ``host:port`` accepts TCP connections; fail early if ``name`` exits."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            pass
        if processes is not None and name is not None and processes.stop_events[name].is_set():
            raise RuntimeError(f"{name} exited before listening on {host}:{port}")
        if time.monotonic() >= deadline:
            target = f"{name} did not listen on {host}:{port}" if name else f"Timed out waiting for {host}:{port}"
            raise TimeoutError(f"{target} within {timeout}s")
        time.sleep(0.5)
