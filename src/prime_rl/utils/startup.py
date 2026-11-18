"""The startup every component process does for itself, so a launcher only runs ``<command> @ <config JSON>``.

A launcher (the node agent, a Kubernetes operator) gives each process only the contract env: the wiring
(``prime_rl.utils.wiring``), ``PRL_RUN_ID`` and, when the run has one, the admin token: raw in ``PRL_ADMIN_TOKEN`` to a
process that sends it, else its digest in ``PRL_ADMIN_TOKEN_SHA256`` to one that checks it. Each process writes its
own log, so a launcher need not capture its output.
"""

import io
import os
import resource
import signal
import subprocess
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from prime_rl.configs.base import AdminTokenUse, ComponentConfig
from prime_rl.utils.admin_token import admin_token_digest, digest_var
from prime_rl.utils.pathing import component_log_path, config_attempt, launcher_attempt_env
from prime_rl.utils.process import DEVICE_OFFSET_ENV, NODE_GPUS_ENV, set_proc_title
from prime_rl.utils.rdma import infiniband_hcas
from prime_rl.utils.wiring import COMPONENT_VAR, Wiring

ADMIN_TOKEN_VAR = "PRL_ADMIN_TOKEN"
"""The variable a launcher passes the run's raw admin token in, to a process that sends it. Each process moves it to
the variables its config names, and drops it."""

ADMIN_TOKEN_DIGEST_VAR = "PRL_ADMIN_TOKEN_SHA256"
"""The variable a launcher passes the SHA-256 digest of the run's admin token in, to a process that only checks it."""

_launcher_keys: frozenset[str] = frozenset()
"""The env vars this process got from its launcher, recorded by ``start_component``."""

LOG_FILE_VAR = "PRL_LOG_FILE"
"""The log file that a process and every process it starts write to (see ``write_own_log``)."""


def common_env() -> dict[str, str]:
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "GIT_LFS_SKIP_SMUDGE": "1",
        # Processes sharing ~/.triton on a shared FS hang or crash. Per-user because /tmp is shared by all users.
        "TRITON_CACHE_DIR": f"/tmp/triton-{os.getuid()}",
    }


def host_env() -> dict[str, str]:
    """Env defaults that depend on this node's hardware."""
    hcas = infiniband_hcas()
    return {"NCCL_IB_HCA": ",".join(hcas)} if hcas else {}


def trainer_env() -> dict[str, str]:
    """Intel XPU's caching allocator also reads ``PYTORCH_CUDA_ALLOC_CONF``, and oneCCL collectives segfault on
    expandable-segment memory, so an XPU trainer keeps the default allocator."""
    from prime_rl.utils.device import DEVICE_TYPE

    return {
        "PYTORCH_CUDA_ALLOC_CONF": f"expandable_segments:{DEVICE_TYPE != 'xpu'}",
        # NCCL flight recorder: on a collective timeout every rank dumps its last 2000 collectives
        # to /tmp/nccl_trace_<uid>_rank_<rank> (read with `torchfrtrace`), showing which rank hung where.
        "TORCH_FR_BUFFER_SIZE": "2000",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        "TORCH_FR_DUMP_TEMP_FILE": f"/tmp/nccl_trace_{os.getuid()}_rank_",
    }


def inference_env() -> dict[str, str]:
    return {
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


def start_component(
    title: str, config: ComponentConfig, defaults: dict[str, str] | None = None, argv: list[str] = sys.argv
) -> None:
    """Prepare this process to run the component of ``config``. Call it first, before torch or vLLM is imported.

    The env takes, from weakest to strongest: prime-rl's defaults (``common_env``, ``host_env``, then ``defaults``,
    those of the component's kind such as ``trainer_env``), the env of the launcher, and ``config.env_vars``. A
    launcher may know the node better than prime-rl's detection, e.g. which RDMA ports a pod may use.
    """
    global _launcher_keys
    set_proc_title(title)
    _launcher_keys = frozenset(os.environ)
    os.environ.update(unset_defaults({**common_env(), **host_env(), **(defaults or {})}, config))
    os.environ.update(config.env_vars)
    share_node_gpus(config)
    scope_admin_token(config.admin_token_use())
    pin_attempt(argv)
    write_own_log()
    raise_limits()


def share_node_gpus(config: ComponentConfig, environ: MutableMapping[str, str] = os.environ) -> None:
    """On Intel XPU, let a process of the NCCL weight broadcast see every GPU of its node, not only its own.

    oneCCL can only connect processes that see every GPU of the communicator, so the trainer and the engines it
    broadcasts to see all of ``NODE_GPUS_ENV`` and find their own GPUs at ``DEVICE_OFFSET_ENV``. Level Zero numbers
    devices in physical order whatever the mask's order, so the node's GPUs must be plain indices in ascending order.
    vLLM uses the first GPUs it sees, so an engine's GPUs must come first.
    """
    broadcast = getattr(config, "weight_broadcast", None)
    if broadcast is None or broadcast.type != "nccl" or NODE_GPUS_ENV not in environ:
        return
    from prime_rl.utils.device import DEVICE_TYPE, VISIBLE_DEVICES_ENV

    own, node = environ[VISIBLE_DEVICES_ENV].split(","), environ[NODE_GPUS_ENV].split(",")
    if DEVICE_TYPE != "xpu" or own == node:
        return
    offset = node.index(own[0]) if own[0] in node else -1
    indices = [int(gpu) if gpu.isdigit() else None for gpu in node]
    if (
        None in indices
        or indices != sorted(set(indices))
        or node[offset : offset + len(own)] != own
        or (config.role == "engine" and offset != 0)
    ):
        raise ValueError(
            f"The NCCL weight broadcast on Intel XPU needs this node's GPUs ({','.join(node)}) as plain device indices "
            f"in ascending order with the engine's first, but {config.role} got GPU(s) {','.join(own)}. Reorder "
            "ZE_AFFINITY_MASK or set weight_broadcast.type = 'filesystem'."
        )
    environ[VISIBLE_DEVICES_ENV] = ",".join(node)
    environ[DEVICE_OFFSET_ENV] = str(offset)


def unset_defaults(values: Mapping[str, str], config: ComponentConfig) -> dict[str, str]:
    """The env defaults in ``values`` that neither the launcher nor ``config.env_vars`` set."""
    return {key: value for key, value in values.items() if key not in _launcher_keys and key not in config.env_vars}


def scope_admin_token(use: AdminTokenUse, environ: MutableMapping[str, str] = os.environ) -> None:
    """Move the token from ``PRL_ADMIN_TOKEN``, or its digest from ``PRL_ADMIN_TOKEN_SHA256``, to where ``use`` reads
    it: the token where the process sends it, the digest where it checks it, so holding what it checks against does
    not let it make calls."""
    token = environ.pop(ADMIN_TOKEN_VAR, None)
    digest = environ.pop(ADMIN_TOKEN_DIGEST_VAR, None)
    if token is not None:
        digest = admin_token_digest(token)
    if digest is None:
        return
    if use.checks is not None:
        environ[digest_var(use.checks)] = digest
        environ.pop(use.checks, None)
    if use.sends is not None and token is not None:
        environ[use.sends] = token


def pin_attempt(argv: list[str], environ: MutableMapping[str, str] = os.environ) -> None:
    """Pin the process to the launch attempt its config is in, when the config is in a run's
    ``configs/<attempt>/resolved``: set ``PRL_ATTEMPT_CONFIG_DIR`` and ``PRL_ATTEMPT_LOG_DIR`` (see
    ``prime_rl.utils.pathing.prepare_attempt_dirs``). A launcher passes ``configs/latest``, which this resolves once,
    so a later attempt does not move a running process."""
    if "@" not in argv[:-1] or "PRL_ATTEMPT_CONFIG_DIR" in environ:
        return
    if attempt := config_attempt(Path(argv[argv.index("@") + 1])):
        environ.update(launcher_attempt_env(*attempt))


def write_own_log() -> None:
    """Copy this process's stdout and stderr to its component's log in its attempt's log dir
    (``prime_rl.utils.pathing.component_log_path``), and still to its stdout. The processes it starts inherit the
    copy, so a process tree writes one log. Without an attempt or a component (``PRL_COMPONENT``), it writes none."""
    log_dir = os.environ.get("PRL_ATTEMPT_LOG_DIR")
    key = os.environ.get(COMPONENT_VAR)
    if not log_dir or not key or LOG_FILE_VAR in os.environ:
        return
    wiring = Wiring.from_env()
    num_nodes = len(wiring.nodes(key)) if wiring.hosts is not None else 1
    path = component_log_path(Path(log_dir), key, wiring.node_rank, num_nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    if num_nodes > 1 and wiring.node_rank == 0:
        link = Path(log_dir) / f"{key}.log"
        link.unlink(missing_ok=True)
        link.symlink_to(path.relative_to(link.parent))
    os.environ[LOG_FILE_VAR] = str(path)
    copy_output_to(path)


def copy_output_to(path: Path) -> None:
    """Point this process's stdout and stderr (fds 1 and 2) at a copier into ``path`` and the original stdout."""
    sys.stdout.flush()
    sys.stderr.flush()
    # The copier ignores the stop signals that a launcher sends the process group: it ends once every writer
    # closed its stdin, so the lines of a process that stops slowly (a trainer finishing its checkpoint) still
    # reach the log, and no writer gets a broken pipe.
    stop_signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    handlers = {signum: signal.signal(signum, signal.SIG_IGN) for signum in stop_signals}
    try:
        copier = subprocess.Popen([sys.executable, "-m", "prime_rl.utils.log_copy", str(path)], stdin=subprocess.PIPE)
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    assert copier.stdin is not None
    os.dup2(copier.stdin.fileno(), 1)
    os.dup2(copier.stdin.fileno(), 2)
    copier.stdin.close()
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(line_buffering=True)


def raise_limits() -> None:
    """Raise the soft open-file and locked-memory limits to the hard ones: the router and the engines hold a socket
    per in-flight request (a 1024 soft limit runs out at ~500), and NIXL/RDMA pins host memory."""
    for limit in (resource.RLIMIT_NOFILE, resource.RLIMIT_MEMLOCK):
        _, hard = resource.getrlimit(limit)
        try:
            resource.setrlimit(limit, (hard, hard))
        except (ValueError, OSError):
            pass
