"""How a launcher starts each component: the process spec that every launcher (local, SLURM, Kubernetes) reads, so
none of them hand-codes a command, an env var or a stop condition."""

import os
from typing import Literal

from pydantic import Field
from pydantic_config import BaseConfig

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


class Process(BaseConfig):
    """How a launcher starts one component on each of its nodes: ``command @ <component JSON>``, with ``env`` and
    the wiring variables (``prime_rl.utils.wiring``) in its environment."""

    command: list[str] = Field(min_length=1)
    """The command, without the config argument. The launcher appends ``@ <path of the component's JSON>``."""

    env: dict[str, str] = {}
    """Environment variables: the launcher defaults, then the user's ``env_vars``."""

    kind: Literal["task", "service"]
    """A task ends the run: the run succeeds when every task's first node exits 0. A service serves the tasks:
    the launcher stops it when the run ends, and a service that exits before then fails the run."""

    log: str
    """Log name, relative to the run's log directory, without suffix (e.g. ``trainer``, ``envs/train/x``)."""

    admin_token_sends: str | None = None
    """Variable the process reads the run's admin token from, to call guarded routes."""

    admin_token_checks: str | None = None
    """Variable naming the token the process checks requests against. It gets the token's SHA-256 digest in
    ``<var>_SHA256``."""


ENGINE_KEYS = ("engine", "engine-prefill", "engine-decode")


def component_process(
    key: str, component: BaseConfig, run_env: dict[str, str], trainer_module: str | None = None
) -> Process:
    """The process of the component ``key`` of ``components()``. ``run_env`` holds the entrypoint's ``env_vars``,
    which every component takes before its own; ``trainer_module`` is the module torchrun runs for the trainer."""
    own_env = getattr(component, "env_vars", {})
    control = getattr(component, "control", None)
    checks = control.admin_token_var if control is not None else None
    if key == "trainer":
        assert trainer_module is not None, "a trainer process needs its module"
        return Process(
            command=["python", "-m", "prime_rl.components.torchrun", trainer_module],
            env={**DEFAULT_COMMON_ENV_VARS, **DEFAULT_TRAINER_ENV_VARS, **run_env, **own_env},
            kind="task",
            log="trainer",
            admin_token_checks=checks,
        )
    if key in ENGINE_KEYS:
        server = component.server
        return Process(
            command=["engine"],
            env={**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **run_env, **own_env},
            kind="service",
            log="inference" if key == "engine" else f"inference/{key.removeprefix('engine-')}",
            admin_token_checks=server.admin_token_var,
        )
    if key == "orchestrator":
        return Process(
            command=["orchestrator"],
            env={**DEFAULT_COMMON_ENV_VARS, **run_env, **own_env},
            kind="task",
            log="orchestrator",
            admin_token_sends=component.model.client.admin_token_var,
            admin_token_checks=checks,
        )
    if key == "online-eval":
        return Process(
            command=["python", "-m", "prime_rl.eval.online"],
            env={**DEFAULT_COMMON_ENV_VARS, **run_env},
            kind="task",
            log="eval",
            admin_token_sends=component.client.admin_token_var,
            admin_token_checks=checks,
        )
    if key == "router":
        return Process(command=["router"], env={**DEFAULT_COMMON_ENV_VARS, **run_env}, kind="service", log="router")
    if key == "modelexpress-server":
        return Process(
            command=["python", "-m", "prime_rl.entrypoints.modelexpress_server"],
            env={**DEFAULT_COMMON_ENV_VARS, **run_env},
            kind="service",
            log="modelexpress",
        )
    if key.startswith("envs/"):
        return Process(command=["env-worker-pool"], env={**DEFAULT_COMMON_ENV_VARS, **run_env}, kind="service", log=key)
    raise ValueError(f"No process for the component {key}")
