"""Run the processes of one node of a run, from the run's ``launch.json`` (``prime_rl.configs.base.dump_launch``).

The local and SLURM launchers start one node agent per node: the local launchers in-process, a SLURM job on each
node through ``srun python -m prime_rl.entrypoints.node_agent <launch.json> --node <index> --hosts <host> ...``.
The agent starts each process that the launch puts on its node as ``<command> @ <key>.json``, with the contract env
(the wiring of ``prime_rl.utils.wiring``, ``PRL_RUN_ID`` and the admin token in ``PRL_ADMIN_TOKEN``) and its GPUs,
and watches them:

- A task (trainer, orchestrator, online evals) that exits 0 on its node rank 0 marks itself done in ``done_dir``.
- The run succeeds when every task is done. Each node's agent then stops its processes and exits 0.
- The run fails when a process exits non-zero, or a service exits before the run succeeds. The agent writes the
  exit code to ``done_dir/stop``, which stops the agents of the other nodes too, then stops its processes and exits
  with that code.
- To stop a process, the agent sends SIGTERM to its process group, and SIGKILL once its ``stop_grace_s`` passes. A
  trainer finishes its checkpoint in flight in that time.

Each process does its own startup (``prime_rl.utils.startup``), so the agent sets no other env.
"""

import argparse
import contextlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from prime_rl.configs.base import DEFAULT_STOP_GRACE_S, LAUNCH_FILE, LAUNCH_VERSION, Placement
from prime_rl.utils.admin_token import digest_var
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import config_attempt
from prime_rl.utils.process import get_physical_gpu_ids, group_alive, set_proc_title
from prime_rl.utils.startup import ADMIN_TOKEN_VAR
from prime_rl.utils.wiring import HOSTS_VAR, LOCALHOST, Wiring

DONE_DIR = "done"
STOP_FILE = "stop"
"""The file in the done dir whose exit code stops the run on every node: the agent that decides that the run failed
writes it, and the agents of the other nodes read it."""


class LaunchComponent(Placement):
    command: list[str]
    kind: Literal["task", "service"]
    stop_grace_s: int = DEFAULT_STOP_GRACE_S


class LaunchStep(BaseModel):
    command: list[str]
    config: str


class Launch(BaseModel):
    """``launch.json``: how and where to start each component of a run."""

    version: int
    admin_token_vars: list[str]
    init: LaunchStep
    components: dict[str, LaunchComponent]

    @classmethod
    def read(cls, path: Path) -> "Launch":
        launch = cls.model_validate_json(path.read_text())
        if launch.version != LAUNCH_VERSION:
            raise ValueError(f"{path} has launch version {launch.version}; this prime-rl reads {LAUNCH_VERSION}")
        return launch


def node_map(components: Mapping[str, LaunchComponent], num_nodes: int) -> dict[str, list[int]]:
    """The node index of each node of each component, replica-major, as ``PRL_HOSTS`` lists their hosts.

    On one node every component runs there. Otherwise the services take the first nodes, then the tasks, each
    component with nodes of its own in the order of ``components``; a component that ``colocate``s runs on the
    nodes of the other one."""
    if num_nodes == 1:
        return {key: [0] * (where.replicas * where.nodes) for key, where in components.items()}
    own = sorted(
        (key for key, where in components.items() if not where.colocate),
        key=lambda key: components[key].kind != "service",
    )
    nodes: dict[str, list[int]] = {}
    next_node = 0
    for key in own:
        count = components[key].replicas * components[key].nodes
        nodes[key] = list(range(next_node, next_node + count))
        next_node += count
    if next_node != num_nodes:
        raise ValueError(f"The run needs {next_node} nodes, but has {num_nodes}")
    for key, where in components.items():
        if where.colocate:
            target = [node for other in where.colocate for node in nodes[other]]
            count = where.replicas * where.nodes
            nodes[key] = [target[(where.colocate_node + index) % len(target)] for index in range(count)]
    return nodes


def log_name(key: str) -> str:
    """The log of a component, relative to the attempt's log dir and without suffix."""
    if key == "engine":
        return "inference"
    if key.startswith("engine-"):
        return f"inference/{key.removeprefix('engine-')}"
    return {"online-eval": "eval", "modelexpress-server": "modelexpress"}.get(key, key)


def admin_token(launch: Launch, environ: Mapping[str, str], num_nodes: int) -> str | None:
    """The run's admin token: the launcher's, else, for a run on one node, a fresh one when a process sends or
    checks it. The agents of a run on several nodes cannot agree on a token of their own, so its launcher must pass
    one."""
    if not launch.admin_token_vars:
        return None
    for name in (ADMIN_TOKEN_VAR, *launch.admin_token_vars):
        if environ.get(name):
            return environ[name]
    if num_nodes > 1:
        raise ValueError(f"A run on {num_nodes} nodes needs its admin token in {ADMIN_TOKEN_VAR}")
    return secrets.token_urlsafe(32)


class NodeAgent:
    """The processes of node ``node`` of the run of ``launch_path``, whose nodes run on ``hosts``. Use it as a
    context manager, so that every exit stops them."""

    def __init__(
        self,
        launch_path: Path,
        node: int,
        hosts: list[str],
        environ: Mapping[str, str] = os.environ,
    ):
        self.launch = Launch.read(launch_path)
        attempt = config_attempt(launch_path)
        if attempt is None:
            raise ValueError(f"{launch_path} is not in a run's configs/<attempt>/resolved: run prepare-attempt first")
        self.config_dir, self.log_dir = attempt
        self.done_dir = self.config_dir.parent / DONE_DIR
        self.node = node
        self.node_map = node_map(self.launch.components, len(hosts))
        # The launcher's PRL_HOSTS may name components that the run talks to but does not start: an external
        # orchestrator of a trainer-only run.
        external = json.loads(environ.get(HOSTS_VAR) or "{}")
        own = {key: [hosts[index] for index in nodes] for key, nodes in self.node_map.items()}
        self.wiring = Wiring({**external, **own})
        token = admin_token(self.launch, environ, len(hosts))
        hidden = {ADMIN_TOKEN_VAR, *self.launch.admin_token_vars, *map(digest_var, self.launch.admin_token_vars)}
        self.base_env = {key: value for key, value in environ.items() if key not in hidden}
        if token is not None:
            self.base_env[ADMIN_TOKEN_VAR] = token
        self.running: dict[tuple[str, int], subprocess.Popen] = {}
        self.exit_code: int | None = None

    def slots(self) -> list[tuple[str, int]]:
        """``(component, node rank)`` of every process on this node: the services first, so the tasks find them."""
        slots = [
            (key, rank) for key, nodes in self.node_map.items() for rank, node in enumerate(nodes) if node == self.node
        ]
        return sorted(slots, key=lambda slot: self.launch.components[slot[0]].kind != "service")

    def gpus(self, slots: list[tuple[str, int]]) -> dict[tuple[str, int], list[int]]:
        """The physical GPUs of each slot: the services (the engines) take the first ones."""
        wanted = [slot for slot in slots if self.launch.components[slot[0]].gpus_per_node > 0]
        if not wanted:
            return {}
        free = get_physical_gpu_ids()
        assigned = {}
        for key, rank in wanted:
            count = self.launch.components[key].gpus_per_node
            if count > len(free):
                raise ValueError(f"Node {self.node} has too few GPUs for {key} ({count}): {get_physical_gpu_ids()}")
            assigned[(key, rank)], free = free[:count], free[count:]
        return assigned

    def log_path(self, key: str, rank: int) -> Path:
        """``<log>.log``, or ``<log>/node_<rank>.log`` for a component on several nodes, with ``<log>.log`` linking
        to its node 0."""
        log = log_name(key)
        if len(self.node_map[key]) == 1:
            return self.log_dir / f"{log}.log"
        path = self.log_dir / log / f"node_{rank}.log"
        if rank == 0:
            link = self.log_dir / f"{log}.log"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            link.symlink_to(path.relative_to(link.parent))
        return path

    def env(self, key: str, rank: int, gpus: list[int] | None) -> dict[str, str]:
        env = {**self.base_env, **self.wiring.env(key, rank)}
        if gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
        return env

    def start(self) -> None:
        logger = get_logger()
        slots = self.slots()
        gpus = self.gpus(slots)
        for key, rank in slots:
            command = [*self.launch.components[key].command, "@", str(self.config_dir / f"{key}.json")]
            log_path = self.log_path(key, rank)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            on_gpus = f" on GPU(s) {','.join(map(str, gpus[(key, rank)]))}" if (key, rank) in gpus else ""
            logger.info(f"Starting {key} (node rank {rank}){on_gpus}, logging to {log_path}")
            logger.debug(f"{key} command: {' '.join(command)}")
            with open(log_path, "w") as log_file:
                # Its own process group, so a stop also reaches what it spawned (engine cores, torchrun ranks).
                self.running[(key, rank)] = subprocess.Popen(
                    command,
                    env=self.env(key, rank, gpus.get((key, rank))),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

    def failed(self) -> bool:
        """Whether the run failed, or a process of this node already exited non-zero."""
        if self.exit_code is not None:
            return self.exit_code != 0
        return any(process.poll() not in (None, 0) for process in self.running.values())

    def done(self) -> bool:
        tasks = [key for key, component in self.launch.components.items() if component.kind == "task"]
        return bool(tasks) and all((self.done_dir / f"{key}.done").exists() for key in tasks)

    def stopped_elsewhere(self) -> int | None:
        """The exit code of a run that another node's agent stopped, if one did."""
        try:
            return int((self.done_dir / STOP_FILE).read_text())
        except (FileNotFoundError, ValueError):
            return None

    def announce_stop(self, code: int) -> None:
        """Tell the agents of the other nodes that the run failed with ``code``, through the shared run dir."""
        path = self.done_dir / STOP_FILE
        if not path.exists():
            self.done_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(str(code))

    def poll(self) -> int | None:
        """Check every process once. Return the run's exit code once it is decided on this node."""
        if (code := self.stopped_elsewhere()) is not None:
            get_logger().error(f"Another node stopped the run (exit code {code})")
            return code
        for (key, rank), process in list(self.running.items()):
            code = process.poll()
            if code is None:
                continue
            if code < 0:
                # Killed by a signal: report it the way a shell does.
                code = 128 - code
            del self.running[(key, rank)]
            if (code != 0 or self.launch.components[key].kind == "service") and self.done():
                # The run already succeeded: the agent of another node saw it first and stopped a peer of this
                # process, such as an engine of the same data parallel group.
                return 0
            if code != 0:
                get_logger().error(f"{key} (node rank {rank}) exited with code {code}")
                return code
            if self.launch.components[key].kind == "service":
                get_logger().error(f"{key} (node rank {rank}) exited before the run finished")
                return 1
            get_logger().info(f"{key} (node rank {rank}) finished")
            if rank == 0:
                self.done_dir.mkdir(parents=True, exist_ok=True)
                (self.done_dir / f"{key}.done").touch()
        if self.done():
            return 0
        return None

    def wait(self) -> int:
        """Watch the processes until the run is decided; return its exit code."""
        while (code := self.poll()) is None:
            time.sleep(1)
        self.exit_code = code
        if code != 0:
            self.announce_stop(code)
        return code

    def stop(self) -> None:
        """SIGTERM every process of this node, and SIGKILL each one that outlives its ``stop_grace_s``."""
        for process in self.running.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        start = time.monotonic()
        left = dict(self.running)
        while left:
            for (key, rank), process in list(left.items()):
                if process.poll() is not None and not group_alive(process.pid):
                    del left[(key, rank)]
                elif time.monotonic() - start > self.launch.components[key].stop_grace_s:
                    get_logger().warning(f"Killing {key} (node rank {rank}): it outlived its stop grace")
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    del left[(key, rank)]
            time.sleep(0.2)
        self.running.clear()

    def __enter__(self) -> "NodeAgent":
        def on_signal(signum, frame):
            raise SystemExit(128 + signum)

        self.previous_handler = signal.signal(signal.SIGTERM, on_signal)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None and self.exit_code is None:
            self.exit_code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
            get_logger().warning(f"Stopping every process ({exc_type.__name__})")
        if self.exit_code not in (None, 0):
            self.announce_stop(self.exit_code)
        try:
            self.stop()
        finally:
            signal.signal(signal.SIGTERM, self.previous_handler)


@contextmanager
def local_agent(config_dir: Path, environ: Mapping[str, str] = os.environ) -> Iterator[NodeAgent]:
    """Start every process of the run whose launch files are in ``config_dir`` on this machine; stop them when the
    block exits."""
    agent = NodeAgent(config_dir / LAUNCH_FILE, 0, [LOCALHOST], environ)
    shutil.rmtree(agent.done_dir, ignore_errors=True)
    with agent:
        agent.start()
        yield agent


def main() -> None:
    set_proc_title("NodeAgent")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("launch", type=Path, help="The run's launch.json, in configs/latest/resolved.")
    parser.add_argument("--node", type=int, required=True, help="This node's index in --hosts.")
    parser.add_argument("--hosts", nargs="+", required=True, help="The host of every node, by index.")
    args = parser.parse_args()
    setup_logger(os.environ.get("PRIME_LOG_LEVEL", "info"))
    with NodeAgent(args.launch, args.node, args.hosts) as agent:
        agent.start()
        code = agent.wait()
    get_logger().info(f"Node {args.node} done (exit code {code})")
    sys.exit(code)


if __name__ == "__main__":
    main()
