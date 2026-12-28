"""Run the processes of one node of a run, from the run's ``launch.json`` (``prime_rl.configs.base.dump_launch``).

The local and SLURM launchers start one node agent per node: the local launchers in-process, a SLURM job on each
node through ``srun python -m prime_rl.entrypoints.node_agent <launch.json> --node <index> --hosts <host> ...``.
The agent starts each process that the launch puts on its node as ``<command> @ <key>.json``, with the contract env
(the wiring of ``prime_rl.utils.wiring``, ``PRL_RUN_ID`` and the admin token as its ``admin_token`` use asks) and
its GPUs,
and watches them:

- A task (trainer, orchestrator, online evals) that exits 0 on its node rank 0 marks itself done in ``done_dir``.
- The run succeeds when every task is done. Each node's agent then stops its processes and exits 0.
- The run fails when a process exits non-zero, or a service exits before the run succeeds. The agent writes the
  exit code to ``done_dir/stop``, which stops the agents of the other nodes too, then stops its processes and exits
  with that code.
- To stop a process, the agent sends SIGTERM to its process group, and SIGKILL once its ``stop_grace_s`` passes. A
  trainer finishes its checkpoint in flight in that time. A SIGTERM during the stop changes nothing; a Ctrl-C kills
  the rest at once.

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

from prime_rl.configs.base import LAUNCH_FILE, Launch, LaunchComponent
from prime_rl.utils.admin_token import admin_token_digest, digest_var
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import component_log_path, config_attempt, marker_exists
from prime_rl.utils.process import NODE_GPUS_ENV, get_physical_gpu_ids, group_alive, set_proc_title
from prime_rl.utils.startup import ADMIN_TOKEN_DIGEST_VAR, ADMIN_TOKEN_VAR
from prime_rl.utils.wiring import HOSTS_VAR, LOCALHOST, Wiring

DONE_DIR = "done"
STOP_FILE = "stop"
"""The file in the done dir whose exit code stops the run on every node: the agent that decides that the run failed
writes it, and the agents of the other nodes read it."""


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


def admin_token(launch: Launch, environ: Mapping[str, str], num_nodes: int) -> tuple[str | None, str | None]:
    """The run's admin token and its digest: the launcher's token; else the launcher's digest, when no process
    sends the token; else, for a run on one node, a fresh token when the run makes one (``Launch.makes_admin_token``).
    The agents of a run on several nodes cannot agree on a token of their own, so its launcher must pass one."""
    names = launch.admin_token_vars
    if not names:
        return None, None
    for name in (ADMIN_TOKEN_VAR, *names):
        if environ.get(name):
            return environ[name], admin_token_digest(environ[name])
    if not launch.sends_admin_token:
        for name in (ADMIN_TOKEN_DIGEST_VAR, *map(digest_var, names)):
            if environ.get(name):
                return None, environ[name]
    if not launch.makes_admin_token:
        return None, None
    if num_nodes > 1:
        raise ValueError(f"A run on {num_nodes} nodes needs its admin token in {ADMIN_TOKEN_VAR}")
    token = secrets.token_urlsafe(32)
    return token, admin_token_digest(token)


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
        self.token, self.digest = admin_token(self.launch, environ, len(hosts))
        names = self.launch.admin_token_vars
        hidden = {ADMIN_TOKEN_VAR, ADMIN_TOKEN_DIGEST_VAR, *names, *map(digest_var, names)}
        self.base_env = {key: value for key, value in environ.items() if key not in hidden}
        self.running: dict[tuple[str, int], subprocess.Popen] = {}
        self.started: dict[tuple[str, int], subprocess.Popen] = {}
        """Every process the agent started. A stop signals the process group of each, even one whose leader exited:
        its children (engine cores, torchrun ranks) may still hold GPUs and ports."""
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

    def env(self, key: str, rank: int, gpus: list[int] | None, node_gpus: list[int] | None = None) -> dict[str, str]:
        env = {**self.base_env, **self.wiring.env(key, rank)}
        use = self.launch.components[key].admin_token
        if self.token is not None and use.sends is not None:
            env[ADMIN_TOKEN_VAR] = self.token
        elif self.digest is not None and use.checks is not None:
            env[ADMIN_TOKEN_DIGEST_VAR] = self.digest
        if gpus is not None:
            from prime_rl.utils.device import VISIBLE_DEVICES_ENV

            env[VISIBLE_DEVICES_ENV] = ",".join(map(str, gpus))
            env[NODE_GPUS_ENV] = ",".join(map(str, node_gpus or gpus))
        return env

    def start(self) -> None:
        logger = get_logger()
        slots = self.slots()
        gpus = self.gpus(slots)
        node_gpus = [gpu for slot_gpus in gpus.values() for gpu in slot_gpus]
        for key, rank in slots:
            command = [*self.launch.components[key].command, "@", str(self.config_dir / f"{key}.json")]
            log_path = component_log_path(self.log_dir, key, rank, len(self.node_map[key]))
            on_gpus = f" on GPU(s) {','.join(map(str, gpus[(key, rank)]))}" if (key, rank) in gpus else ""
            logger.info(f"Starting {key} (node rank {rank}){on_gpus}, logging to {log_path}")
            logger.debug(f"{key} command: {' '.join(command)}")
            # The process writes its own log (``start_component``). Its stderr stays the agent's, so an error before
            # that (a bad config, an import error) still shows. Its own process group, so a stop also reaches what
            # it spawned (engine cores, torchrun ranks).
            process = subprocess.Popen(
                command,
                env=self.env(key, rank, gpus.get((key, rank)), node_gpus),
                stdout=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.running[(key, rank)] = process
            self.started[(key, rank)] = process

    def failed(self) -> bool:
        """Whether the run failed, or a process of this node already exited non-zero."""
        if self.exit_code is not None:
            return self.exit_code != 0
        return any(process.poll() not in (None, 0) for process in self.running.values())

    def done(self) -> bool:
        tasks = [key for key, component in self.launch.components.items() if component.kind == "task"]
        return bool(tasks) and all(marker_exists(self.done_dir / f"{key}.done") for key in tasks)

    def stopped_elsewhere(self) -> int | None:
        """The exit code of a run that another node's agent stopped, if one did."""
        path = self.done_dir / STOP_FILE
        try:
            return int(path.read_text()) if marker_exists(path) else None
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
        """SIGTERM every process of this node, and SIGKILL each one that outlives its ``stop_grace_s``. A Ctrl-C
        during the wait kills the rest at once."""
        for process in self.started.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        start = time.monotonic()
        left = dict(self.started)
        try:
            while left:
                for (key, rank), process in list(left.items()):
                    if process.poll() is not None and not group_alive(process.pid):
                        del left[(key, rank)]
                    elif time.monotonic() - start > self.launch.components[key].stop_grace_s:
                        get_logger().warning(f"Killing {key} (node rank {rank}): it outlived its stop grace")
                        kill_group(process)
                        process.wait()
                        del left[(key, rank)]
                time.sleep(0.2)
        finally:
            # Kill them all before the first wait, which another Ctrl-C may end.
            for process in left.values():
                kill_group(process)
            for process in left.values():
                process.wait()
        self.running.clear()

    def __enter__(self) -> "NodeAgent":
        def on_signal(signum, frame):
            raise SystemExit(128 + signum)

        self.previous_handler = signal.signal(signal.SIGTERM, on_signal)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # The stop has begun: another SIGTERM must not end it before every process is gone.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if exc_type is not None and self.exit_code is None:
            self.exit_code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
            get_logger().warning(f"Stopping every process ({exc_type.__name__})")
        try:
            if self.exit_code not in (None, 0):
                self.announce_stop(self.exit_code)
        except OSError as error:
            get_logger().error(f"Could not tell the other nodes to stop the run: {error}")
        finally:
            try:
                self.stop()
            finally:
                signal.signal(signal.SIGTERM, self.previous_handler)


def kill_group(process: subprocess.Popen) -> None:
    """SIGKILL the process group of ``process``."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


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
