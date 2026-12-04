"""Run the processes of one node of a run, from the run's node plan.

Every launcher starts one node agent per node: the local launchers in-process, a SLURM job on each node through
``srun python -m prime_rl.entrypoints.node_agent <plan.json> --node <index> --hosts <host> ...``. The agent starts
each process that the plan puts on its node, with the process's env, wiring (``prime_rl.utils.wiring``), GPUs and
admin token, and watches them:

- A task (trainer, orchestrator, online evals) that exits 0 on its node rank 0 marks itself done in ``done_dir``.
- The run succeeds when every task is done. Each node's agent then stops its processes and exits 0.
- The run fails when a process exits non-zero, or a service exits before the run succeeds. The agent then waits
  for an in-flight trainer checkpoint, stops its processes and exits non-zero.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

from prime_rl.configs.base import Placement
from prime_rl.configs.blocks.process import ENGINE_KEYS, Process
from prime_rl.utils.admin_token import AdminTokenUses, TokenUse
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import launcher_attempt_env
from prime_rl.utils.process import get_physical_gpu_ids, set_proc_title, stop_process_groups
from prime_rl.utils.wiring import LOCALHOST, Wiring

PLAN_FILE = "plan.json"
DONE_DIR = "done"


class NodePlan(BaseModel):
    """What every node of a run starts. A launcher writes it next to the component configs."""

    config_dir: Path
    """Directory of the component configs: the process of component ``key`` runs ``<config_dir>/<key>.json``."""

    log_dir: Path
    done_dir: Path
    """Where a task marks itself done (``<key>.done``). Shared by every node; empty when the run starts."""

    processes: dict[str, Process]
    placement: dict[str, Placement]

    node_map: dict[str, list[int]]
    """The node index of each node of each component, replica-major, as ``PRL_HOSTS`` lists their hosts."""

    ckpt_dir: Path | None = None
    """The trainer's checkpoint directory, whose in-flight checkpoint a failing run waits for."""

    grace_period: int = 0
    """Seconds a failing run waits for an in-flight trainer checkpoint."""

    @classmethod
    def local(cls, placement: dict[str, Placement], **fields) -> "NodePlan":
        """Every component on one node, as a local launcher runs them."""
        node_map = {key: [0] * (where.replicas * where.nodes) for key, where in placement.items()}
        return cls(placement=placement, node_map=node_map, **fields)


def admin_token_uses(processes: Mapping[str, Process]) -> AdminTokenUses:
    return AdminTokenUses(
        {key: TokenUse(process.admin_token_sends, process.admin_token_checks) for key, process in processes.items()}
    )


def latest_checkpoint_in_flight(ckpt_dir: Path) -> bool:
    """Whether the newest trainer checkpoint is still being written: it has no DCP ``.metadata`` yet."""
    steps = sorted(ckpt_dir.glob("step_*/trainer"), key=lambda path: int(path.parent.name.removeprefix("step_")))
    return bool(steps) and not (steps[-1] / ".metadata").exists()


class NodeAgent:
    """The processes of node ``node`` of ``plan``, whose nodes run on ``hosts``. Use it as a context manager, so
    that every exit stops them."""

    def __init__(self, plan: NodePlan, node: int, hosts: list[str], environ: Mapping[str, str] = os.environ):
        self.plan = plan
        self.node = node
        self.wiring = Wiring({key: [hosts[index] for index in nodes] for key, nodes in plan.node_map.items()})
        self.base_env, self.admin_envs = admin_token_uses(plan.processes).split(environ)
        self.running: dict[tuple[str, int], subprocess.Popen] = {}
        self.exit_code: int | None = None

    def slots(self) -> list[tuple[str, int]]:
        """``(component, node rank)`` of every process on this node: the services first, so the tasks find them."""
        slots = [
            (key, rank)
            for key, nodes in self.plan.node_map.items()
            for rank, node in enumerate(nodes)
            if node == self.node
        ]
        return sorted(slots, key=lambda slot: self.plan.processes[slot[0]].kind != "service")

    def gpus(self, slots: list[tuple[str, int]]) -> dict[tuple[str, int], list[int]]:
        """The physical GPUs of each slot: the engines take the first ones."""
        wanted = [slot for slot in slots if self.plan.placement[slot[0]].gpus_per_node > 0]
        if not wanted:
            return {}
        wanted.sort(key=lambda slot: slot[0] not in ENGINE_KEYS)
        free = get_physical_gpu_ids()
        assigned = {}
        for key, rank in wanted:
            count = self.plan.placement[key].gpus_per_node
            if count > len(free):
                raise ValueError(f"Node {self.node} has too few GPUs for {key} ({count}): {get_physical_gpu_ids()}")
            assigned[(key, rank)], free = free[:count], free[count:]
        return assigned

    def log_path(self, key: str, rank: int) -> Path:
        """``<log>.log``, or ``<log>/node_<rank>.log`` for a component on several nodes, with ``<log>.log`` linking
        to its node 0."""
        log = self.plan.processes[key].log
        if len(self.plan.node_map[key]) == 1:
            return self.plan.log_dir / f"{log}.log"
        path = self.plan.log_dir / log / f"node_{rank}.log"
        if rank == 0:
            link = self.plan.log_dir / f"{log}.log"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            link.symlink_to(path.relative_to(link.parent))
        return path

    def env(self, key: str, rank: int, gpus: list[int] | None) -> dict[str, str]:
        process = self.plan.processes[key]
        env = {
            **self.base_env,
            **launcher_attempt_env(self.plan.config_dir, self.plan.log_dir),
            **process.env,
            **self.admin_envs.get(key, {}),
            **self.wiring.env(key, rank),
        }
        if gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
        if env.get("WANDB_SHARED_MODE") == "1" and "PRL_RUN_ID" in env:
            env["WANDB_RUN_ID"] = env["PRL_RUN_ID"]
        return env

    def start(self) -> None:
        logger = get_logger()
        slots = self.slots()
        gpus = self.gpus(slots)
        for key, rank in slots:
            process = self.plan.processes[key]
            command = [*process.command, "@", str(self.plan.config_dir / f"{key}.json")]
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
        tasks = [key for key, process in self.plan.processes.items() if process.kind == "task"]
        return bool(tasks) and all((self.plan.done_dir / f"{key}.done").exists() for key in tasks)

    def poll(self) -> int | None:
        """Check every process once. Return the run's exit code once it is decided on this node."""
        for (key, rank), process in list(self.running.items()):
            code = process.poll()
            if code is None:
                continue
            if code < 0:
                # Killed by a signal: report it the way a shell does.
                code = 128 - code
            del self.running[(key, rank)]
            if code != 0:
                get_logger().error(f"{key} (node rank {rank}) exited with code {code}")
                return code
            if self.plan.processes[key].kind == "service":
                get_logger().error(f"{key} (node rank {rank}) exited before the run finished")
                return 1
            get_logger().info(f"{key} (node rank {rank}) finished")
            if rank == 0:
                self.plan.done_dir.mkdir(parents=True, exist_ok=True)
                (self.plan.done_dir / f"{key}.done").touch()
        if self.done():
            return 0
        return None

    def wait(self) -> int:
        """Watch the processes until the run is decided; return its exit code."""
        while (code := self.poll()) is None:
            time.sleep(1)
        self.exit_code = code
        return code

    def stop(self) -> None:
        if self.exit_code not in (None, 0) and self.plan.ckpt_dir is not None and self.plan.grace_period > 0:
            deadline = time.monotonic() + self.plan.grace_period
            if latest_checkpoint_in_flight(self.plan.ckpt_dir):
                get_logger().warning(f"Waiting up to {self.plan.grace_period}s for the trainer checkpoint to finish")
            while time.monotonic() < deadline and latest_checkpoint_in_flight(self.plan.ckpt_dir):
                time.sleep(10)
        stop_process_groups(list(self.running.values()))
        self.running.clear()

    def __enter__(self) -> "NodeAgent":
        def on_signal(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, on_signal)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None and self.exit_code is None:
            self.exit_code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
            get_logger().warning(f"Stopping every process ({exc_type.__name__})")
        self.stop()


def write_plan(plan: NodePlan) -> Path:
    path = plan.config_dir / PLAN_FILE
    path.write_text(plan.model_dump_json(indent=2))
    return path


@contextmanager
def local_agent(plan: NodePlan, environ: Mapping[str, str] = os.environ) -> Iterator[NodeAgent]:
    """Start every process of the single-node ``plan`` on this machine; stop them when the block exits."""
    shutil.rmtree(plan.done_dir, ignore_errors=True)
    write_plan(plan)
    with NodeAgent(plan, 0, [LOCALHOST], environ) as agent:
        agent.start()
        yield agent


def main() -> None:
    set_proc_title("NodeAgent")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--node", type=int, required=True, help="This node's index in --hosts.")
    parser.add_argument("--hosts", nargs="+", required=True, help="The host of every node, by index.")
    args = parser.parse_args()
    setup_logger(os.environ.get("PRIME_LOG_LEVEL", "info"))
    plan = NodePlan.model_validate_json(args.plan.read_text())
    with NodeAgent(plan, args.node, args.hosts) as agent:
        agent.start()
        code = agent.wait()
    get_logger().info(f"Node {args.node} done (exit code {code})")
    sys.exit(code)


if __name__ == "__main__":
    main()
