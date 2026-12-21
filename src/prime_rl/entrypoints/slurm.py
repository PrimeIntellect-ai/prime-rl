import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prime_rl.configs.base import Placement
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.utils.config import find_package_resource
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from jinja2 import Template


def load_slurm_template(slurm: SlurmConfig) -> "Template":
    """Load ``slurm.template_path``. Includes resolve next to the template first, then in the
    bundled templates, so a custom template can include the bundled launch helpers."""
    from jinja2 import Environment, FileSystemLoader

    assert slurm.template_path is not None
    template_dirs = [slurm.template_path.parent]
    bundled_templates = find_package_resource("templates")
    if bundled_templates is not None:
        template_dirs.append(bundled_templates)
    env = Environment(loader=FileSystemLoader(template_dirs), keep_trailing_newline=True)
    return env.get_template(slurm.template_path.name)


def submit_sbatch(script_path: Path, log_message: str) -> None:
    """Submit ``script_path`` with sbatch and exit on failure."""
    logger = get_logger()
    logger.info(f"Submitting: sbatch {script_path}")
    result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)
    logger.success(f"{result.stdout.strip()}\n\n{log_message}")


def modelexpress_template_vars(weight_broadcast: WeightBroadcastConfig | None, launch: bool) -> dict[str, Any]:
    """Variables of the multi-node sbatch templates' ModelExpress server (``_launch_modelexpress.sh.j2``).
    ``launch`` starts a job-scoped server from ``modelexpress-server.json``; otherwise the job uses the one at
    ``weight_broadcast.host``."""
    mx = weight_broadcast if weight_broadcast is not None and weight_broadcast.type == "modelexpress" else None
    return {
        "uses_modelexpress_server": mx is not None,
        "launch_modelexpress": mx is not None and launch,
        "modelexpress_host": mx.host if mx is not None else "",
        "modelexpress_port": mx.port if mx is not None else 0,
    }


ENGINE_KEYS = ("engine", "engine-prefill", "engine-decode")


def node_map(
    placement: dict[str, Placement], engine_replicas: int = 1, orchestrator_on_inference: bool = False
) -> dict[str, list[int]]:
    """The indices of each component's nodes in the allocation, in the order of ``PRL_HOSTS``.

    The engines take the first nodes, deployment replica by deployment replica: each of the ``engine_replicas``
    replicas runs its prefill nodes, then its decode nodes. The trainer takes the nodes after them. The router and
    the online evals and the Mooncake master run on the first engine node; the orchestrator runs on the trainer's first node, or on the last
    engine node with ``orchestrator_on_inference``; a job-scoped ModelExpress server runs on the trainer's first
    node; each env worker pool runs its replicas on the first engine nodes.
    """
    engines = [key for key in ENGINE_KEYS if key in placement]
    nodes: dict[str, list[int]] = {key: [] for key in engines}
    next_node = 0
    for _ in range(engine_replicas):
        for key in engines:
            where = placement[key]
            count = where.replicas // engine_replicas * where.nodes
            nodes[key] += range(next_node, next_node + count)
            next_node += count
    num_engine_nodes = next_node
    if "trainer" in placement:
        nodes["trainer"] = list(range(num_engine_nodes, num_engine_nodes + placement["trainer"].nodes))
    trainer_head = num_engine_nodes
    for key, where in placement.items():
        if key in nodes:
            continue
        if key in ("router", "online-eval", "mooncake"):
            nodes[key] = [0]
        elif key == "orchestrator":
            nodes[key] = [num_engine_nodes - 1 if orchestrator_on_inference and num_engine_nodes else trainer_head]
        elif key == "modelexpress-server":
            nodes[key] = [trainer_head]
        else:
            nodes[key] = list(range(where.replicas * where.nodes))
    return nodes
