import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prime_rl.configs.base import Placement
from prime_rl.configs.blocks.process import ENGINE_KEYS
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig
from prime_rl.configs.entrypoints.inference import ServingSection
from prime_rl.entrypoints.node_agent import NodePlan, admin_token_uses, write_plan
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


def node_map(
    placement: dict[str, Placement], engine_replicas: int = 1, orchestrator_on_inference: bool = False
) -> dict[str, list[int]]:
    """The indices of each component's nodes in the allocation, in the order of ``PRL_HOSTS``.

    The engines take the first nodes, deployment replica by deployment replica: each of the ``engine_replicas``
    replicas runs its prefill nodes, then its decode nodes. The trainer takes the nodes after them. The router and
    the online evals run on the first engine node; the orchestrator runs on the trainer's first node, or on the last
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
        if key in ("router", "online-eval"):
            nodes[key] = [0]
        elif key == "orchestrator":
            nodes[key] = [num_engine_nodes - 1 if orchestrator_on_inference and num_engine_nodes else trainer_head]
        elif key == "modelexpress-server":
            nodes[key] = [trainer_head]
        else:
            nodes[key] = list(range(where.replicas * where.nodes))
    return nodes


def mooncake_offloads(config: ServingSection | None) -> dict[str, MooncakeKVCacheOffloadConfig]:
    """Mooncake offload per role (``prefill``/``decode``, or ``all``), for the shared store that a job's engine
    nodes start."""
    if config is None:
        return {}
    return {
        role: offload
        for role, offload in config.kv_cache_offload_by_role.items()
        if offload is not None and offload.type == "mooncake"
    }


def node_agent_template_vars(plan: NodePlan, inference: ServingSection | None) -> dict[str, Any]:
    """The variables of a multi-node template's run step (``_node_agent.sh.j2``), with ``plan`` written next to
    the component configs. ``inference`` is the run's inference section, if it serves any."""
    uses = admin_token_uses(plan.processes)
    return {
        "plan_path": write_plan(plan),
        "done_dir": plan.done_dir,
        "node_map": plan.node_map,
        "engine_keys": [key for key in ENGINE_KEYS if key in plan.node_map],
        "admin_token_var": uses.names[0] if uses.guards else None,
        "mooncake_offloads": mooncake_offloads(inference),
        "is_disaggregated": "prefill" in plan.node_map,
    }
