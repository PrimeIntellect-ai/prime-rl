import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prime_rl.configs.base import LAUNCH_FILE, Launch
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.entrypoints._supervised import SupervisedConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.entrypoints.attempt import write_bundle
from prime_rl.entrypoints.node_agent import node_map
from prime_rl.utils.config import find_package_resource
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import (
    component_config_entries,
    format_config_message,
    get_launcher_dir,
    get_launcher_log_dir,
)

if TYPE_CHECKING:
    from jinja2 import Template


AGENT_WAIT_MARGIN_S = 120
"""Time on top of the longest stop grace for the other agents to see the stop and exit."""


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


SlurmEntrypointConfig = RLConfig | SupervisedConfig | InferenceConfig


def check_launcher(config: SlurmEntrypointConfig) -> None:
    """Without SLURM, a launcher starts every component on its own node."""
    if config.slurm is None and config.deployment.type != "single_node":
        raise ValueError(f"deployment.type = '{config.deployment.type}' spans nodes: add [slurm] to launch it.")


def job_nodes(config: SlurmEntrypointConfig) -> int:
    """The nodes of the SLURM job of ``config``: one for a single-node deployment, else the nodes that its
    placement gives a component of its own."""
    if config.deployment.type == "single_node":
        return 1
    return sum(where.replicas * where.nodes for where in config.placement().values() if not where.colocate)


def write_slurm_script(
    config: SlurmEntrypointConfig, run_dir: Path, serves_clients: bool = False, **template_vars: Any
) -> Path:
    """Write the SLURM script of ``config`` and the launch files its job reads under ``run_dir``. Return the
    script. ``template_vars`` adds the entrypoint's own template variables.

    A job on one node runs its processes on ``localhost``, so they bind loopback, and it skips the node cleanup,
    which kills every process of the user on the node. A job whose servers take clients from outside the job
    (``serves_clients``) runs on its node's host name instead, so they bind every interface."""
    assert config.slurm is not None
    logger = get_logger()
    entrypoint = config.entrypoint
    # The job allocates its attempt from the launch files (prepare-attempt), so a requeued job gets a new one.
    bundle = write_bundle(config, run_dir)
    keys = list(config.components())
    components = [(entrypoint, bundle / f"{entrypoint}.json"), *component_config_entries(bundle, keys)]
    logger.info(f"Launch files:\n{format_config_message(bundle, entrypoint, components)}")
    num_nodes = job_nodes(config)
    script = load_slurm_template(config.slurm).render(
        **config.slurm.template_vars,
        **node_agent_template_vars(bundle, num_nodes),
        output_dir=run_dir,
        launcher_log_dir=get_launcher_log_dir(run_dir),
        gpus_per_node=config.deployment.gpus_per_node,
        num_nodes=num_nodes,
        local_hosts=num_nodes == 1 and not serves_clients,
        entrypoint=entrypoint,
        **template_vars,
    )
    script_path = get_launcher_dir(run_dir) / f"{entrypoint}.sbatch"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    get_launcher_log_dir(run_dir).mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)
    logger.info(f"Wrote SLURM script to {script_path}")
    return script_path


def submit_sbatch(script_path: Path, log_message: str) -> None:
    """Submit ``script_path`` with sbatch and exit on failure."""
    logger = get_logger()
    logger.info(f"Submitting: sbatch {script_path}")
    result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)
    logger.success(f"{result.stdout.strip()}\n\n{log_message}")


def node_agent_template_vars(bundle: Path, num_nodes: int) -> dict[str, Any]:
    """The variables of a template's init step and node agents (``_node_agent.sh.j2`` on several nodes), for the
    launch files in ``bundle`` on ``num_nodes`` nodes."""
    launch = Launch.read(bundle / LAUNCH_FILE)
    return {
        "init_command": shlex.join([*launch.init.command, "@", str(bundle / launch.init.config)]),
        "node_map": node_map(launch.components, num_nodes),
        "admin_token_var": launch.admin_token_vars[0] if launch.makes_admin_token else None,
        "admin_token_sent": launch.sends_admin_token,
        "agent_wait_s": agent_wait_s(launch),
    }


def agent_wait_s(launch: Launch) -> int:
    """How long ``srun --wait`` lets the other node agents run once one has ended. An agent that ends on its own
    stops its node and tells the others, which stop theirs within the longest stop grace. One that dies (an OOM
    kill) tells no one: srun then ends the others."""
    grace = max((component.stop_grace_s for component in launch.components.values()), default=0)
    return int(grace) + AGENT_WAIT_MARGIN_S
