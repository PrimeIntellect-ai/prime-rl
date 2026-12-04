import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prime_rl.configs.base import LAUNCH_FILE, Launch
from prime_rl.configs.blocks.slurm import SlurmConfig
from prime_rl.configs.components.engine.kv_cache import MooncakeKVCacheOffloadConfig
from prime_rl.configs.entrypoints.inference import ServingSection
from prime_rl.entrypoints.node_agent import node_map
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


def node_agent_template_vars(
    bundle: Path, num_nodes: int, inference: ServingSection | None, ckpt_dir: Path | None = None, grace_period: int = 0
) -> dict[str, Any]:
    """The variables of a multi-node template's init and run steps (``_node_agent.sh.j2``), for the launch files in
    ``bundle`` on ``num_nodes`` nodes. ``inference`` is the run's inference section, if it serves any."""
    launch = Launch.read(bundle / LAUNCH_FILE)
    nodes = node_map(launch.components, num_nodes)
    engines = [key for key, component in launch.components.items() if component.command == ["engine"]]
    return {
        "init_command": shlex.join([*launch.init.command, "@", str(bundle / launch.init.config)]),
        "node_map": nodes,
        "engine_keys": engines,
        "admin_token_var": launch.admin_token_vars[0] if launch.admin_token_vars else None,
        "mooncake_offloads": mooncake_offloads(inference),
        "is_disaggregated": "engine-prefill" in nodes,
        "ckpt_dir": ckpt_dir,
        "grace_period": grace_period,
    }
