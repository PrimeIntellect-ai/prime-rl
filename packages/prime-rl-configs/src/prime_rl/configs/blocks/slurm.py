from pathlib import Path

from pydantic import model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.utils.config import find_package_resource


class SlurmConfig(BaseConfig):
    """Submit the launch as a SLURM job."""

    job_name: str | None = None
    """SLURM job name. Defaults to ``run.name`` for ``rl`` and ``sft``, and to ``inference`` for ``inference``."""

    project_dir: Path = Path(".")
    """Path to the project root, used to source .env, activate .venv, and run uv sync."""

    template_path: Path | None = None
    """SLURM template file. If None, uses the bundled template, which every entrypoint shares."""

    partition: str | None = None
    """SLURM partition (#SBATCH --partition). If None, the job goes to the cluster's default partition."""

    nodelist: str | None = None
    """Comma-separated list of specific nodes to run on (#SBATCH --nodelist)."""

    exclude: str | None = None
    """Comma-separated list of nodes to exclude (#SBATCH --exclude)."""

    account: str | None = None
    """SLURM account to charge (#SBATCH --account)."""

    time: str | None = None
    """Maximum wall time, e.g. '24:00:00' or '7-00:00:00' (#SBATCH --time)."""

    pre_run_command: str | None = None
    """Shell command to run on the head node after cd, .env sourcing, and venv activation. Useful for cleanup like ``sudo pkill -f vllm``; wrap with ``srun bash -c '...'`` to fan out to all nodes."""

    launch_modelexpress: bool = True
    """Start a job-scoped ModelExpress server for ModelExpress weight broadcasts on multi-node jobs."""

    shared_fs: bool = True
    """Whether the project filesystem (including the venv) is shared across nodes (e.g. NFS). When True, a single ``uv sync`` on the batch node suffices. Set to False when the venv is node-local (e.g. ``UV_PROJECT_ENVIRONMENT`` on ``/tmp``) so ``uv sync`` runs on every node via srun."""

    sync_args: str = "--all-extras --all-packages"
    """Arguments of the ``uv sync`` the job runs before it starts. Narrow them to install less, e.g. ``--extra train`` for an SFT job without online evals. Set it in a TOML file: on the command line a value starting with ``--`` is read as a flag."""

    @property
    def template_vars(self) -> dict:
        """Common template variables for all SLURM templates."""
        return {
            "job_name": self.job_name,
            "project_dir": self.project_dir,
            "partition": self.partition,
            "nodelist": self.nodelist,
            "exclude": self.exclude,
            "account": self.account,
            "time": self.time,
            "pre_run_command": self.pre_run_command,
            "shared_fs": self.shared_fs,
            "sync_args": self.sync_args,
        }

    @model_validator(mode="after")
    def auto_setup_template_path(self):
        if self.template_path is None and (templates_dir := find_package_resource("templates")) is not None:
            self.template_path = templates_dir / "job.sbatch.j2"
        return self

    @model_validator(mode="after")
    def resolve_project_dir(self):
        self.project_dir = self.project_dir.resolve()
        return self
