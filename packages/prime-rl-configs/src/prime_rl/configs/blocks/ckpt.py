import re
from pathlib import Path

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig


class BaseCheckpointConfig(BaseConfig):
    """Where and how often a process saves checkpoints, and which old ones it keeps."""

    output_dir: Path | None = None
    """Override directory for checkpoints. If set, checkpoints are written here instead of under the run's
    ``output_dir``, e.g. on a separate storage volume. In an RL run the trainer and the orchestrator each write
    their half of a step here."""

    interval: int | None = Field(None, ge=1)
    """Step interval at which to save checkpoints (None = only the final checkpoint)."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints on disk. If None, never clean old checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep checkpoints at every N steps permanently (e.g. ``keep_interval=100`` keeps step 100, 200, ...). If None, no interval-based keeping."""


def ckpt_output_dir(output_dir: Path, ckpt_config: BaseCheckpointConfig | None) -> Path:
    """Where a run's checkpoints live: ``ckpt.output_dir`` when set, else the run's ``output_dir``."""
    return (ckpt_config.output_dir if ckpt_config else None) or output_dir


class ResumeConfig(BaseConfig):
    """Resume the run from a checkpoint. A bare ``--resume`` (or empty ``[resume]`` block)
    resumes from the latest checkpoint."""

    step: int | None = Field(None, ge=1)
    """Checkpoint step to resume from. None resumes from the latest checkpoint."""

    dir: Path | None = None
    """External checkpoint step directory to resume from (e.g. ``other/run/checkpoints/step_50``) — forks another run's checkpoint into this run. Mutually exclusive with ``step``."""

    @model_validator(mode="after")
    def validate_step_xor_dir(self):
        if self.step is not None and self.dir is not None:
            raise ValueError(
                "resume.step and resume.dir are mutually exclusive — the step is taken from the directory name"
            )
        if self.dir is not None:
            validate_step_dir(self.dir, field="resume.dir")
        return self

    @property
    def dir_step(self) -> int:
        """The step encoded in ``dir``'s name (validated to exist)."""
        assert self.dir is not None
        return int(self.dir.name.removeprefix("step_"))


def validate_step_dir(path: Path, *, field: str) -> None:
    """Raise unless ``path`` names a checkpoint step directory (``.../step_<N>``)."""
    if not re.fullmatch(r"step_\d+", path.name):
        raise ValueError(f"{field} must point at a checkpoint step directory (`.../step_<N>`), got '{path}'")
