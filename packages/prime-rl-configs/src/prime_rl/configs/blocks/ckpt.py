import re
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit, urlunsplit

from pydantic import AfterValidator, Field, model_validator

from prime_rl.configs.base import BaseConfig

REMOTE_URL_SCHEMES = frozenset({"s3", "s3a", "gs", "az", "azure", "abfs", "abfss", "file"})


def is_remote_url(value: str | Path | None) -> bool:
    """Return True when ``value`` is an object-store URL such as ``s3://...`` or ``file://...``."""
    return isinstance(value, str) and "://" in value


def split_remote_step_url(url: str, *, field: str = "resume.dir") -> tuple[str, int]:
    """Split a remote checkpoint step URL (``s3://bucket/.../step_<N>``) into ``(parent_url, step)``."""
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in REMOTE_URL_SCHEMES:
        raise ValueError(f"{field} remote URL scheme must be one of {sorted(REMOTE_URL_SCHEMES)}, got '{url}'")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{field} remote URL must not contain query or fragment parameters, got '{url}'")
    if parsed.scheme.lower() != "file" and not parsed.netloc:
        raise ValueError(f"{field} remote URL must include a bucket/host, got '{url}'")
    clean_path = parsed.path.rstrip("/")
    if any(seg == ".." for seg in clean_path.split("/")):
        raise ValueError(f"{field} remote URL must not contain '..' segments, got '{url}'")
    parent_path, _, name = clean_path.rpartition("/")
    if not re.fullmatch(r"step_\d+", name):
        raise ValueError(f"{field} must point at a checkpoint step directory (`.../step_<N>`), got '{url}'")
    if parsed.scheme.lower() == "file" and not parent_path:
        parent_path = "/"
    parent_url = urlunsplit((parsed.scheme, parsed.netloc, parent_path, "", ""))
    return parent_url, int(name.removeprefix("step_"))


def _normalize_resume_dir(value: str | Path | None) -> str | Path | None:
    if value is None:
        return None
    if isinstance(value, str) and "://" in value:
        return value.rstrip("/")
    if isinstance(value, str):
        return Path(value)
    return value


class RemoteCheckpointConfig(BaseConfig):
    """Object store that checkpoints are mirrored to."""

    dir: str
    """Object store URL checkpoints are mirrored to, e.g. ``s3://bucket/run/checkpoints`` (credentials and endpoint from the ``AWS_*`` environment)."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints in the remote. If None, never clean old remote checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep remote checkpoints at every N steps permanently. If None, no interval-based keeping."""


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

    remote: RemoteCheckpointConfig | None = None
    """Mirror checkpoints to an object store. Each step uploads once on disk, with its commit marker last; ``keep_last``/``keep_interval`` apply to the disk and ``remote.keep_last``/``remote.keep_interval`` to the remote. Resume pulls a step that is not complete on disk."""


def ckpt_output_dir(output_dir: Path, ckpt_config: BaseCheckpointConfig | None) -> Path:
    """Where a run's checkpoints live: ``ckpt.output_dir`` when set, else the run's ``output_dir``."""
    return (ckpt_config.output_dir if ckpt_config else None) or output_dir


class ResumeConfig(BaseConfig):
    """Resume the run from a checkpoint. A bare ``--resume`` (or empty ``[resume]`` block)
    resumes from the latest checkpoint."""

    step: int | None = Field(None, ge=1)
    """Checkpoint step to resume from. None resumes from the latest checkpoint."""

    dir: Annotated[str | Path | None, AfterValidator(_normalize_resume_dir)] = None
    """External checkpoint step directory or object-store URL to resume from (e.g. ``other/run/checkpoints/step_50`` or ``s3://bucket/run/checkpoints/step_50``) - forks another run's checkpoint into this run. Mutually exclusive with ``step``."""

    @model_validator(mode="after")
    def validate_step_xor_dir(self):
        if self.step is not None and self.dir is not None:
            raise ValueError(
                "resume.step and resume.dir are mutually exclusive - the step is taken from the directory name"
            )
        if self.dir is not None:
            validate_step_dir(self.dir, field="resume.dir")
        return self

    @property
    def is_remote_dir(self) -> bool:
        """Whether ``dir`` is an object-store URL (e.g. ``s3://.../step_<N>``)."""
        return is_remote_url(self.dir)

    @property
    def remote_url(self) -> str | None:
        """Object-store URL when ``dir`` is a remote URL, else None."""
        return self.dir if isinstance(self.dir, str) else None

    @property
    def local_dir(self) -> Path | None:
        """Local filesystem path when ``dir`` is a local directory, else None."""
        return self.dir if isinstance(self.dir, Path) else None

    @property
    def dir_step(self) -> int:
        """The step encoded in ``dir``'s name (validated to exist)."""
        assert self.dir is not None
        if isinstance(self.dir, str):
            _, step = split_remote_step_url(self.dir)
            return step
        return int(self.dir.name.removeprefix("step_"))


def validate_step_dir(path: str | Path, *, field: str) -> None:
    """Raise unless ``path`` names a checkpoint step directory (``.../step_<N>``)."""
    if isinstance(path, str) and is_remote_url(path):
        split_remote_step_url(path)
        return
    name = Path(path).name
    if not re.fullmatch(r"step_\d+", name):
        raise ValueError(f"{field} must point at a checkpoint step directory (`.../step_<N>`), got '{path}'")
