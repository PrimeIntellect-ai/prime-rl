from pathlib import Path
from typing import Annotated

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class WandbSharedRunConfig(BaseConfig):
    """One W&B run that several processes of a training run write to, keyed by ``$PRL_RUN_ID``. Its entrypoint
    sets it."""

    label: str
    """This process's label in the shared run."""

    primary: str
    """Label of the process that creates the run."""

    finisher: str
    """Label of the process that writes the run's final state: the one that lives longest."""


class WandbMonitorConfig(BaseConfig):
    """Log metrics to Weights & Biases."""

    project: str = "prime-rl"
    """W&B project to log to."""

    entity: str | None = None
    """W&B entity to log to."""

    name: str | None = None
    """W&B run name. Inherits ``run.name`` when unset."""

    group: str | None = None
    """W&B group."""

    tags: list[str] | None = None
    """W&B tags attached to the run."""

    offline: bool = False
    """Run W&B in offline mode."""

    shared: WandbSharedRunConfig | None = None
    """Write to the W&B run shared by the run's processes. None gives the process a run of its own."""


class FileMonitorStorageConfig(BaseConfig):
    """How the file monitor stores metrics and trace streams in the run's output directory."""

    path: Path = Path("metrics.jsonl")
    """Path of the metrics JSONL file, relative to the file monitor's directory under the
    component's ``output_dir`` (``monitors/file/``; absolute paths win)."""

    chunk_bytes: int = 5 * 1024**3
    """Size at which a trace stream (the episodes, each producer's annotations) rolls to
    a new numbered chunk file. A line never spans chunks."""

    compress: bool = True
    """Seal full chunks with zstd once the stream rolls past them (the live chunk stays
    plain text). Sealed chunks use seekable frames: a reader still lands on one line,
    and ``zstd -dcf stream/*.jsonl* | jq`` reads a whole stream."""

    float_decimals: int | None = 4
    """Decimals kept for per-token float streams (logprobs, entropies, advantages) in
    trace and annotation records; ``None`` keeps every digit. Training reads the wire,
    not the records, so this only trades record size against overlay precision."""


class FileMonitorTracesConfig(BaseConfig):
    """Which episode traces the file monitor writes. Only a process that logs episodes reads these."""

    live: bool = True
    """Write in-flight traces under ``traces/live/`` for the dashboard's live view: one file
    per trace, appended as each turn streams, plus a placeholder per dispatched episode. Off,
    an episode is written once, when it finishes (the dashboard shows finished episodes only),
    which spares the run directory a small append per turn of every in-flight rollout."""

    trace_sample: Annotated[float, Field(gt=0, le=1)] = 1.0
    """Fraction of train rollout groups whose traces are written: their episodes in the
    trace stream, their live traces, and the annotations of the process that logs the
    episodes (the orchestrator). A group is in or out as a whole, decided by a hash of its
    id, so every written group is complete. Eval episodes and metrics are always written.
    Annotations from a process that logs no episodes (the trainer's ``annotations``) are
    not sampled. Lower it to cut the run directory's write load on a busy run."""


class FileMonitorConfig(FileMonitorTracesConfig, FileMonitorStorageConfig):
    """Log metrics and episode traces to files in the run's output directory."""


class PrimeMonitorConfig(BaseConfig):
    """Log metrics and episodes to the Prime Intellect platform."""

    name: str | None = None
    """Run or evaluation name shown on Prime. Inherits ``run.name`` when unset."""

    run_id: str | None = None
    """An existing Prime run to log to instead of registering one (a platform that created the run sets it). The
    launcher makes it ``$PRL_RUN_ID``, and leaves the run's status to the platform."""


class MonitorsConfig(BaseConfig):
    """The metric monitors of a process. Each monitor that is not None is on."""

    def share_wandb(self, label: str, primary: str, finisher: str | None = None) -> "MonitorsConfig":
        """A copy whose W&B monitor, if on, writes to the run's shared W&B run as ``label``."""
        if self.wandb is None:
            return self
        shared = WandbSharedRunConfig(label=label, primary=primary, finisher=finisher or primary)
        return self.model_copy(update={"wandb": self.wandb.model_copy(update={"shared": shared})})

    wandb: WandbMonitorConfig | None = None
    """Log metrics to Weights & Biases. Enable with ``--monitors.wandb``."""

    file: FileMonitorConfig | None = FileMonitorConfig()
    """Log metrics and episode traces to the run's output directory. Disable with ``--no-monitors.file``."""

    prime: PrimeMonitorConfig | None = None
    """Log metrics and episodes to the Prime Intellect platform: a training run's processes
    log to one platform run, and a standalone eval uploads each source's epoch as an
    evaluation. Enable with ``--monitors.prime``. Needs a Prime API key, and a
    training run also needs a team enabled for external training runs."""
