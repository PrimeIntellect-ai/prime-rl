from pydantic import Field

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import BaseCheckpointConfig


class TrainerCheckpointSection(BaseConfig):
    """The checkpoint settings that only the trainer reads: how it saves and loads its state."""

    skip_dataloader: bool = False
    """Skip loading the dataloader from checkpoint."""

    skip_optimizer: bool = False
    """Start the optimizer state fresh: new moments and Muon step counts. Loads none of the checkpoint's param
    groups, so it has no hyperparameters to compare and logs no mismatch warning."""

    stop_grace_s: int = Field(3600, ge=30)
    """Seconds the trainer may take to stop after SIGTERM. It first finishes the checkpoint it is writing and its
    uploads to ``remote``, so a failing run keeps its newest checkpoint: with a remote, allow for an upload.
    Launchers kill it after this time; a Kubernetes launcher sets ``terminationGracePeriodSeconds`` from it. A SLURM
    job that is cancelled or reaches its time limit gets only the cluster's ``KillWait`` (30 s by default)."""

    async_save: bool = False
    """Write checkpoints in the background. A save copies this rank's model and optimizer state into pinned host
    buffers and returns; a background thread writes the copy while training continues. The buffers are kept for
    the next save, so this costs pinned host memory about the size of the rank's checkpoint shard. Without
    optimizer offload the copy also overlaps the next step, until its optimizer step. A save first waits for the
    previous write to finish. The buffers are allocated right after the first optimizer step."""

    write_sync_mib: int | None = Field(64, ge=1)
    """MiB written to each checkpoint file between fsyncs; each synced range is then dropped from the page cache. If
    None, each file is synced (and dropped) once at its end."""

    adapter_only: bool = False
    """Leave a LoRA run's frozen base out of its checkpoints, which then hold the adapter, its optimizer state and the
    progress. A resume loads the base from ``model.name`` and checks it against the base recorded in the step's
    ``adapter/manifest.json``. Needs ``model.lora`` and a ``model.name`` that is not a checkpoint step."""


class TrainerCheckpointConfig(TrainerCheckpointSection, BaseCheckpointConfig):
    """Trainer checkpoints: the model, optimizer, scheduler and dataloader state of a step."""


__all__ = ["TrainerCheckpointConfig", "TrainerCheckpointSection"]
