from pydantic import Field

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import BaseCheckpointConfig


class RemoteCheckpointConfig(BaseConfig):
    """Object store that the trainer mirrors its checkpoints to."""

    dir: str
    """Object store URL checkpoints are mirrored to, e.g. ``s3://bucket/run/checkpoints`` (credentials and endpoint from the ``AWS_*`` environment)."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints in the remote. If None, never clean old remote checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep remote checkpoints at every N steps permanently. If None, no interval-based keeping."""


class TrainerCheckpointSection(BaseConfig):
    """The checkpoint settings that only the trainer reads: how it saves, mirrors and loads its state."""

    remote: RemoteCheckpointConfig | None = None
    """Mirror checkpoints to an object store. A sync process per node uploads each step once it is on disk, with ``.metadata`` last; ``keep_last``/``keep_interval`` apply to the disk and ``remote.keep_last``/``remote.keep_interval`` to the remote. Resume pulls a step that is not complete on disk while the trainer starts up."""

    skip_dataloader: bool = False
    """Skip loading the dataloader from checkpoint."""

    skip_optimizer: bool = False
    """Start the optimizer state fresh: new moments and Muon step counts. Loads none of the checkpoint's param
    groups, so it has no hyperparameters to compare and logs no mismatch warning."""

    stop_grace_s: int = Field(3600, ge=30)
    """Seconds the trainer may take to stop after SIGTERM. It first finishes the checkpoint it is writing and its
    uploads to ``remote``, so a failing or cancelled run keeps its newest checkpoint: with a remote, allow for an
    upload. Launchers kill it after this time; a Kubernetes launcher sets ``terminationGracePeriodSeconds`` from
    it."""

    async_save: bool = False
    """Write checkpoints in the background. A save copies this rank's model and optimizer state into pinned host
    buffers and returns; a background thread writes the copy while training continues. The buffers are kept for
    the next save, so this costs pinned host memory about the size of the rank's checkpoint shard. Without
    optimizer offload the copy also overlaps the next step, until its optimizer step. A save first waits for the
    previous write to finish."""


class TrainerCheckpointConfig(TrainerCheckpointSection, BaseCheckpointConfig):
    """Trainer checkpoints: the model, optimizer, scheduler and dataloader state of a step."""
