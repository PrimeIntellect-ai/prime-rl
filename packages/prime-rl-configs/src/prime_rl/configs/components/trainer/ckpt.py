from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import BaseCheckpointConfig


class TrainerCheckpointSection(BaseConfig):
    """The checkpoint settings that only the trainer reads: how it saves and loads its state."""

    skip_dataloader: bool = False
    """Skip loading the dataloader from checkpoint."""

    skip_optimizer: bool = False
    """Start the optimizer state fresh: new moments and Muon step counts. Loads none of the checkpoint's param
    groups, so it has no hyperparameters to compare and logs no mismatch warning."""

    async_save: bool = False
    """Write checkpoints in the background. A save copies this rank's model and optimizer state into pinned host
    buffers and returns; a background thread writes the copy while training continues. The buffers are kept for
    the next save, so this costs pinned host memory about the size of the rank's checkpoint shard. Without
    optimizer offload the copy also overlaps the next step, until its optimizer step. A save first waits for the
    previous write to finish."""

    adapter_only: bool = False
    """Leave a LoRA run's frozen base out of its checkpoints, which then hold the adapter, its optimizer state and the
    progress. A resume loads the base from ``model.name`` and checks it against the base recorded in the step's
    ``adapter/manifest.json``. Needs ``model.lora`` and a ``model.name`` that is not a checkpoint step."""


class TrainerCheckpointConfig(TrainerCheckpointSection, BaseCheckpointConfig):
    """Trainer checkpoints: the model, optimizer, scheduler and dataloader state of a step."""


__all__ = ["TrainerCheckpointConfig", "TrainerCheckpointSection"]
