from pydantic import Field

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.ckpt import BaseCheckpointConfig


class OrchestratorCheckpointSection(BaseConfig):
    """The checkpoint settings that only the orchestrator reads: whether it also saves the rollout pipeline."""

    rollouts: bool = False
    """Also checkpoint the pipeline: the finished but unshipped train episodes, and the
    running train rollouts, each as a memory checkpoint of its sandbox. A resumed run
    continues them, so it starts with the batches the checkpointed run would have
    shipped. A rollout that cannot take a memory checkpoint starts over. The checkpoint
    of step N is cut when the trainer publishes the weights of N. Rollouts take their
    memory checkpoints while training continues. The next publish barrier waits for
    the checkpoint to finish, up to the save timeout. Eval rollouts are never checkpointed."""

    rollouts_save_timeout: int = Field(120, ge=1)
    """Seconds each running train rollout gets to take its memory checkpoint. A rollout
    that takes longer has no restore point and starts over on resume. The next publish
    barrier also waits up to this long for the checkpoint to finish before closing any
    pending saves. At a checkpoint requested by a pause or checkpoint action, the
    trainer waits in its weight broadcast for the whole save."""


class OrchestratorCheckpointConfig(OrchestratorCheckpointSection, BaseCheckpointConfig):
    """Checkpointing of the orchestrator."""
