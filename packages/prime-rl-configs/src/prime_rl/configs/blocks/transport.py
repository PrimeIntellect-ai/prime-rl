from prime_rl.configs.base import BaseConfig

RETAIN_NCCL_ERROR = (
    "rollout_transport.retain is not supported with weight_broadcast.type = 'nccl': the engines join the "
    "trainer's NCCL group once at startup, so a restarted trainer cannot rejoin it. "
    "Use weight_broadcast.type = 'modelexpress' or 'filesystem'."
)


class ZMQTransportConfig(BaseConfig):
    """Send rollouts from the orchestrator to the trainer over ZMQ."""

    host: str = "localhost"
    """Host address for ZMQ transport."""

    port: int = 5555
    """Port for ZMQ transport."""

    retain: bool = False
    """Keep every shipped step, and the training arrays the env worker pools hold for it,
    until a trainer checkpoint covers it, so a restarted trainer resumes from its newest
    checkpoint and trains the steps since again. Needs a checkpoint interval, the filesystem
    or ModelExpress weight broadcast, a run directory the orchestrator and trainer share, and a rollout store
    in every train env worker pool: the ``rl`` launcher sets ``store_dir`` for the pools it
    starts, a pool started separately needs it in its own config."""
