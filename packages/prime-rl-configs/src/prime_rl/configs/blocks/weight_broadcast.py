from typing import Any, Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig, dump_resolved_config


class WeightBroadcastSection(BaseConfig):
    """Weight transfer from the trainer to the inference workers, as ``rl`` and ``sft`` take it. Full weights go through
    ModelExpress (NIXL). LoRA that sends only its adapter writes it to the run directory, where only ``timeout``
    applies."""

    timeout: int = 3600
    """Timeout in seconds for the broadcast handshake and transfer, including the orchestrator's wait
    for the trainer's startup broadcast. The trainer fails the run when no consumer acknowledges an
    offered version in time. Raise it for large models that start slowly."""

    host: str = "localhost"
    """ModelExpress server host. Set it only for a server that the run does not start."""

    port: int = 8001
    """ModelExpress gRPC port."""

    metadata_port: int = 5655
    """Base port of the trainer's NIXL metadata listener. Each local rank listens on this plus its device id."""

    manifest_port: int = 6555
    """Base port of the trainer's gRPC server that describes its shards. Each local rank serves on this plus its device
    id."""

    staging_mode: Literal["COPY_TO_HOST", "COPY_TO_DEVICE", "IN_PLACE"] = "COPY_TO_HOST"
    """Trainer storage policy passed to ModelExpress."""

    staging_buffer_bytes: int | None = Field(4 * 1024**3, gt=0)
    """Capacity of each buffer that an inference GPU stages an update in, at most the size of its shard. It must hold
    the largest tensor. None stages a complete update."""

    staging_buffers_count: int = Field(2, ge=1)
    """Number of receiver buffers. Two overlap the next read with installation. An inference GPU uses fewer when its
    free memory does not hold them all."""

    sparse: bool = False
    """Send only the weights that a step changed. The engines read them from the trainer's host memory while they serve,
    and pause to write them. The trainer does not wait for that. An engine that missed versions catches up from the
    last ones. One whose weights are older or unknown reads all weights while it is paused."""

    sparse_buffer_fraction: float = Field(0.05, gt=0, le=1)
    """Size of the log with the last changes to bf16 weights, as a share of the bf16 weights that a trainer rank sends.
    Each change takes 4 bytes of page-locked host memory. If an engine missed more changes than the
    log holds, or a step changes more, the engine reads all weights from the trainer's copy. The trainer log says how much of it
    each update needs. The log for fp32 weights has room to change all of them 8 times."""


class WeightBroadcastConfig(WeightBroadcastSection):
    """``[weight_broadcast]`` as a process takes it: the section plus what the launcher knows about the run."""

    host: str | None = None
    """ModelExpress server host. None finds the run's own server, the ``modelexpress-server`` component, in
    ``PRL_HOSTS``."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one pulls its shards from the server."""

    adapter_only: bool = False
    """The trainer sends only its LoRA adapter, as files in the run directory, and ModelExpress takes no part. It
    must be the same in the trainer and its consumer."""


def validate_adapter_broadcast(section: WeightBroadcastSection) -> None:
    """Reject the settings that a run which sends only its LoRA adapter would ignore."""
    ignored = [
        name
        for name, field in WeightBroadcastSection.model_fields.items()
        if name != "timeout" and getattr(section, name) != field.default
    ]
    if ignored:
        raise ValueError(
            f"LoRA sends only its adapter, through the run directory, and does not use weight_broadcast.{ignored[0]}. "
            "Remove it, or set model.lora.merge_for_inference = true to send the merged weights through ModelExpress."
        )


def weight_broadcast_config(
    section: WeightBroadcastSection, inference_world_size: int, starts_modelexpress_server: bool, adapter_only: bool
) -> dict[str, Any]:
    """The ``WeightBroadcastConfig`` fields of a process. They keep the section's server host only when the run does not
    start its own server."""
    config = dump_resolved_config(section)
    config |= {"inference_world_size": inference_world_size, "adapter_only": adapter_only}
    if starts_modelexpress_server:
        config["host"] = None
    return config
