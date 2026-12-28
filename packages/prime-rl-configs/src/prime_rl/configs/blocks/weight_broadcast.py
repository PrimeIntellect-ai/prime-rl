from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field

from prime_rl.configs.base import BaseConfig, dump_resolved_config


class BaseWeightBroadcastConfig(BaseConfig):
    """Weight transfer from the trainer to inference."""

    timeout: int = 3600
    """Timeout in seconds for the broadcast handshake and transfer, including the orchestrator's wait
    for the trainer's startup broadcast. The trainer fails the run when no consumer acknowledges an
    offered version in time. Raise it for large models on slow shared filesystems."""


class FileSystemWeightBroadcastConfig(BaseWeightBroadcastConfig):
    """Send weights through a filesystem that the trainer and inference share."""

    type: Literal["filesystem"] = "filesystem"


class NCCLWeightBroadcastSection(BaseWeightBroadcastConfig):
    """Broadcast weights from the trainer to the inference workers over NCCL."""

    type: Literal["nccl"] = "nccl"

    port: int = 29501
    """Port for the NCCL broadcast rendezvous."""


class ModelExpressWeightBroadcastSection(BaseWeightBroadcastConfig):
    """Transfer weights from the trainer to the inference workers through ModelExpress (NIXL)."""

    type: Literal["modelexpress"] = "modelexpress"

    host: str = "localhost"
    """ModelExpress server host. Set it only for a server that the run does not start."""

    port: int = 8001
    """ModelExpress gRPC port."""

    metadata_port: int = 5655
    """Base port of the trainer's NIXL metadata listener. Each local rank listens on this plus its device id."""

    staging_mode: Literal["COPY_TO_HOST", "COPY_TO_DEVICE", "IN_PLACE"] = "COPY_TO_HOST"
    """Trainer storage policy passed to ModelExpress."""

    staging_buffer_bytes: int | None = Field(None, gt=0)
    """Receiver staging capacity per buffer. None stages a complete update."""

    staging_buffers_count: int = Field(1, ge=1)
    """Number of receiver buffers. Two overlap the next read with installation."""


WeightBroadcastSection: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastSection | ModelExpressWeightBroadcastSection,
    Field(discriminator="type"),
]
"""Weight transfer from trainer to inference, as ``rl`` and ``sft`` take it."""


class NCCLWeightBroadcastConfig(NCCLWeightBroadcastSection):
    """``[weight_broadcast]`` over NCCL as a process takes it: the section plus the transfer group size. The
    rendezvous is on the first node of the ``trainer`` component in ``PRL_HOSTS``."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one joins the transfer group."""


class ModelExpressWeightBroadcastConfig(ModelExpressWeightBroadcastSection):
    """``[weight_broadcast]`` through ModelExpress as a process takes it: the section plus the transfer group
    size."""

    host: str | None = None  # ty: ignore[incompatible-attribute-override]
    """ModelExpress server host. None finds the run's own server, the ``modelexpress-server`` component, in
    ``PRL_HOSTS``."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one pulls its shards from the server."""


WeightBroadcastConfig: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastConfig | ModelExpressWeightBroadcastConfig,
    Field(discriminator="type"),
]
"""Weight transfer from trainer to inference, as a process takes it."""


def weight_broadcast_config(
    section: WeightBroadcastSection, inference_world_size: int, starts_modelexpress_server: bool
) -> dict[str, Any]:
    """The ``WeightBroadcastConfig`` fields of a process: ``section`` plus the transfer group size. A ModelExpress
    broadcast keeps the section's server host only when the run does not start its own server."""
    config = dump_resolved_config(section)
    if section.type != "filesystem":
        config["inference_world_size"] = inference_world_size
    if section.type == "modelexpress" and starts_modelexpress_server:
        config["host"] = None
    return config
