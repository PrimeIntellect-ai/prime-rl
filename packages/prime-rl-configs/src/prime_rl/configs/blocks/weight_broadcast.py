from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, model_validator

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

    staging_host_bytes: int | None = Field(None, gt=0)
    """Pinned host staging per GPU. Requires an MX build with host staging support."""

    staging_buffers_count: int = Field(1, ge=1)
    """Number of receiver buffers. Two overlap the next read with installation."""

    model_name: str | None = None
    """With ``pull``, the name the trainer publishes versions under in ModelExpress and the engines follow. ``rl``
    sets ``<model>@<run name>``: the engines follow only this run's trainer (a trainer resumed under the run's name
    included), a new trainer retires only this run's versions, and runs that share a ModelExpress server stay apart.
    Without ``pull`` versions go under the model's name."""

    elastic: bool = False
    """Discover independently scalable engine pods through the Kubernetes router. Requires pull."""

    pull: bool = False
    """The engines pull every version themselves instead of the orchestrator pausing them and pushing each update.
    Each server (on several nodes, the first rank of each expert-parallel DP group, for all its ranks) watches
    ModelExpress for new versions, stages the newest one while it keeps serving, then pauses, installs it, labels
    the tokens sampled from then on with it and resumes. The orchestrator only reads the version each engine
    serves. The trainer publishes without waiting for the engines; before publishing the next version it waits
    only for reads of the previous one still in flight (with ``staging_mode = "IN_PLACE"``, before each optimizer
    step)."""

    @model_validator(mode="after")
    def validate_model_name(self):
        if self.elastic and not self.pull:
            raise ValueError("Elastic inference requires weight_broadcast.pull")
        if self.staging_host_bytes is not None and self.staging_buffer_bytes is None:
            raise ValueError("weight_broadcast.staging_host_bytes needs staging_buffer_bytes")
        if self.model_name is not None and not self.pull:
            raise ValueError("weight_broadcast.model_name names the versions engines pull: set it only with pull")
        return self


WeightBroadcastSection: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastSection | ModelExpressWeightBroadcastSection,
    Field(discriminator="type"),
]
"""Weight transfer from trainer to inference, as ``rl`` and ``sft`` take it."""


class NCCLWeightBroadcastConfig(NCCLWeightBroadcastSection):
    """``[weight_broadcast]`` over NCCL as a process takes it: the section plus the rendezvous host and the
    transfer group size."""

    host: str = "localhost"
    """Rendezvous host: the address the trainer binds, and the trainer's address for the other processes."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one joins the transfer group."""


class ModelExpressWeightBroadcastConfig(ModelExpressWeightBroadcastSection):
    """``[weight_broadcast]`` through ModelExpress as a process takes it: the section plus the transfer group
    size."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one pulls its shards from the server."""


WeightBroadcastConfig: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastConfig | ModelExpressWeightBroadcastConfig,
    Field(discriminator="type"),
]
"""Weight transfer from trainer to inference, as a process takes it."""


def weight_broadcast_config(
    section: WeightBroadcastSection, inference_world_size: int, nccl_host: str = "localhost"
) -> dict[str, Any]:
    """The ``WeightBroadcastConfig`` fields of a process: ``section`` plus the transfer group size and the
    NCCL rendezvous host."""
    config = dump_resolved_config(section)
    if section.type != "filesystem":
        config["inference_world_size"] = inference_world_size
    if section.type == "nccl":
        config["host"] = nccl_host
    return config
