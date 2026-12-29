from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, ValidatorFunctionWrapHandler, WrapValidator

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


class ModelExpressWeightBroadcastSection(BaseWeightBroadcastConfig):
    """Transfer weights from the trainer to the inference workers through ModelExpress (NIXL)."""

    type: Literal["modelexpress"] = "modelexpress"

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


def default_to_modelexpress(section: Any, validate: ValidatorFunctionWrapHandler) -> Any:
    if not isinstance(section, dict) or "type" in section:
        return validate(section)
    config = validate({"type": "modelexpress", **section})
    # Keep a default type apart from one the user chose: ``resolve_weight_broadcast`` replaces only the former.
    config.model_fields_set.discard("type")
    return config


WeightBroadcastSection: TypeAlias = Annotated[
    Annotated[
        FileSystemWeightBroadcastConfig | ModelExpressWeightBroadcastSection,
        Field(discriminator="type"),
    ],
    WrapValidator(default_to_modelexpress),
]
"""Weight transfer from trainer to inference, as ``rl`` and ``sft`` take it. ``resolve_weight_broadcast`` settles the
type of a section without one."""


def resolve_weight_broadcast(
    section: WeightBroadcastSection | None, sends_adapter: bool, has_inference: bool
) -> WeightBroadcastSection:
    """The ``weight_broadcast`` of a run: ``section``, with a default type unless the user chose the type or set a field
    that only ModelExpress has. The default is ModelExpress, or the filesystem for LoRA that sends only its adapter (vLLM
    loads adapters from disk) and for a run that starts no inference (untested over ModelExpress)."""
    if section is not None and not section.model_fields_set <= {"timeout"}:
        return section
    fields = {} if section is None else section.model_dump(include={"timeout"})
    if sends_adapter or not has_inference:
        return FileSystemWeightBroadcastConfig(**fields)
    return ModelExpressWeightBroadcastSection(**fields)


class ModelExpressWeightBroadcastConfig(ModelExpressWeightBroadcastSection):
    """``[weight_broadcast]`` through ModelExpress as a process takes it: the section plus the transfer group
    size."""

    host: str | None = None
    """ModelExpress server host. None finds the run's own server, the ``modelexpress-server`` component, in
    ``PRL_HOSTS``."""

    inference_world_size: int = Field(1, ge=1)
    """Inference GPUs across all engines. Each one pulls its shards from the server."""


WeightBroadcastConfig: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | ModelExpressWeightBroadcastConfig,
    Field(discriminator="type"),
]
"""Weight transfer from trainer to inference, as a process takes it."""


def weight_broadcast_config(
    section: WeightBroadcastSection, inference_world_size: int, starts_modelexpress_server: bool
) -> dict[str, Any]:
    """The ``WeightBroadcastConfig`` fields of a process: ``section`` plus the transfer group size. A ModelExpress
    broadcast keeps the section's server host only when the run does not start its own server."""
    config = dump_resolved_config(section)
    if section.type == "modelexpress":
        config["inference_world_size"] = inference_world_size
        if starts_modelexpress_server:
            config["host"] = None
    return config
