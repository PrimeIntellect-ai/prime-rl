from typing import Any, ClassVar

from pydantic import BaseModel, Field, model_validator
from verifiers.v1.configs.client import ClientConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.trace import RunInfo


class BaseRequest(BaseModel):
    """`method` is sent as its own route frame, not as payload data."""

    method: ClassVar[str]


class BaseResponse(BaseModel):
    success: bool = True
    error: str | None = None


class HealthRequest(BaseRequest):
    method: ClassVar[str] = "health"


class HealthResponse(BaseResponse):
    pass


class CancelRequest(BaseRequest):
    """Abort an in-flight run by its wire ``request_id``. Idempotent — a
    finished or unknown run cancels successfully with ``cancelled=False``."""

    method: ClassVar[str] = "cancel"
    request_id: str


class CancelResponse(BaseResponse):
    cancelled: bool = False
    """Whether a live run was found and aborted."""


class TrainRequest(BaseModel):
    """What a train rollout needs beyond the rollout itself: the source's algorithm, whose
    rollout-local scoring runs in the worker before it keeps the episode's samples."""

    algo: dict
    """The source's dumped `AlgoConfig`."""


class SampleToScore(BaseModel):
    key: str
    """The sample's id in the replica's store."""
    context: dict = Field(default_factory=dict)
    """What the algorithm's scoring needs beyond the sample's tokens (`Algorithm.sample_context`)."""


class ScoreRequest(BaseRequest):
    """Score kept samples with the source's algorithm (`Algorithm.score_sample`): sent by an
    env worker to its replica's sample server, with the client and model its rollout
    sampled from."""

    method: ClassVar[str] = "score"
    train: TrainRequest
    client: ClientConfig
    model: str
    samples: list[SampleToScore]


class RecordRequest(BaseModel):
    """Return the episode's record (`Episode.to_json`) for the trace monitors."""

    float_decimals: int | None = 4
    """Digits per-token float streams are rounded to; None keeps every digit."""

    accept_zstd: bool = Field(default=False, exclude_if=lambda value: not value)
    """This client can unpack a zstd record before persisting it."""


class RunRequest(BaseRequest):
    """One env-rollout, shipping the task itself: `task_data` is the dumped
    `TaskData` the worker validates into the taskset's declared type."""

    method: ClassVar[str] = "run"
    task_data: dict
    client: ClientConfig
    model: str
    sampling: SamplingConfig
    train: TrainRequest | None = None
    """Set on train rollouts: the worker keeps their training samples. None for eval."""
    run: RunInfo | None = None
    """The run identity the worker stamps on the episode before recording it."""
    env_name: str | None = None
    """The name of the source the run belongs to, which the worker stamps on the episode."""
    group_id: str | None = None
    """The rollout group the run belongs to, which the worker stamps on the episode."""
    record: RecordRequest | None = None
    """Return the episode's record; None: the client persists no trace of it."""
    live: bool = True
    """Stream every change of the episode's traces; False streams only their progress (phase,
    turns, errors), without messages."""
    restore: str | None = None
    """Path of a restore file a `save` wrote: the run continues that rollout instead
    of starting the task. A file the worker cannot read starts the task over."""


class SaveRequest(BaseRequest):
    """Take a memory checkpoint of every rollout running on the worker, and write each
    running episode's restore point to `<dir>/<episode id>.restore`."""

    method: ClassVar[str] = "save"
    dir: str
    timeout: float | None = None
    """Seconds each rollout gets to take its memory checkpoint. A rollout that takes
    longer has no restore point and starts over."""


class RestoreRef(BaseModel):
    """An episode's restore file, and the snapshots it continues from: those of its boxes
    and of the VMs stopped with them. Whoever holds the reference owns the snapshots and
    deletes them (`discard`) once nothing restores them."""

    episode_id: str
    path: str
    snapshots: list[dict]

    # TODO: remove the two legacy readers once checkpoints from before `snapshots`
    # (2026-12) are gone.
    @model_validator(mode="before")
    @classmethod
    def _legacy_snapshot(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = _legacy_fields(dict(data))
        return data

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A pickled reference (`OpenEpisode`) loads without validation.
        fields = state.get("__dict__", {})
        if "snapshot" in fields or "trace_id" in fields:
            state["__dict__"] = fields = _legacy_fields(fields)
            state["__pydantic_fields_set__"] = set(fields)
        super().__setstate__(state)


def _legacy_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """A reference to one rollout's trace, as a reference to its episode's restore file."""
    if "snapshot" in fields and "snapshots" not in fields:
        fields["snapshots"] = [fields.pop("snapshot")]
    if "trace_id" in fields and "episode_id" not in fields:
        fields["episode_id"] = fields.pop("trace_id")
    return fields


class SaveResponse(BaseResponse):
    restores: dict[str, RestoreRef] = Field(default_factory=dict)
    """The restore points taken, by the wire ``request_id`` of the run they continue.
    A running episode without an entry took none and starts over."""
    orphans: list[dict] = Field(default_factory=list)
    """Unused snapshots the worker could not delete. The owner retries their cleanup."""
    skipped: list[str] = Field(default_factory=list)
    """Why a running episode took no restore point: one reason per such episode."""


class ReleaseRequest(BaseRequest):
    """Let the rollouts a ``save`` holds at their restore points go on."""

    method: ClassVar[str] = "release"


class DiscardRequest(BaseRequest):
    """Delete snapshots (dumped `Snapshot`s) that nothing will restore."""

    method: ClassVar[str] = "discard"
    snapshots: list[dict]


class DiscardResponse(BaseResponse):
    deleted: list[str] = Field(default_factory=list)
    """Ids of the snapshots deleted."""


class RunResponse(BaseResponse):
    """The end of a run: what the client knows of the episode. The worker keeps the episode
    itself and its training samples."""

    head: dict | None = None
    """The episode's `EpisodeHead`, dumped."""
    record: bytes | None = None
    """The episode's record (`Episode.to_json`), when the request asked for it."""
    index: dict | None = None
    """The record's index row source (`index_record`), with the record."""
    record_size: int | None = Field(default=None, gt=0, exclude_if=lambda size: size is None)
    """Uncompressed bytes if ``record`` is a zstd frame. Omitted for plain JSON."""

    def compress_record(self) -> None:
        if self.record is None or len(self.record) < 1 << 20:
            return
        import pyzstd

        options = {pyzstd.CParameter.compressionLevel: 1, pyzstd.CParameter.checksumFlag: 1}
        frame = pyzstd.compress(self.record, options)
        if len(frame) * 8 <= 7 * len(self.record):
            self.record_size = len(self.record)
            self.record = frame
