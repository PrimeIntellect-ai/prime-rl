from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from prime_rl.configs.base import BaseConfig


class FakeDataLoaderConfig(BaseConfig):
    """Fake data loader that samples random micro batches, for debugging."""

    batch_size: int = Field(2, ge=1)
    """Batch size of the fake data loader."""

    generate_samples: bool = False
    """Generate separate samples and pack them into a single micro-batch instead of using random tensors."""

    doc_len: int | None = Field(None, ge=1)
    """Length of each generated sample, the last one cut to fill the micro batch. If None, lengths are random up to a micro batch's length / 8. Requires generate_samples."""

    @model_validator(mode="after")
    def doc_len_requires_generate_samples(self):
        if self.doc_len is not None and not self.generate_samples:
            raise ValueError("data.fake.doc_len requires data.fake.generate_samples")
        return self


class DataLoaderConfig(BaseConfig):
    """How the RL trainer loads the micro batches of each step."""

    fake: FakeDataLoaderConfig | None = None
    """Use a fake data loader sampling random micro-batches (for debugging)."""

    num_workers: int = Field(1, ge=0)
    """Number of background threads that prepare micro batches ahead of the training loop, analogous to torch DataLoader's ``num_workers`` but with threads instead of processes. 0 prepares them on the main thread."""

    pad_to_seq_len: bool = False
    """Pad every micro batch to ``model.seq_len`` instead of to a multiple of the context-parallel degree. Rows then have one static shape, which avoids recompilation on dynamic sequence lengths (torch.compile, DeepGEMM JIT kernels, ...) at the cost of extra padding."""


class BaseDataConfig(BaseConfig):
    """Batching and loading of the supervised training data."""

    batch_size: int = Field(128, ge=1)
    """Global batch size."""

    seq_len: int = Field(128, ge=1)
    """Sequence length."""

    micro_batch_size: int = Field(1, ge=1)
    """Per-step micro batch size. ``batch_size`` must be divisible by this."""

    num_workers: int = Field(1, ge=1)
    """Number of dataloader worker processes. Batches are prepared and pinned in the background so tokenization/packing overlaps with training."""

    pad_to_seq_len: bool = False
    """Pad every packed row to ``seq_len * micro_batch_size`` instead of to a multiple of ``model.cp``. Rows then have
    one static shape, which avoids recompilation on dynamic sequence lengths (torch.compile, DeepGEMM JIT kernels, ...)
    at the cost of extra padding."""

    @model_validator(mode="after")
    def validate_batch_size(self):
        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError("Batch size must be divisible by micro batch size")
        if self.batch_size < self.micro_batch_size:
            raise ValueError("Batch size must be greater than or equal to micro batch size")
        return self


class BaseSourceConfig(BaseConfig):
    """One named source of the training data (``[[data.source]]``), in pretraining and SFT."""

    name: str = Field(pattern=r"^[^/]+$")
    """Names the source in the ``progress/<name>/*`` metrics."""

    weight: float | None = Field(None, ge=0)
    """The source's relative weight: its share of the training data (tokens in pretraining, samples in SFT) is its
    weight over the sum of all weights. If None on every source, the share is the source's share of all sources' data
    (tokens in pretraining, rows in SFT)."""


def check_sources(sources: list[BaseSourceConfig]) -> None:
    """Raise if two sources share a name, or the weights are set on only some sources or sum to 0."""
    names = [source.name for source in sources]
    if len(set(names)) < len(names):
        raise ValueError(f"data.source: the names must be unique, got {names}")
    weights = [source.weight for source in sources]
    if None in weights and any(weight is not None for weight in weights):
        raise ValueError("data.source: set weight on every source or on none (natural shares)")
    if None not in weights and sum(weights) <= 0:
        raise ValueError("data.source: the weights must sum to more than 0")


class BaseValConfig(BaseConfig):
    """Validation on held-out data, run every ``interval`` training steps."""

    interval: int = Field(50, ge=1)
    """Run validation every N training steps."""

    eval_on_start: bool = False
    """Run validation before the first training step."""

    data: BaseDataConfig
    """The held-out data to validate on."""


class DocumentsValSetConfig(BaseConfig):
    """Pre-tokenized documents. Every document is scored on its own, from its first token, in non-overlapping windows
    of ``seq_len`` scored tokens: a longer document continues in the next window, which does not see the tokens
    before it."""

    type: Literal["documents"] = "documents"

    name: str = Field(pattern=r"^[^/]+$")
    """Names the set's metrics, ``val/<name>/<metric>@<seq_len>``, e.g. ``val/fineweb-edu/bpb@2k``."""

    path: Path
    """Folder of datatrove tokenized shards, as for a pretraining source's ``path``. The tokens are scored as stored."""

    seq_len: int | None = Field(None, ge=1)
    """Context length: the most input tokens a scored sequence has. Defaults to the training ``data.seq_len``."""


class ValConfig(BaseConfig):
    """Validation on held-out document sets, run every ``interval`` training steps."""

    interval: int = Field(50, ge=1)
    """Run validation every N training steps."""

    eval_on_start: bool = False
    """Run validation before the first training step."""

    set: list[DocumentsValSetConfig] = Field(min_length=1)
    """The validation sets (``[[val.set]]``). Each logs ``val/<name>/loss@<seq_len>``, the mean loss per scored
    token, and with a byte-level BPE tokenizer ``val/<name>/bpb@<seq_len>``, bits per UTF-8 byte of the scored
    tokens."""

    num_samples: int | None = Field(None, ge=1)
    """Items per set and validation: the first ``num_samples`` documents of each set, the same ones every time. If
    None, every item."""

    micro_batch_tokens: int | None = Field(None, ge=1)
    """Tokens per packed row of the sets (one forward pass). Defaults to the training micro-batch
    (``data.seq_len * data.micro_batch_size``) or the longest set ``seq_len``, whichever is larger, rounded up to a
    multiple of ``model.cp``; must be at least that longest ``seq_len``."""

    save_arrays: bool = False
    """Write the per-item arrays (npz) and summary (json) of every set to ``<run_dir>/val/step_N/``."""

    @model_validator(mode="after")
    def validate_unique_names(self):
        names = [val_set.name for val_set in self.set]
        if len(set(names)) < len(names):
            raise ValueError(f"val.set names must be unique: {names}")
        return self


class LossMaskConfig(BaseConfig):
    """Message types that contribute to the loss."""

    system: bool = False
    """System messages contribute to the loss."""

    user: bool = False
    """User messages contribute to the loss."""

    assistant: bool = True
    """Assistant messages contribute to the loss."""

    tool: bool = False
    """Tool messages contribute to the loss."""


class SFTColumnsConfig(BaseConfig):
    """Dataset columns the trainer reads. Set a field to read a column under another name."""

    messages: str = "messages"
    """Column with the whole chat as a list of OpenAI chat messages."""

    prompt: str = "prompt"
    """Column with the prompt as a list of OpenAI chat messages, read with ``completion`` when a row has no messages."""

    completion: str = "completion"
    """Column with the completion as a list of OpenAI chat messages."""

    tools: str = "tools"
    """Column with the tool schemas in OpenAI function-calling format."""

    message_loss_mask: str = "message_loss_mask"
    """Optional column of booleans or integer 0/1 flags, one per resolved message (prompt + completion for split rows). Zero excludes a message from loss; one preserves its normal supervision. Missing or null masks leave supervision unchanged."""

    renderer: dict[str, str] = {"reasoning_effort": "reasoning_effort"}
    """Per-sample renderer arguments as ``renderer field = dataset column``, e.g. ``reasoning_effort = "effort"``. A row's non-null value overrides the ``[renderer]`` setting; rows and datasets without the column use it unchanged."""


class HFSourceConfig(BaseSourceConfig):
    """One ``(dataset, subset, split)`` of a Hugging Face dataset."""

    dataset: str
    """HF dataset name or local path."""

    revision: str | None = None
    """HF dataset revision to load. Ignored for a local path."""

    subset: str | None = None
    """Subset (config name) of the dataset."""

    split: str = "train"
    """Split of the dataset."""


class HFDatasetSourceConfig(HFSourceConfig):
    """One Hugging Face dataset of chat rows."""

    columns: SFTColumnsConfig | None = None
    """Columns of this source. Unset fields keep ``data.columns``."""

    renderer: dict[str, Any] = {}
    """Chat-template kwargs for this source's rows, applied over ``[renderer]`` and under a row's ``columns.renderer``
    values, e.g. ``{ reasoning_effort = "high" }``."""


class FakeDataConfig(BaseConfig):
    """Synthetic token sequences of up to ``data.seq_len`` tokens, for throughput and plumbing tests."""

    length: Literal["fixed", "variable"] = "fixed"
    """Use fixed-length samples or variable-length samples."""

    input_ids: Literal["increasing", "random"] = "increasing"
    """Token id generator: ``increasing`` for deterministic sequences, ``random`` for random ids."""


class HFDataConfig(BaseDataConfig):
    """Sources of Hugging Face dataset rows, each drawn in a seeded order per pass."""

    shuffle: bool = True
    """Shuffle every source at the start of each of its passes."""

    seed: int = 0
    """Seed for the order of every source, re-shuffled per pass by adding the pass count, and for fake tokens."""

    @model_validator(mode="after")
    def validate_sources(self):
        check_sources(self.source)
        for source in self.source:
            overrides = source.columns.model_dump(exclude_unset=True) if source.columns is not None else {}
            source.columns = type(self.columns).model_validate({**self.columns.model_dump(), **overrides})
        return self


class SFTDataConfig(HFDataConfig):
    """Samples drawn from one or more sources into packed rows of ``seq_len`` tokens."""

    type: Literal["sft"] = "sft"

    source: list[HFDatasetSourceConfig] = Field(
        default_factory=lambda: [HFDatasetSourceConfig(name="reverse-text", dataset="PrimeIntellect/Reverse-Text-SFT")],
        min_length=1,
    )
    """The sources to draw samples from (``[[data.source]]``)."""

    fake: FakeDataConfig | None = None
    """Train on synthetic token sequences instead of the sources. Needs no renderer."""

    @field_validator("fake", mode="before")
    @classmethod
    def expand_bare_flag(cls, value: Any) -> Any:
        # Inside the [data] union, the CLI passes a bare --data.fake / --no-data.fake on as a boolean
        return ({} if value else None) if isinstance(value, bool) else value

    columns: SFTColumnsConfig = SFTColumnsConfig()
    """Columns of every source. A source's ``columns`` override single fields."""

    loss_mask: LossMaskConfig = LossMaskConfig()
    """Which message types contribute to the loss."""


class SystemOneColumnsConfig(BaseConfig):
    """Dataset columns of a System One record. Set a field to read a column under another name."""

    id: str = "id"
    """Column with the record id for warnings and errors. Absent or null: ``<source name>/<split>/<row index>``."""

    state: str = "state"
    """Column with the state to decide on, as JSON text (a text state as a JSON string)."""

    questions: str = "questions"
    """Column with the System One questions as JSON text: question id -> ``{type, instructions, criteria}``."""

    label: str = "label"
    """Column with hard labels as JSON text: question id -> option. Any question may go without one."""

    soft_label: str = "soft_label"
    """Column with soft labels as JSON text: question id -> option id -> probability. Used over the hard label."""


class SystemOneSourceConfig(HFSourceConfig):
    """One Hugging Face dataset of System One records."""

    columns: SystemOneColumnsConfig | None = None
    """Columns of this source. Unset fields keep ``data.columns``."""


class SystemOneDataConfig(HFDataConfig):
    """System One records: a state and typed questions per row, with hard and/or soft labels."""

    type: Literal["system_one"] = "system_one"

    source: list[SystemOneSourceConfig] = Field(min_length=1)
    """The sources to draw records from (``[[data.source]]``)."""

    columns: SystemOneColumnsConfig = SystemOneColumnsConfig()
    """Dataset columns of every source's records. A source's ``columns`` override single fields."""


class SFTCrossEntropyLossConfig(BaseConfig):
    """Token cross-entropy: the stock SFT loss."""

    type: Literal["ce"] = "ce"


class SFTDecisionLossConfig(BaseConfig):
    """Soft cross-entropy plus ``brier_weight`` x Brier score per labelled question of System One data."""

    type: Literal["decision"] = "decision"

    brier_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Weight of the Brier score (the squared error between a question's distribution and its target)."""


SFTLossConfig = Annotated[SFTCrossEntropyLossConfig | SFTDecisionLossConfig, Field(discriminator="type")]
DataConfig = Annotated[SFTDataConfig | SystemOneDataConfig, Field(discriminator="type")]


class SFTValConfig(BaseValConfig):
    """SFT validation: the loss on the rows of held-out sources."""

    data: DataConfig
    """The held-out sources to validate on. Fake data is not allowed."""

    @model_validator(mode="after")
    def validate_sources(self):
        if self.data.type == "sft" and self.data.fake is not None:
            raise ValueError("val.data.fake: validation scores the rows of its sources, not fake data")
        return self


class TokenSourceConfig(BaseSourceConfig):
    """A folder of datatrove tokenized shards, one source of the training data."""

    path: Path
    """Folder of ``*.ds`` token files, each with its ``.ds.index`` and ``.ds.metadata``."""

    repetitions: float | None = Field(None, ge=1)
    """How often every token of a fixed subset of the source is seen over the run (needs ``max_steps``). If None, the
    whole source is read."""


class PretrainDataConfig(BaseDataConfig):
    """Training shards: documents sampled from one or more sources into rows of ``seq_len`` tokens."""

    type: Literal["datatrove"] = "datatrove"

    source: list[TokenSourceConfig] = Field(min_length=1)
    """The folders to sample documents from (``[[data.source]]``)."""

    seed: int = Field(0, ge=0)
    """Seed for the order of the documents, within rows too, and for the subsets."""

    document_masking: bool = True
    """Attention and positions restart at every document and piece. If False, a row is one sequence."""

    eod_mask_loss: bool = True
    """Don't train the model to predict the first token of the next, unrelated document: no loss where the input is
    the document separator. The separator is the special token the training shards' documents end with, detected at
    startup; startup fails if they don't all end with one, unless they start with BOS (then there is nothing to
    mask)."""

    @model_validator(mode="after")
    def validate_sources(self):
        check_sources(self.source)
        return self
