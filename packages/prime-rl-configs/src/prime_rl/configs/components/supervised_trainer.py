import uuid
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from prime_rl.configs.components.online_eval import SFTOnlineEvalSection
from prime_rl.configs.components.trainer import BaseTrainerConfig, mega_moe_max_tokens_per_rank
from prime_rl.configs.monitors import MonitorsConfig
from prime_rl.configs.shared import ResumeConfig, RunConfig, SupervisedLogConfig, WeightBroadcastSection
from prime_rl.utils.config import BaseConfig, default_output_dir


class BaseDataConfig(BaseConfig):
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
    interval: int = Field(50, ge=1)
    """Run validation every N training steps."""

    eval_on_start: bool = False
    """Run validation before the first training step."""

    data: BaseDataConfig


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


class SupervisedTrainerSection(BaseTrainerConfig):
    """The trainer fields of SFT and pretraining (next-token loss on a fixed dataset, as opposed to RL), at the top
    level of their entrypoints."""

    auto_freeze_moe_router = False
    # Standard L2 regularization for supervised training.
    auto_weight_decay = 0.01
    data: BaseDataConfig

    log: SupervisedLogConfig = SupervisedLogConfig()

    val: BaseValConfig | ValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    eval: SFTOnlineEvalSection | None = None
    """Online evaluation configuration: rollout-based evals against a live inference
    server that receives the trainer's weight broadcasts. If None, no online evals run."""

    weight_broadcast: WeightBroadcastSection | None = None
    """Trainer-to-inference weight transport for online evals. Defaults to NCCL; set
    ``type = "modelexpress"`` to send weights through ModelExpress. LoRA and external
    inference use filesystem broadcast."""

    resume: ResumeConfig | None = None
    """Resume the run from a checkpoint (point at it with the previous run's ``run.name``). Without ``[ckpt]`` the run loads the checkpoint but saves no new ones. The checkpoint supplies the training state; the hyperparameters and the learning rate schedule come from this config. If None, does not resume."""

    monitors: MonitorsConfig = MonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    run: RunConfig = Field(default_factory=RunConfig)
    """Run metadata. ``run.name`` names the run directory under ``output_dir``."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory that groups related runs. Each run writes its artifacts (checkpoints, logs, ...) to ``output_dir / run.name``. Should be a persistent directory with enough disk space. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    @property
    def run_dir(self) -> Path:
        assert self.run.dir is not None  # resolved at construction
        return self.output_dir / self.run.dir

    @model_validator(mode="after")
    def auto_setup_run_identity(self):
        """Auto-generate the run name (``<source>--<model>--<short-id>``, with the source only if it is the only
        one) when unset and default the run directory, W&B run name and platform run name to it when not set
        explicitly."""
        if self.run.name is None:
            sources = getattr(self.data, "source", [])
            dataset = "fake" if getattr(self.data, "fake", None) else sources[0].name if len(sources) == 1 else ""
            model = self.model.name.split("/")[-1]
            parts = [part for part in (dataset, model) if part]
            self.run.name = "--".join([*parts, uuid.uuid4().hex[:8]]).lower()
        if self.run.dir is None:
            self.run.dir = self.run.name
        if self.monitors.wandb is not None and self.monitors.wandb.name is None:
            self.monitors.wandb.name = self.run.name
        if self.monitors.prime is not None and self.monitors.prime.name is None:
            self.monitors.prime.name = self.run.name
        return self

    @model_validator(mode="after")
    def auto_setup_val(self):
        if not isinstance(self.val, ValConfig):
            return self
        for val_set in self.val.set:
            if val_set.seq_len is None:
                val_set.seq_len = self.data.seq_len
        longest = max(val_set.seq_len for val_set in self.val.set)
        if self.val.micro_batch_tokens is None:
            row_len = max(self.data.seq_len * self.data.micro_batch_size, longest)
            self.val.micro_batch_tokens = -(-row_len // self.model.cp) * self.model.cp
        elif self.val.micro_batch_tokens < longest:
            raise ValueError(f"val.micro_batch_tokens must be at least the longest set seq_len ({longest})")
        return self

    @model_validator(mode="after")
    def validate_cp_seq_len(self):
        if self.model.cp > 1:
            if self.data.seq_len % self.model.cp != 0:
                raise ValueError("Sequence length must be divisible by CP degree")
            if isinstance(self.val, ValConfig) and self.val.micro_batch_tokens % self.model.cp != 0:
                raise ValueError("val.micro_batch_tokens must be divisible by CP degree")
            if isinstance(self.val, BaseValConfig) and self.val.data.seq_len % self.model.cp != 0:
                raise ValueError("Validation sequence length must be divisible by CP degree")
        return self

    @model_validator(mode="after")
    def resolve_mega_moe_max_tokens_per_rank(self):
        dispatch = self.model.moe.dispatch
        if dispatch.type == "mega_moe":
            row_lens = [self.data.micro_batch_size * self.data.seq_len]
            if isinstance(self.val, ValConfig):
                row_lens.append(self.val.micro_batch_tokens)
            elif self.val is not None:
                row_lens.append(self.val.data.micro_batch_size * self.val.data.seq_len)
            dispatch.max_tokens_per_rank = mega_moe_max_tokens_per_rank(
                dispatch.max_tokens_per_rank,
                max(row_lens),
                self.model.cp,
            )
        return self

    @model_validator(mode="after")
    def validate_cp_micro_batch_size(self):
        if self.model.cp > 1:
            if self.data.micro_batch_size != 1:
                raise ValueError("Micro batch size must be 1 when CP is enabled")
            if isinstance(self.val, BaseValConfig) and self.val.data.micro_batch_size != 1:
                raise ValueError("Validation micro batch size must be 1 when CP is enabled")
        return self
