from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import numpy as np
from datasets import Dataset, Value
from torch import Tensor, nn
from transformers import PretrainedConfig
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.components.trainer.data import SystemOneColumnsConfig
from prime_rl.trainer.data import Sample
from prime_rl.trainer.sft.data import HFRowSource
from prime_rl.trainer.sft.system_one.record import QuestionType, SystemOneRequest, parse_record
from prime_rl.utils.logger import get_logger


class RenderedRequest(TypedDict):
    input_ids: list[int]
    seq_lens: list[int]  # attention segments, summing to len(input_ids)
    # Per question, the [start, end) token spans its logits are read from: disjoint, increasing, each in one segment
    read_spans: list[list[tuple[int, int]]]
    options: NotRequired[list[list[str]]]  # per question, its option ids in logit order if not Question.options


@dataclass(frozen=True)
class ReadQuestion:
    type: QuestionType
    options: tuple[str, ...]  # in logit order
    reads: tuple[tuple[int, int], ...]  # [start, end) row positions its logits are read from
    record: tuple[int, int]  # [start, end) row positions of its record


class SystemOneStrategy(ABC):
    """How a decision model renders a request and reads each question's logits. Registered in
    ``SYSTEM_ONE_STRATEGIES`` by architecture name. Must be deterministic, so a resumed run reads the same samples."""

    def __init__(self, tokenizer: PreTrainedTokenizer, config: PretrainedConfig):
        self.tokenizer, self.config = tokenizer, config

    @abstractmethod
    def render_request(self, request: SystemOneRequest, max_tokens: int) -> RenderedRequest | None:
        """The rendering, or None to skip the record; one longer than ``max_tokens`` is skipped, never truncated."""

    @abstractmethod
    def option_logits(
        self, model: nn.Module, hidden_states: Tensor, input_ids: Tensor, questions: list[ReadQuestion]
    ) -> Tensor:
        """The packed row's [seq, hidden] states and [seq] ids -> every question's option logits, concatenated, 1-D.
        Runs once per micro-batch in the forward: call the same head modules once each on every micro-batch."""


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _find_violation(rendered: RenderedRequest, request: SystemOneRequest, vocab_size: int) -> str | None:
    keys, optional = RenderedRequest.__required_keys__, RenderedRequest.__optional_keys__
    if not isinstance(rendered, dict) or not keys <= rendered.keys() <= keys | optional:
        got = sorted(rendered) if isinstance(rendered, dict) else type(rendered).__name__
        return f"expected a dict with input_ids, seq_lens, read_spans and optionally options, got {got}"
    if not_lists := [key for key in ("input_ids", "seq_lens", "read_spans") if not isinstance(rendered[key], list)]:
        return f"{not_lists} must be lists"
    input_ids, seq_lens, read_spans = rendered["input_ids"], rendered["seq_lens"], rendered["read_spans"]
    if not all(_is_int(token) and 0 <= token < vocab_size for token in input_ids):
        return f"input_ids must be token ids in [0, {vocab_size})"
    if not seq_lens or not all(_is_int(n) and n > 0 for n in seq_lens) or sum(seq_lens) != len(input_ids):
        return f"seq_lens must be positive ints that sum to the {len(input_ids)} input_ids, got {seq_lens}"
    if len(read_spans) != len(request.questions):
        return f"read_spans has {len(read_spans)} entries for {len(request.questions)} questions"
    segment, previous_end = np.repeat(np.arange(len(seq_lens)), seq_lens), 0
    for question, spans in zip(request.questions, read_spans):
        if not isinstance(spans, (list, tuple)) or not spans:
            return f"question {question.id!r}: read_spans must be a non-empty list of spans, got {spans!r}"
        for span in spans:
            if not isinstance(span, (list, tuple)) or len(span) != 2 or not all(_is_int(i) for i in span):
                return f"question {question.id!r}: read span {span!r} must be a (start, end) pair of ints"
            if not previous_end <= span[0] < span[1] <= len(input_ids) or segment[span[0]] != segment[span[1] - 1]:
                return (
                    f"question {question.id!r}: read span {span!r} must be non-empty, after {previous_end} and "
                    f"within one of the segments {seq_lens}"
                )
            previous_end = span[1]
    options = rendered.get("options", [question.options for question in request.questions])
    if not isinstance(options, list) or len(options) != len(request.questions):
        return f"options must list the option ids of each of the {len(request.questions)} questions, got {options!r}"
    for question, order in zip(request.questions, options):
        # Options are distinct, so an order of the same length holding each of them is a permutation
        wanted = question.options
        if not isinstance(order, (list, tuple)) or len(order) != len(wanted) or any(o not in order for o in wanted):
            return f"question {question.id!r}: options {order!r} must be a permutation of {wanted}"


def check_rendered_request(rendered: RenderedRequest, request: SystemOneRequest, vocab_size: int) -> None:
    if violation := _find_violation(rendered, request, vocab_size):
        raise ValueError(f"record {request.id!r}: the strategy broke the RenderedRequest contract: {violation}")


def build_sample(rendered: RenderedRequest, request: SystemOneRequest, targets: list[list[float] | None]) -> Sample:
    loss_mask, questions = np.zeros(len(rendered["input_ids"]), dtype=bool), []
    orders = rendered.get("options", [question.options for question in request.questions])
    for question, spans, order, target in zip(request.questions, rendered["read_spans"], orders, targets, strict=True):
        loss_mask[[i for start, end in spans for i in range(start, end)]] = True
        target = None if target is None else [target[question.options.index(option)] for option in order]
        reads = [list(span) for span in spans]
        questions.append({"type": question.type, "options": list(order), "reads": reads, "target": target})
    return {
        "input_ids": np.array(rendered["input_ids"], dtype=np.int64),
        "position_ids": np.concatenate([np.arange(n) for n in rendered["seq_lens"]]),
        "seq_lens": rendered["seq_lens"],
        "loss_mask": loss_mask,
        "target_ids": np.zeros_like(loss_mask, dtype=np.int64),  # targets are per question, in sample_data
        "mm_kwargs": None,
        "mm_token_type_ids": None,
        "sample_data": {"id": request.id, "questions": questions},
    }


def render_sample(strategy, request, seq_len, targets=None) -> Sample | None:
    """The record's sample (``targets`` in ``Question.options`` order), or None when skipped."""
    if (rendered := strategy.render_request(request, seq_len)) is None:
        get_logger().debug(f"Skipping record {request.id!r}: the strategy returned None")
        return None
    # Before the length check, so a broken rendering raises instead of being skipped
    check_rendered_request(rendered, request, strategy.config.get_text_config().vocab_size)
    if (num_tokens := len(rendered["input_ids"])) > seq_len:
        get_logger().warning(
            f"Skipping record {request.id!r}: its {num_tokens} tokens exceed seq_len ({seq_len}), never truncated"
        )
        return None
    return build_sample(rendered, request, targets or [None] * len(request.questions))


def check_columns(dataset: Dataset, columns: SystemOneColumnsConfig) -> None:
    names, fields = dataset.column_names, columns.model_dump()
    # state and questions are required; the other columns only when renamed
    for field, column in fields.items():
        if (field in ("state", "questions") or column != field) and column not in names:
            raise ValueError(f"data.columns.{field} is {column!r}, but the dataset has only {names}")
    # A label column that is null in every row has the null type
    labels = [f for f in ("label", "soft_label") if fields[f] in names and dataset.features[fields[f]] != Value("null")]
    if not labels:
        raise ValueError(
            f"System One data needs a label column, {columns.label!r} (data.columns.label) or {columns.soft_label!r} "
            f"(data.columns.soft_label), that is not null in every row, but the dataset has only {names}"
        )
    # Not structs: a struct row gains the other rows' keys as nulls
    for field in ("state", "questions", *labels):
        feature = dataset.features[fields[field]]
        if not (isinstance(feature, Value) and feature.dtype in ("string", "large_string", "string_view")):
            raise ValueError(
                f"data.columns.{field} is {fields[field]!r}, a column of type {feature}, but System One columns hold "
                "JSON text: store each value with json.dumps (a text state as a JSON string)"
            )


def check_records(dataset, columns, rank=0, world_size=1, source=None, split=None) -> None:
    """Parse every ``world_size``-th row from ``rank`` once, so that a malformed record stops the run at startup."""
    check_columns(dataset, columns)
    names = [n for n in dict.fromkeys(columns.model_dump().values()) if n in dataset.column_names]
    indices = iter(range(rank, len(dataset), world_size))  # The rows of a non-contiguous shard
    for batch in dataset.select_columns(names).shard(world_size, rank, contiguous=False).iter(batch_size=1024):
        for values in zip(*batch.values()):
            parse_record(dict(zip(batch, values)) | {"__index": next(indices)}, columns, source, split)


class SystemOneSource(HFRowSource):
    """Rows of a HF dataset of System One records, one sample per record with a labelled question."""

    def __init__(self, dataset, strategy, *, split=None, columns=SystemOneColumnsConfig(), seq_len=128, **kwargs):
        super().__init__(dataset, **kwargs)
        self.strategy, self.split, self.columns, self.seq_len = strategy, split, columns, seq_len
        check_columns(dataset, columns)

    def _process(self, example: dict) -> Sample | None:
        request, targets = parse_record(example, self.columns, self.name, self.split)
        if all(target is None for target in targets):
            self.logger.warning(f"Skipping record {request.id!r}: none of its questions has a label")
            return None
        return render_sample(self.strategy, request, self.seq_len, targets)
