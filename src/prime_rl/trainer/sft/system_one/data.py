import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import numpy as np
from datasets import Dataset
from torch import Tensor, nn
from transformers import PretrainedConfig
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.system_one import SystemOneColumnsConfig
from prime_rl.trainer.data import Sample
from prime_rl.trainer.sft.data import HFSource

QuestionType = Literal["noul", "choice", "score"]


@dataclass(frozen=True)
class Question:
    id: str
    type: QuestionType
    instructions: Any
    criteria: Any

    @property
    def options(self) -> list[str]:
        if self.type == "choice":
            return list(self.criteria)
        return ["false", "true"] if self.type == "noul" else [str(level) for level in range(len(self.criteria))]


@dataclass(frozen=True)
class SystemOneRequest:
    id: Any
    state: Any
    questions: tuple[Question, ...]


def _decode(row: Mapping, column: str) -> Any:
    if not isinstance(text := row.get(column), str):
        raise ValueError(f"column {column!r} must hold JSON text, got {type(text).__name__}")
    return json.loads(text)


def _decode_labels(row: Mapping, column: str, questions: Mapping) -> Mapping:
    labels = None if row.get(column) is None else _decode(row, column)
    if labels is not None and (not isinstance(labels, Mapping) or labels.keys() - questions.keys()):
        raise ValueError(f"column {column!r} must map question ids to labels, got {labels!r}")
    return labels or {}


def _parse_question(question_id: str, definition: Any) -> Question:
    where = f"question {question_id!r}"
    if not isinstance(definition, Mapping):
        raise ValueError(f"{where}: the definition must be an object")
    if unknown := definition.keys() - {"type", "instructions", "criteria"}:
        raise ValueError(f"{where}: unknown field(s) {sorted(unknown)}")
    kind, criteria, instructions = definition.get("type"), definition.get("criteria"), definition.get("instructions")
    if kind == "noul":
        if criteria is not None and (not isinstance(criteria, Mapping) or not criteria.keys() <= {"true", "false"}):
            raise ValueError(f"{where}: noul criteria may only describe true and false")
        criteria = {option: text for option, text in (criteria or {}).items() if text is not None} or None
    elif kind == "choice":
        if not isinstance(criteria, Mapping) or not 1 <= len(criteria) <= 255 or "" in criteria:
            raise ValueError(f"{where}: choice criteria must map 1 to 255 non-empty option ids")
    elif kind == "score":
        levels = criteria if isinstance(criteria, list) else []
        if not 2 <= len(set(map(str, levels))) == len(levels) <= 10 or "" in levels:
            raise ValueError(f"{where}: score criteria must list 2 to 10 distinct levels")
    else:
        raise ValueError(f"{where}: type must be noul, choice or score, got {kind!r}")
    return Question(question_id, kind, "" if instructions is None else instructions, criteria)


def _hard_label(question: Question, label: Any) -> list[float]:
    if question.type == "noul" and isinstance(label, bool):
        label = str(label).lower()
    # pandas writes a whole level as a float in a column with nulls
    if question.type == "score" and type(label) in (int, float) and float(label).is_integer():
        label = str(int(label))
    if label not in question.options:
        raise ValueError(f"question {question.id!r}: label {label!r} is not one of {question.options}")
    return [float(option == label) for option in question.options]


def _soft_label(question: Question, soft_label: Any) -> list[float]:
    where, options = f"question {question.id!r}", question.options
    if not isinstance(soft_label, Mapping) or soft_label.keys() != set(options):
        raise ValueError(f"{where}: soft label keys must be {options}")
    values = [soft_label[option] for option in options]
    if any(type(p) not in (int, float) or not math.isfinite(p) or p < 0 for p in values):
        raise ValueError(f"{where}: soft label values must be non-negative numbers")
    # Rounding to two decimals moves each probability by up to 0.005; 1e-9 absorbs float error at the bound
    total, tolerance = sum(values), max(0.05, 0.005 * len(values))
    if total <= 0 or abs(total - 1) > tolerance + 1e-9:
        raise ValueError(f"{where}: the soft label must sum to 1 within {tolerance:g}")
    return [p / total for p in values]


def parse_record(
    row: Mapping, columns: SystemOneColumnsConfig, source: str | None = None, split: str | None = None
) -> tuple[SystemOneRequest, list[list[float] | None]]:
    """The request and each question's target over its options: the soft label, else the hard label one-hot, else
    None. A record without an id is named by its source, split and row index."""
    if (record_id := row.get(columns.id)) is None:
        record_id = "/".join(str(part) for part in (source, split, row.get("__index")) if part is not None)
    try:
        state, definitions = _decode(row, columns.state), _decode(row, columns.questions)
        if not isinstance(definitions, Mapping) or not definitions or "" in definitions:
            raise ValueError(f"column {columns.questions!r} must hold a non-empty object with non-empty question ids")
        questions = tuple(_parse_question(question_id, definition) for question_id, definition in definitions.items())
        hard, soft = (_decode_labels(row, column, definitions) for column in (columns.label, columns.soft_label))
        one_hot = [None if hard.get(q.id) is None else _hard_label(q, hard[q.id]) for q in questions]
        targets = [h if soft.get(q.id) is None else _soft_label(q, soft[q.id]) for q, h in zip(questions, one_hot)]
    # Deeply nested JSON raises RecursionError, a number too large for a float OverflowError
    except (ValueError, RecursionError, OverflowError) as error:
        raise ValueError(f"record {record_id!r}: {error}") from None
    return SystemOneRequest(record_id, state, questions), targets


class RenderedRequest(TypedDict):
    input_ids: list[int]
    seq_lens: list[int]  # attention segments, summing to len(input_ids)
    read_spans: list[list[tuple[int, int]]]  # per question, the [start, end) positions its logits are read from


@dataclass(frozen=True)
class ReadQuestion:
    type: QuestionType
    options: list[str]
    reads: list[tuple[int, int]]  # [start, end) row positions
    record: tuple[int, int]  # [start, end) row positions of its record


class SystemOneStrategy(ABC):
    """How a decision model renders a request and reads each question's option logits. Rules: be deterministic (a
    resumed run must read the same samples), attend causally within a segment, call head modules rather than raw
    weights (an untied LM head's weight may be read: it stays gathered with the final norm through the forward), and
    freeze any trainable parameter the readout never uses."""

    def __init__(self, tokenizer: PreTrainedTokenizer, config: PretrainedConfig):
        self.tokenizer, self.config = tokenizer, config

    @abstractmethod
    def render_request(self, request: SystemOneRequest, max_tokens: int) -> RenderedRequest | None:
        """The rendering, or None to skip the record. One longer than ``max_tokens`` is skipped, never truncated."""

    @abstractmethod
    def option_logits(
        self, model: nn.Module, hidden_states: Tensor, input_ids: Tensor, questions: list[ReadQuestion]
    ) -> Tensor:
        """The row's [seq, hidden] states and [seq] ids -> every question's logits in ``Question.options`` order,
        concatenated into one 1-D tensor."""


SYSTEM_ONE_STRATEGIES: dict[str, type[SystemOneStrategy]] = {}  # architectures[0] -> strategy


def get_strategy_cls(model_config: PretrainedConfig) -> type[SystemOneStrategy]:
    if (architectures := model_config.architectures or []) and architectures[0] in SYSTEM_ONE_STRATEGIES:
        return SYSTEM_ONE_STRATEGIES[architectures[0]]
    raise ValueError(f"System One has no strategy for {architectures}; registered: {sorted(SYSTEM_ONE_STRATEGIES)}")


def check_rendered(rendered: RenderedRequest, request: SystemOneRequest, vocab_size: int) -> None:
    ids, seq_lens, spans = rendered["input_ids"], rendered["seq_lens"], rendered["read_spans"]
    flat = [span for question_spans in spans for span in question_spans]
    ok = min(seq_lens, default=0) > 0 and sum(seq_lens) == len(ids) and 0 <= min(ids) and max(ids) < vocab_size
    if ok := ok and len(spans) == len(request.questions) and all(spans):
        segment, ends = np.repeat(np.arange(len(seq_lens)), seq_lens), [0] + [end for _, end in flat]
        ok = all(e0 <= s < e <= len(ids) and segment[s] == segment[e - 1] for e0, (s, e) in zip(ends, flat))
    if not ok:
        raise ValueError(
            f"record {request.id!r}: the strategy's rendering breaks the RenderedRequest contract: positive seq_lens "
            f"summing to the {len(ids)} input_ids in [0, {vocab_size}), and per question non-empty read spans, "
            f"increasing across questions, each inside one segment. Got seq_lens {seq_lens}, read_spans {spans}"
        )


def check_records(dataset: Dataset, columns: SystemOneColumnsConfig, rank: int, world_size: int, source, split) -> None:
    """Parse every ``world_size``-th row from ``rank`` once, so that a malformed record stops the run at startup."""
    names = [n for n in dict.fromkeys([*columns.model_dump().values(), "__index"]) if n in dataset.column_names]
    for batch in dataset.select_columns(names).shard(world_size, rank, contiguous=False).iter(batch_size=1024):
        for values in zip(*batch.values()):
            parse_record(dict(zip(batch, values)), columns, source, split)


class SystemOneSource(HFSource):
    """Rows of a HF dataset of System One records, one sample per record with a labelled question. ``loss_mask`` is
    True at one token per labelled question, so the trainer's token counts count labelled questions."""

    def __init__(self, dataset, strategy, columns, *, name, split, shuffle, seed, seq_len):
        super().__init__(dataset, None, name=name, shuffle=shuffle, seed=seed, seq_len=seq_len)
        self.strategy, self.system_one_columns, self.split = strategy, columns, split
        self.skips, self.skipped = 0, set()

    def _process(self, example: dict) -> Sample | None:
        if (sample := self._render(example)) is not None:
            self.skips, self.skipped = 0, set()
        else:
            self.skips += 1
            self.skipped.add(example["__index"])
        # A data rank reads some rows per pass: shuffled, other rows each pass; unshuffled, the same ones
        if len(self.skipped) == self.size or (not self.shuffle and self.skips > 2 * self.size):
            raise ValueError(f"System One source {self.name!r}: every record this rank reads is skipped")
        return sample

    def _render(self, example: dict) -> Sample | None:
        request, targets = parse_record(example, self.system_one_columns, self.name, self.split)
        if all(target is None for target in targets):
            self.logger.warning(f"Skipping record {request.id!r}: none of its questions has a label")
            return None
        if (rendered := self.strategy.render_request(request, self.seq_len)) is None:
            return None
        check_rendered(rendered, request, self.strategy.config.get_text_config().vocab_size)
        if (num_tokens := len(rendered["input_ids"])) > self.seq_len:
            self.logger.warning(f"Skipping record {request.id!r}: {num_tokens} tokens exceed seq_len {self.seq_len}")
            return None
        loss_mask, questions = np.zeros(num_tokens, dtype=bool), []
        for question, spans, target in zip(request.questions, rendered["read_spans"], targets):
            if target is not None:
                loss_mask[spans[-1][1] - 1] = True
            questions.append({"type": question.type, "options": question.options, "reads": spans, "target": target})
        return {
            "input_ids": np.array(rendered["input_ids"], dtype=np.int64),
            "position_ids": np.concatenate([np.arange(n) for n in rendered["seq_lens"]]),
            "seq_lens": rendered["seq_lens"],
            "loss_mask": loss_mask,
            "target_ids": np.zeros(num_tokens, dtype=np.int64),
            "sample_data": {"len": num_tokens, "questions": questions},
        }
