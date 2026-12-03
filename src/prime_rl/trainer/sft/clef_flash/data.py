"""Clef records: one structured decision request with its labels per row, rendered as vLLM renders the request."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from datasets import Dataset

from prime_rl.configs.sft import SFTDataConfig
from prime_rl.trainer.data import Sample
from prime_rl.trainer.sft.clef_flash.images import check_image_token, has_stray_image_token, render_images
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, Question, StructuredDecisionError, parse_questions
from prime_rl.trainer.sft.data import SFTDataset, load_sft_dataset
from prime_rl.utils.logger import get_logger

COLUMNS = ("id", "state", "questions", "label", "soft_label", "images")
# Request fields Clef-Flash refuses, or that training does not support
REFUSED_COLUMNS = {
    "instructions": "Clef-Flash reads a fixed prompt, so it takes no instructions",
    "videos": "training on videos is not supported",
    "audio": "Clef-Flash takes no audio",
}


@dataclass(frozen=True)
class ClefRecord:
    """A row's request, decoded but not yet checked as vLLM checks it, and its labels by question id."""

    id: str
    state: Any
    questions: dict[str, Any]
    images: list[str]
    label: dict[str, Any]
    soft_label: dict[str, Any]


def _decode(row: Mapping, column: str) -> Any:
    text = row.get(column)
    if not isinstance(text, str):
        raise ValueError(f"column {column!r} must hold JSON text, got {type(text).__name__}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"column {column!r} is not JSON text (a text state is stored as a JSON string): {error}")


def _decode_labels(row: Mapping, column: str, questions: dict) -> dict:
    """A label column as question id -> label. An absent column and a null both mean no labels."""
    labels = None if row.get(column) is None else _decode(row, column)
    if labels is None:
        return {}
    if not isinstance(labels, dict):
        raise ValueError(f"column {column!r} must hold an object (question id -> label)")
    if unknown := labels.keys() - questions.keys():
        raise ValueError(f"column {column!r} has labels for unknown questions {sorted(unknown)}")
    return labels


def _decode_images(row: Mapping) -> list[str]:
    """The images as base64 data URLs, not decoded here. An absent column and a null both mean no images."""
    images = None if row.get("images") is None else _decode(row, "images")
    if images is None:
        return []
    if not isinstance(images, list) or not all(
        isinstance(url, str) and url.startswith("data:image/") and ";base64," in url for url in images
    ):
        raise ValueError("column 'images' must hold a list of base64 data URLs (data:image/...;base64,...)")
    return images


def parse_record(row: Mapping, source: str | None = None, split: str | None = None) -> ClefRecord:
    """A row's record. A malformed row raises, naming the record: its ``id``, else its source, split and row index."""
    record_id = row.get("id")
    if record_id is None:
        record_id = "/".join(str(part) for part in (source, split, row.get("__index")) if part is not None)
    record_id = str(record_id)
    try:
        state = _decode(row, "state")
        questions = _decode(row, "questions")
        if not isinstance(questions, dict):
            raise ValueError("column 'questions' must hold an object (question id -> question)")
        label = _decode_labels(row, "label", questions)
        soft_label = _decode_labels(row, "soft_label", questions)
        images = _decode_images(row)
    # Deeply nested JSON raises RecursionError, a number too large for a float OverflowError
    except (ValueError, RecursionError, OverflowError) as error:
        raise ValueError(f"record {record_id!r}: {error}") from None
    return ClefRecord(record_id, state, questions, images, label, soft_label)


def _option_keys(question: Question) -> list[str]:
    """The keys of a soft label, in ``question.options`` order."""
    if question.type.name == "noul":
        return ["true", "false"]
    if question.type.name == "score":
        return [str(level) for level in range(len(question.options))]
    return [option.name for option in question.options]


def _hard_label(question: Question, label: Any) -> list[float]:
    """True/false for noul, an option name for choice or a level index for score, one-hot over the options."""
    if question.type.name == "noul" and isinstance(label, bool):
        label = "true" if label else "false"
    # pandas writes a whole level as a float in a column with nulls
    if question.type.name == "score" and isinstance(label, float) and label.is_integer():
        label = int(label)
    if question.type.name == "score" and isinstance(label, int) and not isinstance(label, bool):
        label = str(label)
    keys = _option_keys(question)
    if not isinstance(label, str) or label not in keys:
        raise ValueError(f"question {question.id!r}: label {label!r} is not one of {keys}")
    return [float(key == label) for key in keys]


def _soft_label(question: Question, soft_label: Any) -> list[float]:
    where, keys = f"question {question.id!r}", _option_keys(question)
    if not isinstance(soft_label, dict) or soft_label.keys() != set(keys):
        raise ValueError(f"{where}: soft label keys must be {keys}")
    values = [soft_label[key] for key in keys]
    if any(isinstance(p, bool) or not isinstance(p, (int, float)) for p in values):
        raise ValueError(f"{where}: soft label values must be numbers")
    # Rounding to two decimals moves each probability by up to 0.005; the 1e-9 absorbs float error at the bound
    total, tolerance = sum(values), max(0.05, 0.005 * len(values))
    if any(not math.isfinite(p) or p < 0 for p in values) or total <= 0 or abs(total - 1) > tolerance + 1e-9:
        raise ValueError(
            f"{where}: the soft label must be a distribution (non-negative probabilities that sum to 1 within "
            f"{tolerance:g})"
        )
    return [p / total for p in values]


def request_targets(question: Question, label: Any, soft_label: Any) -> list[float] | None:
    """The question's target in ``question.options`` order: the soft label if given, else the hard label one-hot, else
    None (the question is not trained)."""
    if soft_label is not None:
        return _soft_label(question, soft_label)
    if label is not None:
        return _hard_label(question, label)
    return None


def record_targets(record: ClefRecord, questions: list[Question]) -> list[list[float] | None]:
    """Every question's target, raising on a bad label, naming the record."""
    try:
        return [request_targets(q, record.label.get(q.id), record.soft_label.get(q.id)) for q in questions]
    except ValueError as error:
        raise ValueError(f"record {record.id!r}: {error}") from None


def check_images(record: ClefRecord, images: bool) -> None:
    if record.images and not images:
        raise ValueError(f"record {record.id!r} has images, which need [model.vlm]")


def check_columns(dataset: Dataset) -> None:
    names = dataset.column_names
    for column, reason in REFUSED_COLUMNS.items():
        if column in names:
            raise ValueError(f"Clef records cannot have a {column!r} column: {reason}")
    if missing := [column for column in ("state", "questions") if column not in names]:
        raise ValueError(f"Clef records need the columns {missing}, but the dataset has only {names}")


def check_records(dataset, rank: int, world_size: int, *, source: str, split: str, images: bool) -> None:
    """Parse this rank's share of the rows and their labels, raising on the first malformed row."""
    check_columns(dataset)
    rows = dataset.shard(world_size, rank, contiguous=False)
    rows = rows.select_columns([name for name in (*COLUMNS, "__index") if name in rows.column_names])
    refused = 0
    # A few rows at a time, as a row may hold images
    for batch in rows.iter(batch_size=32):
        for values in zip(*batch.values()):
            record = parse_record(dict(zip(batch, values)), source, split)
            check_images(record, images)
            try:
                questions = parse_questions(record.questions, ClefFlashPrompt.limits())
            except StructuredDecisionError:
                refused += 1
                continue
            record_targets(record, questions)
    if refused:
        get_logger().warning(
            f"Source {source!r}, split {split!r}: {refused} of this rank's {len(rows)} records are requests vLLM "
            "refuses, and are skipped"
        )


class ClefFlashSource:
    """Rows of a HF dataset of Clef records, one sample per record with a labelled question. The ``k``-th sample is
    row ``k % size`` of pass ``k // size``, each pass in its own seeded order. ``processor`` renders images, with
    ``[model.vlm]`` only."""

    def __init__(
        self,
        dataset: Dataset,
        prompt: ClefFlashPrompt,
        *,
        name: str = "train",
        split: str | None = None,
        shuffle: bool = True,
        seed: int = 0,
        seq_len: int = 128,
        processor=None,
        image_token_id: int | None = None,
    ):
        check_columns(dataset)
        if processor is not None:
            check_image_token(prompt, image_token_id)
        self.logger = get_logger()
        self.name = name
        self.split = split
        self.dataset = dataset
        self.size = len(dataset)
        self.prompt = prompt
        self.shuffle = shuffle
        self.seed = seed
        self.seq_len = seq_len
        self.processor = processor
        self.image_token_id = image_token_id
        self.order, self.order_pass = self.dataset, None
        # The draw before the current run of skipped records, None until this instance's first draw
        self.last_usable: int | None = None

    def _process(self, row: dict, log: bool = True) -> Sample | None:
        record = parse_record(row, self.name, self.split)
        check_images(record, self.processor is not None)

        def skip(reason: str) -> None:
            if log:
                self.logger.warning(f"Skipping record {record.id!r}: {reason}")

        try:
            questions = parse_questions(record.questions, self.prompt.limits())
        except StructuredDecisionError as error:
            return skip(f"vLLM refuses it: {error}")
        targets = record_targets(record, questions)
        if all(target is None for target in targets):
            return skip("none of its questions has a label")

        state = self.prompt.render_state(record.state)
        mm_kwargs, mm_token_type_ids = None, None
        try:
            if record.images:
                prefix, mm_kwargs, mm_token_type_ids = render_images(
                    self.prompt, record.images, self.processor, self.image_token_id
                )
            else:
                prefix = self.prompt.prefix
            input_ids, joint_schema, orders = self.prompt.encode(questions, state, prefix)
        except StructuredDecisionError as error:
            return skip(f"vLLM refuses it: {error}")
        num_tokens = len(input_ids)
        if num_tokens > self.seq_len:
            return skip(f"its prompt has {num_tokens} tokens, more than seq_len ({self.seq_len})")
        if self.processor is not None and has_stray_image_token(
            input_ids, self.image_token_id, sum(mm_token_type_ids or [])
        ):
            return skip("its text holds the model's image token")
        if log and num_tokens == self.prompt.max_length:
            # The state's tokens without the cut, as the prompt with an empty state has the rest
            uncut = len(self.prompt.encode(questions, "", prefix)[0]) + len(self.prompt._tokens(state))
            if uncut > num_tokens:
                self.logger.warning(
                    f"Record {record.id!r}: the last {uncut - num_tokens} tokens of its state are cut to fit "
                    f"{self.prompt.max_length}, as vLLM cuts them"
                )

        loss_mask = np.zeros(num_tokens, dtype=bool)
        for start, end in joint_schema["question_spans"] + joint_schema["option_spans"]:
            loss_mask[num_tokens + start : num_tokens + end] = True
        if mm_token_type_ids is not None:
            mm_token_type_ids = np.array(mm_token_type_ids + [0] * (num_tokens - len(prefix)), dtype=np.int64)
        return {
            "input_ids": np.array(input_ids, dtype=np.int64),
            "position_ids": np.arange(num_tokens),
            "seq_lens": [num_tokens],
            "loss_mask": loss_mask,
            "target_ids": np.zeros(num_tokens, dtype=np.int64),
            "mm_kwargs": mm_kwargs,
            "mm_token_type_ids": mm_token_type_ids,
            "clef": {
                "id": record.id,
                "len": num_tokens,
                "joint_schema": joint_schema,
                # Permuted from the request's option order into the head's
                "targets": [
                    None if target is None else [target[i] for i in order] for target, order in zip(targets, orders)
                ],
            },
        }

    def _sample(self, k: int, log: bool = True) -> Sample | None:
        pass_, index = divmod(k, self.size)
        if pass_ != self.order_pass:
            self.order = self.dataset.shuffle(seed=self.seed + pass_) if self.shuffle else self.dataset
            self.order_pass = pass_
        return self._process(cast(dict, self.order[index]), log)

    def sample(self, k: int) -> Sample | None:
        """The ``k``-th sample, or None if its record is skipped. Raises if the draws up to ``k`` since the last usable
        record (counted from this instance's first draw) are twice the rows."""
        if self.last_usable is None:
            self.last_usable = k - 1
        sample = self._sample(k)
        if sample is not None:
            self.last_usable = k
            return sample
        # Across a reshuffle, two usable rows can be almost two passes apart
        if k - self.last_usable >= 2 * self.size:
            # Other data ranks read most of the draws between: look at them before raising
            others = range(k - 1, self.last_usable, -1)
            usable = next((j for j in others if self._sample(j, log=False) is not None), None)
            if usable is None:
                raise RuntimeError(
                    f"Source {self.name!r} skipped {k - self.last_usable} records in a row, twice its {self.size} "
                    "rows: every record it reads is skipped"
                )
            self.last_usable = usable
        return None


def setup_clef_flash_dataset(
    tokenizer,
    config: SFTDataConfig,
    *,
    dp_rank,
    dp_size,
    max_epochs=None,
    raw_datasets=None,
    processor=None,
    images: bool = False,
    image_token_id: int | None = None,
) -> SFTDataset:
    """The SFT dataset of Clef records. With ``images`` (``[model.vlm]``), records' images are rendered by
    ``processor``, with the model's ``image_token_id``."""
    if raw_datasets is None:
        raw_datasets = load_sft_dataset(config)
    prompt = ClefFlashPrompt(tokenizer)
    sources = [
        ClefFlashSource(
            raw_datasets[source.name],
            prompt,
            name=source.name,
            split=source.split,
            shuffle=config.shuffle,
            seed=config.seed,
            seq_len=config.seq_len,
            processor=processor if images else None,
            image_token_id=image_token_id if images else None,
        )
        for source in config.source
    ]
    weights = [source.weight for source in config.source]
    return SFTDataset(
        sources,
        weights=None if None in weights else weights,
        max_epochs=max_epochs,
        dp_rank=dp_rank,
        dp_size=dp_size,
    )
