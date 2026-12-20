import json
import math
from collections import namedtuple
from typing import Any, cast

import numpy as np
from datasets import Dataset

from prime_rl.configs.components.trainer.data import SFTDataConfig
from prime_rl.trainer.data import Sample
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, Question, StructuredDecisionError, parse_questions
from prime_rl.utils.logger import get_logger

ClefRecord = namedtuple("ClefRecord", "id state questions label soft_label")


def _decode(row: dict, column: str) -> Any:
    if not isinstance(text := row.get(column), str):
        raise ValueError(f"column {column!r} must hold JSON text, got {type(text).__name__}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"column {column!r} is not JSON text (a text state is stored as a JSON string): {error}")


def _decode_labels(row: dict, column: str, questions: dict) -> dict:
    if (labels := None if row.get(column) is None else _decode(row, column)) is None:
        return {}
    if not isinstance(labels, dict):
        raise ValueError(f"column {column!r} must hold an object (question id -> label)")
    if unknown := labels.keys() - questions.keys():
        raise ValueError(f"column {column!r} has labels for unknown questions {sorted(unknown)}")
    return labels


def parse_record(row: dict, source: str | None = None, split: str | None = None) -> ClefRecord:
    parts = (source, split, row.get("__index")) if row.get("id") is None else (row["id"],)
    record_id = "/".join(str(part) for part in parts if part is not None)
    try:
        state, questions = _decode(row, "state"), _decode(row, "questions")
        if not isinstance(questions, dict):
            raise ValueError("column 'questions' must hold an object (question id -> question)")
        label, soft_label = _decode_labels(row, "label", questions), _decode_labels(row, "soft_label", questions)
    except (ValueError, RecursionError, OverflowError) as error:
        raise ValueError(f"record {record_id!r}: {error}") from None
    return ClefRecord(record_id, state, questions, label, soft_label)


def _target(q: Question, label: Any, soft_label: Any) -> list[float] | None:
    keys = [str(i) for i in range(len(q.options))] if q.type.name == "score" else [o.name for o in q.options]
    keys = ["true", "false"] if q.type.name == "noul" else keys
    if soft_label is not None:
        if not isinstance(soft_label, dict) or soft_label.keys() != set(keys):
            raise ValueError(f"question {q.id!r}: soft label keys must be {keys}")
        values = [soft_label[key] for key in keys]
        if any(isinstance(p, bool) or not isinstance(p, (int, float)) for p in values):
            raise ValueError(f"question {q.id!r}: soft label values must be numbers")
        # Rounding to two decimals moves each probability by up to 0.005; the 1e-9 absorbs float error at the bound
        total, tolerance = sum(values), max(0.05, 0.005 * len(values))
        if any(not math.isfinite(p) or p < 0 for p in values) or total <= 0 or abs(total - 1) > tolerance + 1e-9:
            raise ValueError(f"question {q.id!r}: soft label must be non-negative and sum to 1 within {tolerance:g}")
        return [p / total for p in values]
    if label is None:
        return None
    if isinstance(label, bool) and q.type.name == "noul":
        label = str(label).lower()
    elif q.type.name == "score" and (type(label) is int or type(label) is float and label.is_integer()):
        label = str(int(label))
    if label not in keys:
        raise ValueError(f"question {q.id!r}: label {label!r} is not one of {keys}")
    return [float(key == label) for key in keys]


def record_targets(record: ClefRecord, questions: list[Question]) -> list[list[float] | None]:
    try:
        return [_target(q, record.label.get(q.id), record.soft_label.get(q.id)) for q in questions]
    except ValueError as error:
        raise ValueError(f"record {record.id!r}: {error}") from None


def check_records(dataset, rank: int, world_size: int, *, source: str, split: str) -> None:
    names = dataset.column_names
    if bad := [column for column in ("instructions", "images", "videos", "audio") if column in names]:
        raise ValueError(f"Clef records cannot have the columns {bad}: Clef-Flash training reads text alone")
    if missing := [column for column in ("state", "questions") if column not in names]:
        raise ValueError(f"Clef records need the columns {missing}, but the dataset has only {names}")
    columns = [c for c in ("id", "state", "questions", "label", "soft_label") if c in names]
    rows = dataset.shard(world_size, rank, contiguous=False).select_columns(columns)
    refused, indices = 0, iter(range(rank, len(dataset), world_size))  # The rows of a non-contiguous shard
    for batch in rows.iter(batch_size=32):
        for values in zip(*batch.values()):
            record = parse_record(dict(zip(batch, values)) | {"__index": next(indices)}, source, split)
            try:
                questions = parse_questions(record.questions, ClefFlashPrompt.limits())
            except StructuredDecisionError:
                refused += 1
            else:
                record_targets(record, questions)
    if refused:
        get_logger().warning(f"{source}/{split}: vLLM refuses {refused} of this rank's {len(rows)} records, skipped")


class ClefFlashSource:
    def __init__(
        self, dataset: Dataset, prompt: ClefFlashPrompt, *, name="train", split=None, shuffle=True, seed=0, seq_len=128
    ):
        self.dataset, self.prompt, self.name, self.split, self.size = dataset, prompt, name, split, len(dataset)
        self.shuffle, self.seed, self.seq_len, self.logger = shuffle, seed, seq_len, get_logger()
        # The draw before the current run of skipped records, None until this instance's first draw
        self.order, self.order_pass, self.last_usable = None, None, None

    def _process(self, row: dict, log: bool = True) -> Sample | None:
        record = parse_record(row, self.name, self.split)

        def skip(reason: str) -> None:
            if log:
                self.logger.warning(f"Skipping record {record.id!r}: {reason}")

        state = self.prompt.render_state(record.state)
        try:
            questions = parse_questions(record.questions, self.prompt.limits())
            targets = record_targets(record, questions)
            if all(target is None for target in targets):
                return skip("none of its questions has a label")
            input_ids, joint_schema, orders = self.prompt.encode(questions, state)
        except StructuredDecisionError as error:
            return skip(f"vLLM refuses it: {error}")
        if (n := len(input_ids)) > self.seq_len:
            return skip(f"its prompt has {n} tokens, more than seq_len ({self.seq_len})")
        if log and n == self.prompt.max_length:
            uncut = len(self.prompt.encode(questions, "")[0]) + len(self.prompt._tokens(state))
            if uncut > n:
                self.logger.warning(f"Record {record.id!r}: its state is cut by {uncut - n} tokens, as vLLM cuts it")
        loss_mask = np.zeros(n, dtype=bool)
        for start, end in joint_schema["question_spans"] + joint_schema["option_spans"]:
            loss_mask[n + start : n + end] = True
        targets = [None if t is None else [t[i] for i in order] for t, order in zip(targets, orders)]
        return {
            "input_ids": np.array(input_ids, dtype=np.int64),
            "position_ids": np.arange(n),
            "seq_lens": [n],
            "loss_mask": loss_mask,
            "target_ids": np.zeros(n, dtype=np.int64),
            "clef": {"id": record.id, "len": n, "joint_schema": joint_schema, "targets": targets},
        }

    def _sample(self, k: int, log: bool = True) -> Sample | None:
        pass_, index = divmod(k, self.size)
        if pass_ != self.order_pass:
            # The seeded permutation of Dataset.shuffle, as HFSource draws it
            self.order = np.random.default_rng(self.seed + pass_).permutation(self.size) if self.shuffle else None
            self.order_pass = pass_
        row = index if self.order is None else int(self.order[index])
        return self._process(cast(dict, self.dataset[row]) | {"__index": row}, log)

    def sample(self, k: int) -> Sample | None:
        """The ``k``-th sample, or None if its record is skipped. Raises once two passes' draws in a row are skipped."""
        if self.last_usable is None:
            self.last_usable = k - 1
        if (sample := self._sample(k)) is not None:
            self.last_usable = k
        elif (run := k - self.last_usable) >= 2 * self.size:
            # Other data ranks read most of the draws since the last usable one: look at them before raising
            draws = range(k - 1, self.last_usable, -1)
            if (usable := next((j for j in draws if self._sample(j, log=False) is not None), None)) is None:
                raise RuntimeError(f"Source {self.name!r} skipped {run} records in a row, twice its {self.size} rows")
            self.last_usable = usable
        return sample


def clef_flash_sources(tokenizer, config: SFTDataConfig, raw_datasets: dict) -> list[ClefFlashSource]:
    prompt, kwargs = ClefFlashPrompt(tokenizer), dict(shuffle=config.shuffle, seed=config.seed, seq_len=config.seq_len)
    return [ClefFlashSource(raw_datasets[s.name], prompt, name=s.name, split=s.split, **kwargs) for s in config.source]
