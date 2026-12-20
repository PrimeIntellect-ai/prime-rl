import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from prime_rl.configs.components.trainer.data import SystemOneColumnsConfig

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
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"column {column!r} is not JSON text (plain text is stored as a JSON string): {error}")


def _decode_labels(row: Mapping, column: str, questions: Mapping) -> Mapping:
    if (labels := None if row.get(column) is None else _decode(row, column)) is None:
        return {}
    if not isinstance(labels, Mapping):
        raise ValueError(f"column {column!r} must hold an object (question id -> label)")
    if unknown := labels.keys() - questions.keys():
        raise ValueError(f"column {column!r} has labels for unknown questions {sorted(unknown)}")
    return labels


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
    """The checked request and each question's target over its options: the soft label, else the hard label one-hot,
    else None. A record without an id is named by its source, split and row index."""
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
