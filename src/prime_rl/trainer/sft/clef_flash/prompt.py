"""Clef-Flash's joint schema prompt, as vLLM v0.34.0 parses and renders a structured decision request."""

import json
import string
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


class StructuredDecisionError(ValueError):
    """An invalid request, which vLLM answers with a 400. Training skips its record."""


#: A choice's option labels, A to Z, kept as in vLLM. Clef-Flash's prompt does
#: not show them; they bound a choice to 26 options.
LABELS = tuple(string.ascii_uppercase)


@dataclass(frozen=True)
class Option:
    name: str
    description: str | None = None


@dataclass(frozen=True)
class Question:
    id: str
    type: "QuestionType"
    instructions: str
    options: tuple[Option, ...]
    labels: tuple[str, ...]


class QuestionType(ABC):
    name: ClassVar[str]
    #: The labels of a question's options, in option order.
    label_set: ClassVar[tuple[str, ...]] = LABELS

    @abstractmethod
    def parse_options(self, qid: str, criteria: Any) -> list[Option]: ...


def get_question_type(name: str) -> QuestionType:
    try:
        return QUESTION_TYPES[name]
    except KeyError:
        raise StructuredDecisionError(f"unknown question type {name!r}; supported: {sorted(QUESTION_TYPES)}") from None


def build_question(
    qid: str,
    type_name: str,
    instructions: Any,
    criteria: Any,
    max_options: int,
    labeled: bool = True,
) -> Question:
    if not qid:
        raise StructuredDecisionError("question ids must be non-empty")
    qtype = get_question_type(type_name)
    options = qtype.parse_options(qid, criteria)
    if not options:
        raise StructuredDecisionError(f"question {qid!r}: needs at least one option")
    names = [o.name for o in options]
    if len(set(names)) != len(names):
        raise StructuredDecisionError(f"question {qid!r}: duplicate option names")
    limit = min(max_options, len(qtype.label_set)) if labeled else max_options
    if len(options) > limit:
        raise StructuredDecisionError(f"question {qid!r}: at most {limit} options for this model")
    if not isinstance(instructions, str):
        instructions = "" if instructions is None else str(instructions)
    return Question(
        id=qid,
        type=qtype,
        instructions=instructions,
        options=tuple(options),
        labels=qtype.label_set[: len(options)],
    )


class ChoiceQuestion(QuestionType):
    """Pick one option. ``criteria`` maps each option name to a description,
    or to null."""

    name = "choice"

    def parse_options(self, qid: str, criteria: Any) -> list[Option]:
        if not isinstance(criteria, dict) or not criteria:
            raise StructuredDecisionError(
                f"question {qid!r}: choice criteria must map option names to a description or null"
            )
        return [Option(str(name), None if desc is None else str(desc)) for name, desc in criteria.items()]


class NoulQuestion(QuestionType):
    """Yes or no. ``criteria`` may describe what true and false mean."""

    name = "noul"
    label_set = ("yes", "no")

    def parse_options(self, qid: str, criteria: Any) -> list[Option]:
        if criteria is not None and (not isinstance(criteria, dict) or not criteria.keys() <= {"true", "false"}):
            raise StructuredDecisionError(f"question {qid!r}: noul criteria must be an object with true and false")
        criteria = criteria or {}
        true = criteria.get("true")
        false = criteria.get("false")
        return [
            Option("yes", None if true is None else str(true)),
            Option("no", None if false is None else str(false)),
        ]


class ScoreQuestion(QuestionType):
    """Rate the state on an ordered scale. ``criteria`` is the ordered list of
    level names, from the first to the last level of the scale."""

    name = "score"
    # The levels' labels, 0 to 9, kept as in vLLM; they bound a score to 10 levels.
    label_set = tuple(string.digits)

    def parse_options(self, qid: str, criteria: Any) -> list[Option]:
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise StructuredDecisionError(f"question {qid!r}: score criteria must be an ordered list of levels")
        return [Option(str(level)) for level in criteria]


QUESTION_TYPES: dict[str, QuestionType] = {cls.name: cls() for cls in (ChoiceQuestion, NoulQuestion, ScoreQuestion)}


@dataclass(frozen=True)
class DecisionLimits:
    max_questions: int
    max_options: int
    #: Kept as in vLLM; always True for Clef-Flash, so a question has at most
    #: as many options as its type has labels.
    labeled: bool = True


QUESTION_FIELDS = {"type", "instructions", "criteria"}


def parse_questions(questions: dict[str, Any], limits: DecisionLimits) -> list[Question]:
    """The request's questions from its decoded ``questions`` object, in order."""
    if not questions:
        raise StructuredDecisionError("questions: needs at least one question")
    if len(questions) > limits.max_questions:
        raise StructuredDecisionError(f"questions: at most {limits.max_questions} for this model")
    parsed = []
    for qid, spec in questions.items():
        # What the server's request schema refuses before parsing: a question that is not an object with a string type
        if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
            raise StructuredDecisionError(f"question {qid!r}: must be an object with a string type")
        if extra := [field for field in spec if field not in QUESTION_FIELDS]:
            raise StructuredDecisionError(f"question {qid!r}: unknown field(s) {sorted(extra)}")
        parsed.append(
            build_question(
                qid,
                spec["type"],
                spec.get("instructions", ""),
                spec.get("criteria"),
                limits.max_options,
                labeled=limits.labeled,
            )
        )
    return parsed


class ClefFlashPrompt:
    """The whole request as one prompt: the system prompt, the images if there are any, the state, then every question
    with its options, as the model was trained to read them. Each piece is tokenized on its own, so the spans of the
    questions and the options are known; they count from the prompt's end, so they hold after the images expand."""

    SYSTEM_PROMPT = (
        "Read the complete state and schema. Decide every field jointly. Each "
        "answer must be exactly one of that field's allowed options."
    )
    #: The bound on a prompt, in tokens, of a server that reads at least this many.
    MAX_LENGTH = 16384
    TYPE_IDS = {"noul": 0, "choice": 1, "score": 2}
    NOUL_CRITERIA = {
        "true": "The proposition is true or the answer is yes.",
        "false": "The proposition is false or the answer is no.",
    }

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.max_length = self.MAX_LENGTH
        self.prefix = self._tokens(f"<|im_start|>system\n{self.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n")
        self.suffix = self._tokens(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
        )

    @staticmethod
    def limits() -> DecisionLimits:
        return DecisionLimits(max_questions=64, max_options=len(LABELS))

    def render_state(self, state: Any) -> str:
        return self._render(state)

    @staticmethod
    def _render(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

    def _tokens(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _options(self, q: Question) -> list[tuple[int, str, Any]]:
        """Each option's index in ``q.options``, id and description, in the
        model's order: choices sorted by name, noul true then false, score
        levels by index."""
        if q.type.name == "noul":
            return [
                (
                    i,
                    key,
                    self.NOUL_CRITERIA[key] if o.description is None else o.description,
                )
                for i, (key, o) in enumerate(zip(("true", "false"), q.options))
            ]
        if q.type.name == "choice":
            return sorted(
                ((i, o.name, o.description) for i, o in enumerate(q.options)),
                key=lambda option: option[1],
            )
        if q.type.name == "score":
            return [(i, str(i), o.name) for i, o in enumerate(q.options)]
        raise StructuredDecisionError(f"question {q.id!r}: this model does not answer {q.type.name!r} questions")

    def encode(
        self, questions: list[Question], state: str, prefix: list[int] | None = None
    ) -> tuple[list[int], dict[str, list[Any]], list[list[int]]]:
        """The prompt, the schema for the head, and each question's option
        indices in the order of the output. ``prefix`` is what precedes the
        state: the system prompt, and the images if there are any."""
        prefix = self.prefix if prefix is None else prefix
        schema_ids = self._tokens("\n\nSCHEMA FIELDS:\n")
        question_spans, option_spans, orders = [], [], []
        for n, q in enumerate(questions, start=1):
            schema_ids += self._tokens(f"\nFIELD {n}\nID: {q.id}\nTYPE: {q.type.name}\nINSTRUCTION: ")
            start = len(schema_ids)
            schema_ids += self._tokens(q.instructions or q.id)
            question_spans.append([start, len(schema_ids)])
            schema_ids += self._tokens("\nALLOWED OPTIONS:\n")
            options = self._options(q)
            for m, (_, option_id, description) in enumerate(options, start=1):
                schema_ids += self._tokens(f"OPTION {m}: ")
                start = len(schema_ids)
                semantics = {"option_id": option_id}
                if description is not None:
                    semantics["description"] = description
                schema_ids += self._tokens(self._render(semantics))
                option_spans.append([start, len(schema_ids)])
                schema_ids += self._tokens("\n")
            schema_ids += self._tokens("END FIELD\n")
            orders.append([i for i, _, _ in options])

        fixed = len(prefix) + len(schema_ids) + len(self.suffix)
        if fixed > self.max_length:
            raise StructuredDecisionError(
                f"the questions take {fixed} tokens, more than the {self.max_length} this model reads"
            )
        state_ids = self._tokens(state)[: self.max_length - fixed]
        prompt = prefix + state_ids + schema_ids + self.suffix
        # The schema ends len(self.suffix) tokens before the prompt does.
        end = len(schema_ids) + len(self.suffix)
        schema: dict[str, list[Any]] = {
            "question_types": [self.TYPE_IDS[q.type.name] for q in questions],
            "question_spans": [[s - end, e - end] for s, e in question_spans],
            "option_spans": [[s - end, e - end] for s, e in option_spans],
            "option_counts": [len(order) for order in orders],
        }
        return prompt, schema, orders
