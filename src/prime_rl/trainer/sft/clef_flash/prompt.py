# Mixes code copied and ported from vLLM v0.34.0 (Apache-2.0, Copyright contributors to the vLLM project) with
# code written for this PR. Copied code sits between "# --- Begin vLLM v0.34.0 copy" and "# --- End vLLM copy ---",
# ported code between "# --- Begin port of vLLM v0.34.0" and "# --- End port ---"; each marker gives the source
# lines. Everything outside the markers is written for this PR. Sources:
#   vllm/entrypoints/openai/decisions/question_types.py (question types)
#   vllm/entrypoints/openai/decisions/strategies.py (DecisionLimits, JointSchemaStrategy, ClefFlashStrategy)
#   vllm/entrypoints/generate/structured_decisions/serving.py (parse_questions)
#   vllm/entrypoints/generate/structured_decisions/protocol.py (QuestionSpec)
# Inside the copies, lines are rewrapped to this repo's 120 columns and adjacent string literals joined. A "# vLLM:"
# or "# Changed from vLLM:" comment on a line of its own applies to the line or the code below it.
"""Clef-Flash's joint schema prompt, as vLLM v0.34.0 parses and renders a structured decision request."""

import json
import string
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar


# --- Begin vLLM v0.34.0 copy: vllm/entrypoints/openai/decisions/question_types.py:17-248
# (StructuredDecisionError through ScoreQuestion), unchanged except where marked ---
class StructuredDecisionError(ValueError):
    # vLLM: """An invalid request. Returned as a 400."""
    """An invalid request, which vLLM answers with a 400. Training skips its record."""


# Changed from vLLM: LABELS' comment (lines 21-22), on label reads, is left out.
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

    # Changed from vLLM: reply_instruction (line 45) is left out.

    @abstractmethod
    def parse_options(self, qid: str, criteria: Any) -> list[Option]: ...

    # Changed from vLLM: answer, reply_line, body and prompt (lines 50-79), which serve label reads, are left out.


# Changed from vLLM: QUESTION_TYPES = {} and register_question_type (lines 82-89) are left out; QUESTION_TYPES is
# built below the question types instead.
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


# Changed from vLLM: argmax and label_softmax (lines 134-143), for label reads, are left out.
# vLLM: @register_question_type
# Changed from vLLM: answer (lines 164-175), for label reads, is left out.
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


# vLLM: @register_question_type
# Changed from vLLM: reply_instruction (line 184), reply_line and answer (lines 201-216), for label reads, are left out.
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


# vLLM: @register_question_type
# Changed from vLLM: the comment on label_set (line 225), reply_instruction (line 227) and answer (lines 236-248), for
# label reads, are left out.
class ScoreQuestion(QuestionType):
    """Rate the state on an ordered scale. ``criteria`` is the ordered list of
    level names, from the first to the last level of the scale."""

    name = "score"
    label_set = tuple(string.digits)

    def parse_options(self, qid: str, criteria: Any) -> list[Option]:
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise StructuredDecisionError(f"question {qid!r}: score criteria must be an ordered list of levels")
        return [Option(str(level)) for level in criteria]


# Changed from vLLM: vLLM declares QUESTION_TYPES: dict[str, QuestionType] = {} (line 82) and fills it in this order
# with the @register_question_type decorator (lines 85-89) on each class.
QUESTION_TYPES: dict[str, QuestionType] = {cls.name: cls() for cls in (ChoiceQuestion, NoulQuestion, ScoreQuestion)}
# --- End vLLM copy ---


# --- Begin vLLM v0.34.0 copy: vllm/entrypoints/openai/decisions/strategies.py:83-89 (DecisionLimits),
# unchanged except where marked ---
@dataclass(frozen=True)
class DecisionLimits:
    max_questions: int
    max_options: int
    # Changed from vLLM: the comment on labeled (lines 87-88) is left out.
    labeled: bool = True


# --- End vLLM copy ---


# --- Begin port of vLLM v0.34.0 vllm/entrypoints/generate/structured_decisions/serving.py:27-53 (parse_questions)
# and vllm/entrypoints/generate/structured_decisions/protocol.py:15-18 (QuestionSpec): it takes the questions as a
# dict rather than a validated StructuredDecisionRequest, so it checks by hand what QuestionSpec checks (an object
# with a string type; instructions default to "" and criteria to None) and raises StructuredDecisionError where
# vLLM's pydantic validation raises a ValidationError; vLLM's refusal of other fields (spec.model_extra, lines 39-42)
# becomes a check against QUESTION_FIELDS ---
QUESTION_FIELDS = {"type", "instructions", "criteria"}


def parse_questions(questions: dict[str, Any], limits: DecisionLimits) -> list[Question]:
    if not questions:
        raise StructuredDecisionError("questions: needs at least one question")
    if len(questions) > limits.max_questions:
        raise StructuredDecisionError(f"questions: at most {limits.max_questions} for this model")
    parsed = []
    for qid, spec in questions.items():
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


# --- End port ---


# --- Begin vLLM v0.34.0 copy: vllm/entrypoints/openai/decisions/strategies.py:841-1068 (JointSchemaStrategy) and :1142
# (ClefFlashStrategy.MAX_LENGTH), unchanged except where marked; text only, so the media handling is left out ---
# vLLM: class JointSchemaStrategy(ReadStrategy), read by Clef-Flash as its subclass ClefFlashStrategy (lines 1138-1190)
# Changed from vLLM: read (lines 1070-1135), and ClefFlashStrategy's docstring, modalities, PLACEHOLDERS and
# _render_media (lines 1139-1141 and 1143-1190), are left out.
class ClefFlashPrompt:
    # Changed from vLLM: the docstring (lines 842-849), task and modalities (lines 851-852) are left out.
    SYSTEM_PROMPT = (
        "Read the complete state and schema. Decide every field jointly. Each "
        "answer must be exactly one of that field's allowed options."
    )
    # vLLM: MAX_LENGTH = 64000 in JointSchemaStrategy, after a #: comment (lines 858-859); 16384 is
    # ClefFlashStrategy's (line 1142)
    MAX_LENGTH = 16384
    TYPE_IDS = {"noul": 0, "choice": 1, "score": 2}
    NOUL_CRITERIA = {
        "true": "The proposition is true or the answer is yes.",
        "false": "The proposition is false or the answer is no.",
    }
    # Changed from vLLM: PLACEHOLDERS, IMAGE_SIZE and VIDEO_FPS (lines 865-873), for media, are left out.

    # vLLM: def __init__(self, context: ReadContext):, followed by super().__init__(context)
    def __init__(self, tokenizer):
        # vLLM: self.tokenizer = context.online_renderer.renderer.get_tokenizer()
        self.tokenizer = tokenizer
        # vLLM: self.max_length = min(self.MAX_LENGTH, context.engine_client.model_config.max_model_len)
        self.max_length = self.MAX_LENGTH
        self.prefix = self._tokens(f"<|im_start|>system\n{self.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n")
        self.suffix = self._tokens(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
        )

    # vLLM: def limits(self) -> DecisionLimits:, an instance method
    @staticmethod
    def limits() -> DecisionLimits:
        return DecisionLimits(max_questions=64, max_options=len(LABELS))

    def render_state(self, state: Any) -> str:
        return self._render(state)

    # Changed from vLLM: num_requests (lines 896-897) is left out.

    @staticmethod
    def _render(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

    def _tokens(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    # Changed from vLLM: _fetch, _soundtrack and _render_media (lines 910-996), for media, are left out.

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

    # vLLM: def encode(self, questions: list[Question], state: str, prefix: list[int] | None = None), where prefix is
    # what precedes the state: the system prompt, and the media if there are any
    def encode(self, questions: list[Question], state: str) -> tuple[list[int], dict[str, list[Any]], list[list[int]]]:
        # Changed from vLLM: the docstring says "head" for "pooler", and its sentence on ``prefix`` is left out.
        """The prompt, the schema for the head, and each question's option
        indices in the order of the output."""
        # Changed from vLLM: prefix = self.prefix if prefix is None else prefix (line 1028) is left out.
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

        # vLLM: fixed = len(prefix) + len(schema_ids) + len(self.suffix)
        fixed = len(self.prefix) + len(schema_ids) + len(self.suffix)
        if fixed > self.max_length:
            raise StructuredDecisionError(
                f"the questions take {fixed} tokens, more than the {self.max_length} this model reads"
            )
        state_ids = self._tokens(state)[: self.max_length - fixed]
        # vLLM: prompt = prefix + state_ids + schema_ids + self.suffix
        prompt = self.prefix + state_ids + schema_ids + self.suffix
        # The schema ends len(self.suffix) tokens before the prompt does.
        end = len(schema_ids) + len(self.suffix)
        schema: dict[str, list[Any]] = {
            "question_types": [self.TYPE_IDS[q.type.name] for q in questions],
            "question_spans": [[s - end, e - end] for s, e in question_spans],
            "option_spans": [[s - end, e - end] for s, e in option_spans],
            "option_counts": [len(order) for order in orders],
        }
        return prompt, schema, orders


# --- End vLLM copy ---
