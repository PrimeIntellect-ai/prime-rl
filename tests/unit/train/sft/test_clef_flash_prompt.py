"""Clef-Flash's prompt is vLLM v0.34.0's: the golden prompt of vLLM's own tests, and the installed vLLM's encode."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import AutoTokenizer

from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, StructuredDecisionError, parse_questions

# vLLM's golden joint schema prompt and its request, verbatim
JOINT_SCHEMA_PROMPT = """<|im_start|>system
Read the complete state and schema. Decide every field jointly. Each answer \
must be exactly one of that field's allowed options.<|im_end|>
<|im_start|>user
STATE:
{"customer":{"tier":"gold"},"ticket":"Charged twice"}

SCHEMA FIELDS:

FIELD 1
ID: team
TYPE: choice
INSTRUCTION: Which team?
ALLOWED OPTIONS:
OPTION 1: {"description":"payments","option_id":"billing"}
OPTION 2: {"option_id":"security"}
OPTION 3: {"description":"deliveries","option_id":"shipping"}
END FIELD

FIELD 2
ID: urgent
TYPE: noul
INSTRUCTION: urgent
ALLOWED OPTIONS:
OPTION 1: {"description":"money is moving","option_id":"true"}
OPTION 2: {"description":"The proposition is false or the answer is no.",\
"option_id":"false"}
END FIELD

FIELD 3
ID: tone
TYPE: score
INSTRUCTION: How upset?
ALLOWED OPTIONS:
OPTION 1: {"description":"calm","option_id":"0"}
OPTION 2: {"description":"annoyed","option_id":"1"}
OPTION 3: {"description":"furious","option_id":"2"}
END FIELD

<|im_end|>
<|im_start|>assistant
<think>

</think>

JOINT SCHEMA DECISIONS:"""

JOINT_SCHEMA_REQUEST: dict[str, Any] = dict(
    state={"ticket": "Charged twice", "customer": {"tier": "gold"}},
    questions={
        "team": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {
                "shipping": "deliveries",
                "billing": "payments",
                "security": None,
            },
        },
        "urgent": {"type": "noul", "criteria": {"true": "money is moving"}},
        "tone": {
            "type": "score",
            "instructions": "How upset?",
            "criteria": ["calm", "annoyed", "furious"],
        },
    },
)


@pytest.fixture(scope="module")
def prompt() -> ClefFlashPrompt:
    return ClefFlashPrompt(AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"))


def encode(prompt: ClefFlashPrompt, request: dict) -> tuple[list[int], dict, list[list[int]]]:
    questions = parse_questions(request["questions"], prompt.limits())
    return prompt.encode(questions, prompt.render_state(request["state"]))


def test_renders_vllms_golden_prompt(prompt):
    ids, schema, orders = encode(prompt, JOINT_SCHEMA_REQUEST)
    decode = prompt.tokenizer.decode

    assert decode(ids) == JOINT_SCHEMA_PROMPT
    assert schema["question_types"] == [1, 0, 2]
    assert schema["option_counts"] == [3, 2, 3]
    assert [decode(ids[s:e]) for s, e in schema["question_spans"]] == ["Which team?", "urgent", "How upset?"]
    assert [decode(ids[s:e]) for s, e in schema["option_spans"]][:3] == [
        '{"description":"payments","option_id":"billing"}',
        '{"option_id":"security"}',
        '{"description":"deliveries","option_id":"shipping"}',
    ]
    # Choices sorted by name, noul true then false, score levels in order, as indices into the request's options
    assert orders == [[1, 2, 0], [0, 1], [0, 1, 2]]
    assert all(s < e <= 0 for s, e in schema["question_spans"] + schema["option_spans"])


def test_a_text_state_is_read_as_is(prompt):
    ids, _, _ = encode(prompt, {**JOINT_SCHEMA_REQUEST, "state": "Charged twice"})
    assert "STATE:\nCharged twice\n\nSCHEMA FIELDS:" in prompt.tokenizer.decode(ids)


def test_cuts_the_state_and_refuses_questions_that_do_not_fit(prompt):
    full, schema, _ = encode(prompt, {**JOINT_SCHEMA_REQUEST, "state": "word " * 100})
    cut = ClefFlashPrompt(prompt.tokenizer)
    cut.max_length = len(full) - 50
    ids, cut_schema, _ = encode(cut, {**JOINT_SCHEMA_REQUEST, "state": "word " * 100})
    # The state loses its last 50 tokens and the questions stay at the end
    assert len(ids) == cut.max_length
    assert ids[-200:] == full[-200:]
    assert cut_schema == schema
    cut.max_length = 100
    with pytest.raises(StructuredDecisionError, match="questions take"):
        encode(cut, {**JOINT_SCHEMA_REQUEST, "state": "word"})


def with_question(**question) -> dict:
    return {"state": "s", "questions": {"q": question}}


REFUSED = [
    pytest.param({"state": "s", "questions": {}}, id="no-questions"),
    pytest.param({"state": "s", "questions": {f"q{i}": {"type": "noul"} for i in range(65)}}, id="65-questions"),
    pytest.param(with_question(type="choice", criteria={f"o{i}": None for i in range(27)}), id="27-choices"),
    pytest.param(with_question(type="score", criteria=[str(i) for i in range(11)]), id="11-levels"),
    pytest.param(with_question(type="score", criteria=["only"]), id="1-level"),
    pytest.param(with_question(type="score", criteria=[1, "1"]), id="duplicate-levels"),
    pytest.param(with_question(type="choice", criteria={}), id="no-choices"),
    pytest.param(with_question(type="noul", criteria={"yes": "y"}), id="noul-criteria"),
    pytest.param(with_question(type="rank"), id="unknown-type"),
    pytest.param(with_question(type="noul", instruction="typo"), id="unknown-field"),
    pytest.param({"state": "s", "questions": {"": {"type": "noul"}}}, id="empty-id"),
    pytest.param(with_question(type=1), id="type-not-a-string"),
    pytest.param(with_question(instructions="no type"), id="no-type"),
]


@pytest.mark.parametrize("request_", REFUSED)
def test_refuses_what_vllm_refuses(request_):
    with pytest.raises(StructuredDecisionError):
        parse_questions(request_["questions"], ClefFlashPrompt.limits())


@pytest.fixture(scope="module")
def vllm_strategy(prompt):
    strategies = pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")
    renderer = SimpleNamespace(get_tokenizer=lambda: prompt.tokenizer)
    context = SimpleNamespace(
        online_renderer=SimpleNamespace(renderer=renderer),
        engine_client=SimpleNamespace(model_config=SimpleNamespace(max_model_len=ClefFlashPrompt.MAX_LENGTH)),
    )
    return strategies.ClefFlashStrategy(context)


def vllm_encode(strategy, request: dict) -> tuple[list[int], dict, list[list[int]]]:
    from vllm.entrypoints.generate.structured_decisions.protocol import StructuredDecisionRequest
    from vllm.entrypoints.generate.structured_decisions.serving import parse_questions as vllm_parse_questions

    parsed = StructuredDecisionRequest(**copy.deepcopy(request))
    questions = vllm_parse_questions(parsed, strategy.limits())
    return strategy.encode(questions, strategy.render_state(parsed.state))


ENCODED = [
    pytest.param(JOINT_SCHEMA_REQUEST, id="golden"),
    pytest.param(
        {
            "state": {"Kunde": "Zoë", "nachricht": "Die Zahlung schlägt fehl: 支払いエラー 🙃"},
            "questions": {
                "é": {"type": "choice", "instructions": "Qui gère ça ?", "criteria": {"équipe": "Technik", "ä": None}}
            },
        },
        id="non-ascii",
    ),
    pytest.param(
        {
            "state": "Checkout fails.",
            "questions": {
                "c": {"type": "choice", "instructions": {"ask": "who?"}, "criteria": {"zeta": 1, "alpha": None}},
                "n": {"type": "noul", "instructions": None, "criteria": {"true": None, "false": ["a", 2]}},
                "s": {"type": "score", "instructions": 7, "criteria": [0, 1.5, {"level": "top"}]},
            },
        },
        id="non-str-instructions-and-null-descriptions",
    ),
    pytest.param(
        {"state": {"n": None, "x": [True, 1.0]}, "questions": {"n": {"type": "noul", "criteria": None}}},
        id="null-criteria",
    ),
    pytest.param(
        {
            "state": {"log": " ".join(str(i) for i in range(20000))},
            "questions": {"n": {"type": "noul"}, "s": {"type": "score", "criteria": ["a", "b", "c"]}},
        },
        id="state-longer-than-16384",
    ),
]


@pytest.mark.parametrize("request_", ENCODED)
def test_encodes_what_vllm_encodes(prompt, vllm_strategy, request_):
    expected = vllm_encode(vllm_strategy, request_)
    assert encode(prompt, request_) == expected


def test_the_long_state_is_cut_to_16384(prompt):
    ids, _, _ = encode(prompt, ENCODED[-1].values[0])
    assert len(ids) == ClefFlashPrompt.MAX_LENGTH


@pytest.mark.parametrize("request_", REFUSED)
def test_vllm_refuses_the_same_requests(vllm_strategy, request_):
    from pydantic import ValidationError
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError as VllmError

    # A question that is not an object with a string type fails the server's request schema, also a 400
    with pytest.raises((VllmError, ValidationError)):
        vllm_encode(vllm_strategy, request_)
