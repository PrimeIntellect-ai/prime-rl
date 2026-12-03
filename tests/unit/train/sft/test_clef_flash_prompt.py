# Written for this PR, except the golden prompt and request copied from vLLM v0.34.0 (Apache-2.0, Copyright
# contributors to the vLLM project), between "# --- Begin vLLM v0.34.0 copy" and "# --- End vLLM copy ---", and two
# test bodies ported from it, each between "# --- Begin port of vLLM v0.34.0" and "# --- End port ---". Each marker
# gives the source lines and what differs.
import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import AutoTokenizer

from prime_rl.configs.system_one import SystemOneColumnsConfig
from prime_rl.trainer.sft.clef_flash import strategy as clef_flash_strategy
from prime_rl.trainer.sft.clef_flash.prompt import (
    ClefFlashPrompt,
    StructuredDecisionError,
    build_question,
    parse_questions,
)
from prime_rl.trainer.sft.clef_flash.strategy import ClefFlashStrategy, head_order
from prime_rl.trainer.sft.system_one.data import PackedQuestion, check_rendered, parse_record

# vLLM's golden joint schema prompt and its request
# --- Begin vLLM v0.34.0 copy: tests/entrypoints/generate/structured_decisions/test_strategies.py:523-589
# (JOINT_SCHEMA_PROMPT, JOINT_SCHEMA_REQUEST), unchanged ---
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
# --- End vLLM copy ---


@pytest.fixture(scope="module")
def prompt() -> ClefFlashPrompt:
    return ClefFlashPrompt(AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"))


def encode(prompt: ClefFlashPrompt, request: dict) -> tuple[list[int], dict, list[list[int]]]:
    questions = parse_questions(request["questions"], prompt.limits())
    return prompt.encode(questions, prompt.render_state(request["state"]))


def test_renders_vllms_golden_prompt(prompt):
    # --- Begin port of vLLM v0.34.0 tests/entrypoints/generate/structured_decisions/test_strategies.py:624 and 628-634
    # (test_joint_schema_reads_every_question_at_once): the prompt and schema come from ClefFlashPrompt.encode rather
    # than from the mocked engine's encode call, and the asserts are joined ---
    ids, schema, orders = encode(prompt, JOINT_SCHEMA_REQUEST)
    decode = prompt.tokenizer.decode
    assert decode(ids) == JOINT_SCHEMA_PROMPT
    assert schema["question_types"] == [1, 0, 2] and schema["option_counts"] == [3, 2, 3]
    assert [decode(ids[s:e]) for s, e in schema["question_spans"]] == ["Which team?", "urgent", "How upset?"]
    # --- End port ---
    assert [decode(ids[s:e]) for s, e in schema["option_spans"]][:3] == [
        '{"description":"payments","option_id":"billing"}',
        '{"option_id":"security"}',
        '{"description":"deliveries","option_id":"shipping"}',
    ]
    # Choices sorted by name, noul true then false, score levels in order, as indices into the request's options
    assert orders == [[1, 2, 0], [0, 1], [0, 1, 2]]
    assert all(s < e <= 0 for s, e in schema["question_spans"] + schema["option_spans"])
    # A text state is read as is
    ids, _, _ = encode(prompt, {**JOINT_SCHEMA_REQUEST, "state": "Charged twice"})
    assert "STATE:\nCharged twice\n\nSCHEMA FIELDS:" in decode(ids)


def test_cuts_the_state_and_refuses_questions_that_do_not_fit(prompt):
    # --- Begin port of vLLM v0.34.0 tests/entrypoints/generate/structured_decisions/test_strategies.py:661-675
    # (test_joint_schema_truncates_the_state): the state "word " * 100 goes in the request rather than straight to
    # encode; the shorter max_length is set on a second ClefFlashPrompt rather than on the strategy under test; the
    # three asserts are joined and their comment reworded ---
    full, schema, _ = encode(prompt, {**JOINT_SCHEMA_REQUEST, "state": "word " * 100})
    cut = ClefFlashPrompt(prompt.tokenizer)
    cut.max_length = len(full) - 50
    ids, cut_schema, _ = encode(cut, {**JOINT_SCHEMA_REQUEST, "state": "word " * 100})
    # The state loses its last 50 tokens and the questions stay at the end
    assert len(ids) == cut.max_length and ids[-200:] == full[-200:] and cut_schema == schema
    cut.max_length = 100
    with pytest.raises(StructuredDecisionError, match="questions take"):
        encode(cut, {**JOINT_SCHEMA_REQUEST, "state": "word"})
    # --- End port ---
    assert len(encode(prompt, ENCODED[-1].values[0])[0]) == ClefFlashPrompt.MAX_LENGTH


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


@pytest.fixture(scope="module")
def vllm_strategy(prompt):
    strategies = pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")
    renderer = SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: prompt.tokenizer))
    engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=ClefFlashPrompt.MAX_LENGTH))
    return strategies.ClefFlashStrategy(SimpleNamespace(online_renderer=renderer, engine_client=engine))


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
    assert encode(prompt, request_) == vllm_encode(vllm_strategy, request_)


@pytest.mark.parametrize("request_", REFUSED)
def test_refuses_what_vllm_refuses(request, request_):
    with pytest.raises(StructuredDecisionError):
        parse_questions(request_["questions"], ClefFlashPrompt.limits())
    vllm_strategy = request.getfixturevalue("vllm_strategy")
    from pydantic import ValidationError
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError as VllmError

    # A question that is not an object with a string type fails the server's request schema, also a 400
    with pytest.raises((VllmError, ValidationError)):
        vllm_encode(vllm_strategy, request_)


def parsed(request: dict):
    row = {"id": "r", "state": json.dumps(request["state"]), "questions": json.dumps(request["questions"])}
    return parse_record(row, SystemOneColumnsConfig())[0]


@pytest.fixture
def warnings(monkeypatch) -> list[str]:
    warnings = []
    monkeypatch.setattr(clef_flash_strategy, "get_logger", lambda: SimpleNamespace(warning=warnings.append))
    return warnings


@pytest.mark.parametrize("request_", ENCODED)
def test_strategy_renders_the_prompt(prompt, warnings, request_):
    ids, schema, _ = encode(prompt, request_)
    request = parsed(request_)
    rendered = ClefFlashStrategy(prompt.tokenizer, None).render_request(request, max_tokens=len(ids))
    options = iter(schema["option_spans"])
    spans = [
        [q, *[next(options) for _ in range(count)]]
        for q, count in zip(schema["question_spans"], schema["option_counts"])
    ]
    assert rendered == {
        "input_ids": ids,
        "seq_lens": [len(ids)],
        "read_spans": [[(len(ids) + s, len(ids) + e) for s, e in question] for question in spans],
    }
    check_rendered(rendered, request, len(prompt.tokenizer))
    # Only the long state is cut
    assert len(warnings) == (len(ids) == ClefFlashPrompt.MAX_LENGTH)


def test_strategy_skips_what_vllm_refuses(prompt, warnings):
    strategy = ClefFlashStrategy(prompt.tokenizer, None)
    for request_ in REFUSED:
        if request_.id in ("65-questions", "27-choices", "11-levels"):  # System One's records allow them
            assert strategy.render_request(parsed(request_.values[0]), max_tokens=65536) is None
    assert warnings == [
        "Skipping record 'r': vLLM refuses it: questions: at most 64 for this model",
        "Skipping record 'r': vLLM refuses it: question 'q': at most 26 options for this model",
        "Skipping record 'r': vLLM refuses it: question 'q': at most 10 options for this model",
    ]


def test_strategy_warns_of_a_cut_state(prompt, warnings):
    request_ = {**JOINT_SCHEMA_REQUEST, "state": "word " * 100}
    full, _, _ = encode(prompt, request_)
    strategy = ClefFlashStrategy(prompt.tokenizer, None)
    strategy.prompt.max_length = len(full) - 50
    assert len(strategy.render_request(parsed(request_), max_tokens=len(full))["input_ids"]) == len(full) - 50
    assert warnings == ["Record 'r': its state is cut by 50 tokens, as vLLM cuts it"]
    # Not for a record skipped as too long, nor for a state that fits exactly
    strategy.render_request(parsed(request_), max_tokens=len(full) - 51)
    strategy.prompt.max_length = len(full)
    strategy.render_request(parsed(request_), max_tokens=len(full))
    assert len(warnings) == 1


def test_head_order_is_vllms_option_order(prompt):
    questions = parsed(JOINT_SCHEMA_REQUEST).questions
    assert [q.type for q in questions] == ["choice", "noul", "score"]
    for q in questions:
        vllm_question = build_question(q.id, q.type, q.instructions, q.criteria, ClefFlashPrompt.limits().max_options)
        expected = [option_id for _, option_id, _ in prompt._options(vllm_question)]
        assert head_order(PackedQuestion(q.type, q.options, [], (0, 0))) == expected
