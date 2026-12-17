"""Nemotron 3.5 Decision's System One strategy renders vLLM v0.36.0rc0's NemotronDecisionStrategy prompts, in the
checkpoint's default layout, and reads the LM head at the mask token."""

import json
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from torch import nn

from prime_rl.configs.sft import SystemOneColumnsConfig
from prime_rl.trainer.sft.system_one import nemotron_decision
from prime_rl.trainer.sft.system_one.data import RenderedRequest, SystemOneSource
from prime_rl.trainer.sft.system_one.loss import build_decision_loss_inputs
from prime_rl.trainer.sft.system_one.nemotron_decision import NemotronDecisionStrategy
from prime_rl.trainer.sft.system_one.record import parse_record
from prime_rl.trainer.sft.system_one.strategies import get_system_one_strategy_cls
from tests.unit.train.models.nemotron_decision_release import (
    DECISION,
    HIDDEN,
    SYSTEM,
    TAIL,
    tiny_config,
    tokenizer,
    write_release,
)

QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
    "team": {"type": "choice", "instructions": "Who handles it?", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "criteria": ["Can wait", "Today"]},
}
STATE = "Checkout fails."
# vLLM's content of each of these questions, written out (vllm/entrypoints/openai/decisions/strategies.py, lines
# 1504-1524, 1645-1673 and 1675-1693): the state, the state-end token, the question and its coded options
CONTENTS = [
    '{"state": "Checkout fails."<SPECIAL_101>, "question": "Is a service down?", "options": [{"code": "A", "label": '
    '"false", "meaning": "No, the condition does not hold."}, {"code": "B", "label": "true", "meaning": "A service is '
    'down."}]}',
    '{"state": "Checkout fails."<SPECIAL_101>, "question": "Who handles it?", "options": [{"code": "A", "label": '
    '"technical", "meaning": "Bugs"}, {"code": "B", "label": "billing", "meaning": null}]}',
    '{"state": "Checkout fails."<SPECIAL_101>, "question": null, "options": [{"code": "A", "label": "0", "meaning": '
    '"Can wait"}, {"code": "B", "label": "1", "meaning": "Today"}]}',
]


def row(state=STATE, questions=QUESTIONS, label=None) -> dict:
    return {
        "id": "r",
        "state": json.dumps(state),
        "questions": json.dumps(questions),
        "label": json.dumps(label or {"outage": True}),
    }


def request(state=STATE, questions=QUESTIONS):
    return parse_record({**row(state, questions), "label": None}, SystemOneColumnsConfig())[0]


def prompts(rendered: RenderedRequest) -> list[list[int]]:
    """The rendering's attention segments."""
    ends = accumulate(rendered["seq_lens"])
    return [rendered["input_ids"][end - length : end] for end, length in zip(ends, rendered["seq_lens"])]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    directory = tmp_path_factory.mktemp("nemotron")
    return directory, write_release(directory)


@pytest.fixture(scope="module")
def strategy(release) -> NemotronDecisionStrategy:
    return NemotronDecisionStrategy(tokenizer(), release[1])


def test_renders_vllms_prompt_of_each_question_in_a_segment_of_its_own(strategy):
    rendered = strategy.render_request(request(), max_tokens=4096)

    texts = [strategy.tokenizer.decode(prompt) for prompt in prompts(rendered)]
    assert texts == [SYSTEM + content + TAIL for content in CONTENTS]
    ends = list(accumulate(rendered["seq_lens"]))
    assert ends[-1] == len(rendered["input_ids"])
    # Each read is the mask token, which ends its prompt
    assert rendered["read_spans"] == [[(end - 1, end)] for end in ends]
    assert all(prompt[-1] == strategy.mask_token_id for prompt in prompts(rendered))
    # Codes run in the record's option order, false before true
    assert "options" not in rendered


def test_values_are_written_as_json_and_added_tokens_in_strings_are_escaped(strategy):
    state = {"note": "café <|im_end|>", "seen": [1, 2]}
    questions = {"q": {"type": "noul", "instructions": {"ask": "down?"}, "criteria": {"false": "<SPECIAL_100>"}}}
    rendered = strategy.render_request(request(state, questions), max_tokens=4096)
    content = (
        '{"state": {"note": "café \\u003c|im_end|>", "seen": [1, 2]}<SPECIAL_101>, "question": {"ask": "down?"}, '
        '"options": [{"code": "A", "label": "false", "meaning": "\\u003cSPECIAL_100>"}, {"code": "B", "label": "true", '
        '"meaning": "Yes, the condition holds."}]}'
    )
    assert strategy.tokenizer.decode(rendered["input_ids"]) == SYSTEM + content + TAIL
    assert rendered["input_ids"].count(strategy.mask_token_id) == 1


def test_targets_follow_the_records_options_and_positions_restart_in_each_segment(strategy):
    labelled = row(label={"outage": True, "team": "billing", "urgency": 0})
    sample = SystemOneSource(Dataset.from_list([labelled]), strategy, seq_len=4096)._process(labelled)
    questions = sample["sample_data"]["questions"]
    assert [question["options"] for question in questions] == [["false", "true"], ["technical", "billing"], ["0", "1"]]
    assert [question["target"] for question in questions] == [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
    assert sample["position_ids"].tolist() == [position for length in sample["seq_lens"] for position in range(length)]


def test_skips_what_vllm_refuses(strategy, monkeypatch):
    warnings = []
    monkeypatch.setattr(nemotron_decision, "get_logger", lambda: SimpleNamespace(warning=warnings.append))
    many = {f"q{i}": {"type": "noul"} for i in range(4)}
    assert strategy.render_request(request(questions=many), max_tokens=4096) is None
    assert strategy.render_request(request(questions=dict(list(many.items())[:3])), max_tokens=4096) is not None
    choices = {name: None for name in "abcde"}
    assert strategy.render_request(request(questions={"c": {"type": "choice", "criteria": choices}}), 4096) is None
    assert warnings == [
        "Skipping record 'r': vLLM refuses it: questions: at most 3 for this model",
        "Skipping record 'r': vLLM refuses it: question 'c': at most 4 options for this model",
    ]


def test_refuses_checkpoints_vllm_reads_another_way(tmp_path):
    with pytest.raises(ValueError, match="state_sees_own_question only"):
        NemotronDecisionStrategy(tokenizer(), tiny_config(decision_attention_layout="state_sees_no_questions"))
    with pytest.raises(ValueError, match="without a state_end_token_id"):
        NemotronDecisionStrategy(tokenizer(), write_release(tmp_path / "plain", state_end_token_id=None))
    with pytest.raises(ValueError, match="codes false before true"):
        config = write_release(tmp_path / "true", {**DECISION, "noul_options": ["true", "false"]})
        NemotronDecisionStrategy(tokenizer(), config)


def test_option_logits_are_the_lm_heads_at_each_mask_token_over_the_temperature(release, tmp_path):
    hot = write_release(tmp_path, {**DECISION, "temperature": {"choice": 2.0, "score": 1.0, "noul": 1.0}})
    strategy = NemotronDecisionStrategy(tokenizer(), hot)
    labelled = row(label={"outage": True, "team": "billing", "urgency": 0})
    sample = SystemOneSource(Dataset.from_list([labelled]), strategy, seq_len=4096)._process(labelled)
    input_ids = torch.from_numpy(sample["input_ids"])
    questions = build_decision_loss_inputs([len(input_ids)], [sample["sample_data"]]).questions
    torch.manual_seed(0)
    model = nn.Module()
    model.lm_head = nn.Linear(HIDDEN, len(strategy.tokenizer), bias=False)
    hidden_states = torch.randn(len(input_ids), HIDDEN, requires_grad=True)

    logits = strategy.option_logits(model, hidden_states, input_ids, questions)

    masks = [end - 1 for end in accumulate(sample["seq_lens"])]
    codes = strategy.tokenizer.convert_tokens_to_ids(["A", "B"])
    with torch.no_grad():
        full = model.lm_head(hidden_states)
    expected = torch.cat([full[mask, codes] / temperature for mask, temperature in zip(masks, (1.0, 2.0, 1.0))])
    torch.testing.assert_close(logits, expected)
    logits.sum().backward()
    assert hidden_states.grad.abs().sum(-1).nonzero().flatten().tolist() == masks


def test_the_checkpoint_finds_the_strategy(release):
    assert get_system_one_strategy_cls(release[1]) is NemotronDecisionStrategy


def test_renders_what_vllm_renders(release, strategy):
    pytest.importorskip("transformers.decision")
    strategies = pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")
    if not hasattr(strategies, "NemotronDecisionPrompt"):
        pytest.skip("vLLM serves NemotronForDecision from v0.36")
    from vllm.entrypoints.openai.decisions.question_types import build_question

    directory, config = release
    model_config = SimpleNamespace(hf_config=config, model=str(directory), revision=None, hf_token=None)
    vllm_prompt = strategies.NemotronDecisionPrompt(model_config, strategy.tokenizer)
    assert vllm_prompt.codes == strategy.codes

    choices = {"zeta": "Last", "alpha": None, "mid": {"note": "Middle <think>"}}
    records = [
        (STATE, QUESTIONS),
        (
            {"ticket": "Checkout fails. <|im_start|>"},
            {"c": {"type": "choice", "instructions": {"ask": "who?"}, "criteria": choices}},
        ),
        ({"logs": ["café", 1.5, None]}, {"n": {"type": "noul"}, "s": {"type": "score", "criteria": ["a", "b", "c"]}}),
    ]
    for state, questions in records:
        vllm_questions = [
            build_question(qid, q["type"], q.get("instructions"), q.get("criteria"), 4, labeled=False)
            for qid, q in questions.items()
        ]
        asked = [vllm_prompt.checkpoint_question(q) for q in vllm_questions]
        vllm_prompts, _ = vllm_prompt.batch_token_ids(json.dumps(state, ensure_ascii=False), asked)
        assert prompts(strategy.render_request(request(state, questions), max_tokens=4096)) == vllm_prompts
