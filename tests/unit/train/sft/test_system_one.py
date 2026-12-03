import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset
from pydantic import ValidationError
from torch import nn
from transformers import PretrainedConfig

from prime_rl.configs.sft import SFTConfig
from prime_rl.configs.system_one import SystemOneColumnsConfig
from prime_rl.trainer.data import CatDataset, cat_collate
from prime_rl.trainer.models.layers.lm_head import _patch_model_forward
from prime_rl.trainer.sft.data import SFTDataset
from prime_rl.trainer.sft.system_one.data import SystemOneSource, SystemOneStrategy, parse_record
from prime_rl.trainer.sft.system_one.train import build_inputs, decision_loss

COLUMNS = SystemOneColumnsConfig()
QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?"},
    "team": {"type": "choice", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
}
LABEL = {"outage": True, "urgency": 2}


def row(state="Checkout fails.", label=None, soft_label=None, questions=QUESTIONS):
    values = dict(state=state, questions=questions, label=label, soft_label=soft_label)
    return {"id": "r", **{column: json.dumps(value) for column, value in values.items()}}


def test_parse_record():
    request, targets = parse_record(row(label={"outage": False, "team": "billing", "urgency": 2.0}), COLUMNS)
    assert [q.options for q in request.questions] == [["false", "true"], ["technical", "billing"], ["0", "1", "2"]]
    assert targets == [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0, 1.0]]
    # A soft label is normalised and used over the hard label; a question without either has no target
    _, targets = parse_record(
        row(label={"team": "technical"}, soft_label={"team": {"technical": 0.5, "billing": 0.52}}), COLUMNS
    )
    assert targets == [None, pytest.approx([0.5 / 1.02, 0.52 / 1.02]), None]
    unnamed = {**row(questions={"q": {"type": "rank"}}), "id": None, "__index": 7}
    with pytest.raises(ValueError, match="record 'records/train/7': question 'q'"):
        parse_record(unnamed, COLUMNS, "records", "train")
    with pytest.raises(ValueError, match=r"question 'q': unknown field\(s\) \['instruction'\]"):
        parse_record(row(questions={"q": {"type": "noul", "instruction": "?"}}), COLUMNS)


class ToyStrategy(SystemOneStrategy):
    """Three prefix tokens, then two tokens per question in a second segment, each read at its two tokens."""

    def render_request(self, request, max_tokens):
        if request.state == "skip":
            return None
        num_questions = len(request.questions)
        input_ids = [1, 2, 3] + [4] * (2 * num_questions) + [5] * (20 if request.state == "long" else 0)
        read_spans = [[(3 + 2 * i, 5 + 2 * i)] for i in range(num_questions)]
        if request.state == "overlap":
            read_spans[1] = [(3, 4)]
        return {"input_ids": input_ids, "seq_lens": [3, len(input_ids) - 3], "read_spans": read_spans}

    def option_logits(self, model, hidden_states, input_ids, packed_questions): ...


STRATEGY = ToyStrategy(None, PretrainedConfig(vocab_size=8))


def source(rows: list[dict]) -> SystemOneSource:
    dataset = Dataset.from_list([{**row, "__index": index} for index, row in enumerate(rows)])
    return SystemOneSource(dataset, STRATEGY, COLUMNS, name="s", split="train", shuffle=False, seed=0, seq_len=16)


def test_source_refuses_missing_columns():
    dataset = Dataset.from_list([row(label=LABEL)])
    kwargs = dict(name="s", split="train", shuffle=False, seed=0, seq_len=16)
    for columns in (SystemOneColumnsConfig(state="ticket"), SystemOneColumnsConfig(label="labels")):
        with pytest.raises(ValueError, match="but source 's' has only"):
            SystemOneSource(dataset, STRATEGY, columns, **kwargs)
    SystemOneSource(dataset.remove_columns(["soft_label", "id"]), STRATEGY, COLUMNS, **kwargs)


def test_source_sample():
    sample = source([row(label=LABEL)]).sample(0)
    assert sample["loss_mask"].nonzero()[0].tolist() == [4, 8]
    assert sample["position_ids"].tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 5]
    assert (sample["seq_lens"], sample["target_ids"].tolist()) == ([3, 6], [0] * 9)
    assert sample["sample_data"] == {
        "len": 9,
        "questions": [
            {"type": "noul", "options": ["false", "true"], "read_spans": [(3, 5)], "target": [0.0, 1.0]},
            {"type": "choice", "options": ["technical", "billing"], "read_spans": [(5, 7)], "target": None},
            {"type": "score", "options": ["0", "1", "2"], "read_spans": [(7, 9)], "target": [0.0, 0.0, 1.0]},
        ],
    }
    skipped = source([row(), row("long", LABEL), row("skip", LABEL), row(label=LABEL)])
    assert [skipped.sample(k) is None for k in range(5)] == [True, True, True, False, True]
    with pytest.raises(ValueError, match="RenderedRequest contract"):
        source([row("overlap", LABEL)]).sample(0)


def test_packing_carries_sample_data():
    dataset = SFTDataset([source([row(label=LABEL)] * 2)], max_epochs=1)
    batch = cat_collate([next(iter(CatDataset(dataset, seq_len=20, pad_to_multiple_of=4)))])
    assert batch["seq_lens"].tolist() == [3, 6, 3, 8]
    assert [record["len"] for record in batch["sample_data"]] == [9, 9]
    assert batch["loss_mask"][0].nonzero().flatten().tolist() == [4, 8, 13, 17]
    assert build_inputs(batch["sample_data"]).packed_questions[5].read_spans == [(16, 18)]
    text = {"input_ids": np.arange(3), "position_ids": np.arange(3), "loss_mask": np.ones(3, dtype=bool)}
    text = {**text, "target_ids": np.arange(3), "seq_lens": [3]}
    assert cat_collate([next(iter(CatDataset([text], seq_len=4, pad_to_multiple_of=1)))])["sample_data"] is None


def test_decision_loss():
    noul = {"type": "noul", "options": ["false", "true"], "read_spans": [[1, 2]], "target": [0.25, 0.75]}
    choice = {"type": "choice", "options": ["a", "b", "c"], "read_spans": [[0, 1], [2, 3]], "target": None}
    score = {"type": "score", "options": ["0", "1", "2"], "read_spans": [[4, 5]], "target": [0.5, 0.5, 0.0]}
    inputs = build_inputs([{"len": 4, "questions": [noul]}, {"len": 5, "questions": [choice, score]}])
    assert [(q.read_spans, q.record_span) for q in inputs.packed_questions] == [
        ([(1, 2)], (0, 4)),
        ([(4, 5), (6, 7)], (4, 9)),
        ([(8, 9)], (4, 9)),
    ]
    assert (inputs.option_slots.tolist(), inputs.labelled.tolist()) == ([0, 1, 3, 4, 5, 6, 7, 8], [0, 2])
    assert inputs.targets.tolist() == [[0.25, 0.75, 0.0], [0.5, 0.5, 0.0]]

    logits = torch.tensor([1.0, 0.0, 5.0, 5.0, 5.0, 2.0, 2.0, 0.0], dtype=torch.bfloat16, requires_grad=True)
    out = decision_loss(logits, inputs, brier_weight=0.5)
    probs = [torch.tensor([1.0, 0.0]).softmax(0), torch.tensor([2.0, 2.0, 0.0]).softmax(0)]
    targets = [torch.tensor([0.25, 0.75]), torch.tensor([0.5, 0.5, 0.0])]
    ce = [-(t * p.log()).sum().item() for p, t in zip(probs, targets)]
    brier = [(p - t).square().sum().item() for p, t in zip(probs, targets)]
    assert out["ce"].tolist() == pytest.approx(ce) and out["brier"].tolist() == pytest.approx(brier)
    assert out["loss"].dtype == torch.float32 and out["loss"].item() == pytest.approx(sum(ce) + 0.5 * sum(brier))
    assert out["accuracy"].tolist() == [0.0, 1.0]  # a tie of top target options counts as correct
    out["loss"].backward()
    assert logits.grad[2:5].tolist() == [0.0, 0.0, 0.0]  # the unlabelled question


def test_hidden_states_fn():
    model = nn.Module()
    model.model = lambda input_ids, position_ids, **kwargs: SimpleNamespace(last_hidden_state=2 * input_ids[..., None])
    model.lm_head = lambda hidden_states, labels, temperature, support: ("lm_head", hidden_states)
    _patch_model_forward(model)
    input_ids = torch.tensor([[1, 2, 3]])
    assert model(input_ids=input_ids, hidden_states_fn=lambda hidden: {"loss": hidden.sum()})["loss"].item() == 12
    name, hidden_states = model(input_ids=input_ids)
    assert name == "lm_head" and hidden_states.flatten().tolist() == [2, 4, 6]


def test_config():
    system_one = {"model": {"name": "nobody/decision-model"}, "data": {"system_one": {}}}
    config = SFTConfig.model_validate(system_one)
    assert config.data.system_one.brier_weight == 0.0
    with pytest.raises(ValidationError, match="requires a typed renderer"):
        SFTConfig.model_validate({"model": {"name": "nobody/decision-model"}})
    with pytest.raises(ValidationError, match="brier_weight"):
        SFTConfig.model_validate({"data": {"system_one": {"brier_weight": -1}}})
    val = {"data": {"system_one": {"columns": {"state": "s"}}}}
    config = SFTConfig.model_validate({**system_one, "val": val})
    # The launcher hands the trainer a resolved config, so every field arrives set
    assert SFTConfig.model_validate(config.model_dump(mode="json")).val.data.system_one.columns.state == "s"
    for refused in ({"val": val}, {**system_one, "val": {"data": {"system_one": {"brier_weight": 0.5}}}}):
        with pytest.raises(ValidationError, match="val.data.system_one needs data.system_one"):
            SFTConfig.model_validate(refused)
