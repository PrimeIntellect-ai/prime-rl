import itertools
import json
from types import SimpleNamespace

import pytest
from datasets import Dataset

from prime_rl.configs.components.trainer.data import SFTDataConfig
from prime_rl.trainer.sft.clef_flash import data as clef_data
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, parse_questions
from prime_rl.trainer.sft.data import SFTDataset
from tests.unit.train.models.qwen3_5.clef_flash_release import QUESTIONS, tokenizer

LABEL = {"outage": True, "urgency": 2}
SOFT_LABEL = {"team": {"billing": 0.25, "technical": 0.75}}


def row(questions=QUESTIONS, label=None, soft_label=None, state="Checkout fails.", **columns) -> dict:
    return {
        "id": "r",
        "state": json.dumps(state),
        "questions": json.dumps(questions),
        "label": None if label is None else json.dumps(label),
        "soft_label": None if soft_label is None else json.dumps(soft_label),
        **columns,
    }


ROW = row(label=LABEL, soft_label=SOFT_LABEL)


def targets(example: dict) -> list[list[float] | None]:
    record = clef_data.parse_record(example)
    return clef_data.record_targets(record, parse_questions(record.questions, ClefFlashPrompt.limits()))


@pytest.fixture(scope="module")
def prompt() -> ClefFlashPrompt:
    return ClefFlashPrompt(tokenizer())


def source(prompt, rows: list[dict], **kwargs) -> clef_data.ClefFlashSource:
    clef_source = clef_data.ClefFlashSource(Dataset.from_list(rows), prompt, **{"seq_len": 4096, **kwargs})
    clef_source.warnings = []
    clef_source.logger = SimpleNamespace(warning=clef_source.warnings.append)
    return clef_source


def skipped(prompt, example: dict, **kwargs) -> list[str]:
    clef_source = source(prompt, [example], **kwargs)
    assert clef_source._process(example) is None
    return clef_source.warnings


def test_sample_layout_and_targets_in_the_heads_option_order(prompt):
    sample = source(prompt, [ROW])._process(ROW)
    input_ids, joint_schema, _ = prompt.encode(parse_questions(QUESTIONS, prompt.limits()), "Checkout fails.")
    n = len(input_ids)
    assert sample["input_ids"].tolist() == input_ids and sample["position_ids"].tolist() == list(range(n))
    assert sample["seq_lens"] == [n] and sample["target_ids"].tolist() == [0] * n
    assert sample["clef"]["id"] == "r" and sample["clef"]["len"] == n and sample["clef"]["joint_schema"] == joint_schema
    spans = joint_schema["question_spans"] + joint_schema["option_spans"]
    assert sample["loss_mask"].nonzero()[0].tolist() == sorted(i for s, e in spans for i in range(n + s, n + e))

    # Request order: yes, no; technical, billing; levels. Head order: true, false; billing, technical; levels.
    assert targets(ROW) == [[1.0, 0.0], [0.75, 0.25], [0.0, 0.0, 1.0]]
    assert sample["clef"]["targets"] == [[1.0, 0.0], [0.25, 0.75], [0.0, 0.0, 1.0]]
    hard = row(label={"outage": "false", "team": "technical", "urgency": "0"})
    assert source(prompt, [hard])._process(hard)["clef"]["targets"] == [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0, 0.0]]
    for level in (2, 2.0, "2"):
        assert targets(row(label={"urgency": level}))[2] == [0.0, 0.0, 1.0]


def soft_choice(probabilities: list[float]) -> list[float] | None:
    options = [f"o{index}" for index in range(len(probabilities))]
    questions = {"q": {"type": "choice", "criteria": dict.fromkeys(options)}}
    return targets(row(questions, soft_label={"q": dict(zip(options, probabilities))}))[0]


def test_soft_labels_win_and_are_rescaled_and_label_columns_may_be_absent_or_null():
    label = {"outage": False, "team": None}  # a null label is no label
    soft_label = {"outage": {"false": 0.25, "true": 0.75}, "urgency": {"0": 0.33, "1": 0.33, "2": 0.33}}
    got = targets(row(label=label, soft_label=soft_label))
    assert got[:2] == [[0.75, 0.25], None] and got[2] == pytest.approx([1 / 3] * 3)
    # Probabilities rounded to two decimals: ten may sum to 0.95, and 26 may be off by 0.13
    probabilities = [0.01] * 7 + [0.12, 0.35, 0.41]
    assert soft_choice(probabilities) == pytest.approx([p / 0.95 for p in probabilities])
    assert soft_choice([0.04] * 26) == pytest.approx([1 / 26] * 26)
    with pytest.raises(ValueError, match="within 0.13"):
        soft_choice([0.044] * 26)

    without_soft_label = {key: value for key, value in row(label=LABEL).items() if key != "soft_label"}
    assert targets(without_soft_label) == [[1.0, 0.0], None, [0.0, 0.0, 1.0]]
    assert targets(row()) == [None, None, None]
    assert targets({**row(label=LABEL), "soft_label": json.dumps(None)})[1] is None


@pytest.mark.parametrize(
    "example",
    [
        pytest.param(row(label={"team": "sales"}), id="not-an-option"),
        pytest.param(row(label={"team": True}), id="bool-for-choice"),
        pytest.param(row(label={"outage": "yes"}), id="noul-yes"),
        pytest.param(row(label={"urgency": 3}), id="level-out-of-range"),
        pytest.param(row(label={"urgency": True}), id="bool-level"),
        pytest.param(row(label={"urgency": 1.5}), id="level-not-whole"),
        pytest.param(row(label={"urgency": 3.0}), id="whole-level-out-of-range"),
        pytest.param(row(label={"urgency": "Today"}), id="level-name"),
        pytest.param(row(label={"other": True}), id="unknown-question"),
        pytest.param(row(label=["outage"]), id="labels-not-an-object"),
        pytest.param(row(soft_label={"other": {"false": 1.0, "true": 0.0}}), id="soft-unknown-question"),
        pytest.param(row(soft_label={"team": {"technical": 1.0}}), id="soft-missing-option"),
        pytest.param(row(soft_label={"team": {"technical": 0.7, "billing": 0.7}}), id="soft-not-a-distribution"),
        pytest.param(row(soft_label={"team": {"technical": 0.5, "billing": 0.44}}), id="soft-sum-off"),
        pytest.param(row(soft_label={"team": {"technical": 1.5, "billing": -0.5}}), id="soft-negative"),
        pytest.param(row(soft_label={"team": {"technical": "0.5", "billing": 0.5}}), id="soft-not-numbers"),
        pytest.param(row(soft_label={"team": {"technical": 0, "billing": 0}}), id="soft-all-zero"),
        pytest.param(row(soft_label={"outage": {"yes": 1.0, "no": 0.0}}), id="soft-noul-yes-no"),
        pytest.param({**ROW, "questions": json.dumps(["outage"])}, id="questions-not-an-object"),
        pytest.param({**ROW, "state": "Checkout fails."}, id="state-not-json"),
        pytest.param({**ROW, "state": None}, id="state-null"),
        pytest.param({**ROW, "questions": None}, id="questions-null"),
        pytest.param({**ROW, "label": "{"}, id="label-not-json"),
        pytest.param({**ROW, "soft_label": SOFT_LABEL}, id="soft-label-not-text"),
    ],
)
def test_rejects_malformed_records(example):
    with pytest.raises(ValueError, match="record 'r'"):
        targets(example)


def test_check_records_parses_the_ranks_share_of_the_rows_and_checks_labels_and_columns():
    def check(rows: list[dict], rank: int = 0, world_size: int = 1, split: str = "train") -> None:
        clef_data.check_records(Dataset.from_list(rows), rank, world_size, source="records", split=split)

    rows = [ROW, {**ROW, "id": "bad", "label": "{"}, ROW]
    with pytest.raises(ValueError, match="record 'bad': column 'label'"):
        check(rows)
    check(rows, 0, 2)  # rows 0 and 2
    with pytest.raises(ValueError, match="record 'bad'"):
        check(rows, 1, 2)
    with pytest.raises(ValueError, match="record 'records/validation/0': column 'label'"):
        check([{**ROW, "id": None, "label": "{", "__index": 0}], split="validation")
    with pytest.raises(ValueError, match="record 'r': question 'team'"):
        check([row(label={"team": "sales"})])
    with pytest.raises(ValueError, match=r"need the columns \['state'\]"):
        check([{key: value for key, value in ROW.items() if key != "state"}])
    for column in ("instructions", "images", "videos", "audio"):
        with pytest.raises(ValueError, match=rf"columns \['{column}'\]"):
            check([{**ROW, column: None}])
    check([row(questions={"q": {"type": "rank"}}, label={"q": "x"})])  # vLLM refuses it, so it is skipped


def test_skips_what_vllm_refuses_and_records_without_labels(prompt):
    choices = {f"o{i:02d}": None for i in range(26)}
    many = row(questions={"c": {"type": "choice", "criteria": choices}}, label={"c": "o00"})
    assert source(prompt, [many])._process(many) is not None
    choices["o26"] = None
    (warning,) = skipped(prompt, row(questions={"c": {"type": "choice", "criteria": choices}}, label={"c": "o00"}))
    assert warning == "Skipping record 'r': vLLM refuses it: question 'c': at most 26 options for this model"
    questions = {f"q{i}": {"type": "noul"} for i in range(65)}
    (warning,) = skipped(prompt, row(questions=questions, label={"q0": True}), seq_len=65536)
    assert warning == "Skipping record 'r': vLLM refuses it: questions: at most 64 for this model"
    (warning,) = skipped(prompt, row(label={"team": None}))
    assert warning == "Skipping record 'r': none of its questions has a label"


def test_cuts_the_state_as_vllm_does_and_skips_prompts_longer_than_max_length_or_seq_len(prompt):
    full = source(prompt, [ROW])._process(ROW)
    n = full["clef"]["len"]
    assert source(prompt, [ROW], seq_len=n)._process(ROW) is not None
    (warning,) = skipped(prompt, ROW, seq_len=n - 1)
    assert warning == f"Skipping record 'r': its prompt has {n} tokens, more than seq_len ({n - 1})"

    cut = ClefFlashPrompt(prompt.tokenizer)
    cut.max_length = n - 5
    clef_source = source(cut, [ROW])
    sample = clef_source._process(ROW)
    assert sample["clef"]["len"] == cut.max_length and sample["clef"]["joint_schema"] == full["clef"]["joint_schema"]
    assert clef_source.warnings == ["Record 'r': its state is cut by 5 tokens, as vLLM cuts it"]
    assert "STATE:\nCheckout f\n\nSCHEMA FIELDS:" in prompt.tokenizer.decode(sample["input_ids"])
    cut.max_length = n - len("Checkout fails.")  # one token per byte, the state cut entirely
    assert source(cut, [ROW])._process(ROW) is not None
    cut.max_length -= 1
    (warning,) = skipped(cut, ROW)
    assert "vLLM refuses it: the questions take" in warning


@pytest.mark.parametrize("dp_size, run", [(1, 6), (2, 7)])
def test_raises_when_every_record_is_skipped(prompt, dp_size, run):
    with pytest.raises(RuntimeError, match=f"skipped {run} records in a row, twice its 3 rows"):
        next(iter(SFTDataset([source(prompt, [row()] * 3)], dp_size=dp_size)))


def test_a_sparse_source_does_not_raise_between_samples_or_on_any_data_rank(prompt):
    # One usable record in three rows: a data rank often reads none of its draws for several passes
    for dp_rank in range(4):
        samples = itertools.islice(SFTDataset([source(prompt, [ROW, row(), row()])], dp_rank=dp_rank, dp_size=4), 20)
        assert [sample["clef"]["id"] for sample in samples] == ["r"] * 20
    clef_source = source(prompt, [ROW, row(), row()], shuffle=False)
    ids = [None if sample is None else sample["clef"]["id"] for sample in map(clef_source.sample, range(30))]
    assert ids == ["r", None, None] * 10


def test_samples_are_the_same_across_passes_and_runs(prompt):
    rows = [{**ROW, "id": str(index)} for index in range(5)]

    def ids(clef_source: clef_data.ClefFlashSource) -> list[str]:
        return [clef_source.sample(k)["clef"]["id"] for k in range(10)]

    first = ids(source(prompt, rows, seed=3))
    assert first == ids(source(prompt, rows, seed=3))
    assert sorted(first[:5]) == sorted(first[5:]) == [str(index) for index in range(5)]
    assert first[:5] != first[5:]  # each pass in its own order
    later = source(prompt, rows, seed=3)
    assert [later.sample(k)["clef"]["id"] for k in (7, 2)] == [first[7], first[2]]


def test_clef_flash_sources_and_the_record_id(prompt):
    config = SFTDataConfig(source=[{"name": "records", "dataset": "unused", "split": "train"}], seq_len=4096)
    raw = {"records": Dataset.from_list([{**{k: v for k, v in ROW.items() if k != "id"}, "__index": 0}])}
    (sample,) = list(SFTDataset(clef_data.clef_flash_sources(prompt.tokenizer, config, raw), max_epochs=1))
    assert sample["clef"]["id"] == "records/train/0"
    assert clef_data.parse_record({**ROW, "id": 3}).id == "3"
