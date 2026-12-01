"""Clef records: parsing, labels in the head's option order, the sample's layout and the records that are skipped."""

import itertools
import json
from types import SimpleNamespace

import pytest
from datasets import Dataset

from prime_rl.configs.sft import SFTDataConfig
from prime_rl.trainer.sft.clef_flash.data import (
    ClefFlashSource,
    check_records,
    parse_record,
    record_targets,
    setup_clef_flash_dataset,
)
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, parse_questions
from prime_rl.trainer.sft.data import SFTDataset
from tests.unit.train.models.qwen3_5.clef_flash_release import tokenizer

QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
    "team": {"type": "choice", "instructions": "Who handles it?", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "This week", "Today"]},
}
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
    """The targets in the request's option order."""
    record = parse_record(example)
    return record_targets(record, parse_questions(record.questions, ClefFlashPrompt.limits()))


@pytest.fixture(scope="module")
def prompt() -> ClefFlashPrompt:
    return ClefFlashPrompt(tokenizer())


def source(prompt, rows: list[dict], **kwargs) -> ClefFlashSource:
    return ClefFlashSource(Dataset.from_list(rows), prompt, **{"seq_len": 4096, **kwargs})


def warnings_of(clef_source: ClefFlashSource) -> list[str]:
    warnings = []
    clef_source.logger = SimpleNamespace(warning=warnings.append)
    return warnings


def test_targets_are_permuted_into_the_heads_option_order(prompt):
    sample = source(prompt, [ROW])._process(ROW)
    # Request order: yes, no; technical, billing; levels. Head order: true, false; billing, technical; levels.
    assert targets(ROW) == [[1.0, 0.0], [0.75, 0.25], [0.0, 0.0, 1.0]]
    assert sample["clef"]["targets"] == [[1.0, 0.0], [0.25, 0.75], [0.0, 0.0, 1.0]]
    hard = row(label={"outage": "false", "team": "technical", "urgency": "0"})
    assert source(prompt, [hard])._process(hard)["clef"]["targets"] == [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0, 0.0]]


def test_sample_layout(prompt):
    sample = source(prompt, [ROW])._process(ROW)
    questions = parse_questions(QUESTIONS, prompt.limits())
    input_ids, joint_schema, _ = prompt.encode(questions, "Checkout fails.")
    n = len(input_ids)

    assert sample["input_ids"].tolist() == input_ids
    assert sample["position_ids"].tolist() == list(range(n))
    assert sample["seq_lens"] == [n]
    assert sample["target_ids"].tolist() == [0] * n
    assert sample["mm_kwargs"] is None and sample["mm_token_type_ids"] is None
    assert sample["clef"]["id"] == "r" and sample["clef"]["len"] == n
    assert sample["clef"]["joint_schema"] == joint_schema
    spans = joint_schema["question_spans"] + joint_schema["option_spans"]
    assert sample["loss_mask"].nonzero()[0].tolist() == sorted(i for s, e in spans for i in range(n + s, n + e))


def test_spans_count_from_each_records_end_in_a_padded_row(prompt):
    other = row(questions={"q": {"type": "noul", "instructions": "Other?"}}, label={"q": False}, state={"a": 1})
    samples = [source(prompt, [example])._process(example) for example in (ROW, other)]
    # Two records and padding in one row: each record's spans are read from its own end, at its start plus its len
    row_ids = [token for sample in samples for token in sample["input_ids"].tolist()] + [0] * 7
    start, texts = 0, []
    for sample in samples:
        end = start + sample["clef"]["len"]
        texts += [
            prompt.tokenizer.decode(row_ids[end + s : end + e])
            for s, e in sample["clef"]["joint_schema"]["question_spans"]
        ]
        start = end
    assert texts == ["Is a service down?", "Who handles it?", "How urgent?", "Other?"]


def test_soft_label_wins_and_unlabelled_questions_have_no_target():
    label = {"outage": False, "team": None}  # a null label is no label
    soft_label = {"outage": {"false": 0.25, "true": 0.75}, "urgency": {"0": 0.33, "1": 0.33, "2": 0.33}}
    got = targets(row(label=label, soft_label=soft_label))
    assert got[:2] == [[0.75, 0.25], None]
    assert got[2] == pytest.approx([1 / 3] * 3)  # a sum within 0.05 of 1 is rescaled


def test_soft_label_rounded_to_two_decimals_is_rescaled():
    # [0.015] * 7 + [0.125, 0.355, 0.415] rounded to two decimals: a sum of 0.95
    probabilities = [0.01] * 7 + [0.12, 0.35, 0.41]
    options = [f"o{index}" for index in range(10)]
    questions = {"q": {"type": "choice", "criteria": dict.fromkeys(options)}}
    got = targets(row(questions, soft_label={"q": dict(zip(options, probabilities))}))
    assert got[0] == pytest.approx([p / 0.95 for p in probabilities])


def test_soft_label_sum_tolerance_grows_with_the_options():
    # 26 options: within 0.005 per option, 0.13
    options = [f"o{index}" for index in range(26)]
    questions = {"q": {"type": "choice", "criteria": dict.fromkeys(options)}}
    assert targets(row(questions, soft_label={"q": dict.fromkeys(options, 0.04)}))[0] == pytest.approx([1 / 26] * 26)
    with pytest.raises(ValueError, match="within 0.13"):
        targets(row(questions, soft_label={"q": dict.fromkeys(options, 0.044)}))


@pytest.mark.parametrize("level", [2, 2.0, "2"])
def test_score_labels(level):
    assert targets(row(label={"urgency": level}))[2] == [0.0, 0.0, 1.0]


def test_label_columns_may_be_absent_or_null():
    without_soft_label = {key: value for key, value in row(label=LABEL).items() if key != "soft_label"}
    assert targets(without_soft_label) == [[1.0, 0.0], None, [0.0, 0.0, 1.0]]
    assert targets(row()) == [None, None, None]
    assert targets({**row(label=LABEL), "soft_label": json.dumps(None)})[1] is None


def test_the_id_falls_back_to_the_source_split_and_row_index():
    assert parse_record({**ROW, "id": None, "__index": 7}, "records", "train").id == "records/train/7"
    unnamed = {key: value for key, value in ROW.items() if key != "id"}
    assert parse_record({**unnamed, "__index": 7}, "records", "train").id == "records/train/7"
    assert parse_record({**ROW, "id": 3}).id == "3"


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
        pytest.param(row(images=json.dumps(["https://example.com/a.png"])), id="image-not-a-data-url"),
        pytest.param(row(images=json.dumps("data:image/png;base64,AAAA")), id="images-not-a-list"),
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


def test_check_records_parses_the_ranks_share_of_the_rows():
    dataset = Dataset.from_list([ROW, {**ROW, "id": "bad", "label": "{"}, ROW])
    with pytest.raises(ValueError, match="record 'bad': column 'label'"):
        check_records(dataset, 0, 1, source="records", split="train", images=False)
    check_records(dataset, 0, 2, source="records", split="train", images=False)  # rows 0 and 2
    with pytest.raises(ValueError, match="record 'bad'"):
        check_records(dataset, 1, 2, source="records", split="train", images=False)
    unnamed = Dataset.from_list([{**ROW, "id": None, "label": "{", "__index": 0}])
    with pytest.raises(ValueError, match="record 'records/validation/0': column 'label'"):
        check_records(unnamed, 0, 1, source="records", split="validation", images=False)


def test_check_records_checks_labels_and_images_but_not_refused_requests():
    bad_label = Dataset.from_list([row(label={"team": "sales"})])
    with pytest.raises(ValueError, match="record 'r': question 'team'"):
        check_records(bad_label, 0, 1, source="records", split="train", images=False)
    with_images = Dataset.from_list([row(label=LABEL, images=json.dumps(["data:image/png;base64,AAAA"]))])
    with pytest.raises(ValueError, match=r"record 'r' has images, which need \[model.vlm\]"):
        check_records(with_images, 0, 1, source="records", split="train", images=False)
    check_records(with_images, 0, 1, source="records", split="train", images=True)
    refused = Dataset.from_list([row(questions={"q": {"type": "rank"}}, label={"q": "x"})])
    check_records(refused, 0, 1, source="records", split="train", images=False)


def test_images_without_vlm_raise(prompt):
    example = row(label=LABEL, images=json.dumps(["data:image/png;base64,AAAA"]))
    with pytest.raises(ValueError, match=r"record 'r' has images, which need \[model.vlm\]"):
        source(prompt, [example])._process(example)


@pytest.mark.parametrize("column", ["instructions", "videos", "audio"])
def test_refuses_request_fields_clef_flash_does_not_take(prompt, column):
    with pytest.raises(ValueError, match=f"cannot have a '{column}' column"):
        source(prompt, [{**ROW, column: None}])


def test_needs_state_and_questions_columns(prompt):
    with pytest.raises(ValueError, match=r"need the columns \['state'\]"):
        source(prompt, [{key: value for key, value in ROW.items() if key != "state"}])


def skipped(prompt, example: dict, **kwargs) -> list[str]:
    clef_source = source(prompt, [example], **kwargs)
    warnings = warnings_of(clef_source)
    assert clef_source._process(example) is None
    return warnings


def test_skips_what_vllm_refuses(prompt):
    choices = {f"o{i:02d}": None for i in range(26)}
    many = row(questions={"c": {"type": "choice", "criteria": choices}}, label={"c": "o00"})
    assert source(prompt, [many])._process(many) is not None
    choices["o26"] = None
    too_many = row(questions={"c": {"type": "choice", "criteria": choices}}, label={"c": "o00"})
    (warning,) = skipped(prompt, too_many)
    assert warning == "Skipping record 'r': vLLM refuses it: question 'c': at most 26 options for this model"

    questions = {f"q{i}": {"type": "noul"} for i in range(65)}
    (warning,) = skipped(prompt, row(questions=questions, label={"q0": True}), seq_len=65536)
    assert warning == "Skipping record 'r': vLLM refuses it: questions: at most 64 for this model"


def test_skips_questions_longer_than_max_length(prompt):
    fits = ClefFlashPrompt(prompt.tokenizer)
    sample = source(fits, [ROW])._process(ROW)
    fits.max_length = sample["clef"]["len"] - len("Checkout fails.")  # one token per byte, the state cut entirely
    assert source(fits, [ROW])._process(ROW) is not None
    fits.max_length -= 1
    (warning,) = skipped(fits, ROW)
    assert "vLLM refuses it: the questions take" in warning


def test_cuts_the_state_as_vllm_does_and_warns(prompt):
    full = source(prompt, [ROW])._process(ROW)
    cut_prompt = ClefFlashPrompt(prompt.tokenizer)
    cut_prompt.max_length = full["clef"]["len"] - 5
    clef_source = source(cut_prompt, [ROW])
    warnings = warnings_of(clef_source)
    sample = clef_source._process(ROW)
    assert sample["clef"]["len"] == cut_prompt.max_length
    assert sample["clef"]["joint_schema"] == full["clef"]["joint_schema"]
    assert warnings == [
        f"Record 'r': the last 5 tokens of its state are cut to fit {cut_prompt.max_length}, as vLLM cuts them"
    ]
    assert "STATE:\nCheckout f\n\nSCHEMA FIELDS:" in prompt.tokenizer.decode(sample["input_ids"])


def test_skips_a_prompt_longer_than_seq_len_instead_of_cutting_it(prompt):
    n = source(prompt, [ROW])._process(ROW)["clef"]["len"]
    assert source(prompt, [ROW], seq_len=n)._process(ROW) is not None
    (warning,) = skipped(prompt, ROW, seq_len=n - 1)
    assert warning == f"Skipping record 'r': its prompt has {n} tokens, more than seq_len ({n - 1})"


def test_skips_records_without_labels(prompt):
    (warning,) = skipped(prompt, row(label={"team": None}))
    assert warning == "Skipping record 'r': none of its questions has a label"


@pytest.mark.parametrize("dp_size, run", [(1, 6), (2, 7)])
def test_raises_when_every_record_is_skipped(prompt, dp_size, run):
    clef_source = source(prompt, [row()] * 3)
    warnings_of(clef_source)
    with pytest.raises(RuntimeError, match=f"skipped {run} records in a row, twice its 3 rows"):
        next(iter(SFTDataset([clef_source], dp_size=dp_size)))


def test_a_sparse_source_does_not_raise_on_any_data_rank(prompt):
    # One usable record in three rows: a data rank often reads none of its draws for several passes
    for dp_rank in range(4):
        clef_source = source(prompt, [ROW, row(), row()])
        warnings_of(clef_source)
        samples = itertools.islice(SFTDataset([clef_source], dp_rank=dp_rank, dp_size=4), 20)
        assert [sample["clef"]["id"] for sample in samples] == ["r"] * 20


def test_a_skip_between_samples_does_not_raise(prompt):
    clef_source = source(prompt, [ROW, row(), row()], shuffle=False)
    warnings_of(clef_source)
    ids = [None if sample is None else sample["clef"]["id"] for sample in map(clef_source.sample, range(30))]
    assert ids == ["r", None, None] * 10


def test_samples_are_the_same_across_passes_and_runs(prompt):
    rows = [{**ROW, "id": str(index)} for index in range(5)]

    def ids(clef_source: ClefFlashSource) -> list[str]:
        return [clef_source.sample(k)["clef"]["id"] for k in range(10)]

    first = ids(source(prompt, rows, seed=3))
    assert first == ids(source(prompt, rows, seed=3))
    assert sorted(first[:5]) == sorted(first[5:]) == [str(index) for index in range(5)]
    assert first[:5] != first[5:]  # each pass in its own order
    later = source(prompt, rows, seed=3)
    assert [later.sample(k)["clef"]["id"] for k in (7, 2)] == [first[7], first[2]]


def test_setup_clef_flash_dataset(prompt):
    config = SFTDataConfig(source=[{"name": "records", "dataset": "unused", "split": "train"}], seq_len=4096)
    raw = {"records": Dataset.from_list([{**ROW, "id": None, "__index": 0}])}
    dataset = setup_clef_flash_dataset(prompt.tokenizer, config, dp_rank=0, dp_size=1, max_epochs=1, raw_datasets=raw)
    (sample,) = list(dataset)
    assert sample["clef"]["id"] == "records/train/0"
