import json
import math
import os
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from datasets import Dataset
from torch import nn
from transformers import PretrainedConfig

import prime_rl.trainer.parallel_dims as parallel_dims_module
from prime_rl.configs.components.trainer.data import SystemOneColumnsConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.data import CatDataset
from prime_rl.trainer.model import forward, reshard_module, setup_fsdp
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.sft.data import SFTDataset
from prime_rl.trainer.sft.system_one import data, loss, strategies
from prime_rl.trainer.sft.system_one.record import parse_record

COLUMNS = SystemOneColumnsConfig()
QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
    "team": {"type": "choice", "instructions": "Who handles it?", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "This week", "Today"]},
}
LABEL = {"outage": True, "urgency": 2}
SOFT_LABEL = {"team": {"billing": 0.25, "technical": 0.75}}


def row(questions=QUESTIONS, label=None, soft_label=None):
    columns = dict(state="Checkout fails.", questions=questions, label=label, soft_label=soft_label)
    return {"id": "r", **{column: json.dumps(value) for column, value in columns.items()}}


def choice_row(probs: list[float]) -> dict:
    ids = [str(index) for index in range(len(probs))]
    return row({"q": {"type": "choice", "criteria": dict.fromkeys(ids)}}, soft_label={"q": dict(zip(ids, probs))})


ROW = row(label=LABEL, soft_label=SOFT_LABEL)


def test_parse_record():
    request, targets = parse_record(ROW, COLUMNS)
    assert (request.id, request.state) == ("r", "Checkout fails.")
    assert [q.options for q in request.questions] == [["false", "true"], ["technical", "billing"], ["0", "1", "2"]]
    assert targets == [[0.0, 1.0], [0.75, 0.25], [0.0, 0.0, 1.0]]
    # A soft label wins, a null label is no label, and a sum within 0.05 of 1 is rescaled
    soft_label = {"outage": {"false": 0.25, "true": 0.75}, "urgency": {"0": 0.33, "1": 0.33, "2": 0.33}}
    _, targets = parse_record(row(label={"outage": False, "team": None}, soft_label=soft_label), COLUMNS)
    assert targets == [[0.25, 0.75], None, pytest.approx([1 / 3] * 3)]
    assert parse_record(row(label={"urgency": 2.0}), COLUMNS)[1][2] == [0.0, 0.0, 1.0]  # a whole float is a level
    # Label columns may be absent or null
    without_soft_label = {key: value for key, value in row(label=LABEL).items() if key != "soft_label"}
    assert parse_record(without_soft_label, COLUMNS)[1] == [[0.0, 1.0], None, [0.0, 0.0, 1.0]]
    assert parse_record({**ROW, "label": None, "soft_label": None}, COLUMNS)[1] == [None, None, None]
    # Instructions are optional, and null noul descriptions are absent
    questions = {
        "a": {"type": "noul"},
        "b": {"type": "noul", "instructions": None, "criteria": {"true": None}},
        "c": {"type": "noul", "instructions": "?", "criteria": {"true": "Down.", "false": None}},
    }
    expected = [("", None), ("", None), ("?", {"true": "Down."})]
    assert [(q.instructions, q.criteria) for q in parse_record(row(questions), COLUMNS)[0].questions] == expected
    # Columns can be renamed, and a record without an id is named by its source, split and row index
    renamed = {"__index": 7, "input": json.dumps({"ticket": 7}), "questions": json.dumps(QUESTIONS)}
    columns = SystemOneColumnsConfig(state="input", soft_label="probs")
    request, targets = parse_record({**renamed, "probs": json.dumps(SOFT_LABEL)}, columns, "records", "train")
    assert (request.id, request.state, targets[1]) == ("records/train/7", {"ticket": 7}, [0.75, 0.25])
    with pytest.raises(ValueError, match="record 'records/train/7': question 'team'"):
        parse_record({**renamed, "probs": json.dumps({"team": {"technical": 1.0}})}, columns, "records", "train")


@pytest.mark.parametrize(
    "probs, too_far",
    [
        ([0.01] * 7 + [0.12, 0.35, 0.41], [0.5, 0.44] + [0] * 8),  # sums of 0.95 and 0.94: 0.05 from 1 at most
        ([0.03] * 30, [0.028] * 30),  # 0.9 and 0.84: 0.005 per option at most
        ([0.03] * 40, [0.031] * 40),  # 1.2 and 1.24
    ],
)
def test_soft_label_sum_tolerance_grows_with_the_options(probs, too_far):
    # A soft label rounded to two decimals, each probability off by up to 0.005, is rescaled
    assert parse_record(choice_row(probs), COLUMNS)[1][0] == pytest.approx([p / sum(probs) for p in probs])
    with pytest.raises(ValueError, match=f"within {max(0.05, 0.005 * len(probs)):g}"):
        parse_record(choice_row(too_far), COLUMNS)


@pytest.mark.parametrize(
    "record",
    [
        row({}),  # no questions
        row({"q": "noul"}),  # a definition that is not an object
        row({"q": {"type": "rank"}}),  # unknown type
        row({"q": {"type": "noul", "instruction": "?"}}),  # an unknown key
        row({"q": {"type": "noul", "criteria": {"yes": "y"}}}),  # noul criteria keys
        row({"q": {"type": "choice", "criteria": {}}}),  # no options
        row({"q": {"type": "choice", "criteria": {"": None}}}),  # an empty option id
        row({"q": {"type": "score", "criteria": ["low", ""]}}),  # an empty level
        row({"q": {"type": "score", "criteria": [1, "1"]}}),  # the same level twice
        row({"": {"type": "noul"}}),  # an empty question id
        row({"q": {"type": "score", "criteria": ["one"]}}),  # one level
        row({"q": {"type": "score", "criteria": [str(level) for level in range(11)]}}),  # too many levels
        row(label={"team": "sales"}),  # a label that is not an option
        row(label={"team": True}),  # true/false is a noul label only
        row(label={"urgency": 3}),  # a level out of range
        row(label={"urgency": True}),  # a bool is not a level
        row(label={"urgency": 1.5}),  # a level that is not whole
        row(label={"urgency": 3.0}),  # a whole level out of range
        row(label={"other": True}),  # an unknown question
        row(label=["outage"]),  # labels that are not an object
        row(soft_label={"other": {"false": 1.0, "true": 0.0}}),  # an unknown question
        row(soft_label={"team": {"technical": 1.0}}),  # a missing option
        row(soft_label={"team": {"technical": 0.7, "billing": 0.7}}),  # not a distribution
        row(soft_label={"team": {"technical": 1.5, "billing": -0.5}}),  # a negative probability
        row(soft_label={"team": {"technical": "0.5", "billing": 0.5}}),  # not numbers
        choice_row([0] * 200),  # all zeros, within 1 of 1
        {**ROW, "state": "Checkout fails."},  # plain text is not JSON text
        {**ROW, "state": {"ticket": 7}},  # an object that is not encoded
        {**ROW, "state": None},
        {**ROW, "questions": None},
        {**ROW, "label": "{"},
        {**ROW, "soft_label": SOFT_LABEL},
    ],
)
def test_rejects_malformed_records(record):
    with pytest.raises(ValueError, match="record 'r'"):
        parse_record(record, COLUMNS)


CONFIG = PretrainedConfig(vocab_size=32)
READ_SPANS = [[(1, 2)], [(2, 4)], [(6, 7), (8, 10)]]


class StubStrategy(data.SystemOneStrategy):
    """Ten tokens of record r, or of another record, in two segments; noul and choice options reordered."""

    def render_request(self, request, max_tokens):
        input_ids = list(range(10, 20) if request.id == "r" else range(20, 30))
        options = [["true", "false"], ["billing", "technical"], ["0", "1", "2"]]
        return data.RenderedRequest(input_ids=input_ids, seq_lens=[4, 6], read_spans=READ_SPANS, options=options)

    def option_logits(self, model, hidden_states, input_ids, questions):
        model.seen.append((hidden_states, input_ids, questions))
        return model.logits


STRATEGY = StubStrategy(None, CONFIG)


def _source(strategy=STRATEGY) -> data.SystemOneSource:
    return data.SystemOneSource(Dataset.from_list([ROW]), strategy)


def test_system_one_source():
    sample = _source()._process(ROW)
    keys = ("type", "options", "reads", "target")
    questions = [  # in the strategy's option order
        ("noul", ["true", "false"], [[1, 2]], [1.0, 0.0]),
        ("choice", ["billing", "technical"], [[2, 4]], [0.25, 0.75]),
        ("score", ["0", "1", "2"], [[6, 7], [8, 10]], [0.0, 0.0, 1.0]),
    ]
    assert {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in sample.items()} == {
        "input_ids": list(range(10, 20)),
        "position_ids": [0, 1, 2, 3, 0, 1, 2, 3, 4, 5],
        "seq_lens": [4, 6],
        "loss_mask": [False, True, True, True, False, False, True, False, True, True],
        "target_ids": [0] * 10,
        "mm_kwargs": None,
        "mm_token_type_ids": None,
        "sample_data": {"id": "r", "questions": [dict(zip(keys, question)) for question in questions]},
    }
    assert _source()._process(row()) is None  # no question has a label
    strategy = StubStrategy(None, CONFIG)
    strategy.render_request = lambda request, max_tokens: None
    with pytest.raises(RuntimeError, match="skipped 7 rows in a row"):
        next(iter(SFTDataset([data.SystemOneSource(Dataset.from_list([ROW] * 3), strategy)])))


@pytest.mark.parametrize(
    "input_ids, seq_lens, read_spans",
    [
        (list(range(10)), [4, 6], [[(1, 3)], [(2, 4)], [(6, 7)]]),  # overlapping spans
        (list(range(10)), [4, 6], [[(1, 2)], [(3, 5)], [(6, 7)]]),  # a span across two segments
        ([True, *range(9)], [4, 6], [[(1, 2)], [(2, 4)], [(6, 7)]]),  # a bool token
        (list(range(10)), [True, 3, 6], [[(1, 2)], [(2, 4)], [(6, 7)]]),  # a bool segment length
        (list(range(10)), [4, 6], [[(True, 2)], [(2, 4)], [(6, 7)]]),  # a bool span start
        ([32, *range(9)], [4, 6], [[(1, 2)], [(2, 4)], [(6, 7)]]),  # a token id past the vocabulary
        ([-1, *range(9)], [4, 6], [[(1, 2)], [(2, 4)], [(6, 7)]]),  # a negative token id
    ],
)
def test_check_rendered_request_rejects_broken_renderings(input_ids, seq_lens, read_spans):
    rendered = data.RenderedRequest(input_ids=input_ids, seq_lens=seq_lens, read_spans=read_spans)
    with pytest.raises(ValueError, match="record 'r': the strategy broke the RenderedRequest contract"):
        data.check_rendered_request(rendered, parse_record(ROW, COLUMNS)[0], vocab_size=32)


def test_check_records_parses_the_data_rank_share_of_the_rows():
    # A record without an id is named by its source, split and row index
    rows = [ROW, {**ROW, "id": None, "label": "{"}, ROW]
    dataset = Dataset.from_list([{**example, "__index": index} for index, example in enumerate(rows)])
    with pytest.raises(ValueError, match="record 'records/validation/1': column 'label'"):
        data.check_records(dataset, COLUMNS, source="records", split="validation")
    data.check_records(dataset, COLUMNS, rank=0, world_size=2)  # rows 0 and 2


def test_get_system_one_strategy_cls_looks_up_the_first_architecture(monkeypatch):
    monkeypatch.setattr(strategies, "SYSTEM_ONE_STRATEGIES", {"Stub": StubStrategy, "Heads": HeadsStrategy})
    assert strategies.get_system_one_strategy_cls(PretrainedConfig(architectures=["Heads", "Stub"])) is HeadsStrategy
    with pytest.raises(ValueError, match=r"\['Qwen3', 'Stub'\] do not start with one. .* \['Heads', 'Stub'\]"):
        strategies.get_system_one_strategy_cls(PretrainedConfig(architectures=["Qwen3", "Stub"]))
    with pytest.raises(ValueError, match=r"architectures \[\] do not start with one"):
        strategies.get_system_one_strategy_cls(PretrainedConfig())


# Record s: outage has no label, the target of team is tied, and urgency's is [1, 0, 0]
SECOND = {**row(label={"urgency": 0}, soft_label={"team": {"billing": 0.5, "technical": 0.5}}), "id": "s"}
# Probability 0, a logit of -inf, on false in r's outage and on 0 and 1 in r's urgency, whose targets are 0 there
PROBS = [[1.0, 0.0], [0.75, 0.25], [0.0, 0.0, 1.0], [0.9, 0.1], [0.2, 0.8], [0.5, 0.25, 0.25]]
INPUT_IDS = torch.arange(24)[None]
stub_loss = partial(loss.decision_loss, strategy=STRATEGY, input_ids=INPUT_IDS, brier_weight=0.1)


def stub_model() -> SimpleNamespace:
    """Its logits are the log of PROBS, flat, in float64 so the loss has to cast them."""
    logits = torch.tensor([p for dist in PROBS for p in dist], dtype=torch.float64).log().requires_grad_()
    return SimpleNamespace(logits=logits, seen=[])


def _micro_batch(rows=(ROW, SECOND), strategy=STRATEGY) -> loss.SystemOneBatch:
    """The rows' records packed into one micro-batch of seq_len 12 and micro_batch_size 2, padded to 24 tokens."""
    (packed,) = CatDataset([_source(strategy)._process(example) for example in rows], seq_len=24, pad_to_multiple_of=24)
    return loss.system_one_collate([packed])


def test_decision_loss_on_a_packed_micro_batch():
    batch = _micro_batch()
    assert batch["seq_lens"].tolist() == [4, 6, 4, 6, 4]  # the last segment is the padding
    assert batch["sample_lens"].tolist() == [10, 10]
    assert batch["sample_data"] is None  # replaced by the decision-loss inputs
    inputs = batch["decision_loss_inputs"].to("cpu")
    reads = [((1, 2),), ((2, 4),), ((6, 7), (8, 10)), ((11, 12),), ((12, 14),), ((16, 17), (18, 20))]
    assert [question.reads for question in inputs.questions] == reads
    read_positions = [position for spans in reads for start, end in spans for position in range(start, end)]
    assert read_positions == batch["loss_mask"][0].nonzero().squeeze(-1).tolist()
    assert [question.record for question in inputs.questions] == [(0, 10)] * 3 + [(10, 20)] * 3
    assert inputs.questions[4] == data.ReadQuestion("choice", ("billing", "technical"), ((12, 14),), (10, 20))
    # Questions of 2, 2, 3, 2, 2 and 3 options in a grid 3 wide
    assert inputs.option_slots.tolist() == [0, 1, 3, 4, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17]
    assert inputs.labelled.tolist() == [0, 1, 2, 4, 5] and inputs.num_labelled == 5
    targets = [[1, 0, 0], [0.25, 0.75, 0], [0, 0, 1], [0.5, 0.5, 0], [1, 0, 0]]
    torch.testing.assert_close(inputs.targets, torch.tensor(targets, dtype=torch.float32))
    model, hidden_states = stub_model(), torch.randn(1, 24, 4)
    out = stub_loss(model, hidden_states, inputs=inputs)
    out["loss"].backward()
    ce = [0.0, -0.25 * math.log(0.75) - 0.75 * math.log(0.25), 0.0, -math.log(0.4), math.log(2)]
    brier = [0.0, 0.5, 0.0, 0.18, 0.375]
    torch.testing.assert_close(out["loss"], torch.tensor(sum(ce) + 0.1 * sum(brier)))
    assert torch.isfinite(model.logits.grad).all()
    # One value per labelled question. Accuracy: team is wrong in r, and right in s at either option of its tied target.
    metrics = torch.stack([out[name] for name in loss.DECISION_METRICS])
    torch.testing.assert_close(metrics, torch.tensor([ce, brier, [1.0, 0.0, 1.0, 1.0, 1.0]]))
    # One readout for the micro-batch, on its packed row, without the targets
    ((states, input_ids, questions),) = model.seen
    assert torch.equal(states, hidden_states[0]) and torch.equal(input_ids, INPUT_IDS[0])
    assert questions == inputs.questions


@pytest.mark.parametrize(
    "logits, got",
    [
        (torch.zeros(13), r"torch.float32 of shape \(13,\)"),
        (torch.zeros(2, 7), r"torch.float32 of shape \(2, 7\)"),
        (torch.zeros(14, dtype=torch.long), r"torch.int64 of shape \(14,\)"),
        ([torch.zeros(2)] * 7, "list"),
    ],
)
def test_decision_loss_rejects_broken_readouts(logits, got):
    model, inputs = SimpleNamespace(logits=logits, seen=[]), _micro_batch()["decision_loss_inputs"]
    match = r"StubStrategy.option_logits must return a 1-D float tensor with the 14 option logits of the micro-batch's"
    with pytest.raises(ValueError, match=rf"{match} 6 questions, got {got}"):
        stub_loss(model, torch.zeros(1, 24, 4), inputs=inputs)


def test_decision_loss_without_labelled_questions_backpropagates_zero():
    requests = [parse_record(example, COLUMNS)[0] for example in (ROW, SECOND)]
    samples = [data.render_sample(STRATEGY, request, 12) for request in requests]  # targets default to None
    inputs = loss.build_decision_loss_inputs([10, 10], [sample["sample_data"] for sample in samples])
    out = stub_loss(model := stub_model(), torch.zeros(1, 24, 4), inputs=inputs)
    out["loss"].backward()
    assert inputs.num_labelled == 0 and out["loss"].item() == 0.0 and not model.logits.grad.any()
    assert all(out[name].numel() == 0 for name in loss.DECISION_METRICS)
    assert len(model.seen) == 1  # the head still runs, as on every micro-batch


class Backbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 8):
        super().__init__()
        self.embed_tokens, self.embed_positions = nn.Embedding(vocab, hidden), nn.Embedding(16, hidden)
        self.layers, self.norm = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)]), nn.LayerNorm(hidden)

    def forward(self, input_ids, position_ids, *, seq_lens, seq_lens_are_pre_shard=False):
        x = self.embed_tokens(input_ids) + self.embed_positions(position_ids)
        for layer in self.layers:
            x = x + torch.tanh(layer(x))
        # Each attention segment both ways: every token adds its segment's mean
        x = torch.cat([segment + segment.mean(0) for segment in x[0].split(seq_lens.tolist())])[None]
        return SimpleNamespace(last_hidden_state=self.norm(x))


def heads_model(tied: bool, lm_head: bool) -> nn.Module:
    """A decision model with a score head, and an LM head tied to the embeddings or not, frozen when untied and unread.
    The score head and a tied LM head are in the root FSDP unit; an untied LM head shares a unit with the final norm."""
    torch.manual_seed(0)
    model = nn.Module()
    model.config, model.model = SimpleNamespace(tie_word_embeddings=tied), Backbone()
    model.lm_head, model.score_head = nn.Linear(8, 32, bias=False).requires_grad_(lm_head or tied), nn.Linear(8, 1)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    inject_prime_lm_head(model)
    return model


class HeadsStrategy(StubStrategy):
    """Reads a question's options as the score head's mean over its reads times 0, 1, 2..., plus, with ``lm_head``,
    the LM head's logits at its first read token."""

    def __init__(self, lm_head: bool = True):
        super().__init__(None, CONFIG)
        self.lm_head = lm_head

    def option_logits(self, model, hidden_states, input_ids, questions):
        lm_logits = model.lm_head(hidden_states[None])["logits"][0] if self.lm_head else None
        scores, logits = model.score_head(hidden_states)[:, 0].float(), []
        for question in questions:
            n = len(question.options)
            score = torch.cat([scores[start:end] for start, end in question.reads]).mean() * torch.arange(n)
            logits.append(score + (lm_logits[question.reads[0][0], :n] if self.lm_head else 0))
        return torch.cat(logits)


def packed_loss(model, strategy, rows=(ROW, SECOND), seq_lens=None):
    """The rows' decision loss through ``forward``, on their packed segments or on ``seq_lens``."""
    batch = _micro_batch(rows, strategy)
    inputs, ids = batch["decision_loss_inputs"], batch["input_ids"]
    loss_fn = partial(loss.decision_loss, model, strategy=strategy, inputs=inputs, input_ids=ids, brier_weight=0.1)
    seq_lens = batch["seq_lens"] if seq_lens is None else seq_lens
    return forward(model, ids, batch["position_ids"], seq_lens=seq_lens, hidden_states_fn=loss_fn)["loss"]


def reference_loss(model, strategy, sample: dict, brier_weight: float = 0.1):
    """A record's decision loss computed alone, without packing, in plain torch per labelled question."""
    input_ids, position_ids = (torch.from_numpy(sample[key])[None] for key in ("input_ids", "position_ids"))
    hidden_states = model.model(input_ids, position_ids, seq_lens=torch.tensor(sample["seq_lens"])).last_hidden_state
    questions = [SimpleNamespace(**question) for question in sample["sample_data"]["questions"]]
    logits = strategy.option_logits(model, hidden_states[0], input_ids[0], questions)
    total = torch.zeros(())
    for question, question_logits in zip(questions, logits.split([len(q.options) for q in questions])):
        if question.target is not None:
            p, target = question_logits.softmax(-1), torch.tensor(question.target)
            total = total - (target * p.log()).sum() + brier_weight * ((p - target) ** 2).sum()
    return total


def test_decision_loss_equals_a_per_record_reference():
    model, strategy, head_calls = heads_model(tied=False, lm_head=True), HeadsStrategy(), []
    model.score_head.register_forward_hook(lambda *args: head_calls.append(1))
    packed = packed_loss(model, strategy)
    packed.backward()
    assert len(head_calls) == 1  # one readout for the micro-batch's two records
    grads = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad()
    reference = sum(reference_loss(model, strategy, _source(strategy)._process(example)) for example in (ROW, SECOND))
    reference.backward()
    torch.testing.assert_close(packed, reference)
    torch.testing.assert_close(grads, {name: param.grad for name, param in model.named_parameters()})
    # The padding joined to the last record's segment changes that record's read states, and the loss
    with torch.no_grad():
        assert not torch.allclose(packed_loss(model, strategy, seq_lens=torch.tensor([4, 6, 4, 10])), packed)


# Each rank's micro-batch: records r and s, with r's labels on rank 0 and s's on rank 1
RANK_ROWS = [[ROW, SECOND], [{**SECOND, "id": "r"}, {**ROW, "id": "s"}]]


def fsdp_worker(rank: int, tied: bool, lm_head: bool, tmp_path) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=rank, world_size=2)
    parallel_dims_module.device_type = "cpu"  # the mesh is built on CUDA by default
    model, config = heads_model(tied, lm_head), TrainerModelConfig(name="heads", ep=1, compile=None)
    setup_fsdp(model, config, get_parallel_dims(config))  # prime-rl's real FSDP setup
    strategy, steps = HeadsStrategy(lm_head), []
    # As in the trainer: a step's backward, then validation (a no-grad forward, then reshard_module before clipping),
    # then the next step's backward on cleared gradients
    for step in range(2):
        model.zero_grad(set_to_none=True)
        packed_loss(model, strategy, RANK_ROWS[rank]).backward()
        if step == 0:
            assert all(param.grad is not None for param in model.parameters() if param.requires_grad)
            with torch.no_grad():
                packed_loss(model, strategy, RANK_ROWS[rank])
            reshard_module(model)
        steps.append({name: p.grad.full_tensor() for name, p in model.named_parameters() if p.grad is not None})
    torch.save(steps, tmp_path / f"{rank}.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("lm_head", [True, False])
@pytest.mark.parametrize("tied", [True, False])
def test_decision_loss_under_fsdp(tied, lm_head, tmp_path):
    mp.spawn(fsdp_worker, args=(tied, lm_head, tmp_path), nprocs=2)
    # The same micro-batches on one process without FSDP, in bf16 as FSDP computes; FSDP averages over ranks.
    model = heads_model(tied, lm_head).to(torch.bfloat16)
    sum(packed_loss(model, HeadsStrategy(lm_head), rows) for rows in RANK_ROWS).div(2).backward()
    expected = {name: param.grad.float() for name, param in model.named_parameters() if param.grad is not None}
    if not tied:  # a tied LM head's weight is listed as the embeddings'
        assert ("lm_head.weight" in expected) == lm_head
    for rank in range(2):
        torch.testing.assert_close(torch.load(tmp_path / f"{rank}.pt"), [expected] * 2, rtol=0.05, atol=0.02)
