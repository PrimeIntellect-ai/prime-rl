# Written for this PR, except two blocks ported from vLLM v0.34.0 (Apache-2.0, Copyright contributors to the vLLM
# project), each between "# --- Begin port of vLLM v0.34.0" and "# --- End port ---"; each marker gives the source
# lines and what differs.
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from datasets import Dataset
from huggingface_hub import constants, errors, hf_hub_download, try_to_load_from_cache
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor, Shard

import prime_rl.trainer.parallel_dims as parallel_dims_module
from prime_rl.configs.system_one import SystemOneColumnsConfig
from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.data import CatDataset, cat_collate
from prime_rl.trainer.model import configure_trainable_parameters, freeze_vision_encoder, setup_fsdp
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.layers import fla_ops
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.models.qwen3_5 import modeling_clef_flash
from prime_rl.trainer.models.qwen3_5.attention import Qwen3_5Attention
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import JointSchemaHead, joint_schema_indices, parse_joint_schema
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import HEAD, SCALARS, ClefFlashForJointSchema
from prime_rl.trainer.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from prime_rl.trainer.models.qwen3_5.vision import Qwen3_5VisionAttention
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.sft.system_one.data import SystemOneSource, SystemOneStrategy, get_strategy_cls
from prime_rl.trainer.sft.system_one.train import build_inputs, decision_loss
from tests.unit.train.models.qwen3_5 import clef_flash_release as tiny

# The records of a packed row: every question type, choices out of name order, and one option alone, as a choice may
# have. Every question is labelled, so every record token and head parameter reaches the loss.
REQUESTS = [
    {"state": "Checkout fails.", "questions": {"outage": tiny.QUESTIONS["outage"]}, "label": {"outage": True}},
    {
        "state": {"ticket": "Charged twice", "tier": "gold"},
        "questions": tiny.QUESTIONS,
        "label": {"outage": False, "team": "billing"},
        "soft_label": {"urgency": {"0": 0.25, "1": 0.5, "2": 0.25}},
    },
    {
        "state": "Where is my parcel?",
        "questions": {
            "lone": {"type": "choice", "criteria": {"only": None}},
            "desk": {"type": "choice", "instructions": "Which?", "criteria": {"zeta": "z", "alpha": None, "mid": "m"}},
        },
        "label": {"lone": "only", "desk": "alpha"},
    },
]
PADDING = 6
BRIER_WEIGHT = 0.5
# Schemas for the parser: (record length, each question's option count). One option alone, as a choice may have.
RECORDS = [(23, [2]), (41, [3, 1, 5]), (30, [4, 2])]


def varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, **kwargs):
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    bounds, outputs = cu_seqlens_q.tolist(), []
    for start, end in zip(bounds, bounds[1:]):
        query, key, value = (t[start:end].transpose(0, 1) for t in (q, k, v))
        outputs.append(F.scaled_dot_product_attention(query, key, value, is_causal=causal).transpose(0, 1))
    return torch.cat(outputs)


def sequences(fla_varlen: fla_ops.FlaVarlen) -> list[tuple[int, int]]:
    bounds = fla_varlen.local_cu_seqlens.tolist()
    return list(zip(bounds, bounds[1:]))


def causal_conv1d(x, weight, activation, fla_varlen, cp_context):
    kernel = weight.shape[1]
    convolved = [
        F.conv1d(x[:, start:end].transpose(1, 2), weight[:, None], padding=kernel - 1, groups=weight.shape[0])
        for start, end in sequences(fla_varlen)
    ]
    return F.silu(torch.cat([y[..., : y.shape[-1] - kernel + 1].transpose(1, 2) for y in convolved], dim=1))


def gated_delta_rule(q, k, v, g, beta, fla_varlen, cp_context):
    outputs = []
    for start, end in sequences(fla_varlen):
        decay = g[0, start:end].float().cumsum(0)
        causal = torch.ones(end - start, end - start, dtype=torch.bool).tril()[..., None]
        weights = (decay[:, None] - decay[None]).masked_fill(~causal, float("-inf")).exp() * beta[0, None, start:end]
        query, key = F.normalize(q[0, start:end].float(), dim=-1), F.normalize(k[0, start:end].float(), dim=-1)
        scores = torch.einsum("thd,shd->tsh", query, key) * weights
        outputs.append(torch.einsum("tsh,shd->thd", scores, v[0, start:end].float()))
    return torch.cat(outputs)[None].to(v.dtype)


def rms_norm_gated(x, gate, weight, eps, activation):
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float() * F.silu(gate.float())).to(x.dtype)


def use_cpu_kernels(model: torch.nn.Module, patch=setattr) -> None:
    patch(fla_ops, "causal_conv1d", causal_conv1d)
    patch(fla_ops, "chunk_gated_delta_rule", gated_delta_rule)
    patch(fla_ops, "rms_norm_gated", rms_norm_gated)
    for module in model.modules():
        if isinstance(module, Qwen3_5Attention):
            patch(module, "func", varlen_attention)
        elif isinstance(module, Qwen3_5VisionAttention):
            patch(module, "flash_attention", varlen_attention)


def release_head(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state = model.convert_to_hf({name: tensor.detach() for name, tensor in model.state_dict().items()})
    return {name.removeprefix(HEAD): tensor for name, tensor in state.items() if name.startswith(HEAD)}


def clef_records() -> list[dict]:
    generator, records = np.random.default_rng(0), []
    for index, (length, counts) in enumerate(RECORDS):
        questions, options, cursor = [], [], 1
        for count in counts:
            for spans in [questions] + [options] * count:
                width = int(generator.integers(1, 3))
                spans.append([cursor - length, cursor + width - length])
                cursor += width + 1
        types = [int(t) for t in generator.integers(0, 3, len(counts))]
        schema = dict(question_types=types, question_spans=questions, option_spans=options, option_counts=counts)
        records.append({"id": f"r{index}", "len": length, "joint_schema": schema})
    return records


def pack(strategy: SystemOneStrategy, requests: list[dict], padding: int = 0) -> dict:
    """The requests as System One records, rendered and packed in order as the trainer packs them, then padded."""
    columns = ("state", "questions", "label", "soft_label")
    rows = [{"id": f"r{i}", "__index": i, **{c: json.dumps(r.get(c)) for c in columns}} for i, r in enumerate(requests)]
    kwargs = dict(name="records", split="train", shuffle=False, seed=0, seq_len=4096)
    source = SystemOneSource(Dataset.from_list(rows), strategy, SystemOneColumnsConfig(), **kwargs)
    samples = [source.sample(index) for index in range(len(rows))]
    length = sum(len(sample["input_ids"]) for sample in samples) + padding
    row = cat_collate([next(iter(CatDataset(samples, seq_len=length, pad_to_multiple_of=length)))])
    assert row["input_ids"].shape == (1, length) and len(row["sample_data"]) == len(requests)
    return row


def forward(model: torch.nn.Module, strategy: SystemOneStrategy, row: dict, hidden: dict | None = None) -> dict:
    """The trainer's System One forward: the strategy's readout and the decision loss, inside the patched forward."""
    inputs = build_inputs(row["sample_data"])

    def decision_head(hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        if hidden is not None:
            hidden_states.retain_grad()
            hidden["states"] = hidden_states
        logits = strategy.option_logits(model, hidden_states[0], row["input_ids"][0], inputs.packed_questions)
        return {"logits": logits, **decision_loss(logits, inputs, BRIER_WEIGHT)}

    positions, seq_lens = row["position_ids"], row["seq_lens"]
    return model(input_ids=row["input_ids"], position_ids=positions, seq_lens=seq_lens, head_fn=decision_head)


def clef_flash(model: torch.nn.Module) -> SystemOneStrategy:
    return get_strategy_cls(model.config)(tiny.tokenizer(), model.config)


@pytest.fixture
def release(tmp_path) -> Path:
    tiny.write_release(tmp_path / "release")
    return tmp_path / "release"


@pytest.fixture
def model(release, monkeypatch) -> ClefFlashForJointSchema:
    model = tiny.meta_model(release, torch.float32)
    inject_prime_lm_head(model)
    tiny.load_on_cpu(model, release, monkeypatch)
    use_cpu_kernels(model, monkeypatch.setattr)
    return model


@pytest.fixture
def vllm(monkeypatch):
    module = pytest.importorskip("vllm.model_executor.models.clef_joint_schema")
    # A CUDA build of vLLM stages host-to-device copies in pinned memory, which needs a GPU
    monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
    return module


@pytest.fixture
def vllm_strategy():
    strategies = pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")
    renderer = SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=tiny.tokenizer))
    engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=16384))
    return strategies.ClefFlashStrategy(SimpleNamespace(online_renderer=renderer, engine_client=engine))


def vllm_encode(strategy, request: dict) -> tuple[list[int], dict, list]:
    """vLLM's prompt ids, joint schema and parsed questions for a request, as its server encodes them."""
    from vllm.entrypoints.generate.structured_decisions.protocol import StructuredDecisionRequest
    from vllm.entrypoints.generate.structured_decisions.serving import parse_questions

    parsed = StructuredDecisionRequest(state=request["state"], questions=copy.deepcopy(request["questions"]))
    questions = parse_questions(parsed, strategy.limits())
    ids, schema, _ = strategy.encode(questions, strategy.render_state(parsed.state))
    return ids, schema, questions


def schemas() -> list[tuple[dict | None, int]]:
    valid = clef_records()[1]["joint_schema"]
    return [
        *((record["joint_schema"], record["len"]) for record in clef_records()),
        (None, 10),
        ([], 10),
        ({**valid, "question_types": []}, 41),
        ({**valid, "question_types": [0, 1, 3]}, 41),
        ({**valid, "question_types": ["x", 0, 1]}, 41),
        ({**valid, "option_counts": [3, 0, 6]}, 41),
        ({**valid, "option_counts": [3, 1]}, 41),
        ({**valid, "question_spans": valid["question_spans"][:2]}, 41),
        ({**valid, "option_spans": valid["option_spans"][:-1]}, 41),
        ({**valid, "option_spans": [[-50, -48], *valid["option_spans"][1:]]}, 41),
        ({**valid, "option_spans": [[-3, -3], *valid["option_spans"][1:]]}, 41),
        ({**valid, "option_spans": [[-2, 1], *valid["option_spans"][1:]]}, 41),
        ({key: value for key, value in valid.items() if key != "option_counts"}, 41),
        ({**valid, "question_spans": [[0, 1, 2], *valid["question_spans"][1:]]}, 41),
        ({**valid, "question_spans": None}, 41),
    ]


def test_the_schema_parser_and_its_indices_equal_vllms(vllm):
    for schema, prompt_len in schemas():
        parsed = parse_joint_schema({"joint_schema": schema}, prompt_len)
        assert parsed == vllm.parse_joint_schema({"joint_schema": schema}, prompt_len), schema
        if parsed is None:
            continue
        ours = joint_schema_indices(*parsed, torch.device("cpu"))
        theirs = vllm.JointSchemaPooler._indices(*parsed, torch.device("cpu"))
        for field in vllm.SchemaIndices.__dataclass_fields__:
            assert torch.equal(getattr(ours[0], field), getattr(theirs[0], field)), field
        assert torch.equal(ours[1], theirs[1]) and torch.equal(ours[2], theirs[2])
    assert parse_joint_schema(None, 10) is None and parse_joint_schema({}, 10) is None


def test_the_readout_equals_vllms_pooler_on_each_record_in_float32(model, vllm, vllm_strategy):
    from vllm.utils.torch_utils import async_tensor_h2d

    reference = vllm.JointSchemaHead(**tiny.JOINT_HEAD_CONFIG)
    reference.load_state_dict(release_head(model))
    strategy, captured = clef_flash(model), {}
    row = pack(strategy, REQUESTS, PADDING)
    out = forward(model, strategy, row, captured)
    out["loss"].backward()

    hidden_states, expected, start = captured["states"][0].detach().clone().requires_grad_(), [], 0
    for request, record in zip(REQUESTS, row["sample_data"]):
        ids, joint_schema, questions = vllm_encode(vllm_strategy, request)
        hidden, token_ids = hidden_states[start : start + len(ids)], row["input_ids"][0, start : start + len(ids)]
        assert token_ids.tolist() == ids
        start += len(ids)
        # --- Begin port of vLLM v0.34.0 vllm/model_executor/models/clef_joint_schema.py:283-297
        # (JointSchemaPooler.forward, for one prompt), with vLLM's own functions: the lexical embeddings are
        # F.embedding on lm_head.weight (vLLM: ClefFlashForJointSchema._embed_lexical, clef_flash.py:43-44), the logits
        # are split per question, and the per-question softmax of lines 298-303 is left out ---
        parsed = vllm.parse_joint_schema({"joint_schema": joint_schema}, hidden.shape[0])
        schema, lexical_ids, lexical_span_ids = vllm.JointSchemaPooler._indices(*parsed, hidden.device)
        embeddings = F.embedding(async_tensor_h2d(token_ids[lexical_ids], hidden.device), model.lm_head.weight.detach())
        lexical = vllm.segment_mean(embeddings, lexical_span_ids, schema.span_lengths[len(parsed[0]) :])
        logits = reference(hidden, lexical, schema).float().split(joint_schema["option_counts"])
        # --- End port ---
        # vLLM's rows follow its prompt's option order; the trainer's follow Question.options, so map them by option id
        for question, question_logits, ours in zip(questions, logits, record["questions"]):
            head = [option_id for _, option_id, _ in vllm_strategy._options(question)]
            expected.append(question_logits[[head.index(option) for option in ours["options"]]])
    expected = torch.cat(expected)
    decision_loss(expected, build_inputs(row["sample_data"]), BRIER_WEIGHT)["loss"].backward()

    assert start == row["input_ids"].shape[1] - PADDING
    assert out["logits"].dtype == torch.float32
    torch.testing.assert_close(out["logits"], expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(captured["states"].grad[0], hidden_states.grad, rtol=1e-5, atol=1e-5)


def test_a_packed_row_equals_each_record_alone_and_one_backward_reaches_every_trainable_parameter(model, release):
    freeze_vision_encoder(configure_trainable_parameters(model, ModelConfig(name=str(release))))
    strategy, embeddings = clef_flash(model), {}
    row = pack(strategy, REQUESTS, PADDING)

    def keep_embeddings(module, args, output):
        output.retain_grad()
        embeddings["row"] = output

    hook = model.model.language_model.embed_tokens.register_forward_hook(keep_embeddings)
    out = forward(model, strategy, row)
    hook.remove()
    out["loss"].backward()

    parameters = dict(model.named_parameters())
    frozen = {name for name, parameter in parameters.items() if not parameter.requires_grad}
    assert frozen == {"lm_head.weight"} | {name for name in parameters if name.startswith("model.visual.")}
    # A bias added to every option leaves each question's softmax unchanged, so its gradient is zero up to rounding
    bias = f"{HEAD}residual_scorer.3.bias"
    assert [n for n, p in parameters.items() if p.requires_grad and n != bias and not p.grad.any()] == []
    assert parameters[bias].grad.abs().max() < 1e-6
    # Every record token reaches the logits; the padding does not
    grad = embeddings["row"].grad[0]
    assert grad[:-PADDING].abs().sum(-1).gt(0).all() and grad[-PADDING:].eq(0).all()

    alone = [forward(model, strategy, pack(strategy, [request]))["logits"] for request in REQUESTS]
    torch.testing.assert_close(out["logits"], torch.cat(alone), rtol=1e-5, atol=1e-5)


# --- Begin port of vLLM v0.34.0 tests/config/test_model_arch_config.py:84-115
# (test_qwen35_joint_head_selects_clef_flash): it builds the model with the trainer's get_model from a tiny release,
# which it rewrites, rather than converting a Qwen3_5Config with ModelConfig.get_model_arch_config; it adds the
# architectures [*STOCK, "Qwen3_5ForCausalLM"] and None, and checks the model's class and that config.json stays
# stock ---
@pytest.mark.parametrize("head_config", [True, False])
@pytest.mark.parametrize("architectures", [tiny.STOCK, ["ColQwen3_5"], [*tiny.STOCK, "Qwen3_5ForCausalLM"], None])
def test_only_a_stock_qwen3_5_beside_joint_head_config_selects_clef_flash(release, architectures, head_config):
    directory, clef = release, architectures == tiny.STOCK and head_config
    config = json.loads((directory / "config.json").read_text())
    (directory / "config.json").write_text(json.dumps({**config, "architectures": architectures}))
    if not head_config:
        (directory / "joint_head_config.json").unlink()
    model = tiny.meta_model(directory)
    assert type(model) is (ClefFlashForJointSchema if clef else Qwen3_5ForCausalLM)
    # Rewritten in memory only, as vLLM does; config.json stays stock
    assert model.config.architectures == (["ClefFlashForJointSchema"] if clef else architectures)
    assert getattr(model.config, "joint_head_config", None) == (tiny.JOINT_HEAD_CONFIG if clef else None)
    assert json.loads((directory / "config.json").read_text())["architectures"] == architectures


# --- End port ---


# The HTTP library the Hub client is built on, which differs by platform
http = sys.modules[errors.HTTPError.__module__]
REQUEST = http.Request("HEAD", "https://huggingface.co/prime-rl-tests/unreachable")


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(None, id="offline"),
        http.ConnectError("connection refused", request=REQUEST),
        http.ReadTimeout("timed out", request=REQUEST),
        errors.HfHubHTTPError("503 Service Unavailable", response=http.Response(503, request=REQUEST)),
    ],
)
def test_offline_or_a_hub_that_cannot_answer_is_not_clef_flash_and_is_asked_once(monkeypatch, error):
    modeling_clef_flash.joint_head_config_on_the_hub.cache_clear()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", error is None)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise error

    monkeypatch.setattr(modeling_clef_flash, "file_exists", fail)
    for _ in range(2):
        assert modeling_clef_flash.read_joint_head_config("prime-rl-tests/unreachable", tiny.tiny_config()) is None
    assert len(calls) == (error is not None)


def test_the_class_refuses_what_it_cannot_train():
    config, valid = tiny.tiny_config(), tiny.JOINT_HEAD_CONFIG
    config._attn_implementation = "flash_attention_2"
    cases = [
        (True, valid, ValueError, "freezes its LM head, so it must be untied"),
        (False, {**valid, "hidden_size": 32}, ValueError, "has hidden_size 32, but the backbone's is 64"),
        (False, {**valid, "dropout": 0.1}, TypeError, "dropout"),
        (False, {key: value for key, value in valid.items() if key != "width"}, TypeError, "width"),
    ]
    for tied, head, error, match in cases:
        config.tie_word_embeddings, config.joint_head_config = tied, head
        with torch.device("meta"), pytest.raises(error, match=match):
            ClefFlashForJointSchema(config)


def test_the_published_release_builds_on_meta_from_its_cached_configs(monkeypatch):
    repo = "Cloudflare/clef-flash"
    files = ("config.json", "joint_head_config.json", "model.safetensors.index.json")
    if not all(isinstance(try_to_load_from_cache(repo, file), str) for file in files):
        pytest.skip(f"{repo}'s config files are not in the Hugging Face cache")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    model = tiny.meta_model(repo)
    assert type(model) is ClefFlashForJointSchema and model.config.text_config.hidden_size == 4096
    assert model.config.joint_head_config["hidden_size"] == 4096 and model.model.visual is not None

    index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text())["weight_map"]
    state = model.state_dict()
    assert {n for n in state if not n.startswith(HEAD)} == {n for n in index if not n.startswith("mtp.")}
    head = JointSchemaHead(**model.config.joint_head_config).state_dict()
    assert {name for name in state if name.startswith(HEAD)} == {tiny.class_name(name) for name in head}
    assert all(state[tiny.class_name(scalar)].shape == (1,) for scalar in SCALARS)


def test_a_head_file_without_every_head_tensor_is_refused(release):
    directory = release
    head = load_file(directory / "joint_head.safetensors")
    del head["residual_gate"]
    save_file(head | {"extra.weight": torch.zeros(1)}, directory / "joint_head.safetensors", metadata={"format": "pt"})
    model = tiny.meta_model(directory)
    model.to_empty(device="cpu")
    with pytest.raises(ValueError, match="missing .*residual_gate.*unexpected .*extra.weight"):
        modeling_clef_flash.load_joint_head(model, directory)


def fsdp_worker(rank: int, world: int, release: str, init_file: str, out_dir: str) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world))
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    parallel_dims_module.device_type = "cpu"  # the mesh is built on CUDA by default
    config = ModelConfig(name=release, attn="flash_attention_2", ep=1, compile=None)
    # As setup_model builds and loads it, with the default fusions and the weights on the CPU
    model = tiny.meta_model(release, torch.float32)
    assert "qkv" in apply_model_fusions(model, config.fusions.enabled)
    inject_prime_lm_head(model)
    freeze_vision_encoder(configure_trainable_parameters(model, config))
    setup_fsdp(model, config, get_parallel_dims(config))
    tiny.load_on_cpu(model, release)
    use_cpu_kernels(model)
    head = model.pooler.head

    # The unsharded model, in the bfloat16 FSDP computes in
    reference = tiny.meta_model(release, torch.float32)
    inject_prime_lm_head(reference)
    tiny.load_on_cpu(reference, release)
    for parameter in reference.parameters():
        parameter.data = parameter.data.bfloat16()
    use_cpu_kernels(reference)

    seen = {}

    def read_lm_head(module, args):
        seen.update(sharded=isinstance(model.lm_head.weight, DTensor), shape=tuple(model.lm_head.weight.shape))

    head.register_forward_pre_hook(read_lm_head)
    strategy = clef_flash(model)
    row = pack(strategy, REQUESTS, PADDING)
    out, expected = [forward(network, strategy, row) for network in (model, reference)]
    (out["loss"] + expected["loss"]).backward()

    gradients = {
        name: (parameter.grad.full_tensor(), reference.pooler.head.get_parameter(name).grad.float())
        for name, parameter in head.named_parameters()
    }
    placement = head.residual_scorer[3].weight.placements
    result = dict(placement=placement, seen=seen, logits=(out["logits"].detach(), expected["logits"].detach()))
    torch.save(result | {"gradients": gradients}, os.path.join(out_dir, f"{rank}.pt"))
    dist.destroy_process_group()


def test_under_fsdp_the_head_loads_reads_the_gathered_lm_head_and_trains(release, tmp_path):
    world = 2
    mp.spawn(fsdp_worker, args=(world, str(release), str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=world)
    for rank in range(world):
        result = torch.load(tmp_path / f"{rank}.pt", weights_only=False)
        assert result["placement"] == (Shard(1),)
        assert result["seen"] == {"sharded": False, "shape": (tiny.VOCAB, tiny.JOINT_HEAD_CONFIG["hidden_size"])}
        torch.testing.assert_close(*result["logits"])
        assert {name.split(".")[-2] for name in result["gradients"] if "parametrizations" in name} == set(SCALARS)
        for name, (gradient, expected) in result["gradients"].items():
            torch.testing.assert_close(gradient, expected, rtol=2e-2, atol=1e-4, msg=name)
