"""Clef-Flash: the joint schema head against vLLM's, the model class, its selection and its loading, on a tiny release
(clef_flash_release.py).

The backbone's kernels need CUDA, so on the CPU the forward runs stand-ins for them that, like the kernels, mix tokens
causally within each packed sequence and read all their inputs."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from huggingface_hub import constants, errors, hf_hub_download, try_to_load_from_cache
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint import load as dcp_load
from torch.distributed.tensor import DTensor, Shard
from transformers import AutoConfig

import prime_rl.trainer.parallel_dims as parallel_dims_module
from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.model import configure_trainable_parameters, freeze_vision_encoder, get_model, setup_fsdp
from prime_rl.trainer.models.fusions import apply_model_fusions, write_back_loaded_packed_parameters
from prime_rl.trainer.models.layers import fla_ops
from prime_rl.trainer.models.qwen3_5.attention import Qwen3_5Attention
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import JointSchemaHead, joint_schema_indices, parse_joint_schema
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import (
    HEAD,
    SCALARS,
    ClefFlashForJointSchema,
    joint_head_config_on_the_hub,
    load_joint_head,
    prime_name,
    read_joint_head_config,
)
from prime_rl.trainer.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from prime_rl.trainer.models.qwen3_5.vision import Qwen3_5VisionAttention
from prime_rl.trainer.parallel_dims import get_parallel_dims
from tests.unit.train.models.qwen3_5.clef_flash_release import (
    JOINT_HEAD_CONFIG,
    VOCAB,
    clef_config,
    tiny_config,
    write_release,
)

# Records of a packed row: (length, each question's option count). One option alone, as a choice may have.
RECORDS = [(23, [2]), (41, [3, 1, 5]), (30, [4, 2])]
PADDING = 6


def varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, **kwargs):
    """Flash attention's varlen call on ``[tokens, heads, dim]``, sequence by sequence."""
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    bounds = cu_seqlens_q.tolist()
    return torch.cat(
        [
            F.scaled_dot_product_attention(
                *(t[start:end].transpose(0, 1) for t in (q, k, v)), is_causal=causal
            ).transpose(0, 1)
            for start, end in zip(bounds, bounds[1:])
        ]
    )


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
    """A decayed linear attention in place of the gated delta rule."""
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


def build(directory: Path, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """The model ``directory`` selects, on the meta device, as the trainer builds it."""
    return get_model(ModelConfig(name=str(directory), attn="flash_attention_2"), dtype=dtype)


def load_release(model: torch.nn.Module, directory: Path, no_dist: bool = True) -> None:
    """The release's weights, loaded as the trainer loads them: the backbone from the shards, then the head file."""
    model.to_empty(device="cpu")
    model.init_buffers_post_meta()
    backbone = {name: tensor for name, tensor in model.state_dict().items() if not name.startswith(HEAD)}
    dcp_load(backbone, storage_reader=HuggingFaceStorageReader(path=str(directory)), no_dist=no_dist)
    write_back_loaded_packed_parameters(model, backbone)
    load_joint_head(model, directory)


def fuse(model: torch.nn.Module, directory: Path) -> None:
    """The runtime fusions setup_model applies by default."""
    assert "qkv" in apply_model_fusions(model, ModelConfig(name=str(directory)).fusions.enabled)


def head_loaded(head: JointSchemaHead, directory: Path) -> bool:
    """Whether every tensor of the head file is in the head, gathered if sharded."""

    def full(name: str) -> torch.Tensor:
        parameter = head.get_parameter(class_name(name).removeprefix(HEAD))
        return parameter.full_tensor() if isinstance(parameter, DTensor) else parameter

    return all(
        torch.equal(full(name), tensor.float().reshape(full(name).shape))
        for name, tensor in load_file(directory / "joint_head.safetensors").items()
    )


def class_name(name: str) -> str:
    """A release tensor's name in the class."""
    if name.startswith(("model.", "lm_head.")):
        return name
    return prime_name(name) if name in SCALARS else f"{HEAD}{name}"


def release_head(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The model's head as the release stores it."""
    state = model.convert_to_hf({name: tensor.detach() for name, tensor in model.state_dict().items()})
    return {name.removeprefix(HEAD): tensor for name, tensor in state.items() if name.startswith(HEAD)}


def clef_records(seed: int = 0) -> list[dict]:
    """The records' ``clef`` entries, each question's instructions and options in spans of 1 or 2 tokens, counted from
    the record's end as the renderer sends them."""
    generator = np.random.default_rng(seed)
    records = []
    for index, (length, counts) in enumerate(RECORDS):
        question_spans, option_spans, cursor = [], [], 1
        for count in counts:
            for spans in [question_spans] + [option_spans] * count:
                width = int(generator.integers(1, 3))
                spans.append([cursor - length, cursor + width - length])
                cursor += width + 1
        assert cursor <= length
        schema = {
            "question_types": [int(t) for t in generator.integers(0, 3, len(counts))],
            "question_spans": question_spans,
            "option_spans": option_spans,
            "option_counts": counts,
        }
        records.append({"id": f"r{index}", "len": length, "joint_schema": schema})
    return records


def packed_row(records: list[dict], seed: int = 0) -> dict:
    """The records back to back in one row, with the packer's padding in the last sequence."""
    generator = torch.Generator().manual_seed(seed)
    lengths = [record["len"] for record in records]
    input_ids = torch.randint(0, VOCAB, (1, sum(lengths) + PADDING), generator=generator)
    position_ids = torch.cat([torch.arange(length) for length in [*lengths, PADDING]])[None]
    seq_lens = torch.tensor([*lengths[:-1], lengths[-1] + PADDING])
    return {"input_ids": input_ids, "position_ids": position_ids, "seq_lens": seq_lens, "clef": records}


def cross_entropy(logits: torch.Tensor, records: list[dict]) -> torch.Tensor:
    """Each question's cross-entropy against its first option, summed."""
    losses, offset = [], 0
    for record in records:
        for count in record["joint_schema"]["option_counts"]:
            losses.append(-logits[offset : offset + count].log_softmax(0)[0])
            offset += count
    return torch.stack(losses).sum()


@pytest.fixture(autouse=True)
def ask_the_hub_afresh():
    joint_head_config_on_the_hub.cache_clear()
    yield
    joint_head_config_on_the_hub.cache_clear()


@pytest.fixture
def release(tmp_path) -> tuple[Path, dict[str, torch.Tensor]]:
    directory = tmp_path / "release"
    return directory, write_release(directory)


@pytest.fixture
def model(release, monkeypatch) -> ClefFlashForJointSchema:
    """The release in float32 on the CPU."""
    model = build(release[0])
    load_release(model, release[0])
    use_cpu_kernels(model, monkeypatch.setattr)
    return model


@pytest.fixture
def vllm(monkeypatch):
    module = pytest.importorskip("vllm.model_executor.models.clef_joint_schema")
    # A CUDA build of vLLM stages host-to-device copies in pinned memory, which needs a GPU
    monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
    return module


def schemas() -> list[tuple[dict | None, int]]:
    """Joint schemas with their prompt lengths: the records', then invalid ones."""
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


def test_the_forward_equals_vllms_pooler_on_each_record_in_float32(model, vllm):
    """The class's forward on a packed row, against vLLM's head run as its pooler runs it on each record's hidden states,
    with the same weights."""
    from vllm.utils.torch_utils import async_tensor_h2d

    reference = vllm.JointSchemaHead(**JOINT_HEAD_CONFIG)
    reference.load_state_dict(release_head(model))
    records = clef_records()
    row = packed_row(records)
    captured = {}

    def keep_hidden_states(module, args, output):
        output.last_hidden_state.retain_grad()
        captured["hidden"] = output.last_hidden_state

    model.model.register_forward_hook(keep_hidden_states)
    logits = model(**row)
    cross_entropy(logits, records).backward()

    hidden_states = captured["hidden"][0].detach().clone().requires_grad_()
    lm_head = model.lm_head.weight.detach()
    expected, start = [], 0
    for record in records:
        hidden = hidden_states[start : start + record["len"]]
        token_ids = row["input_ids"][0, start : start + record["len"]]
        parsed = vllm.parse_joint_schema({"joint_schema": record["joint_schema"]}, hidden.shape[0])
        schema, lexical_ids, lexical_span_ids = vllm.JointSchemaPooler._indices(*parsed, hidden.device)
        lexical = vllm.segment_mean(
            F.embedding(async_tensor_h2d(token_ids[lexical_ids], hidden.device), lm_head),
            lexical_span_ids,
            schema.span_lengths[len(parsed[0]) :],
        )
        expected.append(reference(hidden, lexical, schema).float())
        start += record["len"]
    expected = torch.cat(expected)
    cross_entropy(expected, records).backward()

    assert logits.dtype == torch.float32 and logits.shape == (sum(sum(counts) for _, counts in RECORDS),)
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(captured["hidden"].grad[0], hidden_states.grad, rtol=1e-5, atol=1e-5)


def test_a_packed_row_equals_each_record_alone(model):
    records = clef_records()
    row = packed_row(records)
    embeddings = {}

    def keep_embeddings(module, args, output):
        output.retain_grad()
        embeddings["row"] = output

    hook = model.model.language_model.embed_tokens.register_forward_hook(keep_embeddings)
    logits = model(**row)
    hook.remove()
    cross_entropy(logits, records).backward()

    alone, start = [], 0
    for record in records:
        end = start + record["len"]
        alone.append(
            model(
                row["input_ids"][:, start:end],
                torch.arange(record["len"])[None],
                seq_lens=torch.tensor([record["len"]]),
                clef=[record],
            )
        )
        start = end
    torch.testing.assert_close(logits, torch.cat(alone), rtol=1e-5, atol=1e-5)
    # Every record token reaches the logits; the padding does not
    grad = embeddings["row"].grad[0]
    assert grad[:-PADDING].abs().sum(-1).gt(0).all() and grad[-PADDING:].eq(0).all()


def test_one_backward_reaches_every_trainable_parameter(model, release):
    # As the trainer sets up a text-only run
    freeze_vision_encoder(configure_trainable_parameters(model, ModelConfig(name=str(release[0]))))
    records = clef_records()
    cross_entropy(model(**packed_row(records)), records).backward()

    parameters = dict(model.named_parameters())
    frozen = {name for name, parameter in parameters.items() if not parameter.requires_grad}
    assert frozen == {"lm_head.weight"} | {name for name in parameters if name.startswith("model.visual.")}
    assert [name for name in parameters if name not in frozen and parameters[name].grad is None] == []
    assert [name for name in parameters if name not in frozen and not parameters[name].grad.any()] == []
    # A bias added to every option leaves each question's softmax unchanged, so its gradient is zero up to rounding
    assert parameters[f"{HEAD}residual_scorer.3.bias"].grad.abs().max() < 1e-6


def test_a_stock_qwen3_5_beside_joint_head_config_selects_clef_flash(release):
    directory, _ = release
    model = build(directory)
    assert type(model) is ClefFlashForJointSchema
    # Rewritten in memory only, as vLLM does; the release's config.json stays stock
    assert model.config.architectures == ["ClefFlashForJointSchema"]
    assert model.config.joint_head_config == JOINT_HEAD_CONFIG
    assert json.loads((directory / "config.json").read_text())["architectures"] == ["Qwen3_5ForConditionalGeneration"]


@pytest.mark.parametrize(
    "architectures", [["ColQwen3_5"], ["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"], None]
)
def test_other_architectures_beside_joint_head_config_build_qwen3_5(release, architectures):
    directory, _ = release
    config = json.loads((directory / "config.json").read_text())
    config["architectures"] = architectures
    (directory / "config.json").write_text(json.dumps(config))
    assert read_joint_head_config(str(directory), AutoConfig.from_pretrained(directory)) is None
    assert type(build(directory)) is Qwen3_5ForCausalLM


def test_a_stock_qwen3_5_without_joint_head_config_builds_qwen3_5(release):
    directory, _ = release
    (directory / "joint_head_config.json").unlink()
    assert type(build(directory)) is Qwen3_5ForCausalLM


def test_offline_without_a_cache_answer_is_not_clef_flash(monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    def ask_the_hub(*args, **kwargs):
        raise AssertionError("asked the Hub offline")

    monkeypatch.setattr("prime_rl.trainer.models.qwen3_5.modeling_clef_flash.file_exists", ask_the_hub)
    assert read_joint_head_config("prime-rl-tests/not-cached", tiny_config()) is None


# The HTTP library the Hub client is built on, which differs by platform
http = sys.modules[errors.HTTPError.__module__]
REQUEST = http.Request("HEAD", "https://huggingface.co/prime-rl-tests/unreachable")


@pytest.mark.parametrize(
    "error",
    [
        http.ConnectError("connection refused", request=REQUEST),
        http.ReadTimeout("timed out", request=REQUEST),
        errors.HfHubHTTPError("503 Service Unavailable", response=http.Response(503, request=REQUEST)),
    ],
)
def test_a_hub_that_cannot_answer_is_not_clef_flash_and_is_asked_once(monkeypatch, error):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise error

    monkeypatch.setattr("prime_rl.trainer.models.qwen3_5.modeling_clef_flash.file_exists", fail)
    for _ in range(2):
        assert read_joint_head_config("prime-rl-tests/unreachable", tiny_config()) is None
    assert len(calls) == 1


def test_the_class_refuses_what_it_cannot_train():
    missing = clef_config()
    del missing.joint_head_config["width"]
    cases = [
        (clef_config(tied=True), ValueError, "freezes its LM head, so it must be untied"),
        (clef_config(hidden_size=32), ValueError, "has hidden_size 32, but the backbone's is 64"),
        (clef_config(dropout=0.1), TypeError, "dropout"),
        (missing, TypeError, "width"),
    ]
    for config, error, match in cases:
        with torch.device("meta"), pytest.raises(error, match=match):
            ClefFlashForJointSchema(config)


def test_the_published_release_builds_on_meta_from_its_cached_configs(monkeypatch):
    """Cloudflare/clef-flash's config files, cached as the launcher pre-downloads them, build the class with the
    tensors its weight index names."""
    repo = "Cloudflare/clef-flash"
    files = ("config.json", "joint_head_config.json", "model.safetensors.index.json")
    if not all(isinstance(try_to_load_from_cache(repo, file), str) for file in files):
        pytest.skip(f"{repo}'s config files are not in the Hugging Face cache")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    model = get_model(ModelConfig(name=repo, attn="flash_attention_2"))
    assert type(model) is ClefFlashForJointSchema and model.config.text_config.hidden_size == 4096
    assert model.config.joint_head_config["hidden_size"] == 4096 and model.model.visual is not None

    index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text())["weight_map"]
    state = model.state_dict()
    assert {name for name in state if not name.startswith(HEAD)} == {
        name for name in index if not name.startswith("mtp.")
    }
    head = JointSchemaHead(**model.config.joint_head_config).state_dict()
    assert {name for name in state if name.startswith(HEAD)} == {class_name(name) for name in head}
    for scalar in SCALARS:
        assert state[prime_name(scalar)].shape == (1,)


def test_the_release_loads_beside_its_head_file(release):
    directory, weights = release
    model = build(directory)
    load_release(model, directory)

    state = model.state_dict()
    assert set(state) == {class_name(name) for name in weights}
    for name, tensor in weights.items():
        assert torch.equal(state[class_name(name)], tensor.float().reshape(state[class_name(name)].shape)), name
    for scalar in SCALARS:
        assert state[prime_name(scalar)].shape == (1,)
        assert model.pooler.head.get_parameter(f"parametrizations.{scalar}.original").shape == (1,)
        assert getattr(model.pooler.head, scalar).shape == ()
    assert {name for name, parameter in model.named_parameters() if not parameter.requires_grad} == {"lm_head.weight"}
    # The conversion back gives the file's names and shapes
    assert {name: tensor.shape for name, tensor in release_head(model).items()} == {
        name: tensor.shape for name, tensor in load_file(directory / "joint_head.safetensors").items()
    }


def test_the_head_loads_into_a_model_with_the_default_fusions(release):
    directory, _ = release
    model = build(directory)
    fuse(model, directory)
    load_release(model, directory)
    assert head_loaded(model.pooler.head, directory)


def test_a_head_file_without_every_head_tensor_is_refused(release):
    directory, _ = release
    head = load_file(directory / "joint_head.safetensors")
    del head["residual_gate"]
    head["extra.weight"] = torch.zeros(1)
    save_file(head, directory / "joint_head.safetensors", metadata={"format": "pt"})
    model = build(directory)
    model.to_empty(device="cpu")
    with pytest.raises(ValueError, match="missing .*residual_gate.*unexpected .*extra.weight"):
        load_joint_head(model, directory)


def fsdp_worker(rank: int, world: int, release: str, init_file: str, out_dir: str) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world))
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    parallel_dims_module.device_type = "cpu"  # the mesh is built on CUDA by default
    config = ModelConfig(name=release, attn="flash_attention_2", ep=1, compile=None)
    # As setup_model builds and loads it, with the weights on the CPU
    model = build(Path(release))
    fuse(model, Path(release))
    freeze_vision_encoder(configure_trainable_parameters(model, config))
    setup_fsdp(model, config, get_parallel_dims(config))
    load_release(model, Path(release), no_dist=False)
    use_cpu_kernels(model)
    head = model.pooler.head
    loaded = head_loaded(head, Path(release))

    # The unsharded model, in the bfloat16 FSDP computes in
    reference = build(Path(release))
    load_release(reference, Path(release), no_dist=False)
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
    use_cpu_kernels(reference)

    seen = {}

    def read_lm_head(module, args):
        weight = model.lm_head.weight
        seen.update(sharded=isinstance(weight, DTensor), shape=tuple(weight.shape))

    head.register_forward_pre_hook(read_lm_head)
    records = clef_records()
    logits = model(**packed_row(records))
    cross_entropy(logits, records).backward()
    expected = reference(**packed_row(records))
    cross_entropy(expected, records).backward()

    gradients = {
        name: (parameter.grad.full_tensor(), reference.pooler.head.get_parameter(name).grad.float())
        for name, parameter in head.named_parameters()
    }
    result = {
        "placement": head.residual_scorer[3].weight.placements,
        "loaded": loaded,
        "seen": seen,
        "logits": (logits.detach(), expected.detach()),
        "gradients": gradients,
    }
    torch.save(result, os.path.join(out_dir, f"{rank}.pt"))
    dist.destroy_process_group()


def test_under_fsdp_the_head_loads_reads_the_gathered_lm_head_and_trains(release, tmp_path):
    world = 2
    args = (world, str(release[0]), str(tmp_path / "rendezvous"), str(tmp_path))
    mp.spawn(fsdp_worker, args=args, nprocs=world, join=True)
    for rank in range(world):
        result = torch.load(tmp_path / f"{rank}.pt", weights_only=False)
        assert result["placement"] == (Shard(1),)
        assert result["loaded"]
        assert result["seen"] == {"sharded": False, "shape": (VOCAB, JOINT_HEAD_CONFIG["hidden_size"])}
        torch.testing.assert_close(*result["logits"])
        assert {name.split(".")[-2] for name in result["gradients"] if "parametrizations" in name} == set(SCALARS)
        for name, (gradient, expected) in result["gradients"].items():
            torch.testing.assert_close(gradient, expected, rtol=2e-2, atol=1e-4, msg=name)
