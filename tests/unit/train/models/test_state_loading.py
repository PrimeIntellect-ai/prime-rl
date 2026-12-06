import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.testing._internal.distributed.fake_pg import FakeStore

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import load_dcp_from_hf
from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.gpt_oss.converting_gpt_oss import conversion_chain as gpt_oss_chain
from prime_rl.trainer.models.inkling2.converting_inkling2 import conversion_chain as inkling2_chain
from prime_rl.trainer.models.laguna.configuration_laguna import LagunaConfig
from prime_rl.trainer.models.laguna.converting_laguna import conversion_chain as laguna_chain
from prime_rl.trainer.models.laguna.modeling_laguna import LagunaForCausalLM
from prime_rl.trainer.models.qwen3_8_flash_next.converting_qwen3_8_flash_next import (
    conversion_chain as ngram_chain,
)
from prime_rl.utils.hf_loading import load_converted_state_dict

WORLD_SIZE = 2
MOE = {
    "model.layers.0.mlp.router.gate.weight": (4, 8),
    "model.layers.0.mlp.experts.gate_proj": (4, 6, 8),
    "model.layers.0.mlp.experts.up_proj": (4, 6, 8),
    "model.layers.0.mlp.experts.down_proj": (4, 8, 6),
}
CASES = {
    "laguna_stack": (
        laguna_chain(SimpleNamespace(num_hidden_layers=1)),
        torch.float32,
        {
            **MOE,
            "model.embed_tokens.weight": (16, 8),
            "model.layers.0.mlp.router.selection_bias": (4,),
            "model.layers.0.mlp.shared_expert.gate_proj.weight": (6, 8),
        },
    ),
    "gpt_oss_experts": (
        gpt_oss_chain(SimpleNamespace(num_hidden_layers=1)),
        torch.float32,
        {
            **MOE,
            "model.layers.0.mlp.router.gate.bias": (4,),
            "model.layers.0.mlp.experts.gate_proj_bias": (4, 6),
            "model.layers.0.mlp.experts.up_proj_bias": (4, 6),
        },
    ),
    "inkling2_interleaved_gate_up": (
        inkling2_chain(SimpleNamespace(num_hidden_layers=1, loop_core_layers=False)),
        torch.bfloat16,
        {**MOE, "model.embed_tokens.weight": (16, 8), "model.attn_res.mlp_queries.0": (8,)},
    ),
    "ngram_split_concat": (
        ngram_chain(SimpleNamespace(num_hidden_layers=2, ple_layer_ids=[2], split_ngram_parts=2)),
        torch.float32,
        {
            **MOE,
            "model.ngram.tables.1.weight": (10, 8),
            "model.ngram.tables.1.layer_multipliers": (3,),
        },
    ),
}


@pytest.fixture
def model() -> LagunaForCausalLM:
    config = LagunaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts_per_tok=2,
        num_experts=4,
        sliding_window=None,
        layer_types=["full_attention", "full_attention"],
    )
    with torch.device("meta"):
        return LagunaForCausalLM(config)


@pytest.fixture
def mesh(request):
    dist.init_process_group("fake", store=FakeStore(), rank=request.param, world_size=WORLD_SIZE)
    yield init_device_mesh("cpu", (WORLD_SIZE,))
    dist.destroy_process_group()


@pytest.mark.gpu
def test_load_dcp_from_hf_keeps_checkpoint_selection_bias(model, tmp_path, monkeypatch):
    """Checkpoint values for the persistent selection bias must survive loading."""
    expected = torch.tensor([0.1, 0.2, 0.3, 0.4])

    def fake_dcp_load(state_dict, storage_reader=None, process_group=None):
        buffer = state_dict["model.layers.1.mlp.router.selection_bias"]
        buffer.copy_(expected.to(device=buffer.device, dtype=buffer.dtype))

    monkeypatch.setattr("prime_rl.trainer.model.dcp_load", fake_dcp_load)
    monkeypatch.setattr("prime_rl.trainer.model.load_state_dict_keys", lambda path: model.state_dict().keys())
    monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr("prime_rl.trainer.model.get_dcp_group", lambda: None)

    load_dcp_from_hf(model, TrainerModelConfig(name=str(tmp_path)))

    selection_bias = model.model.layers[1].mlp.router.selection_bias
    torch.testing.assert_close(selection_bias.cpu(), expected.to(selection_bias.dtype))


@pytest.mark.parametrize("to_prime", [True, False])
@pytest.mark.parametrize("case", CASES)
def test_streaming_load_matches_whole_dict_conversion(case, to_prime, tmp_path):
    ops, prime, hf = make_case(case)
    source, expected = (hf, prime) if to_prime else (prime, hf)
    save_shards(source, tmp_path)
    state_dict = {key: torch.zeros_like(value) for key, value in expected.items()}

    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime)

    torch.testing.assert_close(state_dict, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shard_dim", [0, 1])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_load_fills_each_local_slice(mesh, case, shard_dim, tmp_path):
    ops, prime, hf = make_case(case)
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, shard_dim) for key, value in prime.items()}

    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)

    local = {key: value.to_local() for key, value in state_dict.items()}
    expected = {key: value[local_box(state_dict[key])] for key, value in prime.items()}
    torch.testing.assert_close(local, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_load_reads_only_local_rows_and_experts(mesh, tmp_path, monkeypatch):
    ops, prime, hf = make_case("laguna_stack")
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in prime.items()}
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()

    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)

    local_experts = (2 * rank, 2 * rank + 1)
    assert reads == {
        ("model.embed_tokens.weight", 8 * rank, 8 * rank + 8),
        ("model.layers.0.mlp.gate.weight", 2 * rank, 2 * rank + 2),
        ("model.layers.0.mlp.experts.e_score_correction_bias", 2 * rank, 2 * rank + 2),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", 3 * rank, 3 * rank + 3),
        *(
            (f"model.layers.0.mlp.experts.{expert}.{proj}.weight", None, None)
            for expert in local_experts
            for proj in ("gate_proj", "up_proj", "down_proj")
        ),
    }


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_ngram_load_reads_only_overlapping_shards(mesh, tmp_path, monkeypatch):
    ops, prime, hf = make_case("ngram_split_concat")
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in prime.items()}
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()

    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)

    ngram_reads = {entry for entry in reads if "ngram_embedding" in entry[0]}
    assert ngram_reads == {(f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{rank}.weight", 0, 5)}


@pytest.mark.parametrize(
    "corrupt, error",
    [
        (lambda path, state_dict: drop_key(path, "model.embed_tokens.weight"), "does not provide"),
        (lambda path, state_dict: (path / "model-1.safetensors").unlink(), "shapes differ"),
        (
            lambda path, state_dict: state_dict.update({"model.embed_tokens.weight": torch.zeros(15, 8)}),
            "shapes differ",
        ),
        (lambda path, state_dict: truncate(path / "model-0.safetensors"), "is truncated"),
        (
            lambda path, state_dict: (path / "model-0.safetensors").write_bytes(
                (1 << 60).to_bytes(8, "little") + b"{}"
            ),
            "corrupt safetensors header",
        ),
        (
            lambda path, state_dict: (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lost": "model-2.safetensors"}})
            ),
            "lists missing",
        ),
    ],
    ids=[
        "missing_key",
        "missing_shard",
        "shape_mismatch",
        "truncated_shard",
        "corrupt_header_length",
        "index_lists_missing_shard",
    ],
)
def test_streaming_load_rejects_incomplete_checkpoints(corrupt, error, tmp_path):
    ops, prime, hf = make_case("laguna_stack")
    save_shards(hf, tmp_path)
    state_dict = {key: torch.zeros_like(value) for key, value in prime.items()}
    corrupt(tmp_path, state_dict)

    with pytest.raises(RuntimeError, match=error):
        load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)


class SpyHandle:
    """A safetensors handle recording each read as ``(key, start, stop)``, ``None`` bounds for a whole tensor."""

    def __init__(self, path, reads):
        self.handle = safe_open(path, framework="pt")
        self.reads = reads

    def __enter__(self):
        self.handle.__enter__()
        return self

    def __exit__(self, *exc_info):
        return self.handle.__exit__(*exc_info)

    def get_slice(self, key):
        return SpySlice(self.handle.get_slice(key), key, self.reads)

    def get_tensor(self, key):
        self.reads.add((key, None, None))
        return self.handle.get_tensor(key)


class SpySlice:
    def __init__(self, inner, key, reads):
        self.inner, self.key, self.reads = inner, key, reads

    def __getitem__(self, rows):
        self.reads.add((self.key, rows.start, rows.stop))
        return self.inner[rows]


def drop_key(path, key):
    for file in path.glob("*.safetensors"):
        with safe_open(file, framework="pt") as handle:
            shard = {name: handle.get_tensor(name) for name in handle.keys() if name != key}
        save_file(shard, file)


def local_box(tensor: DTensor) -> tuple[slice, ...]:
    shape, offset = compute_local_shape_and_global_offset(tensor.shape, tensor.device_mesh, tensor.placements)
    return tuple(slice(start, start + size) for start, size in zip(offset, shape))


def make_case(name: str):
    ops, dtype, shapes = CASES[name]
    generator = torch.Generator().manual_seed(0)
    prime = {key: torch.randn(shape, generator=generator).to(dtype) for key, shape in shapes.items()}
    hf = apply_prime_to_hf(dict(prime), ops)
    return ops, prime, hf


def save_shards(state_dict, path):
    keys = sorted(state_dict)
    for index in range(2):
        shard = {key: state_dict[key].contiguous().clone() for key in keys[index::2]}
        save_file(shard, path / f"model-{index}.safetensors")


def sharded_zeros(tensor, mesh, shard_dim) -> DTensor:
    placement = Shard(shard_dim) if tensor.ndim > shard_dim else Replicate()
    shape, _ = compute_local_shape_and_global_offset(tensor.shape, mesh, [placement])
    return DTensor.from_local(
        torch.zeros(shape, dtype=tensor.dtype),
        mesh,
        [placement],
        run_check=False,
        shape=tensor.shape,
        stride=torch.empty(tensor.shape).stride(),
    )


def stub_model(ops):
    return SimpleNamespace(
        config=None,
        conversion_chain=lambda config: ops,
        convert_to_prime=lambda state_dict: apply_hf_to_prime(state_dict, ops),
        convert_to_hf=lambda state_dict: apply_prime_to_hf(state_dict, ops),
    )


def truncate(path):
    data = path.read_bytes()
    path.write_bytes(data[:-4])
