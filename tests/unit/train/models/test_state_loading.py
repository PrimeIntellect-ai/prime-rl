import json
import re
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import LlamaConfig, Qwen3Config

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import load_dcp_from_hf
from prime_rl.trainer.models import (
    _CUSTOM_CAUSAL_LM_MODELS,
    AfmoeConfig,
    DeepseekV4Config,
    DeepseekV41Config,
    DeepseekV41TextConfig,
    Glm4MoeConfig,
    Glm5NextConfig,
    Glm5NextTextConfig,
    GlmMoeDsaConfig,
    GptOssConfig,
    Inkling2Config,
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
    LagunaConfig,
    MiniMaxM2Config,
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
    NemotronHConfig,
    NemotronHOmniConfig,
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3_8FlashNextConfig,
    Qwen3_8FlashNextTextConfig,
    Qwen3MoeConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    custom_causal_lm_from_config,
)
from prime_rl.trainer.models.conversion_ops import ConvOp, Rename, Stack, apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.dequantize import Dequantize, dequantize_weight
from prime_rl.trainer.models.gpt_oss.converting_gpt_oss import conversion_chain as gpt_oss_chain
from prime_rl.trainer.models.inkling2.converting_inkling2 import conversion_chain as inkling2_chain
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


def test_streaming_load_uses_index_json_and_ignores_extra_safetensors(tmp_path):
    ops, prime, hf = make_case("laguna_stack")
    save_shards(hf, tmp_path)
    weight_map = {}
    for shard_idx in range(2):
        shard_name = f"model-{shard_idx}.safetensors"
        with safe_open(tmp_path / shard_name, framework="pt") as handle:
            for key in handle.keys():
                weight_map[key] = shard_name
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    # Extra unindexed files (e.g. consolidated.safetensors) must be ignored even if corrupt.
    (tmp_path / "consolidated.safetensors").write_bytes(b"not a valid safetensors file")

    state_dict = {key: torch.zeros_like(value) for key, value in prime.items()}
    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)

    torch.testing.assert_close(state_dict, prime, rtol=0, atol=0)


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_quantized_scale_sibling_keeps_fast_expert_reads(mesh, tmp_path, monkeypatch):
    """A block-quantized weight+scale dequantized in conversion_chain reads whole without forcing experts to read whole."""
    ops, prime, hf = make_case("laguna_stack")
    ops = [
        *ops,
        Dequantize("model.layers.0.engram.embed.weight"),
        Rename("model.layers.0.engram.embed.weight", "model.ngram.tables.0.weight"),
    ]
    engram_w = torch.randn(8, 16, generator=torch.Generator().manual_seed(1)).to(torch.float8_e4m3fn)
    engram_s = torch.full((2, 2), 2.0, dtype=torch.float32).to(torch.float8_e8m0fnu)
    hf["model.layers.0.engram.embed.weight"] = engram_w
    hf["model.layers.0.engram.embed.scale"] = engram_s

    model = stub_model(ops)
    expected_full = apply_hf_to_prime({k: v.clone() for k, v in hf.items()}, ops)
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in expected_full.items()}
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()

    load_converted_state_dict(model, state_dict, tmp_path, to_prime=True)

    local = {key: value.to_local() for key, value in state_dict.items()}
    expected = {key: value[local_box(state_dict[key])] for key, value in expected_full.items()}
    torch.testing.assert_close(local, expected, rtol=0, atol=0)
    expert_reads = {key for key, _, _ in reads if ".experts." in key and key.endswith(".weight")}
    assert expert_reads == {
        f"model.layers.0.mlp.experts.{expert}.{proj}.weight"
        for expert in (2 * rank, 2 * rank + 1)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    assert ("model.layers.0.engram.embed.weight", None, None) in reads
    assert ("model.layers.0.engram.embed.scale", None, None) in reads


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_quantized_experts_read_only_local_experts(mesh, tmp_path, monkeypatch):
    """Quantized MoE experts with .scale siblings still load only this rank's local experts."""
    ops, _, hf = make_case("laguna_stack")
    ops = [
        *(
            Dequantize(f"model.layers.0.mlp.experts.{{e}}.{proj}.weight")
            for proj in ("gate_proj", "up_proj", "down_proj")
        ),
        *ops,
    ]
    gen = torch.Generator().manual_seed(2)
    for key in list(hf):
        if ".experts." in key and key.endswith(".weight"):
            shape = hf[key].shape
            hf[key] = torch.randint(-128, 128, (shape[0], shape[1] // 2), generator=gen, dtype=torch.int8)
            hf[key.removesuffix(".weight") + ".scale"] = torch.ones((shape[0], 1), dtype=torch.float32).to(
                torch.float8_e8m0fnu
            )

    model = stub_model(ops)
    expected_full = apply_hf_to_prime({k: v.clone() for k, v in hf.items()}, ops)
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in expected_full.items()}
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()

    load_converted_state_dict(model, state_dict, tmp_path, to_prime=True)

    local = {key: value.to_local() for key, value in state_dict.items()}
    expected = {key: value[local_box(state_dict[key])] for key, value in expected_full.items()}
    torch.testing.assert_close(local, expected, rtol=0, atol=0)
    expert_reads = {
        key for key, _, _ in reads if ".experts." in key and (key.endswith(".weight") or key.endswith(".scale"))
    }
    assert expert_reads == {
        f"model.layers.0.mlp.experts.{expert}.{proj}.{suffix}"
        for expert in (2 * rank, 2 * rank + 1)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "scale")
    }


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_per_unit_fallback_keeps_healthy_units_fast(mesh, tmp_path, monkeypatch):
    """When one unit's row reads fail to convert, only that unit falls back while experts stay sharded."""
    ops, _, hf = make_case("laguna_stack")
    ops = [
        *ops,
        FixedReshape("model.layers.0.custom.weight", (8, 16)),
        Rename("model.layers.0.custom.weight", "model.layers.0.custom_out.weight"),
    ]
    hf["model.layers.0.custom.weight"] = torch.randn(8, 16, generator=torch.Generator().manual_seed(3))

    model = stub_model(ops)
    expected_full = apply_hf_to_prime({k: v.clone() for k, v in hf.items()}, ops)
    save_shards(hf, tmp_path)
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in expected_full.items()}
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()

    load_converted_state_dict(model, state_dict, tmp_path, to_prime=True)

    local = {key: value.to_local() for key, value in state_dict.items()}
    expected = {key: value[local_box(state_dict[key])] for key, value in expected_full.items()}
    torch.testing.assert_close(local, expected, rtol=0, atol=0)
    expert_reads = {key for key, _, _ in reads if ".experts." in key and key.endswith(".weight")}
    assert expert_reads == {
        f"model.layers.0.mlp.experts.{expert}.{proj}.weight"
        for expert in (2 * rank, 2 * rank + 1)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    assert ("model.layers.0.custom.weight", None, None) in reads


@dataclass
class FixedReshape(ConvOp):
    """Claims to preserve rows but reshapes to a fixed shape, so a row slice fails to convert."""

    key: str
    shape: tuple[int, ...]
    preserves_rows = True

    def hf_to_prime(self, sd):
        if self.key in sd:
            sd[self.key] = sd.pop(self.key).reshape(self.shape)

    def prime_to_hf(self, sd):
        return None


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
    return SimpleNamespace(config=None, conversion_chain=lambda config: ops)


def truncate(path):
    data = path.read_bytes()
    path.write_bytes(data[:-4])


def _inkling2_text_config() -> dict:
    return dict(
        vocab_size=160,
        unpadded_vocab_size=150,
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        local_layer_ids=[0, 1, 2, 4, 5, 6],
        d_rel=4,
        rel_extent=12,
        log_scaling_n_floor=4,
        qk_l2_clip_threshold=8.0,
        rel_l2_clip_threshold=4.0,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
    )


SUPPORTED_MODEL_CONFIGS = {
    "llama": lambda: LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    ),
    "qwen3": lambda: Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    ),
    "qwen3_moe": lambda: Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
    ),
    "qwen3_5": lambda: Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
    ),
    "qwen3_5_moe": lambda: Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
    ),
    "qwen3_8_flash_next": lambda: Qwen3_8FlashNextTextConfig(
        vocab_size=32,
        bos_token_id=31,
        eos_token_id=31,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        hc_count=2,
        hc_lowrank=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=3,
    ),
    "qwen4_moe": lambda: Qwen4MoeTextConfig(
        vocab_size=32,
        bos_token_id=31,
        eos_token_id=31,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        hc_count=2,
        hc_lowrank=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=3,
    ),
    "afmoe": lambda: AfmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        global_attn_every_n_layers=2,
        sliding_window=16,
    ),
    "deepseek_v4": lambda: DeepseekV4Config(
        vocab_size=64,
        hidden_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=32,
        num_key_value_heads=1,
        dsa_backend="tilelang",
        head_dim=32,
        q_lora_rank=64,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        max_position_embeddings=256,
        sliding_window=6,
        o_groups=2,
        o_lora_rank=16,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 8},
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        num_hash_layers=1,
    ),
    "deepseek_v41": lambda: DeepseekV41TextConfig(
        vocab_size=64,
        hidden_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=32,
        head_dim=32,
        q_lora_rank=64,
        o_lora_rank=16,
        o_groups=2,
        partial_rotary_factor=0.5,
        max_position_embeddings=512,
        sliding_window=6,
        compress_ratios=[0, 2, 2, 1, 1, 1],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3, 5],
        candidate_source_layer_id=3,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        index_n_heads=16,
        index_head_dim=64,
        index_topk=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        engram_layer_ids=[1, 4],
        engram_num_embeddings=[240, 306],
        engram_max_ngram_size=3,
        engram_vocab_size=50,
        engram_n_heads=2,
        engram_head_dim=16,
        engram_compressed_vocab_size=64,
    ),
    "glm4_moe": lambda: Glm4MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
    ),
    "glm_moe_dsa": lambda: GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        dsa_backend="tilelang",
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
    ),
    "glm5_next": lambda: Glm5NextTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "sparse"],
        linear_attn_config={"num_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
        q_lora_rank=8,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=128,
        index_topk=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        hc_mult=2,
        pad_token_id=0,
        topk_method="noaux_tc",
    ),
    "gpt_oss": lambda: GptOssConfig(
        num_hidden_layers=2,
        num_local_experts=4,
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        num_experts_per_tok=2,
        sliding_window=4,
        rope_parameters={"rope_type": "default", "rope_theta": 150000.0},
        use_cache=False,
    ),
    "inkling2": lambda: Inkling2Config(text_config=_inkling2_text_config()),
    "inkling2_loop": lambda: Inkling2LoopConfig(
        text_config=_inkling2_text_config() | {"loop_config": dict(core_start=2, core_end=6, num_passes=3, gate_rank=4)}
    ),
    "laguna": lambda: LagunaConfig(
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
    ),
    "minimax_m2": lambda: MiniMaxM2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rotary_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
    ),
    "muse_glimmer": lambda: MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ),
    "nemotron_h": lambda: NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        intermediate_size=64,
        expand=2,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=1,
        conv_kernel=4,
        chunk_size=16,
        n_routed_experts=4,
        n_shared_experts=1,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        moe_latent_size=16,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        hybrid_override_pattern="ME*E",
    ),
    "deepseek_v41_composite": lambda: DeepseekV41Config(text_config=SUPPORTED_MODEL_CONFIGS["deepseek_v41"]()),
    "glm5_next_composite": lambda: Glm5NextConfig(text_config=SUPPORTED_MODEL_CONFIGS["glm5_next"]()),
    "muse_glimmer_composite": lambda: MuseGlimmerConfig(text_config=SUPPORTED_MODEL_CONFIGS["muse_glimmer"]()),
    "nemotron_h_omni": lambda: NemotronHOmniConfig(llm_config=SUPPORTED_MODEL_CONFIGS["nemotron_h"]()),
    "qwen3_5_composite": lambda: Qwen3_5Config(
        text_config=SUPPORTED_MODEL_CONFIGS["qwen3_5"](), language_model_only=True
    ),
    "qwen3_5_moe_composite": lambda: Qwen3_5MoeConfig(
        text_config=SUPPORTED_MODEL_CONFIGS["qwen3_5_moe"](), language_model_only=True
    ),
    "qwen3_8_flash_next_composite": lambda: Qwen3_8FlashNextConfig(
        text_config=SUPPORTED_MODEL_CONFIGS["qwen3_8_flash_next"](), language_model_only=True
    ),
    "qwen4_moe_composite": lambda: Qwen4MoeConfig(
        text_config=SUPPORTED_MODEL_CONFIGS["qwen4_moe"](), language_model_only=True
    ),
    "inkling2_text": lambda: Inkling2TextConfig(**_inkling2_text_config()),
    "inkling2_loop_text": lambda: Inkling2LoopTextConfig(
        **(_inkling2_text_config() | {"loop_config": dict(core_start=2, core_end=6, num_passes=3, gate_rank=4)})
    ),
}


def _dummy_tensor(meta_tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    if meta_tensor.is_floating_point():
        return torch.randn(meta_tensor.shape, generator=generator).to(meta_tensor.dtype)
    if meta_tensor.dtype == torch.bool:
        return torch.randint(0, 2, meta_tensor.shape, generator=generator, dtype=torch.bool)
    return torch.randint(0, 8, meta_tensor.shape, generator=generator, dtype=meta_tensor.dtype)


def test_every_registered_config_is_covered_by_streaming_parity():
    covered = {type(make_config()) for make_config in SUPPORTED_MODEL_CONFIGS.values()}
    assert covered == {config_cls for config_cls, _ in _CUSTOM_CAUSAL_LM_MODELS}


@pytest.mark.parametrize("to_prime", [True, False])
@pytest.mark.parametrize("arch", SUPPORTED_MODEL_CONFIGS)
def test_all_supported_models_stream_bitwise_identical(arch, to_prime, tmp_path):
    with torch.device("meta"):
        model = custom_causal_lm_from_config(SUPPORTED_MODEL_CONFIGS[arch]())
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    if to_prime:
        source = model.convert_to_hf({key: tensor.clone() for key, tensor in seed_prime.items()})
        expected = apply_hf_to_prime(
            {key: tensor.clone() for key, tensor in source.items()}, model.conversion_chain(model.config)
        )
        assert set(expected) == set(seed_prime), f"{arch}: conversion dropped model weights"
    else:
        source = seed_prime
        expected = model.convert_to_hf({key: tensor.clone() for key, tensor in source.items()})
    save_shards(source, tmp_path)

    # Unsharded parity.
    state_dict = {key: torch.zeros_like(tensor) for key, tensor in expected.items()}
    load_converted_state_dict(model, state_dict, tmp_path, to_prime)
    assert state_dict.keys() == expected.keys()
    for key, want in expected.items():
        assert torch.equal(state_dict[key], want), f"{arch} (to_prime={to_prime}): mismatch on {key}"

    # Sharded parity across 3 uneven ranks (e.g. 4 experts -> 2, 2, 0) on both dim 0 and dim 1.
    for rank in range(3):
        dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=3)
        try:
            mesh3 = init_device_mesh("cpu", (3,))
            for shard_dim in (0, 1):
                sharded = {key: sharded_zeros(value, mesh3, shard_dim) for key, value in expected.items()}
                load_converted_state_dict(model, sharded, tmp_path, to_prime)
                for key, want in expected.items():
                    assert torch.equal(sharded[key].to_local(), want[local_box(sharded[key])]), (
                        f"{arch} (to_prime={to_prime}, shard_dim={shard_dim}, rank={rank}): mismatch on {key}"
                    )
        finally:
            dist.destroy_process_group()


def test_empty_expert_shard_skips_expert_reads(tmp_path, monkeypatch):
    """Rank 2 of 3 on 4 experts holds 0 local experts and must neither read experts nor fall back."""
    ops, prime, hf = make_case("laguna_stack")
    save_shards(hf, tmp_path)
    reads = set()
    warnings: list[str] = []
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    monkeypatch.setattr("prime_rl.utils.hf_loading.get_logger", lambda: SimpleNamespace(warning=warnings.append))
    dist.init_process_group("fake", store=FakeStore(), rank=2, world_size=3)
    try:
        mesh3 = init_device_mesh("cpu", (3,))
        state_dict = {key: sharded_zeros(value, mesh3, 0) for key, value in prime.items()}
        load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)
        for key, want in prime.items():
            assert torch.equal(state_dict[key].to_local(), want[local_box(state_dict[key])])
    finally:
        dist.destroy_process_group()

    assert not warnings
    assert reads == {
        ("model.embed_tokens.weight", 12, 16),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", 4, 6),
    }


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_custom_expert_stack_template_reads_only_local_experts(mesh, tmp_path, monkeypatch):
    ops = [
        Stack(
            stacked="model.layers.0.mlp.experts.gate_proj",
            item="model.layers.0.mlp.expert_{e}.gate_proj.weight",
        )
    ]
    generator = torch.Generator().manual_seed(0)
    prime = {"model.layers.0.mlp.experts.gate_proj": torch.randn((4, 6, 8), generator=generator)}
    hf = apply_prime_to_hf(dict(prime), ops)
    save_shards(hf, tmp_path)
    reads = set()
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    rank = dist.get_rank()
    state_dict = {key: sharded_zeros(value, mesh, 0) for key, value in prime.items()}

    load_converted_state_dict(stub_model(ops), state_dict, tmp_path, to_prime=True)

    assert torch.equal(
        state_dict["model.layers.0.mlp.experts.gate_proj"].to_local(),
        prime["model.layers.0.mlp.experts.gate_proj"][local_box(state_dict["model.layers.0.mlp.experts.gate_proj"])],
    )
    assert reads == {
        (f"model.layers.0.mlp.expert_{2 * rank}.gate_proj.weight", None, None),
        (f"model.layers.0.mlp.expert_{2 * rank + 1}.gate_proj.weight", None, None),
    }


def test_fused_gate_up_proj_hf_source_streams_sharded(tmp_path, monkeypatch):
    with torch.device("meta"):
        model = custom_causal_lm_from_config(SUPPORTED_MODEL_CONFIGS["qwen3_moe"]())
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    fused_hf = dict(seed_prime)
    for layer_idx in range(model.config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}.mlp"
        fused_hf[f"{prefix}.gate.weight"] = fused_hf.pop(f"{prefix}.router.gate.weight")
        gate = fused_hf.pop(f"{prefix}.experts.gate_proj")
        up = fused_hf.pop(f"{prefix}.experts.up_proj")
        fused_hf[f"{prefix}.experts.gate_up_proj"] = torch.cat([gate, up], dim=1)
    expected = apply_hf_to_prime(
        {key: tensor.clone() for key, tensor in fused_hf.items()}, model.conversion_chain(model.config)
    )
    save_shards(fused_hf, tmp_path)

    for rank in range(3):
        reads = set()
        monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
        dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=3)
        try:
            mesh3 = init_device_mesh("cpu", (3,))
            sharded = {key: sharded_zeros(value, mesh3, 0) for key, value in expected.items()}
            load_converted_state_dict(model, sharded, tmp_path, to_prime=True)
            for key, want in expected.items():
                assert torch.equal(sharded[key].to_local(), want[local_box(sharded[key])]), key
        finally:
            dist.destroy_process_group()
        gate_up_reads = {entry for entry in reads if entry[0].endswith("experts.gate_up_proj")}
        if rank < 2:
            assert gate_up_reads == {
                (f"model.layers.{i}.mlp.experts.gate_up_proj", 2 * rank, 2 * rank + 2)
                for i in range(model.config.num_hidden_layers)
            }
        else:
            assert not gate_up_reads


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_quantized_deepseek_v4_streams_only_local_experts_and_scales(mesh, tmp_path, monkeypatch):
    with torch.device("meta"):
        model = custom_causal_lm_from_config(SUPPORTED_MODEL_CONFIGS["deepseek_v4"]())
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    hf = model.convert_to_hf({key: tensor.clone() for key, tensor in seed_prime.items()})
    # Quantize every dense matrix to FP8 + a 2x2 grid of block scales and every routed expert to packed MXFP4 + 1x32
    # scales, and dequantize each pair on its own as the reference.
    dequantized = dict(hf)
    dense_keys = []
    for key in [key for key, tensor in hf.items() if key.endswith(".weight") and tensor.ndim == 2]:
        rows, cols = hf[key].shape
        if ".ffn.experts." in key:
            weight = torch.randint(-128, 128, (rows, cols // 2), generator=generator, dtype=torch.int8)
            scale_shape = (rows, cols // 32)
        else:
            weight = hf[key].to(torch.float8_e4m3fn)
            scale_shape = (2, 2)
            dense_keys.append(key)
        scale = torch.randint(125, 130, scale_shape, generator=generator, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        dequantized[key] = dequantize_weight(weight, scale)
        hf[key], hf[key.removesuffix(".weight") + ".scale"] = weight, scale
    expected = apply_hf_to_prime(dequantized, model.conversion_chain(model.config))
    # The published checkpoint's multi-token-prediction heads are quantized too, and dropped.
    hf["mtp.0.attn.wq_a.weight"] = torch.zeros(4, 4).to(torch.float8_e4m3fn)
    hf["mtp.0.attn.wq_a.scale"] = torch.ones(1, 1).to(torch.float8_e8m0fnu)
    # A model truncated with `debug.num_layers` leaves the checkpoint's later quantized layers unloaded.
    beyond_model = f"layers.{model.config.num_hidden_layers}.attn.wq_a"
    hf[f"{beyond_model}.weight"] = torch.zeros(4, 4).to(torch.float8_e4m3fn)
    hf[f"{beyond_model}.scale"] = torch.ones(1, 1).to(torch.float8_e8m0fnu)
    save_shards(hf, tmp_path)

    reads = set()
    warnings: list[str] = []
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    monkeypatch.setattr("prime_rl.utils.hf_loading.get_logger", lambda: SimpleNamespace(warning=warnings.append))
    rank = dist.get_rank()
    sharded = {key: sharded_zeros(value, mesh, 0) for key, value in expected.items()}

    load_converted_state_dict(model, sharded, tmp_path, to_prime=True)

    assert not warnings
    for key, want in expected.items():
        assert torch.equal(sharded[key].to_local(), want[local_box(sharded[key])]), key
    local_experts = {2 * rank, 2 * rank + 1}
    expert_reads = {entry[0] for entry in reads if ".ffn.experts." in entry[0]}
    expected_expert_reads = {
        f"layers.{layer}.ffn.experts.{expert}.{proj}.{kind}"
        for layer in range(model.config.num_hidden_layers)
        for expert in local_experts
        for proj in ("w1", "w2", "w3")
        for kind in ("weight", "scale")
    }
    assert expert_reads == expected_expert_reads
    dense_names = {key.removesuffix(".weight") + suffix for key in dense_keys for suffix in (".weight", ".scale")}
    assert {entry for entry in reads if entry[0] in dense_names} == {(name, None, None) for name in dense_names}


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_quantized_deepseek_v41_engram_tables_stream_only_local_rows(mesh, tmp_path, monkeypatch):
    with torch.device("meta"):
        model = custom_causal_lm_from_config(SUPPORTED_MODEL_CONFIGS["deepseek_v41"]())
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    hf = model.convert_to_hf({key: tensor.clone() for key, tensor in seed_prime.items()})
    # Store the engram tables as the bf16 checkpoint does: fp8 with a scale per block of channels within each row.
    tables = [f"layers.{layer}.engram.embed.weight" for layer in model.config.engram_layer_ids]
    dequantized = dict(hf)
    for key in tables:
        rows, cols = hf[key].shape
        weight = hf[key].to(torch.float8_e4m3fn)
        scale = torch.randint(125, 130, (rows, cols // 8), generator=generator, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        dequantized[key] = dequantize_weight(weight, scale)
        hf[key], hf[key.removesuffix(".weight") + ".scale"] = weight, scale
    expected = apply_hf_to_prime(dequantized, model.conversion_chain(model.config))
    save_shards(hf, tmp_path)

    reads = set()
    warnings: list[str] = []
    monkeypatch.setattr("prime_rl.utils.hf_loading.safe_open", lambda path, framework: SpyHandle(path, reads))
    monkeypatch.setattr("prime_rl.utils.hf_loading.get_logger", lambda: SimpleNamespace(warning=warnings.append))
    rank = dist.get_rank()
    sharded = {key: sharded_zeros(value, mesh, 0) for key, value in expected.items()}

    load_converted_state_dict(model, sharded, tmp_path, to_prime=True)

    assert not warnings
    for key, want in expected.items():
        assert torch.equal(sharded[key].to_local(), want[local_box(sharded[key])]), key
    local_rows = {key: hf[key].shape[0] // WORLD_SIZE for key in tables}
    assert {entry for entry in reads if ".engram.embed." in entry[0]} == {
        (key.removesuffix(".weight") + suffix, rank * rows, (rank + 1) * rows)
        for key, rows in local_rows.items()
        for suffix in (".weight", ".scale")
    }


@pytest.mark.parametrize(
    "quantized", ["layers.0.attn.wq_a.weight", "layers.2.ffn.experts.1.w2.weight", "layers.1.engram.wkv.weight"]
)
def test_quantized_deepseek_v41_weight_outside_engram_tables_is_rejected(quantized, tmp_path):
    with torch.device("meta"):
        model = custom_causal_lm_from_config(SUPPORTED_MODEL_CONFIGS["deepseek_v41"]())
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    hf = model.convert_to_hf({key: tensor.clone() for key, tensor in seed_prime.items()})
    hf[quantized] = hf[quantized].to(torch.float8_e4m3fn)
    hf[quantized.removesuffix(".weight") + ".scale"] = torch.ones((1, 1)).to(torch.float8_e8m0fnu)
    save_shards(hf, tmp_path)
    state_dict = {key: torch.zeros_like(tensor) for key, tensor in seed_prime.items()}

    with pytest.raises(ValueError, match=re.escape(f"{quantized} is quantized; load the bf16 checkpoint")):
        load_converted_state_dict(model, state_dict, tmp_path, to_prime=True)


def test_load_dcp_from_hf_streams_hf_snapshot_without_dcp_load(model, tmp_path, monkeypatch):
    generator = torch.Generator().manual_seed(0)
    seed_prime = {key: _dummy_tensor(tensor, generator) for key, tensor in model.state_dict().items()}
    hf = model.convert_to_hf({key: tensor.clone() for key, tensor in seed_prime.items()})
    expected = apply_hf_to_prime(
        {key: tensor.clone() for key, tensor in hf.items()}, model.conversion_chain(model.config)
    )
    save_shards(hf, tmp_path)

    orig_to_empty = model.to_empty
    monkeypatch.setattr(model, "to_empty", lambda *, device: orig_to_empty(device="cpu"))
    monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr("prime_rl.trainer.model.dcp_load", lambda *args, **kwargs: pytest.fail("dcp_load called"))

    load_dcp_from_hf(model, TrainerModelConfig(name=str(tmp_path)))

    loaded = model.state_dict()
    for key, want in expected.items():
        assert torch.equal(loaded[key], want), key


_ATTENTION_BIAS_HF_SPECS = {
    "llama": (
        transformers.LlamaConfig,
        transformers.LlamaForCausalLM,
        dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        ),
    ),
    "qwen3": (
        transformers.Qwen3Config,
        transformers.Qwen3ForCausalLM,
        dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        ),
    ),
    "qwen3_moe": (
        transformers.Qwen3MoeConfig,
        transformers.Qwen3MoeForCausalLM,
        dict(
            vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
        ),
    ),
    "glm4_moe": (
        transformers.Glm4MoeConfig,
        transformers.Glm4MoeForCausalLM,
        dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            first_k_dense_replace=1,
            n_group=1,
            topk_group=1,
        ),
    ),
}


def _attention_bias_configs(arch: str, attention_bias: bool, *, tie_word_embeddings: bool = False):
    hf_config_cls, hf_model_cls, kwargs = _ATTENTION_BIAS_HF_SPECS[arch]
    shared = dict(kwargs, attention_bias=attention_bias, tie_word_embeddings=tie_word_embeddings)
    prime_cfg_cls = type(SUPPORTED_MODEL_CONFIGS[arch]())
    return prime_cfg_cls(**shared), hf_config_cls(**shared), hf_model_cls


@pytest.mark.parametrize(
    ("arch", "attention_bias", "expect_o_proj_bias"),
    [
        ("llama", True, True),
        ("llama", False, False),
        ("qwen3", True, True),
        ("qwen3_moe", True, True),
        ("qwen3_moe", False, False),
        ("glm4_moe", True, False),
    ],
)
def test_attention_bias_matches_hf_state_dict_keys(arch, attention_bias, expect_o_proj_bias):
    """PrimeRL and HF models expose identical keys and shapes under attention_bias=True/False."""
    prime_cfg, hf_cfg, hf_model_cls = _attention_bias_configs(arch, attention_bias)

    with torch.device("meta"):
        hf_model = hf_model_cls(hf_cfg)
        prime_model = custom_causal_lm_from_config(prime_cfg)

    hf_state = hf_model.state_dict()
    prime_state = prime_model.state_dict()
    hf_as_prime = apply_hf_to_prime(dict(hf_state), prime_model.conversion_chain(prime_cfg))

    qkv_bias_keys = {
        f"model.layers.{layer}.self_attn.{proj}.bias"
        for layer in range(prime_cfg.num_hidden_layers)
        for proj in ("q_proj", "k_proj", "v_proj")
    }
    o_bias_keys = {f"model.layers.{layer}.self_attn.o_proj.bias" for layer in range(prime_cfg.num_hidden_layers)}
    assert (qkv_bias_keys.issubset(prime_state)) is attention_bias
    assert (o_bias_keys.issubset(prime_state)) is expect_o_proj_bias
    assert (o_bias_keys.issubset(hf_state)) is expect_o_proj_bias

    assert {k: v.shape for k, v in prime_state.items()} == {k: v.shape for k, v in hf_as_prime.items()}


@pytest.mark.parametrize("attention_bias", [True, False])
def test_laguna_attention_bias_sets_o_proj_bias(attention_bias):
    """LagunaFlashAttention creates o_proj.bias through AttentionConfig when attention_bias is enabled."""
    cfg = SUPPORTED_MODEL_CONFIGS["laguna"]()
    cfg.attention_bias = attention_bias
    with torch.device("meta"):
        model = custom_causal_lm_from_config(cfg)
    o_bias_keys = {f"model.layers.{layer}.self_attn.o_proj.bias" for layer in range(cfg.num_hidden_layers)}
    assert (o_bias_keys.issubset(model.state_dict())) is attention_bias


@pytest.mark.parametrize(
    ("arch", "tie_word_embeddings"),
    [("llama", False), ("llama", True), ("qwen3_moe", False)],
)
def test_load_dcp_from_hf_preserves_o_proj_bias(arch, tie_word_embeddings, tmp_path, monkeypatch):
    """Loading an HF checkpoint with attention_bias=True preserves all weights including o_proj.bias."""
    _, hf_cfg, hf_model_cls = _attention_bias_configs(arch, True, tie_word_embeddings=tie_word_embeddings)
    hf_model = hf_model_cls(hf_cfg)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in hf_model.parameters():
            param.copy_(_dummy_tensor(param, generator))
    if tie_word_embeddings:
        hf_model.tie_weights()
    hf_model.save_pretrained(tmp_path)
    expected_hf = {k: v.clone() for k, v in hf_model.state_dict().items()}

    loaded_cfg = transformers.AutoConfig.from_pretrained(tmp_path, attn_implementation="flash_attention_2")
    prime_model = custom_causal_lm_from_config(loaded_cfg, dtype=torch.float32)
    if tie_word_embeddings:
        prime_model.tie_weights()
    with torch.no_grad():
        for param in prime_model.parameters():
            param.zero_()

    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    try:
        monkeypatch.setattr("prime_rl.trainer.model.get_dcp_group", lambda: None)
        load_dcp_from_hf(prime_model, TrainerModelConfig(name=str(tmp_path)), materialize=False)
    finally:
        dist.destroy_process_group()

    expected_prime = apply_hf_to_prime(dict(expected_hf), prime_model.conversion_chain(loaded_cfg))
    loaded = prime_model.state_dict()
    assert set(loaded) == set(expected_prime)
    for key, want in expected_prime.items():
        assert torch.equal(loaded[key], want), key

    o_bias_keys = [k for k in expected_hf if k.endswith(".o_proj.bias")]
    assert len(o_bias_keys) == loaded_cfg.num_hidden_layers
    for layer_idx, key in enumerate(sorted(o_bias_keys)):
        o_proj = prime_model.model.layers[layer_idx].self_attn.o_proj
        assert torch.equal(o_proj(torch.zeros(1, o_proj.in_features)).squeeze(0), expected_hf[key])

    roundtrip_hf = prime_model.convert_to_hf({k: v.clone() for k, v in loaded.items()})
    for key in o_bias_keys:
        assert torch.equal(roundtrip_hf[key], expected_hf[key]), key


@pytest.mark.parametrize("mesh", range(WORLD_SIZE), indirect=True)
def test_sharded_streaming_load_preserves_o_proj_bias(mesh, tmp_path):
    """Streaming conversion loads 1D Shard(0) o_proj.bias slices accurately across ranks."""
    prime_cfg, hf_cfg, hf_model_cls = _attention_bias_configs("qwen3_moe", True)
    hf_model = hf_model_cls(hf_cfg)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in hf_model.parameters():
            param.copy_(_dummy_tensor(param, generator))
    hf_state = hf_model.state_dict()
    save_shards(hf_state, tmp_path)

    with torch.device("meta"):
        prime_model = custom_causal_lm_from_config(prime_cfg)
    expected = apply_hf_to_prime(dict(hf_state), prime_model.conversion_chain(prime_cfg))
    sharded = {key: sharded_zeros(value, mesh, 0) for key, value in expected.items()}

    load_converted_state_dict(prime_model, sharded, tmp_path, to_prime=True)

    o_bias_keys = [k for k in expected if k.endswith(".o_proj.bias")]
    assert len(o_bias_keys) == prime_cfg.num_hidden_layers
    for key, want in expected.items():
        assert torch.equal(sharded[key].to_local(), want[local_box(sharded[key])]), key
