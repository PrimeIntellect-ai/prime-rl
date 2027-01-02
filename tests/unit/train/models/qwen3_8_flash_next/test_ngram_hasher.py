import pytest
import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

from prime_rl.trainer.models.layers.ngram import NGramEmbeddings
from prime_rl.trainer.models.qwen3_8_flash_next.configuration_qwen3_8_flash_next import (
    Qwen3_8FlashNextTextConfig,
    Qwen4MoeTextConfig,
)
from prime_rl.trainer.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import (
    Qwen3_8FlashNextForCausalLM,
    Qwen3_8FlashNextTextModel,
)
from prime_rl.trainer.models.qwen3_8_flash_next.ngram_hasher import Qwen3_8FlashNextNGramHasher


def _base_config_kwargs(**overrides) -> dict:
    return {
        "vocab_size": 32,
        "bos_token_id": 31,
        "eos_token_id": 31,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "ple_layer_ids": [1, 2],
        "ple_embed_dim": 16,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 17,
        "make_ngram_vocab_size_divisible_by": 8,
        **overrides,
    }


def _hf_ngram_ids(config: Qwen4ExpTextConfig, input_ids: torch.Tensor, ple_layer_index: int = 0) -> torch.Tensor:
    module = Qwen4ExpTextNGramEmbedding(
        config, embedding_dim=16, layer_idx=ple_layer_index, ple_layer_index=ple_layer_index
    )
    with torch.no_grad():
        rows = torch.arange(module.ngram_embedding.weight.shape[0], dtype=torch.float32)
        module.ngram_embedding.weight.copy_(rows[:, None].expand_as(module.ngram_embedding.weight))
        out = module(input_ids, past_key_values=None)
    return out[0].view(input_ids.shape[1], module.ngram_heads, -1)[:, :, 0].long()


@pytest.mark.parametrize("eos_token_id", [31, [31, 30], (31, 30)], ids=["int", "list", "tuple"])
def test_eos_token_id_matches_hf_ngram_embedding(eos_token_id):
    config = Qwen3_8FlashNextTextConfig(**_base_config_kwargs(eos_token_id=eos_token_id))
    hasher = Qwen3_8FlashNextNGramHasher(config)
    embeddings = NGramEmbeddings(hasher, table_indices={0: 0}, head_dim=4)

    assert hasher.pad_token() == 31

    input_ids = torch.tensor([[31, 5, 6, 31, 31, 7, 8, 30, 9]], dtype=torch.long)
    cu_seqlens = torch.tensor([0, input_ids.shape[1]], dtype=torch.int32)
    prime_ids = embeddings.hash(input_ids, cu_seqlens)
    assert prime_ids is not None

    hf_eos = list(eos_token_id) if isinstance(eos_token_id, tuple) else eos_token_id
    hf_config = Qwen4ExpTextConfig(**_base_config_kwargs(eos_token_id=hf_eos))
    hf_ids = _hf_ngram_ids(hf_config, input_ids)

    assert torch.equal(prime_ids[:, 0, :], hf_ids)


def test_list_eos_token_id_packed_documents_segment_starts():
    config = Qwen3_8FlashNextTextConfig(**_base_config_kwargs(eos_token_id=[31, 30]))
    hasher = Qwen3_8FlashNextNGramHasher(config)

    tokens = torch.tensor([10, 31, 11, 12, 13, 30, 31, 14], dtype=torch.long)
    positions = torch.arange(tokens.shape[0], dtype=torch.long)
    cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)

    starts = hasher.segment_starts(positions, cu_seqlens, tokens)
    assert starts.tolist() == [0, 0, 2, 2, 4, 4, 4, 7]


@pytest.mark.parametrize("seed", [0, 42, 1234])
def test_config_seed_matches_hf_multipliers_and_hashes(seed):
    config = Qwen3_8FlashNextTextConfig(**_base_config_kwargs(seed=seed))
    hasher = Qwen3_8FlashNextNGramHasher(config)
    embeddings = NGramEmbeddings(hasher, table_indices={0: 0, 1: 1}, head_dim=4)

    hf_config = Qwen4ExpTextConfig(**_base_config_kwargs(seed=seed))
    input_ids = torch.tensor([[4, 5, 6, 31, 7, 8, 9]], dtype=torch.long)
    cu_seqlens = torch.tensor([0, input_ids.shape[1]], dtype=torch.int32)
    prime_ids = embeddings.hash(input_ids, cu_seqlens)
    assert prime_ids is not None

    for table_index in (0, 1):
        hf_module = Qwen4ExpTextNGramEmbedding(
            hf_config, embedding_dim=16, layer_idx=table_index, ple_layer_index=table_index
        )
        assert hasher.table_multipliers(table_index) == hf_module.layer_multipliers.tolist()
        assert torch.equal(
            prime_ids[:, table_index, :], _hf_ngram_ids(hf_config, input_ids, ple_layer_index=table_index)
        )

    if seed != 1234:
        default_hasher = Qwen3_8FlashNextNGramHasher(Qwen3_8FlashNextTextConfig(**_base_config_kwargs()))
        assert hasher.table_multipliers(0) != default_hasher.table_multipliers(0)


@pytest.mark.parametrize(
    "eos_token_id", [None, [], (), True, [True]], ids=["none", "empty_list", "empty_tuple", "bool", "bool_list"]
)
def test_invalid_eos_token_id_raises(eos_token_id):
    config = Qwen3_8FlashNextTextConfig(**_base_config_kwargs(eos_token_id=eos_token_id))
    with pytest.raises(ValueError, match="eos_token_id"):
        Qwen3_8FlashNextNGramHasher(config)


@pytest.mark.parametrize("config_cls", [Qwen3_8FlashNextTextConfig, Qwen4MoeTextConfig], ids=["qwen3_8", "qwen4_moe"])
@pytest.mark.parametrize("eos_token_id", [None, []], ids=["none", "empty_list"])
def test_disabled_ple_allows_unset_eos_token_id(config_cls, eos_token_id):
    config = config_cls(
        **_base_config_kwargs(
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            linear_num_key_heads=1,
            linear_num_value_heads=1,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            hc_count=2,
            hc_lowrank=4,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            ple_layer_ids=[],
            pad_token_id=0,
            eos_token_id=eos_token_id,
        )
    )
    restored = config_cls.from_dict(config.to_dict())

    with torch.device("meta"):
        meta_model = Qwen3_8FlashNextForCausalLM(restored)
    assert isinstance(meta_model.model, Qwen3_8FlashNextTextModel)
    assert len(meta_model.model.ngram.tables) == 0

    model = Qwen3_8FlashNextForCausalLM(restored)
    model.init_buffers_post_meta()
    assert isinstance(model.model, Qwen3_8FlashNextTextModel)
    assert len(model.model.ngram.tables) == 0

    input_ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    cu_seqlens = torch.tensor([0, input_ids.shape[1]], dtype=torch.int32)
    ngram_ids = model.model.ngram.hash(input_ids, cu_seqlens)
    assert ngram_ids is None
    assert model.model.ngram.start(ngram_ids).embed(0) is None

    with pytest.raises(ValueError, match="eos_token_id"):
        model.model.ngram.hasher.pad_token()
    with pytest.raises(ValueError, match="eos_token_id"):
        model.model.ngram.hasher.segment_starts(
            torch.arange(input_ids.shape[1], dtype=torch.long), cu_seqlens, input_ids[0]
        )
