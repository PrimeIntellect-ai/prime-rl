from unittest.mock import MagicMock

import pytest
import torch

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import resolve_auto_attn, snapshot_converts_to_prime
from prime_rl.trainer.models import get_custom_causal_lm_cls, get_custom_vlm_cls
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.models.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)
from prime_rl.trainer.models.qwen3_5.converting_qwen3_5 import is_hf_state_dict, is_prime_state_dict
from prime_rl.trainer.vlm import get_vision_encoder
from prime_rl.utils.cp import CPContext


def get_text_config(config_cls=Qwen3_5TextConfig) -> Qwen3_5TextConfig:
    moe_config = {}
    if config_cls is Qwen3_5MoeTextConfig:
        moe_config = dict(
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
        )
    return config_cls(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_conv_kernel_dim=4,
        **moe_config,
    )


@pytest.fixture(params=[Qwen3_5TextConfig, Qwen3_5MoeTextConfig], ids=["dense", "moe"])
def text_config(request):
    return get_text_config(request.param)


def get_vlm_config(text_config) -> Qwen3_5Config:
    vision_config = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=text_config.hidden_size,
    )
    config_cls = Qwen3_5MoeConfig if isinstance(text_config, Qwen3_5MoeTextConfig) else Qwen3_5Config
    return config_cls(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )


def get_model(config, device="cuda", attn="auto"):
    runtime_config = TrainerModelConfig(attn=attn)
    resolve_auto_attn(runtime_config)
    with torch.device(device):
        model = get_custom_causal_lm_cls(config).from_config(
            config, attn_implementation=runtime_config.attn, dtype=torch.bfloat16
        )
    inject_prime_lm_head(model, chunk_size=None)
    return model


def test_tied_word_embeddings_share_lm_head():
    config = get_vlm_config(get_text_config())
    config.tie_word_embeddings = True
    with torch.device("meta"):
        model = get_custom_vlm_cls(config).from_config(config, attn_implementation="flash_attention_2")
    inject_prime_lm_head(model)
    assert model.lm_head.weight is model.get_input_embeddings().weight


@pytest.mark.gpu
def test_context_parallel_setup_chain_text_and_vlm(text_config):
    cp_group = MagicMock()

    text_model = get_model(text_config, device="meta")
    linear_layer = text_model.model.layers[0]
    text_model.model.layers[0] = torch.nn.Sequential(linear_layer)

    text_cp_context = CPContext(cp_group, 1, 2)
    for module in text_model.modules():
        if hasattr(module, "cp_context"):
            module.cp_context = text_cp_context

    assert text_model.model.cp_context is text_cp_context
    assert text_model.model.cp_context.cp_rank == 1
    assert text_model.model.cp_context.cp_world_size == 2
    assert linear_layer.linear_attn.cp_context is text_cp_context

    vlm_model = get_model(get_vlm_config(text_config), device="meta")

    vlm_cp_context = CPContext(cp_group, 0, 2)
    for module in vlm_model.modules():
        if hasattr(module, "cp_context"):
            module.cp_context = vlm_cp_context

    assert vlm_model.model.cp_context is vlm_cp_context
    assert vlm_model.model.language_model.cp_context is vlm_cp_context
    assert vlm_model.model.language_model.layers[0].linear_attn.cp_context is vlm_cp_context


def test_language_model_only_has_no_vision_encoder(text_config):
    config = get_vlm_config(text_config)
    config.language_model_only = True
    config = type(config).from_dict(config.to_dict())
    model = get_model(config, device="meta", attn="flash_attention_2")

    assert config.language_model_only
    assert not model.is_vlm and not model.supports_packed_multimodal_training
    assert get_vision_encoder(model) is None
    assert all(key.startswith(("model.language_model.", "lm_head.")) for key in model.state_dict())


@pytest.mark.gpu
def test_forward_backward_and_packing(text_config):
    prime_model = get_model(text_config)
    fusions = ["qkv", "gate_up"] if isinstance(text_config, Qwen3_5MoeTextConfig) else ["qkv"]
    apply_model_fusions(prime_model, fusions)
    input_ids = torch.randint(0, prime_model.config.vocab_size, (1, 100), device="cuda")
    position_ids = torch.arange(1, 101, device="cuda").unsqueeze(0)
    prime_output = prime_model(
        input_ids,
        position_ids=position_ids,
        seq_lens=torch.tensor([input_ids.shape[1]], device="cuda"),
    )
    prime_output["logits"].sum().backward()
    assert torch.isfinite(prime_output["logits"]).all()
    assert torch.isfinite(prime_model.model.embed_tokens.weight.grad).all()

    packed_position_ids = torch.arange(1, 51, device="cuda").repeat(2).unsqueeze(0)
    # Keep expert selection fixed to isolate packed sequence boundaries.
    config = prime_model.config
    routed_experts = None
    if isinstance(config, Qwen3_5MoeTextConfig):
        routed_experts = (
            torch.rand(1, 100, config.num_hidden_layers, config.num_experts, device="cuda")
            .topk(config.num_experts_per_tok, dim=-1)
            .indices
        )
    with torch.no_grad():
        packed = prime_model(
            input_ids,
            position_ids=packed_position_ids,
            seq_lens=torch.tensor([50, 50], device="cuda"),
            routed_experts=routed_experts,
        )["logits"]
        unpacked = torch.cat(
            [
                prime_model(
                    input_ids[:, start : start + 50],
                    position_ids=packed_position_ids[:, :50],
                    seq_lens=torch.tensor([50], device="cuda"),
                    routed_experts=routed_experts[:, start : start + 50] if routed_experts is not None else None,
                )["logits"]
                for start in (0, 50)
            ],
            dim=1,
        )
    torch.testing.assert_close(packed, unpacked, atol=0.03, rtol=0.01)


@pytest.mark.gpu
def test_moe_router_replay():
    """When routed_experts are provided, the model uses them instead of computing routing."""
    prime_model = get_model(get_text_config(Qwen3_5MoeTextConfig))

    with torch.device("cuda"):
        input_ids = torch.randint(0, prime_model.config.vocab_size, (1, 100))
        position_ids = torch.arange(1, 101).unsqueeze(0)

    seq_lens = torch.tensor([input_ids.shape[1]], device="cuda")
    out_normal = prime_model(input_ids, position_ids=position_ids, seq_lens=seq_lens)

    num_layers = prime_model.config.num_hidden_layers
    topk = prime_model.config.num_experts_per_tok
    routed_experts = torch.randint(0, prime_model.config.num_experts, (1, 100, num_layers, topk), device="cuda")

    prime_model.zero_grad()
    out_replay = prime_model(
        input_ids,
        position_ids=position_ids,
        routed_experts=routed_experts,
        seq_lens=seq_lens,
    )

    assert out_replay["logits"].shape == out_normal["logits"].shape

    out_replay["logits"].sum().backward()
    assert prime_model.model.embed_tokens.weight.grad is not None


def test_qwen3_5_dense_hf_checkpoint_with_mtp_converts_to_prime():
    """Dense HF Qwen3.5 checkpoints containing mtp.fc.weight must not be classified as prime."""
    hf_dense_mtp = {"model.layers.0.linear_attn.A_log": None, "mtp.fc.weight": None}
    prime_dense = {"model.layers.0.linear_attn.A_log": None}

    assert is_hf_state_dict(hf_dense_mtp) is True
    assert is_prime_state_dict(hf_dense_mtp) is False
    assert is_hf_state_dict(prime_dense) is False
    assert is_prime_state_dict(prime_dense) is True

    model_stub = MagicMock()
    model_stub.is_hf_state_dict.side_effect = is_hf_state_dict
    model_stub.is_prime_state_dict.side_effect = is_prime_state_dict
    assert snapshot_converts_to_prime(model_stub, hf_dense_mtp, prime_dense) is True
