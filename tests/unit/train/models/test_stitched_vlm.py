import numpy as np
import pytest
import torch
from PIL import Image
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from prime_rl.trainer.model import freeze_language_model, freeze_multimodal_projector, freeze_vision_encoder
from prime_rl.trainer.models import get_custom_causal_lm_cls, get_custom_vlm_cls
from prime_rl.trainer.models.moonvit import MoonViTConfig, process_image
from prime_rl.trainer.models.stitched_vlm import StitchedVLMConfig

IMAGE, START, END = 7, 5, 6


def make_config(tie: bool = True) -> StitchedVLMConfig:
    text = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=tie,
    )
    vision = MoonViTConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, head_dim=16, pos_emb_size=4
    )
    config = StitchedVLMConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        projector_hidden_size=48,
        image_token_id=IMAGE,
        image_start_token_id=START,
        image_end_token_id=END,
    )
    config._attn_implementation = "flash_attention_2"
    return config


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = make_config()
    model = get_custom_vlm_cls(config).from_config(config, dtype=torch.float32)
    model.model.visual.float().attn_impl = "sdpa"
    for param in model.model.visual.parameters():
        torch.nn.init.normal_(param, std=0.1)
    return model


def images(*sizes):
    rng = np.random.default_rng(0)
    config = MoonViTConfig()
    patches, grids = [], []
    for height, width in sizes:
        pixels, grid = process_image(Image.fromarray((rng.random((height, width, 3)) * 255).astype(np.uint8)), config)
        patches.append(torch.from_numpy(pixels))
        grids.append(grid)
    return torch.cat(patches), torch.tensor(grids)


def test_layout_is_the_text_models_plus_vision(model):
    keys = model.state_dict().keys()
    assert "model.layers.0.self_attn.q_proj.weight" in keys
    assert "model.visual.patch_embed.proj.weight" in keys
    assert "model.visual.encoder.blocks.0.wqkv.weight" in keys
    assert "model.multi_modal_projector.image_start" in keys
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.config.model_type == "qwen3"


def test_tower_is_built_in_bf16():
    config = make_config()
    with torch.device("meta"):
        model = get_custom_vlm_cls(config).from_config(config, dtype=torch.float32)
    assert {param.dtype for param in model.model.visual.parameters()} == {torch.bfloat16}
    assert model.model.multi_modal_projector.linear_1.weight.dtype == torch.float32


def test_images_replace_their_tokens(model):
    pixel_values, grid = images((28, 56), (56, 28))  # 2 merge windows each
    ids = torch.tensor([[1, START, IMAGE, IMAGE, END, 2, 3, START, IMAGE, IMAGE, END, 4]])
    embeds = model.model.embed_tokens(ids)
    out = model.model.embed_images(ids, embeds, pixel_values, grid)

    projector = model.model.multi_modal_projector
    expected = projector(model.model.visual(pixel_values, grid))
    image_positions = (ids[0] == IMAGE).nonzero().squeeze(1)
    torch.testing.assert_close(out[0, image_positions], expected)
    for token, vector in ((START, projector.image_start), (END, projector.image_end)):
        torch.testing.assert_close(out[0, ids[0] == token], vector.expand(2, -1))
    text = (ids[0] < START) | (ids[0] > IMAGE)
    torch.testing.assert_close(out[0, text], embeds[0, text])

    out.sum().backward()
    assert projector.linear_1.weight.grad.abs().sum() > 0
    assert projector.image_start.grad is not None
    assert all(param.grad is None for param in model.model.visual.parameters())


def test_image_token_ids_in_text_stay_text_with_type_ids(model):
    pixel_values, grid = images((28, 56))
    # A text segment with literal image token ids, then a real image.
    ids = torch.tensor([[START, IMAGE, END, 3, START, IMAGE, IMAGE, END, 4]])
    type_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 0, 0]])
    embeds = model.model.embed_tokens(ids)
    out = model.model.embed_images(ids, embeds, pixel_values, grid, type_ids)
    torch.testing.assert_close(out[0, :4], embeds[0, :4], rtol=0, atol=0)
    clean = torch.tensor([[1, 2, 2, 3, START, IMAGE, IMAGE, END, 4]])
    expected = model.model.embed_images(clean, model.model.embed_tokens(clean), pixel_values, grid)
    torch.testing.assert_close(out[0, 4:], expected[0, 4:])
    with pytest.raises(RuntimeError):
        model.model.embed_images(ids, embeds, pixel_values, grid)  # by id, the stray tokens count as image tokens


def test_text_only_rows_keep_their_embeddings_and_reach_the_projector(model):
    ids = torch.tensor([[1, 2, 3, 4]])
    embeds = model.model.embed_tokens(ids)
    out = model.model.embed_images(ids, embeds, None, None)
    torch.testing.assert_close(out, embeds, rtol=0, atol=0)
    out.sum().backward()
    projector = model.model.multi_modal_projector
    assert all(param.grad is not None for param in projector.parameters())


def test_image_count_mismatch_fails(model):
    pixel_values, grid = images((28, 56))
    ids = torch.tensor([[START, IMAGE, END, 1]])  # one image token for two merge windows
    with pytest.raises(RuntimeError):
        model.model.embed_images(ids, model.model.embed_tokens(ids), pixel_values, grid)


def test_freeze_language_model_trains_only_the_projector(model):
    freeze_vision_encoder(model.model.visual)
    freeze_language_model(model)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert trainable and all(name.startswith("model.multi_modal_projector.") for name in trainable)


def test_freeze_projector_trains_only_the_language_model(model):
    freeze_vision_encoder(model.model.visual)
    freeze_multimodal_projector(model)
    frozen = {name for name, param in model.named_parameters() if not param.requires_grad}
    assert frozen == {
        name
        for name, _ in model.named_parameters()
        if name.startswith(("model.visual.", "model.multi_modal_projector."))
    }


@pytest.mark.gpu
def test_text_rows_match_the_text_model():
    """Stitching must not change text: same weights, same hidden states, bit for bit."""
    torch.manual_seed(0)
    config = make_config(tie=False)
    with torch.device("cuda"):
        stitched = get_custom_vlm_cls(config).from_config(config, dtype=torch.bfloat16)
        text = get_custom_causal_lm_cls(config.text_config).from_config(config.text_config, dtype=torch.bfloat16)
    text.load_state_dict(
        {key: value for key, value in stitched.state_dict().items() if ".visual." not in key and "projector" not in key}
    )
    ids = torch.randint(0, 64, (1, 48), device="cuda")
    positions = torch.cat([torch.arange(20), torch.arange(28)]).unsqueeze(0).cuda()
    seq_lens = torch.tensor([20, 28], device="cuda")
    with torch.no_grad():
        expected = text.model(input_ids=ids, position_ids=positions, seq_lens=seq_lens).last_hidden_state
        out = stitched.model(input_ids=ids, position_ids=positions, seq_lens=seq_lens).last_hidden_state
    assert torch.equal(out, expected)
