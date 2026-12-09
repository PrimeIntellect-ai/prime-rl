"""Nemotron-H Omni vision training: the weight conversion with the frozen RADIO tower, the packed forward, and the
preprocessing, which must match vLLM's exactly (the rollout placeholder counts and pixels)."""

import base64
import io
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
from PIL import Image

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress
from prime_rl.trainer.models import get_custom_vlm_cls
from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, view_mapping
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.models.nemotron_h import NemotronHForCausalLM, NemotronHOmniConfig
from prime_rl.trainer.models.nemotron_h.vision import (
    RadioSpec,
    dynamic_resolution_patches,
    load_image_like_vllm,
    materialize_nemotron_omni_images,
    resize_to_patches,
)
from prime_rl.trainer.utils import get_dcp_group
from prime_rl.transports.batch import MMImageRef, MMRefs
from prime_rl.utils.hf_loading import load_converted_state_dict
from prime_rl.utils.utils import default_dtype
from prime_rl.utils.weights import load_state_dict_keys, save_state_dict

IMAGE_TOKEN_ID = 18

_LLM = dict(
    attn_implementation="flash_attention_2",
    vocab_size=256,
    hidden_size=256,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    max_position_embeddings=128,
    intermediate_size=512,
    expand=2,
    mamba_num_heads=8,
    mamba_head_dim=64,
    ssm_state_size=64,
    n_groups=1,
    conv_kernel=4,
    chunk_size=64,
    n_routed_experts=4,
    n_shared_experts=1,
    moe_intermediate_size=256,
    moe_shared_expert_intermediate_size=256,
    moe_latent_size=128,
    num_experts_per_tok=2,
    norm_topk_prob=True,
    routed_scaling_factor=1.0,
    num_nextn_predict_layers=1,
    hybrid_override_pattern="ME*E",
)

_VISION = {
    "model_type": "radio",
    "args": {"min_num_patches": 16, "max_num_patches": 64, "cpe_max_size": 256},
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "mlp_ratio": 4.0,
    "patch_size": 16,
    "image_size": 224,
    "max_img_size": 256,
    "num_cls_tokens": 3,
    "num_registers": 7,
    "layer_norm_eps": 1e-6,
    "video_temporal_patch_size": 2,
}


def _omni_config(vision: bool = True) -> NemotronHOmniConfig:
    config = NemotronHOmniConfig(
        llm_config=_LLM,
        vision_config=_VISION,
        img_context_token_id=IMAGE_TOKEN_ID,
        downsample_ratio=0.5,
        ps_version="v2",
        patch_size=16,
        vit_hidden_size=64,
        projector_hidden_size=128,
        norm_mean=[0.48145466, 0.4578275, 0.40821073],
        norm_std=[0.26862954, 0.26130258, 0.27577711],
    )
    if vision:
        config.language_model_only = False
    return config


def _data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    mime = "jpeg" if fmt == "JPEG" else fmt.lower()
    return f"data:image/{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _random_image(width: int, height: int, mode: str = "RGB", seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4, "LA": 2, "L": 1}[mode]
    array = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    return Image.fromarray(array.squeeze(-1) if channels == 1 else array, mode)


def test_omni_registered_as_vlm_but_text_only_by_default():
    config = _omni_config(vision=False)
    assert get_custom_vlm_cls(config) is NemotronHForCausalLM
    with torch.device("meta"):
        model = NemotronHForCausalLM(config)
    assert not model.is_vlm
    assert not hasattr(model.model, "visual")
    assert not any(key.startswith("model.visual.") for key in model.state_dict())


def test_omni_vision_conversion_roundtrip():
    config = _omni_config()
    with torch.device("meta"):
        model = NemotronHForCausalLM(config)
    assert model.is_vlm and model.supports_packed_multimodal_training
    original = {key: torch.randn(value.shape) for key, value in model.state_dict().items()}
    assert "model.visual.vision_model.radio_model.model.blocks.1.ls2" in original

    hf = model.convert_to_hf(dict(original))
    vision = {key for key in hf if not key.startswith("language_model.")}
    assert vision == {key.removeprefix("model.visual.") for key in original if key.startswith("model.visual.")}
    for key in (
        "language_model.backbone.embeddings.weight",
        "language_model.lm_head.weight",
        "language_model.backbone.layers.1.mixer.experts.0.up_proj.weight",
        "vision_model.radio_model.model.patch_generator.pos_embed",
        "vision_model.radio_model.model.patch_generator.cls_token.token",
        "vision_model.radio_model.model.blocks.0.attn.qkv.weight",
        "vision_model.radio_model.model.blocks.0.ls1",
        "vision_projector.vision_final_layernorm.weight",
        "mlp1.0.weight",
        "mlp1.1.weight",
        "mlp1.3.weight",
    ):
        assert key in hf, key

    # The official checkpoint also carries RADIO's input conditioner, its summary indices and the MTP head.
    hf.update(
        {
            "vision_model.radio_model.input_conditioner.norm_mean": torch.ones(3, 1, 1),
            "vision_model.summary_idxs": torch.tensor([0, 1]),
            "language_model.mtp.layers.0.norm.weight": torch.ones(1),
        }
    )
    converted = apply_hf_to_prime(hf, model.conversion_chain(model.config))
    assert converted.keys() == original.keys()
    for key, value in original.items():
        torch.testing.assert_close(converted[key], value, rtol=0, atol=0)

    mapping = view_mapping(model.conversion_chain(model.config), {k: v.shape for k, v in original.items()})
    assert mapping is not None
    assert mapping.keys() == model.convert_to_hf(dict(original)).keys()


def test_dynamic_resolution_grid():
    # Mirrors DynamicResolutionImageTiler.process_media (patch 16, 1024..13312 patches).
    kwargs = {"patch_size": 16, "min_num_patches": 1024}
    assert dynamic_resolution_patches(1920, 1080, 13312, **kwargs) == (120, 68)  # never upscaled past native
    assert dynamic_resolution_patches(3840, 2160, 13312, **kwargs) == (154, 86)
    cols, rows = dynamic_resolution_patches(4000, 100, 13312, **kwargs)
    assert rows % 2 == 0 and cols % 2 == 0 and rows * cols <= 13312
    cols, rows = dynamic_resolution_patches(64, 64, 13312, **kwargs)  # small images are upscaled to the minimum
    assert rows * cols >= 1024
    for width, height in [(1, 1), (17, 3000), (3000, 17), (511, 513), (2048, 2048), (8000, 6000)]:
        cols, rows = dynamic_resolution_patches(width, height, 13312, **kwargs)
        assert rows % 2 == 0 and cols % 2 == 0 and rows * cols <= 13312


def test_load_image_like_vllm_fills_transparency_white():
    image = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    loaded = load_image_like_vllm(_data_url(image))
    assert loaded.mode == "RGB"
    assert loaded.getpixel((0, 0)) == (255, 255, 255)
    gray = load_image_like_vllm(_data_url(_random_image(8, 8, "L")))
    assert gray.mode == "RGB"


def test_materialize_counts_and_positions():
    spec = RadioSpec(_omni_config())
    images = [_random_image(100, 60, seed=1), _random_image(40, 300, "RGBA", seed=2)]
    grids = []
    for image in images:
        cols, rows = dynamic_resolution_patches(image.width, image.height, 64, patch_size=16, min_num_patches=16)
        grids.append((rows, cols))
    lengths = [rows * cols // 4 for rows, cols in grids]
    refs = MMRefs(
        images=[
            MMImageRef(url=_data_url(images[0]), offset=3, length=lengths[0]),
            MMImageRef(url=_data_url(images[1]), offset=10 + lengths[0], length=lengths[1]),
        ]
    )
    kwargs = materialize_nemotron_omni_images(refs, spec)
    assert kwargs["pixel_values"].dtype == torch.uint8
    assert kwargs["pixel_values"].shape == (sum(r * c for r, c in grids), 3 * 16 * 16)
    assert kwargs["image_grid_hw"].tolist() == [list(grid) for grid in grids]
    expected = list(range(3, 3 + lengths[0])) + list(range(10 + lengths[0], 10 + lengths[0] + lengths[1]))
    assert kwargs["image_positions"].tolist() == expected

    bad = MMRefs(images=[MMImageRef(url=_data_url(images[0]), offset=0, length=lengths[0] + 1)])
    with pytest.raises(ValueError):
        materialize_nemotron_omni_images(bad, spec)


def test_resize_to_patches_layout():
    image = _random_image(32, 48)
    patches = resize_to_patches(image, rows=3, cols=2, patch_size=16)
    array = torch.from_numpy(np.asarray(image)).permute(2, 0, 1)  # same size: the resize is the identity
    # patch (row 1, col 0) is pixels [16:32, 0:16] in (c yy xx) order
    torch.testing.assert_close(patches[2].view(3, 16, 16), array[:, 16:32, 0:16], rtol=0, atol=0)


@pytest.mark.gpu
def test_omni_vision_packed_forward():
    config = _omni_config()
    with torch.device("cuda"), default_dtype(torch.bfloat16):
        model = NemotronHForCausalLM(config)
    # Experts and RADIO tokens are allocated uninitialized; seed every weight so the run does not depend on memory.
    torch.manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.02)
    inject_prime_lm_head(model)
    for param in model.model.visual.parameters():
        param.requires_grad_(False)

    spec = model.model.visual.spec
    image = _random_image(70, 40, seed=3)
    cols, rows = dynamic_resolution_patches(image.width, image.height, 64, patch_size=16, min_num_patches=16)
    length = rows * cols // 4
    # Two packed samples, the second holding the image.
    first = torch.randint(30, 256, (12,))
    second = torch.cat(
        [torch.randint(30, 256, (5,)), torch.full((length,), IMAGE_TOKEN_ID), torch.randint(30, 256, (7,))]
    )
    input_ids = torch.cat([first, second]).unsqueeze(0).cuda()
    seq_lens = torch.tensor([first.numel(), second.numel()], device="cuda")
    refs = MMRefs(images=[MMImageRef(url=_data_url(image), offset=first.numel() + 5, length=length)])
    mm_kwargs = {key: value.cuda() for key, value in materialize_nemotron_omni_images(refs, spec).items()}

    out = model(input_ids, seq_lens=seq_lens, **mm_kwargs)["logits"]
    out.float().sum().backward()
    assert model.model.embed_tokens.weight.grad is not None
    assert all(param.grad is None for param in model.model.visual.parameters())

    # The packed forward equals the second sample alone (samples do not attend across the boundary).
    model.zero_grad(set_to_none=True)
    alone_refs = MMRefs(images=[MMImageRef(url=refs.images[0].url, offset=5, length=length)])
    alone_kwargs = {key: value.cuda() for key, value in materialize_nemotron_omni_images(alone_refs, spec).items()}
    with torch.no_grad():
        alone = model(second.unsqueeze(0).cuda(), seq_lens=seq_lens[1:], **alone_kwargs)["logits"]
    torch.testing.assert_close(out[:, first.numel() :].detach(), alone, rtol=0.02, atol=0.02)

    # A text-only micro batch still runs the tower (a dummy image) and leaves the embeddings untouched.
    with torch.no_grad():
        text = model(first.unsqueeze(0).cuda(), seq_lens=seq_lens[:1])["logits"]
    torch.testing.assert_close(out[:, : first.numel()].detach(), text, rtol=0.02, atol=0.02)

    # The image embeddings change the logits after the image.
    with torch.no_grad():
        no_image = model(input_ids, seq_lens=seq_lens)["logits"]
    assert not torch.equal(no_image[:, -1], out[:, -1].detach())


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/process_group", rank=0, world_size=1)
    yield
    get_dcp_group.cache_clear()
    dist.destroy_process_group()


def _randomized(model: NemotronHForCausalLM, seed: int) -> NemotronHForCausalLM:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator))
    return model


def test_vision_checkpoint_restores_the_tower(tmp_path, process_group):
    # A checkpoint of the vision model holds the tower, and a resume restores it.
    vision = _randomized(NemotronHForCausalLM(_omni_config()), seed=1)
    vision.model.visual.requires_grad_(False)
    trainable = [param for param in vision.parameters() if param.requires_grad]
    manager = CheckpointManager(tmp_path, TrainerCheckpointConfig(), Mock(spec=ModelFiles))
    manager.save_to_path(tmp_path / "rl", vision, [torch.optim.AdamW(trainable)], Progress(step=2))
    resumed = _randomized(NemotronHForCausalLM(_omni_config()), seed=2)
    resumed.model.visual.requires_grad_(False)
    resumed_trainable = [param for param in resumed.parameters() if param.requires_grad]
    manager.load_from_path(tmp_path / "rl", resumed, [torch.optim.AdamW(resumed_trainable)], Progress())
    for key, value in vision.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)


def test_hf_snapshot_loads_the_tower_with_unit_layerscale(tmp_path):
    # The HF checkpoint carries the tower but not RADIO's LayerScale gains: everything else loads from it and the
    # gains are left to the loader to set to 1, as load_dcp_from_hf does.
    source = _randomized(NemotronHForCausalLM(_omni_config()), seed=3)
    reference = {key: value.clone() for key, value in source.state_dict().items()}
    hf = source.convert_to_hf({key: value.clone() for key, value in reference.items()})
    hf = {key: value for key, value in hf.items() if not key.endswith((".ls1", ".ls2"))}
    save_state_dict(hf, tmp_path)

    model = _randomized(NemotronHForCausalLM(_omni_config()), seed=4)
    snapshot_keys = dict.fromkeys(load_state_dict_keys(tmp_path))
    unit_keys = model.unit_weights_absent_from(snapshot_keys)
    assert unit_keys and all(key.startswith("model.visual.") for key in unit_keys)
    assert model.unit_weights_absent_from(dict.fromkeys(source.convert_to_hf(dict(reference)))) == []
    state_dict = model.state_dict()
    for key in unit_keys:
        state_dict.pop(key)
    load_converted_state_dict(model, state_dict, tmp_path, to_prime=True)
    for key in state_dict:
        torch.testing.assert_close(model.state_dict()[key], reference[key], rtol=0, atol=0)
