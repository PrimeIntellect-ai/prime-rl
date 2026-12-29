import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from prime_rl.trainer.models.moonvit import MoonViT, MoonViTConfig, ResizePlan, plan_resize, process_image, render

CONFIG = MoonViTConfig(
    hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2, head_dim=32, pos_emb_size=8
)


def reference_tower(model: MoonViT, image: np.ndarray) -> torch.Tensor:
    """One image the way K3 runs it: raster patches, complex 2D RoPE, interpolated position table, then the
    2x2 merge regrouping. ``image`` is uint8 ``(H, W, 3)``."""
    config, p = model.config, model.config.patch_size
    h, w = image.shape[0] // p, image.shape[1] // p
    x = torch.from_numpy(image).float() / 255.0
    x = (
        ((x - 0.5) * 2.0)
        .to(model.patch_embed.proj.weight.dtype)
        .reshape(h, p, w, p, 3)
        .permute(0, 2, 4, 1, 3)
        .reshape(h * w, 3, p, p)
    )
    x = F.conv2d(x, model.patch_embed.proj.weight, stride=p).flatten(1)
    table = model.patch_embed.pos_emb.weight.permute(2, 0, 1)[None]
    x = x + F.interpolate(table, size=(h, w), mode="bilinear").squeeze(0).permute(1, 2, 0).flatten(0, 1)

    dim = config.head_dim
    freqs = 1.0 / config.rope_theta ** (torch.arange(0, dim, 4)[: dim // 4].float() / dim)
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    rope = torch.stack(
        [
            torch.polar(torch.ones(h * w, dim // 4), xs.flatten()[:, None] * freqs),
            torch.polar(torch.ones(h * w, dim // 4), ys.flatten()[:, None] * freqs),
        ],
        dim=-1,
    ).flatten(1)[:, None]

    def rotate(t):
        return torch.view_as_real(torch.view_as_complex(t.unflatten(-1, (-1, 2))) * rope).flatten(-2)

    for block in model.encoder.blocks:
        q, k, v = block.wqkv(block.norm0(x)).view(h * w, 3, config.num_attention_heads, dim).unbind(1)
        out = F.scaled_dot_product_attention(rotate(q).transpose(0, 1), rotate(k).transpose(0, 1), v.transpose(0, 1))
        x = x + block.wo(out.transpose(0, 1).flatten(1))
        x = x + block.mlp(block.norm1(x))
    x = model.encoder.final_layernorm(x)
    x = x.view(h // 2, 2, w // 2, 2, -1).permute(0, 2, 1, 3, 4)
    return x.reshape(h * w // 4, -1)


@pytest.fixture
def model() -> MoonViT:
    torch.manual_seed(0)
    model = MoonViT(CONFIG, attn_impl="sdpa").double()
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.2)
    return model


def test_packed_images_match_per_image_reference(model):
    rng = np.random.default_rng(0)
    p = CONFIG.patch_size
    grids = [(4, 6), (2, 2), (10, 4), (8, 8), (12, 2)]
    images = [(rng.random((h * p, w * p, 3)) * 255).astype(np.uint8) for h, w in grids]
    pixels = []
    for image in images:
        patches, grid = process_image(Image.fromarray(image), CONFIG)
        assert grid[1:] == (image.shape[0] // p, image.shape[1] // p)
        pixels.append(torch.from_numpy(patches))
    grid_thw = torch.tensor([(1, h, w) for h, w in grids])
    with torch.no_grad():
        out = model(torch.cat(pixels), grid_thw)
        expected = torch.cat([reference_tower(model, image) for image in images])
    # RoPE and the position table are computed in float32, as in K3.
    torch.testing.assert_close(out, expected.to(out.dtype), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("size", "tokens", "padding"),
    [
        # (image size, merge windows, padding) as Kimi-K3's processor computes them
        ((640, 480), 414, (4, 24)),
        ((1904, 1064), 2584, (0, 0)),
        ((33, 20), 2, (23, 8)),
        ((300, 2000), 792, (8, 16)),
        ((4000, 3000), 15444, (4, 24)),
        ((9000, 100), 768, (0, 5)),
        ((100, 9000), 768, (5, 0)),
        ((7169, 50), 512, (0, 7)),
        ((1, 1), 1, (27, 27)),
    ],
)
def test_resize_plan_matches_k3(size, tokens, padding):
    plan = plan_resize(*size, MoonViTConfig())
    assert plan.num_tokens == tokens
    assert (plan.pad_width, plan.pad_height) == padding
    height, width = plan.grid_hw
    assert height <= 512 and width <= 512


def test_patch_budget_bounds_the_unpadded_image():
    # K3 bounds the patches before padding; padding can add one more row and column of merge windows.
    plan = plan_resize(4000, 3000, MoonViTConfig(max_patches=4 * 768))
    assert (plan.width // 14) * (plan.height // 14) <= 4 * 768
    assert plan.num_tokens == 825


def test_exif_orientation_is_applied():
    image = Image.fromarray(np.zeros((40, 100, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    image.info["exif"] = exif.tobytes()
    image.getexif()[0x0112] = 6
    _, grid = process_image(image, MoonViTConfig())
    assert grid == (1, 8, 4)


def test_transparency_goes_on_k3_chessboard():
    image = Image.fromarray(np.zeros((28, 28, 4), dtype=np.uint8), "RGBA")
    patches, _ = process_image(image, MoonViTConfig())
    pixels = patches.reshape(1, 1, 2, 2, 14, 14, 3).transpose(0, 2, 4, 1, 3, 5, 6).reshape(28, 28, 3)
    rows, cols = np.mgrid[0:28, 0:28]
    expected = np.where((rows // 8 + cols // 8) % 2 == 1, 180, 255)
    np.testing.assert_array_equal(pixels[..., 0], expected)


def test_render_from_a_stored_plan_matches_process_image():
    # A plan stored as its target size reproduces the image, as data written ahead of training reads it back.
    config = MoonViTConfig(max_patches=4 * 64)
    rng = np.random.default_rng(1)
    rgba = Image.fromarray((rng.random((300, 500, 4)) * 255).astype(np.uint8), "RGBA")
    for image in (rgba, rgba.convert("RGB"), rgba.convert("RGB").convert("P")):
        expected = process_image(image, config)
        plan = plan_resize(image.width, image.height, config)
        patches, grid = render(image, ResizePlan.of_size(plan.width, plan.height, 14, 2))
        assert grid == expected[1]
        np.testing.assert_array_equal(patches, expected[0])
