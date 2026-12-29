"""Kimi-K3's MoonViT-V2 vision tower for training.

A batch of images runs as one packed sequence of patches. Each image's patches are in merge order: the patches of a
merge window are adjacent (row-major inside the window), windows in raster order. Attention is full within an image
and blocked across images, so the order only matters for the positional terms, which are computed per patch from
its row and column. K3's patch merger is then a reshape.

Patches arrive as uint8 pixels and are normalized here, on the GPU. The positional terms come from the image grids
on the device, without host syncs or per-image Python loops.

Parameter names follow Kimi-K3's ``vision_tower``, so its checkpoint loads as is.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prime_rl.trainer.models.moonvit.configuration_moonvit import MoonViTConfig

# K3 builds its norms as nn.RMSNorm(dim): eps is float32's, also for bf16 inputs. The tower is sensitive to it.
RMS_EPS = torch.finfo(torch.float32).eps


# K3's processor normalizes uint8 x as float32(x / 255 in float64), then (- 0.5) / 0.5 in float32. A table keeps that
# exact on the GPU, where x / 255 in float32 becomes x * (1 / 255).
_NORMALIZED = ((torch.arange(256, dtype=torch.float64) / 255).float() - 0.5) * 2.0


def normalize_pixels(pixels: Tensor, dtype: torch.dtype) -> Tensor:
    table = _NORMALIZED.to(device=pixels.device, dtype=dtype)
    return table.index_select(0, pixels.flatten().int()).view(pixels.shape)


def patch_positions(
    grid_thw: Tensor, cu_seqlens: Tensor, num_patches: int, merge: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Row and column of every patch inside its image, and its image's ``(height, width)`` in patches."""
    device = grid_thw.device
    image = torch.repeat_interleave(
        torch.arange(grid_thw.shape[0], device=device), cu_seqlens.diff(), output_size=num_patches
    )
    local = torch.arange(num_patches, device=device, dtype=cu_seqlens.dtype) - cu_seqlens[image]
    grid = grid_thw[image, 1:]
    window, offset = local // (merge * merge), local % (merge * merge)
    windows_per_row = grid[:, 1] // merge
    row = (window // windows_per_row) * merge + offset // merge
    col = (window % windows_per_row) * merge + offset % merge
    return row, col, grid


def interpolate_pos_emb(table: Tensor, row: Tensor, col: Tensor, grid: Tensor) -> Tensor:
    """``F.interpolate(table, size=grid, mode="bilinear")`` read at each patch's (row, column), for all images at
    once. ``table`` is ``(size, size, dim)``; the arithmetic follows PyTorch's bilinear kernel."""
    size = table.shape[0]

    def source(index: Tensor, out_size: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        src = (size / out_size.float() * (index.float() + 0.5) - 0.5).clamp_min(0.0)
        lo = src.long()
        hi = torch.where(lo < size - 1, lo + 1, lo)
        return lo, hi, (src - lo.float())[:, None]

    y0, y1, fy = source(row, grid[:, 0])
    x0, x1, fx = source(col, grid[:, 1])
    flat = table.flatten(0, 1).float()
    top = (1 - fx) * flat[y0 * size + x0] + fx * flat[y0 * size + x1]
    bottom = (1 - fx) * flat[y1 * size + x0] + fx * flat[y1 * size + x1]
    return ((1 - fy) * top + fy * bottom).to(table.dtype)


def rope_cos_sin(row: Tensor, col: Tensor, head_dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """2D RoPE per patch, ``(num_patches, head_dim // 2)`` float32. Rotary pair ``2i`` turns with the column and
    pair ``2i + 1`` with the row, both at frequency ``theta ** (-4i / head_dim)``."""
    exponent = torch.arange(0, head_dim, 4, device=row.device)[: head_dim // 4].float() / head_dim
    freqs = 1.0 / theta**exponent
    angles = torch.stack([col.float()[:, None] * freqs, row.float()[:, None] * freqs], dim=-1).flatten(1)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the interleaved pairs of ``x`` ``(tokens, heads, head_dim)`` in float32."""
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    cos, sin = cos[:, None], sin[:, None]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2).type_as(x)


def image_attention(q: Tensor, k: Tensor, v: Tensor, cu_seqlens: Tensor, attn_impl: str) -> Tensor:
    """Non-causal attention within each image."""
    if attn_impl == "flash_attention_4":
        from prime_rl.trainer.models.layers.attn import flash_attn_4_varlen_op

        # max_seqlen=None: FA4 bounds the tiles by the total length, so no host sync is needed.
        return flash_attn_4_varlen_op(q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens)[0]
    if attn_impl in ("flash_attention_2", "flash_attention_3"):
        from prime_rl.trainer.models.layers.attn import flash_attn_2_varlen_op, flash_attn_3_varlen_op

        op = flash_attn_2_varlen_op if attn_impl == "flash_attention_2" else flash_attn_3_varlen_op
        # The total length bounds every image's and is known on the host, so the kernel needs no sync.
        return op(q, k, v, cu_seqlens, cu_seqlens, q.shape[0], q.shape[0])
    if attn_impl == "sdpa":
        bounds = cu_seqlens.tolist()
        return torch.cat(
            [
                F.scaled_dot_product_attention(*(t[start:end].transpose(0, 1) for t in (q, k, v))).transpose(0, 1)
                for start, end in zip(bounds[:-1], bounds[1:])
            ]
        )
    raise ValueError(f"MoonViT has no attention implementation {attn_impl!r}")


class MoonViTMLP(nn.Module):
    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.fc0 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.fc1 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc1(F.gelu(self.fc0(x), approximate="tanh"))


class MoonViTBlock(nn.Module):
    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.num_heads, self.head_dim = config.num_attention_heads, config.head_dim
        attention_size = config.num_attention_heads * config.head_dim
        self.norm0 = nn.RMSNorm(config.hidden_size, eps=RMS_EPS)
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=RMS_EPS)
        self.wqkv = nn.Linear(config.hidden_size, 3 * attention_size, bias=False)
        self.wo = nn.Linear(attention_size, config.hidden_size, bias=False)
        self.mlp = MoonViTMLP(config)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cu_seqlens: Tensor, attn_impl: str) -> Tensor:
        q, k, v = self.wqkv(self.norm0(x)).view(x.shape[0], 3, self.num_heads, self.head_dim).unbind(1)
        attention = image_attention(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, cu_seqlens, attn_impl)
        x = x + self.wo(attention.flatten(1))
        return x + self.mlp(self.norm1(x))


class MoonViTPosEmb(nn.Module):
    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.pos_emb_size, config.pos_emb_size, config.hidden_size))


class MoonViTPatchEmbed(nn.Module):
    def __init__(self, config: MoonViTConfig):
        super().__init__()
        # K3's convolution weight; with stride = kernel it is a linear map of each patch.
        self.proj = nn.Conv2d(3, config.hidden_size, config.patch_size, config.patch_size, bias=False)
        self.pos_emb = MoonViTPosEmb(config)

    def forward(self, pixels: Tensor, row: Tensor, col: Tensor, grid: Tensor) -> Tensor:
        # Patches are laid out (row, column, channel); the weight is (out, channel, row, column).
        weight = self.proj.weight.permute(0, 2, 3, 1).flatten(1)
        x = F.linear(normalize_pixels(pixels, weight.dtype), weight)
        return x + interpolate_pos_emb(self.pos_emb.weight, row, col, grid)


class MoonViTEncoder(nn.Module):
    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.blocks = nn.ModuleList(MoonViTBlock(config) for _ in range(config.num_hidden_layers))
        self.final_layernorm = nn.RMSNorm(config.hidden_size, eps=RMS_EPS)


class MoonViT(nn.Module):
    """MoonViT-V2. Takes uint8 ``pixel_values`` ``(num_patches, patch_size**2 * 3)``, each image's patches in merge
    order and laid out (row, column, channel), and ``grid_thw`` ``(num_images, 3)`` with ``t = 1`` and even
    ``h, w``. Returns ``(num_patches // merge**2, config.merged_size)``: per merge window, its patch features
    concatenated row-major, in the order the images' windows come in."""

    def __init__(self, config: MoonViTConfig, attn_impl: str = "flash_attention_4"):
        super().__init__()
        self.config = config
        self.attn_impl = attn_impl
        self.patch_embed = MoonViTPatchEmbed(config)
        self.encoder = MoonViTEncoder(config)

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tensor:
        config = self.config
        lengths = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
        cu_seqlens = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        row, col, grid = patch_positions(grid_thw, cu_seqlens, pixel_values.shape[0], config.merge_kernel_size)
        x = self.patch_embed(pixel_values, row, col, grid)
        cos, sin = rope_cos_sin(row, col, config.head_dim, config.rope_theta)
        for block in self.encoder.blocks:
            x = block(x, cos, sin, cu_seqlens, self.attn_impl)
        return self.encoder.final_layernorm(x).view(-1, config.merged_size)
