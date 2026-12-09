"""Nemotron-H Omni image path: the RADIO ViT, its final LayerNorm, the pixel shuffle and the ``mlp1`` projector.

Everything here reproduces what vLLM's ``NemotronH_Nano_VL_V2`` does at rollout time (dynamic resolution, device-side
normalization), so the embeddings scattered into the ``<image>`` positions are the ones the policy sampled with:

* ``materialize_nemotron_omni_images`` decodes a data URL like vLLM's ``ImageMediaIO`` (EXIF transpose, white
  background for transparency), sizes it with ``DynamicResolutionImageTiler`` and resizes the ``uint8`` image with
  the same antialiased bicubic interpolation, keeping the pixels as ``uint8`` patches;
* ``NemotronHOmniVisionModel`` normalizes them on the GPU like ``FusedMMInputNorm`` (fp32 affine, then bf16), runs
  RADIO with cropped position embeddings and per-image varlen attention, and projects the pixel-shuffled features.

Module names mirror the HF checkpoint keys (``vision_model.radio_model.model.*``, ``vision_projector.*``,
``mlp1.*``) under ``model.visual.``, so the weight conversion is a prefix rename. RADIO's LayerScale gains are 1
(``layerscale_value``) and absent from the checkpoint, so the blocks apply none.
"""

from __future__ import annotations

import base64
import contextlib
import math
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from prime_rl.trainer.models.layers.attn import flash_attn_2_varlen_op, flash_attn_3_varlen_op
from prime_rl.transports.batch import MMRefs
from prime_rl.utils.logger import get_logger

try:
    from flash_attn.flash_attn_interface import _flash_attn_varlen_forward as _fa2_available
except ImportError:
    _fa2_available = None

try:
    from flash_attn_interface import _flash_attn_forward as _fa3_available
except ImportError:
    _fa3_available = None


def _get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


class RadioSpec:
    """The RADIO / projector hyperparameters of a ``nemotron_h_omni`` config."""

    def __init__(self, config: Any) -> None:
        vision = _get(config, "vision_config")
        if vision is None:
            raise ValueError("nemotron_h_omni vision training needs the config's vision_config")
        args = _get(vision, "args", {}) or {}
        text_config = config.text_config
        self.patch_size: int = int(_get(config, "patch_size", _get(vision, "patch_size", 16)))
        self.hidden_size: int = int(_get(config, "vit_hidden_size", _get(vision, "hidden_size", 1280)))
        self.num_heads: int = int(_get(vision, "num_attention_heads", 16))
        self.num_layers: int = int(_get(vision, "num_hidden_layers", 32))
        self.mlp_size: int = int(self.hidden_size * float(_get(vision, "mlp_ratio", 4.0)))
        self.layer_norm_eps: float = float(_get(vision, "layer_norm_eps", 1e-6))
        self.num_channels: int = int(_get(vision, "num_channels", 3))
        self.num_cls_tokens: int = int(_get(vision, "num_cls_tokens", 3))
        self.num_registers: int = int(_get(vision, "num_registers", 7))
        self.video_temporal_patch_size: int = int(_get(vision, "video_temporal_patch_size", 1))
        max_img_size = int(_get(vision, "max_img_size", args.get("cpe_max_size", 2048)))
        image_size = int(_get(vision, "image_size", 224))
        if image_size == max_img_size:
            raise NotImplementedError("Only RADIO checkpoints with cropped position embeddings (CPE) are supported")
        if float(_get(vision, "layerscale_value", args.get("layerscale_value", 1.0))) != 1.0:
            raise NotImplementedError(
                "Only RADIO checkpoints with unit LayerScale gains (layerscale_value 1.0) are supported"
            )
        self.pos_side: int = math.ceil(max_img_size / self.patch_size)
        self.min_num_patches: int = int(args.get("min_num_patches", _get(vision, "min_num_patches", 1024)))
        self.max_num_patches: int = int(args.get("max_num_patches", _get(vision, "max_num_patches", 13312)))
        downsample_ratio = float(_get(config, "downsample_ratio", 0.5))
        if downsample_ratio != 0.5 or _get(config, "ps_version", "v2") != "v2":
            raise NotImplementedError("Only the v2 pixel shuffle with downsample_ratio 0.5 is supported")
        self.shuffle: int = 2
        self.projector_hidden_size: int = int(_get(config, "projector_hidden_size"))
        self.llm_hidden_size: int = int(text_config.hidden_size)
        # vLLM and HF build the final vision LayerNorm only for checkpoints whose language model has MTP layers.
        self.final_layernorm: bool = (getattr(text_config, "num_nextn_predict_layers", 0) or 0) > 0
        self.norm_mean: list[float] = [float(v) for v in _get(config, "norm_mean")]
        self.norm_std: list[float] = [float(v) for v in _get(config, "norm_std")]
        self.image_token_id: int = int(_get(config, "img_context_token_id"))

    @property
    def num_skip(self) -> int:
        return self.num_cls_tokens + self.num_registers


# --------------------------------------------------------------------------------------------------------------------
# Preprocessing (CPU), identical to vLLM's ImageMediaIO + DynamicResolutionImageTiler with mm_device_do_normalize.
# --------------------------------------------------------------------------------------------------------------------


def load_image_like_vllm(url: str) -> Image.Image:
    """Decode a base64 data URL the way vLLM's ``ImageMediaIO(image_mode="RGB")`` does."""
    header, separator, payload = url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Multimodal training requires base64 data image URLs")
    image = Image.open(BytesIO(base64.b64decode(payload, validate=True)))
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    image.load()
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in getattr(image, "info", {}):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        converted = Image.new("RGB", image.size, (255, 255, 255))
        converted.paste(image, mask=image.split()[3])
        return converted
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def dynamic_resolution_patches(
    width: int, height: int, budget: int, *, patch_size: int, min_num_patches: int
) -> tuple[int, int]:
    """``DynamicResolutionImageTiler.process_media``: the (columns, rows) patch grid of one image for a patch budget."""
    closest_patch_height = round(height / patch_size + 0.5)
    closest_patch_width = round(width / patch_size + 0.5)
    patches = closest_patch_height * closest_patch_width
    factor = min(math.sqrt(budget / patches), 1.0)
    target_patch_height = math.floor(factor * closest_patch_height)
    target_patch_width = math.floor(factor * closest_patch_width)
    if budget > min_num_patches and target_patch_height * target_patch_width < min_num_patches:
        up_factor = math.sqrt(min_num_patches / (target_patch_height * target_patch_width))
        target_patch_height = math.ceil(up_factor * target_patch_height)
        target_patch_width = math.ceil(up_factor * target_patch_width)
    divisor = 2
    rem_h = target_patch_height % divisor
    if rem_h != 0:
        inc_h = divisor - rem_h
        if (target_patch_height + inc_h) * target_patch_width <= budget:
            target_patch_height += inc_h
        else:
            target_patch_height = max(divisor, target_patch_height - rem_h)
    rem_w = target_patch_width % divisor
    if rem_w != 0:
        inc_w = divisor - rem_w
        if target_patch_height * (target_patch_width + inc_w) <= budget:
            target_patch_width += inc_w
        else:
            target_patch_width = max(divisor, target_patch_width - rem_w)
    return target_patch_width, target_patch_height


def image_patch_grid(image: Image.Image, spec: RadioSpec, num_tokens: int | None = None) -> tuple[int, int]:
    """The (rows, columns) patch grid vLLM gives ``image``.

    vLLM budgets ``min(max_num_patches, 4 * (max_model_len - prompt - 4))`` patches per image (``max_num_patches``
    unless the context is tiny) and shrinks every image of a request proportionally only when the request's new images
    together exceed ``4 * max_model_len`` patches. Without that rare joint scaling the grid follows from the image alone;
    with it, the rollout's placeholder length ``num_tokens`` pins the grid: the largest budget that reproduces it."""
    kwargs = {"patch_size": spec.patch_size, "min_num_patches": spec.min_num_patches}
    cols, rows = dynamic_resolution_patches(image.width, image.height, spec.max_num_patches, **kwargs)
    if num_tokens is None or rows * cols // spec.shuffle**2 == num_tokens:
        return rows, cols
    for budget in range(spec.max_num_patches - 1, spec.min_num_patches - 1, -1):
        cols, rows = dynamic_resolution_patches(image.width, image.height, budget, **kwargs)
        if rows * cols // spec.shuffle**2 == num_tokens:
            get_logger().warning(
                f"Image {image.width}x{image.height} has {num_tokens} placeholder tokens, not the "
                f"{spec.max_num_patches}-patch budget's; vLLM scaled it down with the other images of its request, "
                f"so it is resized to the {cols}x{rows}-patch grid of a {budget}-patch budget"
            )
            return rows, cols
    raise ValueError(
        f"No vLLM dynamic-resolution grid gives a {image.width}x{image.height} image {num_tokens} placeholder tokens"
    )


def resize_to_patches(image: Image.Image, rows: int, cols: int, patch_size: int) -> torch.Tensor:
    """vLLM's ``_bicubic_resize_and_normalize`` without CPU normalization and its ``stack``: the ``uint8`` image
    resized (antialiased bicubic) to the grid, as ``(rows * cols, C * patch * patch)`` patches in ``(c yy xx)`` order."""
    array = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
    tensor = array.unsqueeze(0).permute(0, 3, 1, 2)
    tensor = F.interpolate(
        tensor, size=(rows * patch_size, cols * patch_size), mode="bicubic", align_corners=False, antialias=True
    ).contiguous()[0]
    channels = tensor.shape[0]
    patches = tensor.reshape(channels, rows, patch_size, cols, patch_size).permute(1, 3, 0, 2, 4)
    return patches.reshape(rows * cols, channels * patch_size * patch_size).contiguous()


def materialize_nemotron_omni_images(refs: MMRefs, spec: RadioSpec) -> dict[str, torch.Tensor]:
    """Decode the image refs of a packed micro batch into the vision forward kwargs:

    * ``pixel_values``: ``uint8 (total_patches, 3 * patch * patch)``, the images' patches in order;
    * ``image_grid_hw``: ``int64 (num_images, 2)``, each image's (rows, columns) patch grid;
    * ``image_positions``: ``int64 (num_image_tokens,)``, the packed-row positions its embeddings go to."""
    pixel_values, grids, positions = [], [], []
    for ref in refs.images:
        image = load_image_like_vllm(ref.url)
        rows, cols = image_patch_grid(image, spec, ref.length)
        num_tokens = rows * cols // spec.shuffle**2
        if num_tokens != ref.length:
            raise ValueError(f"Image placeholder length differs from vLLM: expected {ref.length}, got {num_tokens}")
        pixel_values.append(resize_to_patches(image, rows, cols, spec.patch_size))
        grids.append((rows, cols))
        positions.append(torch.arange(ref.offset, ref.offset + ref.length, dtype=torch.int64))
    patch_dim = spec.num_channels * spec.patch_size**2
    return {
        "pixel_values": torch.cat(pixel_values) if pixel_values else torch.zeros(0, patch_dim, dtype=torch.uint8),
        "image_grid_hw": torch.tensor(grids, dtype=torch.int64).reshape(-1, 2),
        "image_positions": torch.cat(positions) if positions else torch.zeros(0, dtype=torch.int64),
    }


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------


class RadioClsToken(nn.Module):
    def __init__(self, num_tokens: int, hidden_size: int) -> None:
        super().__init__()
        self.token = nn.Parameter(torch.empty(num_tokens, hidden_size))


class RadioPatchGenerator(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        patch_dim = spec.num_channels * spec.patch_size**2
        self.embedder = nn.Linear(patch_dim, spec.hidden_size, bias=False)
        if spec.video_temporal_patch_size > 1:
            # Unused for images; kept so the checkpoint and the inference engine's copy stay complete.
            self.video_embedder = nn.Linear(patch_dim * spec.video_temporal_patch_size, spec.hidden_size, bias=False)
        self.pos_embed = nn.Parameter(torch.empty(1, spec.pos_side * spec.pos_side, spec.hidden_size))
        self.cls_token = RadioClsToken(spec.num_skip, spec.hidden_size)
        self.pos_side = spec.pos_side

    def position_embedding(self, rows: int, cols: int) -> torch.Tensor:
        """vLLM's CPE ``_get_pos_embeddings``: bilinearly resize the square table to the image's longer side (in fp32),
        then crop the top-left ``rows x cols`` window. Returns ``(rows * cols, hidden)``."""
        pos_embed = self.pos_embed
        if (rows, cols) == (self.pos_side, self.pos_side):
            return pos_embed[0]
        pos_embed = pos_embed.reshape(1, self.pos_side, self.pos_side, -1).permute(0, 3, 1, 2)
        max_dim = max(rows, cols)
        pos_embed = F.interpolate(pos_embed.float(), size=(max_dim, max_dim), align_corners=False, mode="bilinear").to(
            pos_embed.dtype
        )
        pos_embed = pos_embed[..., :rows, :cols]
        return pos_embed.flatten(2).permute(0, 2, 1)[0]


class RadioAttention(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.head_dim = spec.hidden_size // spec.num_heads
        self.qkv = nn.Linear(spec.hidden_size, 3 * spec.hidden_size, bias=True)
        self.proj = nn.Linear(spec.hidden_size, spec.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, seq_lens: list[int]) -> torch.Tensor:
        length = hidden_states.shape[0]
        query, key, value = self.qkv(hidden_states).chunk(3, dim=-1)
        query, key, value = (t.reshape(length, self.num_heads, self.head_dim) for t in (query, key, value))
        max_seqlen = max(seq_lens)
        if _fa2_available is not None:
            out = flash_attn_2_varlen_op(query, key, value, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
        elif _fa3_available is not None:
            out = flash_attn_3_varlen_op(query, key, value, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
        else:
            outs = []
            for q, k, v in zip(*(t.split(seq_lens) for t in (query, key, value))):
                outs.append(
                    F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)).transpose(
                        0, 1
                    )
                )
            out = torch.cat(outs)
        return self.proj(out.reshape(length, -1))


class RadioMLP(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.fc1 = nn.Linear(spec.hidden_size, spec.mlp_size, bias=True)
        self.fc2 = nn.Linear(spec.mlp_size, spec.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states)))


class RadioBlock(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.attn = RadioAttention(spec)
        self.norm2 = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.mlp = RadioMLP(spec)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, seq_lens: list[int]) -> torch.Tensor:
        hidden_states = self.attn(self.norm1(hidden_states), cu_seqlens, seq_lens) + hidden_states
        return self.mlp(self.norm2(hidden_states)) + hidden_states


class RadioViT(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.patch_generator = RadioPatchGenerator(spec)
        self.blocks = nn.ModuleList(RadioBlock(spec) for _ in range(spec.num_layers))


class RadioModelWrapper(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.model = RadioViT(spec)


class RadioVisionModel(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.radio_model = RadioModelWrapper(spec)


class VisionProjector(nn.Module):
    def __init__(self, spec: RadioSpec) -> None:
        super().__init__()
        self.vision_final_layernorm = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)


class ProjectorRMSNorm(nn.Module):
    """vLLM's ``RMSNorm``: normalize in fp32, cast back, then scale by the weight in the input dtype."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(hidden_states.dtype) * self.weight


class ReLUSquared(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.square(F.relu(hidden_states))


class NemotronHOmniVisionModel(nn.Module):
    """RADIO + final LayerNorm + pixel shuffle + ``mlp1``: ``uint8`` patches in, LM-space image embeddings out."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        spec = RadioSpec(config)
        self.spec = spec
        self.vision_model = RadioVisionModel(spec)
        if spec.final_layernorm:
            self.vision_projector = VisionProjector(spec)
        merged = spec.hidden_size * spec.shuffle**2
        self.mlp1 = nn.Sequential(
            ProjectorRMSNorm(merged, eps=1e-5),
            nn.Linear(merged, spec.projector_hidden_size, bias=False),
            ReLUSquared(),
            nn.Linear(spec.projector_hidden_size, spec.llm_hidden_size, bias=False),
        )

    def normalize(self, pixel_values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``FusedMMInputNorm``: the per-channel affine ``x * (1/255/std) + (-mean/std)`` in fp32, cast to ``dtype``."""
        channels = self.spec.num_channels
        x = pixel_values.reshape(pixel_values.shape[0], channels, -1).float()
        mean = torch.tensor(self.spec.norm_mean, dtype=torch.float32)
        std = torch.tensor(self.spec.norm_std, dtype=torch.float32)
        scale = ((1.0 / 255.0) / std).to(x.device, non_blocking=True).view(1, channels, 1)
        shift = (-mean / std).to(x.device, non_blocking=True).view(1, channels, 1)
        return (x * scale + shift).reshape(pixel_values.shape).to(dtype)

    def forward(
        self, pixel_values: torch.Tensor, image_grid_hw: Sequence[Sequence[int]] | torch.Tensor
    ) -> torch.Tensor:
        """``pixel_values``: ``uint8 (total_patches, 3 * patch * patch)``; ``image_grid_hw``: each image's (rows,
        columns) patch grid. Returns ``(sum(rows * columns) / 4, llm_hidden_size)``, the images' tokens in order."""
        spec = self.spec
        grids = image_grid_hw.tolist() if isinstance(image_grid_hw, torch.Tensor) else [list(g) for g in image_grid_hw]
        radio = self.vision_model.radio_model.model
        generator = radio.patch_generator
        dtype = generator.embedder.weight.dtype
        patches = generator.embedder(self.normalize(pixel_values, dtype))

        pieces, seq_lens, start = [], [], 0
        cls_token = generator.cls_token.token.to(patches.dtype)
        for rows, cols in grids:
            count = rows * cols
            pieces.append(cls_token)
            pieces.append(patches[start : start + count] + generator.position_embedding(rows, cols))
            seq_lens.append(count + spec.num_skip)
            start += count
        if start != patches.shape[0]:
            raise ValueError(f"pixel_values holds {patches.shape[0]} patches but the grids describe {start}")
        hidden_states = torch.cat(pieces)
        cu_seqlens = torch.tensor([0, *seq_lens], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        cu_seqlens = cu_seqlens.to(hidden_states.device, non_blocking=True)
        for block in radio.blocks:
            hidden_states = block(hidden_states, cu_seqlens, seq_lens)

        features, offset = [], 0
        for (rows, cols), seq_len in zip(grids, seq_lens, strict=True):
            features.append(hidden_states[offset + spec.num_skip : offset + seq_len])
            offset += seq_len
        # vLLM casts the tower output to bf16, the dtype the tower already runs in.
        features = torch.cat(features).to(dtype)
        if spec.final_layernorm:
            features = self.vision_projector.vision_final_layernorm(features)

        shuffled, start = [], 0
        for rows, cols in grids:
            count = rows * cols
            grid = features[start : start + count].reshape(rows // 2, 2, cols // 2, 2, -1)
            shuffled.append(grid.permute(0, 2, 1, 3, 4).reshape((rows // 2) * (cols // 2), -1))
            start += count
        return self.mlp1(torch.cat(shuffled))

    def dummy_inputs(self, device: torch.device) -> tuple[torch.Tensor, list[list[int]]]:
        """The smallest image (one 2x2 patch grid), for a forward that keeps the vision collectives symmetric."""
        patch_dim = self.spec.num_channels * self.spec.patch_size**2
        return torch.zeros(4, patch_dim, dtype=torch.uint8, device=device), [[2, 2]]


__all__ = [
    "NemotronHOmniVisionModel",
    "RadioSpec",
    "dynamic_resolution_patches",
    "image_patch_grid",
    "load_image_like_vllm",
    "materialize_nemotron_omni_images",
    "resize_to_patches",
]
