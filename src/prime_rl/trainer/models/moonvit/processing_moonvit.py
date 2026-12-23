"""Images -> uint8 MoonViT patches on the CPU, as vLLM serves Kimi-K3.

That is Kimi-K3's processor after vLLM's EXIF transpose: ``navit_resize_image`` shrinks (never grows) the image to
at most ``max_patches`` patches (before padding) and ``max_patches_per_side`` per side, PIL resizes it bicubic in
its own mode (PIL uses nearest for palette and bilevel images), transparency is put on K3's chessboard, and the
image is zero-padded to whole merge windows. Normalization happens on the GPU (``modeling_moonvit``), so the
pixels travel as uint8.
"""

import contextlib
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from prime_rl.trainer.models.moonvit.configuration_moonvit import MoonViTConfig


@dataclass(frozen=True)
class ResizePlan:
    width: int
    height: int
    pad_width: int
    pad_height: int
    patch_size: int
    merge: int

    @classmethod
    def of_size(cls, width: int, height: int, patch_size: int, merge: int) -> "ResizePlan":
        """The plan that resizes to ``width`` x ``height``, e.g. one chosen earlier and stored."""
        window = patch_size * merge
        return cls(width, height, -width % window, -height % window, patch_size, merge)

    @property
    def grid_hw(self) -> tuple[int, int]:
        return (self.height + self.pad_height) // self.patch_size, (self.width + self.pad_width) // self.patch_size

    @property
    def num_tokens(self) -> int:
        """Decoder positions of the image: one per merge window."""
        height, width = self.grid_hw
        return (height // self.merge) * (width // self.merge)


def plan_resize(width: int, height: int, config: MoonViTConfig) -> ResizePlan:
    patch, merge = config.patch_size, config.merge_kernel_size
    per_side = config.max_patches_per_side
    scale = min(
        1.0,
        math.sqrt(config.max_patches / (max(1.0, width // patch) * max(1.0, height // patch))),
        per_side * patch / width,
        per_side * patch / height,
    )
    new_width = min(max(1, int(width * scale)), per_side * patch)
    new_height = min(max(1, int(height * scale)), per_side * patch)
    return ResizePlan.of_size(new_width, new_height, patch, merge)


def patchify(pixels: np.ndarray, patch_size: int, merge: int) -> np.ndarray:
    """``(H, W, 3)`` uint8 -> ``(H * W / patch_size**2, patch_size**2 * 3)``: patches in merge order (windows in
    raster order, row-major inside a window), each laid out (row, column, channel)."""
    height, width, channels = pixels.shape
    windows_h, windows_w = height // (patch_size * merge), width // (patch_size * merge)
    x = pixels.reshape(windows_h, merge, patch_size, windows_w, merge, patch_size, channels)
    x = x.transpose(0, 3, 1, 4, 2, 5, 6)
    return np.ascontiguousarray(x).reshape(-1, patch_size * patch_size * channels)


def to_rgb(image: Image.Image) -> np.ndarray:
    """K3's ``fill_transparent_bg_with``: transparent pixels are blended onto an 8-pixel chessboard of 255 and 180
    (white top left), truncated to uint8; an RGB image is kept as is, also with a ``transparency`` key."""
    if image.mode == "RGB":
        return np.asarray(image)
    if "A" not in image.getbands() and "transparency" not in image.info:
        return np.asarray(image.convert("RGB"))
    rgba = np.asarray(image.convert("RGBA"))
    rows = (np.arange(rgba.shape[0]) // 8)[:, None]
    cols = (np.arange(rgba.shape[1]) // 8)[None, :]
    board = np.where((rows + cols) % 2 == 1, 180, 255).astype(np.float32)[..., None]
    alpha = rgba[..., 3:].astype(np.float32) / 255.0
    return (alpha * rgba[..., :3] + (1 - alpha) * board).astype(np.uint8)


def exif_transpose(image: Image.Image) -> Image.Image:
    """Turn the pixels as the image's EXIF orientation says, as vLLM does when it loads an image."""
    with contextlib.suppress(Exception):  # damaged EXIF data, as vLLM tolerates it
        image = ImageOps.exif_transpose(image)
    return image


def render(image: Image.Image, plan: ResizePlan) -> tuple[np.ndarray, tuple[int, int, int]]:
    """An EXIF-transposed image (any PIL mode) -> its uint8 patches and ``(t, h, w)`` grid for ``plan``."""
    if (plan.width, plan.height) != image.size:
        image = image.resize((plan.width, plan.height), resample=Image.Resampling.BICUBIC)
    pixels = np.pad(to_rgb(image), ((0, plan.pad_height), (0, plan.pad_width), (0, 0)))
    return patchify(pixels, plan.patch_size, plan.merge), (1, *plan.grid_hw)


def process_image(image: Image.Image, config: MoonViTConfig) -> tuple[np.ndarray, tuple[int, int, int]]:
    """An image (any PIL mode) -> its uint8 patches and ``(t, h, w)`` grid in patches."""
    image = exif_transpose(image)
    return render(image, plan_resize(image.width, image.height, config))
