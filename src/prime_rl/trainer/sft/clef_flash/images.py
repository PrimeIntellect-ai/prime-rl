"""The images of a Clef record, loaded and rendered before the state as vLLM renders a request's."""

import base64
import contextlib
from io import BytesIO

import torch
from PIL import Image, ImageOps
from torch import Tensor

from prime_rl.trainer.sft.clef_flash.prompt import IMAGE_PLACEHOLDER, ClefFlashPrompt, StructuredDecisionError

# Formats Pillow decodes in-process; others, such as EPS, may run an external program
ALLOWED_IMAGE_FORMATS: tuple[str, ...] = (
    "AVIF",
    "BLP",
    "BMP",
    "CUR",
    "DCX",
    "DDS",
    "DIB",
    "FITS",
    "FLI",
    "FTEX",
    "GBR",
    "GIF",
    "ICNS",
    "ICO",
    "IM",
    "IMT",
    "IPTC",
    "JPEG",
    "JPEG2000",
    "MCIDAS",
    "MSP",
    "PCD",
    "PCX",
    "PIXAR",
    "PNG",
    "PPM",
    "PSD",
    "QOI",
    "SGI",
    "SPIDER",
    "SUN",
    "TGA",
    "TIFF",
    "WEBP",
    "XBM",
    "XPM",
    "XVTHUMB",
)
MAX_IMAGE_PIXELS = 178_956_970


def normalize_image(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation so the pixel data matches visual display."""
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    return image


def rgba_to_rgb(
    image: Image.Image,
    background_color: tuple[int, int, int] | list[int] = (255, 255, 255),
) -> Image.Image:
    """Convert an RGBA image to RGB with filled background color."""
    assert image.mode == "RGBA"
    converted = Image.new("RGB", image.size, background_color)
    converted.paste(image, mask=image.split()[3])  # 3 is the alpha channel
    return converted


def _has_transparency(image: Image.Image) -> bool:
    """Detect whether an image carries transparency data (RGBA, LA, PA,
    or tRNS chunk in P/L/RGB PNGs)."""
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in getattr(image, "info", {})


def convert_image_mode(
    image: Image.Image,
    to_mode: str,
    background_color: tuple[int, int, int] | list[int] = (255, 255, 255),
) -> Image.Image:
    if to_mode == "RGB" and _has_transparency(image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return rgba_to_rgb(image, background_color)

    if image.mode == to_mode:
        return image

    return image.convert(to_mode)


def load_image(url: str) -> Image.Image:
    """The RGB image of a base64 data URL, as vLLM loads it. Raises ValueError if it does not load."""
    if url[:5].lower() != "data:":
        raise ValueError(f"Invalid data URL {url[:32]!r}: only base64 data URLs are supported.")
    data_spec, sep, data = url[5:].partition(",")
    if not sep:
        raise ValueError(f"Invalid data URL {url[:32]!r}: missing ',' separator.")
    _, sep, encoding = data_spec.rpartition(";")
    if not sep or encoding != "base64":
        raise ValueError("Only base64 data URLs are supported for now.")
    data = base64.b64decode(data, validate=True)
    try:
        image = Image.open(BytesIO(data), formats=ALLOWED_IMAGE_FORMATS)
        w, h = image.size
        if w * h > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"Image dimensions {w}x{h} ({w * h} pixels) exceed the maximum of {MAX_IMAGE_PIXELS} pixels."
            )
        image = normalize_image(image)
        image.load()
        return convert_image_mode(image, "RGB")
    # Pillow raises SyntaxError for broken PNG chunks and RuntimeError for undecodable data
    except (OSError, Image.UnidentifiedImageError, SyntaxError, RuntimeError, Image.DecompressionBombError) as e:
        raise ValueError(f"Failed to load image: {e}") from e


def check_image_token(prompt: ClefFlashPrompt, image_token_id: int) -> None:
    """Refuse a tokenizer whose ``<|image_pad|>`` is not the model's image token."""
    if prompt._tokens(IMAGE_PLACEHOLDER).count(image_token_id) != 1:
        raise ValueError(f"The tokenizer's <|image_pad|> is not the model's image token {image_token_id}")


def render_images(
    prompt: ClefFlashPrompt, images: list[str], processor, image_token_id: int
) -> tuple[list[int], dict[str, Tensor], list[int]]:
    """The prefix ids with the images' placeholders expanded, the processor's tensors, and ``mm_token_type_ids`` over
    the prefix. A request vLLM refuses for its images raises StructuredDecisionError."""
    image_processor = processor.image_processor
    try:
        processed = image_processor(images=[load_image(url) for url in images], return_tensors="pt")
    except ValueError as e:
        raise StructuredDecisionError(f"media: {e}") from e
    mm_kwargs = {key: torch.as_tensor(processed[key]).contiguous() for key in ("pixel_values", "image_grid_thw")}

    # Each image's placeholder becomes a token per merged patch
    lengths = iter((mm_kwargs["image_grid_thw"].prod(-1) // image_processor.merge_size**2).tolist())
    prefix_ids, mm_token_type_ids = list(prompt.prefix), [0] * len(prompt.prefix)
    for token in prompt._tokens(IMAGE_PLACEHOLDER * len(images) + "\n"):
        count = next(lengths) if token == image_token_id else 1
        prefix_ids += [token] * count
        mm_token_type_ids += [int(token == image_token_id)] * count
    return prefix_ids, mm_kwargs, mm_token_type_ids


def has_stray_image_token(ids: list[int], image_token_id: int, expected: int) -> bool:
    """Whether the prompt holds the image token beyond its images' ``expected`` tokens, e.g. in the state."""
    return ids.count(image_token_id) != expected
