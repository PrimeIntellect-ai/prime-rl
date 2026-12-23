"""Multimodal token shards: datatrove token shards whose documents hold images, sampled whole (never cut) by the
pretraining sampler, and written by ``tools/write_mm_shards.py`` (`MMShardWriter`).

A folder of them holds ``mm.json`` (`MMFormat`, written last: it makes the folder multimodal) and, next to every shard
``<name>.ds`` (with its ``.ds.index`` and ``.ds.metadata``):

- ``<name>.ds.loss``: one uint8 per token: ``k`` marks a target of the loss category ``categories[k - 1]``, 0 a token
  that is not a target. Position ``i`` of a document predicts token ``i + 1``, so it is scored iff that token's flag
  is set.
- ``<name>.ds.images``: one `IMAGE` record per image, in token order: the offset of its first image token in the
  file, its encoded bytes ``[begin, end)`` in ``.ds.blob``, and the size it is resized to.
- ``<name>.ds.blob``: the images' original encoded bytes (JPEG, PNG, ...), decoded and resized when read.

An image is spelled ``image_start_token_id``, one ``image_token_id`` per merge window of its resized size, then
``image_end_token_id``. Every document has an image and a target, and fits a row."""

import hashlib
import io
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from prime_rl.trainer.models.moonvit import ResizePlan, exif_transpose, render

IMAGE = np.dtype([("token", "<u8"), ("begin", "<u8"), ("end", "<u8"), ("width", "<u4"), ("height", "<u4")])
SIDECARS = (".loss", ".images", ".blob")


@dataclass
class MMFormat:
    """``mm.json``: how a folder's images are spelled and resized, and what wrote it."""

    patch_size: int
    merge: int
    image_token_id: int
    image_start_token_id: int
    image_end_token_id: int
    max_image_tokens: int | None
    tokenizer: str
    renderer: str
    categories: list[str] = field(default_factory=lambda: ["target"])
    processor: str = "moonvit"
    source: dict = field(default_factory=dict)
    format: int = 1

    @classmethod
    def read(cls, folder: Path) -> "MMFormat | None":
        """The folder's format, or None if it holds text only."""
        path = Path(folder) / "mm.json"
        if not path.exists():
            if any(Path(folder).glob("*.ds.images")):
                raise ValueError(f"{folder} holds image sidecars but no mm.json: is it still being written?")
            return None
        return cls(**json.loads(path.read_text()))

    def write(self, folder: Path) -> None:
        (Path(folder) / "mm.json").write_text(json.dumps(asdict(self), indent=2) + "\n")

    def num_tokens(self, width: int, height: int) -> int:
        """Image tokens of an image resized to ``width`` x ``height``."""
        return ResizePlan.of_size(width, height, self.patch_size, self.merge).num_tokens

    def check(self, model_config, name: str) -> None:
        """Raise unless the model is a stitched VLM that spells and patches images as this folder does."""
        if model_config.model_type != "stitched_vlm":
            raise ValueError(
                f"Source {name} is multimodal, but the model is {model_config.model_type!r}, not stitched_vlm"
            )
        vision = model_config.vision_config
        expected = {
            "processor": "moonvit",
            "patch_size": vision.patch_size,
            "merge": vision.merge_kernel_size,
            "image_token_id": model_config.image_token_id,
            "image_start_token_id": model_config.image_start_token_id,
            "image_end_token_id": model_config.image_end_token_id,
        }
        differ = {key: (getattr(self, key), value) for key, value in expected.items() if getattr(self, key) != value}
        if differ:
            found = ", ".join(f"{key} {ours} (model: {model})" for key, (ours, model) in differ.items())
            raise ValueError(f"Source {name}: its images were written for another model: {found}")


def mm_digest(folder: Path, files: list[Path]) -> str | None:
    """A hash of the folder's ``mm.json`` and the sizes of its shards' sidecars, or None if it holds text only."""
    path = Path(folder) / "mm.json"
    if not path.exists():
        return None
    sizes = [os.stat(f"{file}{suffix}").st_size for file in files for suffix in SIDECARS]
    return hashlib.sha256(repr([path.read_text(), sizes]).encode()).hexdigest()[:24]


class MMDocument(NamedTuple):
    """A document's loss flags, its images' token runs (offset in the document, length), their uint8 patches
    ``(num_patches, 3 * patch_size**2)`` and ``(t, h, w)`` grids, in token order."""

    flags: np.ndarray
    slots: list[tuple[int, int]]
    pixels: list[np.ndarray]
    grids: list[tuple[int, int, int]]


def read_document(file: Path, begin: int, end: int, fmt: MMFormat) -> MMDocument:
    """The document of tokens ``[begin, end)`` of a multimodal shard, its images decoded and resized."""
    flags = np.array(np.memmap(f"{file}.loss", dtype=np.uint8, mode="r")[begin:end])
    records = np.memmap(f"{file}.images", dtype=IMAGE, mode="r")
    first, last = np.searchsorted(records["token"], [begin, end])
    records = np.array(records[first:last])
    # One read of the document's images, which are contiguous in the blob.
    base = int(records["begin"][0])
    blob = np.memmap(f"{file}.blob", dtype=np.uint8, mode="r")[base : int(records["end"][-1])].tobytes()
    slots, pixels, grids = [], [], []
    for token, image_begin, image_end, width, height in records.tolist():
        image = exif_transpose(Image.open(io.BytesIO(blob[image_begin - base : image_end - base])))
        patches, grid = render(image, ResizePlan.of_size(width, height, fmt.patch_size, fmt.merge))
        slots.append((token - begin, fmt.num_tokens(width, height)))
        pixels.append(patches)
        grids.append(grid)
    return MMDocument(flags, slots, pixels, grids)


class Rejected(ValueError):
    """A document `MMShardWriter.add` does not write, for ``reason``."""

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


class MMShardWriter:
    """Writes multimodal documents (`add`) to shards ``<folder>/<name>.ds`` of about ``shard_tokens`` tokens or
    fewer, ``name`` formatted with the shard's number. A shard's sidecars are written first and its ``.ds`` last, so
    a shard is read only once complete; `MMFormat.write` then marks the folder multimodal."""

    def __init__(
        self,
        folder: Path,
        header: str,
        fmt: MMFormat,
        max_tokens: int,
        name: str = "part-{:05d}",
        shard_tokens: int | None = None,
    ):
        self.folder, self.header, self.fmt, self.max_tokens = Path(folder), header, fmt, max_tokens
        self.name, self.shard_tokens = name, shard_tokens
        self.dtype = np.dtype(f"<u{int(header.rsplit('|', 1)[1])}")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.num_shards, self.path, self.files = 0, None, None

    def add(self, tokens: np.ndarray, flags: np.ndarray, images: list[tuple[int, bytes, int, int]]) -> None:
        """Write a document: its tokens, their loss flags, and every image's offset (of its first image token),
        original encoded bytes and resized width and height, in token order. Raises `Rejected` for a document that is
        too long, has no image or no target, or whose images are not spelled as the format says."""
        fmt = self.fmt
        tokens, flags = np.asarray(tokens, dtype=np.int64), np.asarray(flags, dtype=np.uint8)
        if len(tokens) != len(flags):
            raise ValueError(f"{len(tokens)} tokens but {len(flags)} flags")
        if len(tokens) > self.max_tokens:
            raise Rejected("too_long", f"{len(tokens)} tokens, more than {self.max_tokens}")
        if not images:
            raise Rejected("no_image", "the document has no image")
        if not flags[1:].any():
            raise Rejected("no_target", "the document has no target")
        if flags[0] or flags.max() > len(fmt.categories):
            raise Rejected(
                "mismatch", f"flags {flags[0]} first, {flags.max()} at most, {len(fmt.categories)} categories"
            )
        vision = np.zeros(len(tokens), dtype=bool)
        for offset, _, width, height in images:
            count = fmt.num_tokens(width, height)
            run = tokens[offset - 1 : offset + count + 1]
            expected = [fmt.image_start_token_id, *[fmt.image_token_id] * count, fmt.image_end_token_id]
            if offset < 1 or run.tolist() != expected:
                raise Rejected("mismatch", f"the image at token {offset} is not {count} image tokens in delimiters")
            vision[offset - 1 : offset + count + 1] = True
        image_ids = [fmt.image_token_id, fmt.image_start_token_id, fmt.image_end_token_id]
        if np.isin(tokens[~vision], image_ids).any():
            raise Rejected("mismatch", "image or delimiter tokens outside the images")
        if flags[vision].any():
            raise Rejected("mismatch", "an image token is a target")

        if self.path is not None and self.shard_tokens is not None and self.ends[-1] + len(tokens) > self.shard_tokens:
            self.close()
        if self.path is None:
            self.path = self.folder / f"{self.name.format(self.num_shards)}.ds"
            self.num_shards += 1
            self.files = {suffix: open(f"{self.path}{suffix}", "wb") for suffix in (".tmp", ".loss", ".blob")}
            self.ends, self.records, self.blob_size = [], [], 0
        start = self.ends[-1] if self.ends else 0
        for offset, data, width, height in images:
            self.records.append((start + offset, self.blob_size, self.blob_size + len(data), width, height))
            self.files[".blob"].write(data)
            self.blob_size += len(data)
        self.files[".tmp"].write(tokens.astype(self.dtype).tobytes())
        self.files[".loss"].write(flags.tobytes())
        self.ends.append(start + len(tokens))

    def close(self) -> None:
        if self.path is None:
            return
        for file in self.files.values():
            file.close()
        np.array(self.records, dtype=IMAGE).tofile(f"{self.path}.images")
        np.array(self.ends, dtype="<u8").tofile(f"{self.path}.index")
        Path(f"{self.path}.metadata").write_text(f"{self.header}\n{self.ends[-1]}\n")
        os.replace(f"{self.path}.tmp", self.path)
        self.path = None
