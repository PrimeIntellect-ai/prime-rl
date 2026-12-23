"""Write a multimodal chat dataset as multimodal token shards for pretraining (`prime_rl.trainer.pretrain.mm_shards`).

Rows have the SFT format: ``messages`` (OpenAI content parts; image parts hold bytes, a path or a data URL), and
optionally ``message_loss_mask`` and ``tools``. Each row is rendered as SFT renders it, with the renderer and the
stitched model's processor, so its tokens and targets are the ones SFT and serving see; it becomes one document,
starting with BOS and ending with the separator as the documents of ``--like`` (a folder of text shards) do. The
images keep their original bytes and are resized at train time to the size chosen here. Rows that do not fit
``--max-tokens``, have no image or no target, or whose images do not decode are dropped and counted in
``stats.json``.

Usage (from the prime-rl repo):
    uv run python tools/write_mm_shards.py <dataset> <out_dir> <stitched model dir> --like <text shards> \\
        [--max-image-tokens 2048] [--max-tokens 8192] [--renderer qwen3-vl] [--workers 16]

``<dataset>`` is an HF dataset, a local dataset folder or a parquet file. The output does not depend on
``--workers``.
"""

import argparse
import base64
import copy
import io
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image
from renderers import config_from_name
from renderers.base import build_training_sample, create_renderer
from transformers import AutoConfig, AutoTokenizer

import prime_rl.trainer.models  # noqa: F401  (registers stitched_vlm with AutoConfig)
from prime_rl.trainer.models.moonvit import exif_transpose, plan_resize
from prime_rl.trainer.models.stitched_vlm.processing_stitched_vlm import MoonViTImageProcessor, StitchedVLMProcessor
from prime_rl.trainer.pretrain.data import TokenShards, detect_separator, document_edges
from prime_rl.trainer.pretrain.mm_shards import MMFormat, MMShardWriter, Rejected
from prime_rl.trainer.sft.data import _drop_null_fields

# Rows per chunk: every chunk writes its own shards, so the output does not depend on the number of workers.
CHUNK_ROWS = 512


def image_bytes(part: dict) -> bytes:
    raw = part.get("image", part.get("image_url"))
    raw = raw.get("url") if isinstance(raw, dict) else raw
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if raw.startswith("data:"):
        return base64.b64decode(raw.partition(",")[2])
    if raw.startswith(("http://", "https://")):
        raise ValueError(f"Image URLs are not supported, store the images: {raw}")
    return Path(raw.removeprefix("file://")).read_bytes()


def render_row(row: dict) -> tuple[list[int], list[int], list[tuple[int, bytes, int, int]]] | str:
    """A row's tokens, loss flags and images (offset, bytes, resized width and height), or why it is dropped."""
    messages = _drop_null_fields(row["messages"])
    parts = [
        part
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") in ("image", "image_url")
    ]
    images = []
    for part in parts:
        data = image_bytes(part)
        try:
            image = exif_transpose(Image.open(io.BytesIO(data)))
        except (OSError, Image.DecompressionBombError):
            return "undecodable"
        plan = plan_resize(image.width, image.height, VISION)
        images.append((data, plan.width, plan.height))
        part.clear()
        part.update(type="image", image=data)
    sample = build_training_sample(
        RENDERER,
        messages,
        tools=row.get("tools"),
        ensure_final_stop=True,
        message_loss_mask=row.get("message_loss_mask"),
    )
    tokens, flags = list(sample.token_ids), [int(flag) for flag in sample.loss_mask]
    mm = sample.multi_modal_data
    placeholders = mm.mm_placeholders.get("image", []) if mm is not None else []
    if len(placeholders) != len(images):
        return "mismatch"
    shift = 0
    if BOS is not None:
        tokens, flags, shift = [BOS, *tokens], [0, *flags], 1
    if SEPARATOR is not None:
        tokens, flags = [*tokens, SEPARATOR], [*flags, flags[-1]]
    return tokens, flags, [(p.offset + shift, data, w, h) for p, (data, w, h) in zip(placeholders, images)]


def write_chunk(chunk: int) -> Counter:
    rows = DATASET.select(range(chunk * CHUNK_ROWS, min((chunk + 1) * CHUNK_ROWS, len(DATASET))))
    writer = MMShardWriter(OUT, HEADER, FORMAT, ARGS.max_tokens, f"part-{chunk:05d}-{{:03d}}", ARGS.shard_tokens)
    stats = Counter()
    for row in rows:
        rendered = render_row(row)
        if isinstance(rendered, str):
            stats[f"dropped/{rendered}"] += 1
            continue
        tokens, flags, images = rendered
        try:
            writer.add(np.array(tokens), np.array(flags), images)
        except Rejected as rejected:
            stats[f"dropped/{rejected.reason}"] += 1
            continue
        stats["docs"] += 1
        stats["positions"] += len(tokens)
        stats["image_positions"] += sum(FORMAT.num_tokens(w, h) for _, _, w, h in images)
        stats["labels"] += sum(flag > 0 for flag in flags[1:])
        stats["images"] += len(images)
        stats["max_doc_positions"] = max(stats["max_doc_positions"], len(tokens))
    writer.close()
    return stats


def main() -> None:
    global ARGS, DATASET, OUT, HEADER, FORMAT, VISION, RENDERER, BOS, SEPARATOR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("model", help="the stitched model's directory (config.json and tokenizer)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--subset", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-image-tokens", type=int, default=None, help="cap every image (default: the model's)")
    parser.add_argument("--max-tokens", type=int, default=8192, help="the longest document: the training seq_len")
    parser.add_argument("--renderer", default="auto")
    parser.add_argument("--like", type=Path, default=None, help="text shards whose header, BOS and separator to use")
    parser.add_argument("--shard-tokens", type=int, default=None, help="tokens per shard at most (default: a chunk)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="the first rows only")
    ARGS = parser.parse_args()

    if ARGS.dataset.endswith(".parquet"):
        DATASET = load_dataset("parquet", data_files=ARGS.dataset, split="train")
    else:
        DATASET = load_dataset(ARGS.dataset, ARGS.subset, split=ARGS.split, revision=ARGS.revision)
    if ARGS.limit is not None:
        DATASET = DATASET.select(range(min(ARGS.limit, len(DATASET))))

    config = AutoConfig.from_pretrained(ARGS.model)
    tokenizer = AutoTokenizer.from_pretrained(ARGS.model)
    VISION = copy.deepcopy(config.vision_config)
    if ARGS.max_image_tokens is not None:
        VISION.max_patches = ARGS.max_image_tokens * VISION.merge_kernel_size**2
    RENDERER = create_renderer(tokenizer, config_from_name(ARGS.renderer))
    if config.image_token_id not in getattr(RENDERER, "mm_token_type_id_map", {}):
        raise ValueError(f"Renderer {type(RENDERER).__name__} does not spell images with the model's image token")
    RENDERER._processor = StitchedVLMProcessor(tokenizer, MoonViTImageProcessor(VISION))

    if ARGS.like is not None:
        like = TokenShards([ARGS.like])
        HEADER = Path(f"{like.files[0]}.metadata").read_text().splitlines()[0]
        SEPARATOR = detect_separator(like, tokenizer)
        firsts = {token for firsts, _ in document_edges(like, 16).values() for token in firsts}
        BOS = tokenizer.bos_token_id if firsts == {tokenizer.bos_token_id} else None
    else:
        HEADER, SEPARATOR, BOS = f"{tokenizer.name_or_path}|4", tokenizer.eos_token_id, None

    FORMAT = MMFormat(
        patch_size=VISION.patch_size,
        merge=VISION.merge_kernel_size,
        image_token_id=config.image_token_id,
        image_start_token_id=config.image_start_token_id,
        image_end_token_id=config.image_end_token_id,
        max_image_tokens=ARGS.max_image_tokens,
        tokenizer=HEADER.rsplit("|", 1)[0],
        renderer=ARGS.renderer,
        source={"dataset": ARGS.dataset, "subset": ARGS.subset, "split": ARGS.split, "revision": ARGS.revision},
    )
    OUT = ARGS.out_dir
    OUT.mkdir(parents=True)
    chunks = range(-(-len(DATASET) // CHUNK_ROWS))
    with Pool(ARGS.workers) as pool:
        written = list(pool.imap(write_chunk, chunks))
    stats = sum(written, Counter())
    stats["max_doc_positions"] = max(chunk["max_doc_positions"] for chunk in written)
    if not stats["docs"]:
        raise ValueError(f"No row was written: {dict(stats)}")
    (OUT / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2) + "\n")
    FORMAT.write(OUT)
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    main()
