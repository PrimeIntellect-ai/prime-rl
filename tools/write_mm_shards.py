"""Write a multimodal chat dataset as multimodal token shards for pretraining (`prime_rl.trainer.pretrain.mm_shards`).

Rows have the SFT format: ``messages`` (OpenAI content parts; image parts hold bytes, a path or a data URL), and
optionally ``message_loss_mask`` (which messages are targets, e.g. a captioned user turn) and ``tools``. Image tokens
are never targets. With ``--raw-document``, a row is a document instead (an interleaved web page or a PDF): its
messages' text and image parts in order, without a chat template, all text a target; ``--split-documents`` cuts a
document longer than ``--max-tokens`` into documents that fit, never through an image. Each row is rendered as SFT renders it, with the renderer and the stitched model's processor, so
its tokens and targets are the ones SFT and serving see; it becomes one document,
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
    if isinstance(raw, dict):
        # An HF image dict ({bytes, path}) or an OpenAI image_url ({url}).
        raw = raw.get("bytes") or raw.get("url") or raw.get("path")
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if raw.startswith("data:"):
        return base64.b64decode(raw.partition(",")[2])
    if raw.startswith(("http://", "https://")):
        raise ValueError(f"Image URLs are not supported, store the images: {raw}")
    return Path(raw.removeprefix("file://")).read_bytes()


def render_document(messages: list[dict]) -> tuple[list[int], list[int], list[tuple[int, bytes, int, int]]] | str:
    """A raw document: every message's text and image parts in order, without a chat template. All text is a target;
    special tokens written in the text stay text."""
    tokens, flags, images = [], [], []
    for message in messages:
        content = message.get("content")
        for part in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
            if part.get("type") in ("image", "image_url"):
                data = image_bytes(part)
                try:
                    image = exif_transpose(Image.open(io.BytesIO(data)))
                except (OSError, Image.DecompressionBombError):
                    return "undecodable"
                plan = plan_resize(image.width, image.height, VISION)
                count = FORMAT.num_tokens(plan.width, plan.height)
                images.append((len(tokens) + 1, data, plan.width, plan.height))
                tokens += [FORMAT.image_start_token_id, *[FORMAT.image_token_id] * count, FORMAT.image_end_token_id]
                flags += [0] * (count + 2)
            elif part.get("text"):
                ids = TOKENIZER(part["text"], add_special_tokens=False, split_special_tokens=True)["input_ids"]
                tokens += ids
                flags += [1] * len(ids)
    return tokens, flags, images


def split_document(
    tokens: list[int], flags: list[int], images: list[tuple[int, bytes, int, int]], budget: int
) -> list[tuple[list[int], list[int], list[tuple[int, bytes, int, int]]]] | str:
    """A raw document cut into pieces of at most ``budget`` positions, in order: text at token boundaries, every image
    whole with its delimiters (one that does not fit the current piece starts the next), or why it is dropped."""
    # Each image's span, from its start delimiter to past its end delimiter.
    spans = {offset - 1: offset + FORMAT.num_tokens(w, h) + 1 for offset, _, w, h in images}
    pieces, start, position = [], 0, 0
    while position < len(tokens):
        end = spans.get(position, position + 1)
        if end - position > budget:
            return "image_too_long"
        if end - start > budget:
            pieces.append((start, position))
            start = position
        position = end
    pieces.append((start, len(tokens)))
    return [
        (
            tokens[a:b],
            flags[a:b],
            [(offset - a, data, w, h) for offset, data, w, h in images if a < offset < b],
        )
        for a, b in pieces
    ]


def render_row(row: dict) -> list[tuple[list[int], list[int], list[tuple[int, bytes, int, int]]]] | str:
    """A row's documents (tokens, loss flags and images: offset, bytes, resized width and height), or why it is
    dropped."""
    messages = _drop_null_fields(row["messages"])
    if ARGS.raw_document:
        rendered = render_document(messages)
        if isinstance(rendered, str):
            return rendered
        if not ARGS.split_documents:
            return [finish(*rendered)]
        framing = (BOS is not None) + (SEPARATOR is not None)
        pieces = split_document(*rendered, ARGS.max_tokens - framing)
        return pieces if isinstance(pieces, str) else [finish(*piece) for piece in pieces]
    if ARGS.drop_reasoning:
        for message in messages:
            message.pop("reasoning_content", None)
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
    # As SFT's [data.loss_mask]: the renderer finds the assistant's targets; other roles add their message bodies.
    roles = set(ARGS.loss_roles.split(","))
    sample = build_training_sample(
        RENDERER,
        messages,
        role_to_mask=None if "assistant" in roles else (lambda message: message["role"] in roles),
        tools=json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools"),
        content_sft_roles=(roles & {"user", "system", "tool"}) or None,
        ensure_final_stop=True,
        message_loss_mask=row.get("message_loss_mask"),
    )
    tokens, flags = list(sample.token_ids), [int(flag) for flag in sample.loss_mask]
    mm = sample.multi_modal_data
    placeholders = mm.mm_placeholders.get("image", []) if mm is not None else []
    if len(placeholders) != len(images):
        return "mismatch"
    # Image tokens and their delimiters are never targets, also in a scored message (e.g. a scored user turn).
    for placeholder in placeholders:
        flags[placeholder.offset - 1 : placeholder.offset + placeholder.length + 1] = [0] * (placeholder.length + 2)
    return [finish(tokens, flags, [(p.offset, data, w, h) for p, (data, w, h) in zip(placeholders, images)])]


def finish(
    tokens: list[int], flags: list[int], images: list[tuple[int, bytes, int, int]]
) -> tuple[list[int], list[int], list[tuple[int, bytes, int, int]]]:
    """Frame a rendered row as the text shards' documents are: BOS before, the separator after (a target when the
    row's last token is one). The first position predicts nothing, so it is never a target."""
    flags = [0, *flags[1:]]
    shift = 0
    if BOS is not None:
        tokens, flags, shift = [BOS, *tokens], [0, *flags], 1
    if SEPARATOR is not None:
        tokens, flags = [*tokens, SEPARATOR], [*flags, flags[-1] if flags else 0]
    return tokens, flags, [(offset + shift, data, w, h) for offset, data, w, h in images]


def write_chunk(chunk: int) -> Counter:
    rows = DATASET.select(range(chunk * CHUNK_ROWS, min((chunk + 1) * CHUNK_ROWS, len(DATASET))))
    writer = MMShardWriter(OUT, HEADER, FORMAT, ARGS.max_tokens, f"part-{chunk:05d}-{{:03d}}", ARGS.shard_tokens)
    stats = Counter()
    for row in rows:
        rendered = render_row(row)
        if isinstance(rendered, str):
            stats[f"dropped/{rendered}"] += 1
            continue
        if len(rendered) > 1:
            stats["split_rows"] += 1
        for tokens, flags, images in rendered:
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
    global ARGS, DATASET, OUT, HEADER, FORMAT, VISION, RENDERER, TOKENIZER, BOS, SEPARATOR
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
    parser.add_argument(
        "--drop-reasoning", action="store_true", help="leave out the assistant messages' reasoning_content"
    )
    parser.add_argument(
        "--preserve-thinking",
        action="store_true",
        help="render every assistant turn's reasoning_content, not only after the last user message (renderers with "
        "a preserve_thinking option, e.g. qwen3.6); agent traces attach images as user messages",
    )
    parser.add_argument(
        "--raw-document",
        action="store_true",
        help="write each row as a document without a chat template: its messages' text and images in order, all "
        "text a target (interleaved web pages, PDFs)",
    )
    parser.add_argument(
        "--split-documents",
        action="store_true",
        help="with --raw-document, cut a document longer than --max-tokens into documents that fit: text at token "
        "boundaries, every image whole with its delimiters (a piece without an image is dropped as no_image)",
    )
    parser.add_argument(
        "--loss-roles",
        default="assistant",
        help="comma-separated roles whose messages are targets, as SFT's [data.loss_mask] (e.g. user,assistant)",
    )
    ARGS = parser.parse_args()
    if ARGS.split_documents and not ARGS.raw_document:
        parser.error("--split-documents cuts raw documents: add --raw-document")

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
    TOKENIZER = tokenizer
    if not ARGS.raw_document:
        renderer_config = config_from_name(ARGS.renderer)
        if ARGS.preserve_thinking:
            if "preserve_thinking" not in type(renderer_config).model_fields:
                raise ValueError(f"Renderer {ARGS.renderer} has no preserve_thinking option")
            renderer_config = renderer_config.model_copy(update={"preserve_thinking": True})
        RENDERER = create_renderer(tokenizer, renderer_config)
    if not ARGS.raw_document and config.image_token_id not in getattr(RENDERER, "mm_token_type_id_map", {}):
        raise ValueError(f"Renderer {type(RENDERER).__name__} does not spell images with the model's image token")
    if not ARGS.raw_document:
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
        renderer="raw-document" if ARGS.raw_document else ARGS.renderer,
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
