"""Sample DSpark draft-training segments from RL traces or an SFT dataset.

A DeepSeek-V4 DSpark draft reads only the last `sliding_window` (128) target hidden states before each anchor, so a
training example does not need its whole conversation stored: the target prefills the full prefix, and only short
segments of it are kept (`specdecode_extract.py`). Each request is one conversation prefix with up to a few
non-overlapping `[start, end)` segments. Labels are the tokens the model sampled (RL) or trains on (SFT).

Writes `<out>/requests/<id>.npz` (`token_ids` int32 up to the last segment end + 1, `label_mask` bool where the token
at that position is a label, `ranges` int32 [K, 2]) and `<out>/manifest.jsonl` (one row per request). Whole task
groups (RL) or a hash fraction of rows (SFT) are held out under `<out>/heldout`.

    uv run python tools/specdecode_segments.py rl <run_dir> <out> --tokens 20e6 [--exclude-env deepswe]
    uv run python tools/specdecode_segments.py sft <dataset> <out> --revision <sha> --renderer <file.py:Class> \
        --tokenizer <dir> --rows-per-subset 16
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def held_out(key: str, fraction: float) -> bool:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10_000 < fraction * 10_000


def place_segments(label_mask: np.ndarray, count: int, length: int, min_labels: float, rng: random.Random):
    """Up to `count` non-overlapping `[start, end)` segments, each ending on a label and holding >= `min_labels`."""
    n = len(label_mask)
    labels = np.flatnonzero(label_mask)
    cumsum = np.concatenate([[0], np.cumsum(label_mask)])
    ranges = []
    for _ in range(32 * count):
        if len(ranges) == count or len(labels) == 0:
            break
        end = int(labels[rng.randrange(len(labels))])
        start = max(0, end - length)
        end = min(n - 1, start + length)
        if cumsum[end + 1] - cumsum[start] < min_labels * (end - start):
            continue
        if any(start < e and s < end for s, e in ranges):
            continue
        ranges.append((start, end))
    return sorted(ranges)


def write_request(out: Path, request_id: str, token_ids: np.ndarray, label_mask: np.ndarray, ranges) -> int:
    last = max(e for _, e in ranges)
    np.savez(
        out / "requests" / f"{request_id}.npz",
        token_ids=token_ids[: last + 1].astype(np.int32),
        label_mask=label_mask[: last + 1].astype(bool),
        ranges=np.asarray(ranges, dtype=np.int32),
    )
    return last


def rl_request(task: tuple) -> dict | None:
    stream_dir, entry, out, length, tokens_per_segment, max_segments, min_labels, seed = task
    from verifiers.v1 import Trace

    from prime_rl.monitors.file.traces.chunks import open_chunk

    rng = random.Random(seed)
    with open_chunk(stream_dir, entry["chunk"]) as f:
        f.seek(entry["offset"])
        record = json.loads(f.readline())
    branches = [
        branch
        for trace in record["traces"]
        for branch in Trace.model_validate(trace).branches
        if branch.trainable
        and np.asarray(branch.sampled_mask).any()
        and len(branch.sampled_mask) == len(branch.token_ids)
    ]
    if not branches:
        return None
    branch = rng.choices(branches, weights=[int(np.asarray(b.sampled_mask).sum()) for b in branches])[0]
    token_ids = np.asarray(branch.token_ids, dtype=np.int64)
    label_mask = np.asarray(branch.sampled_mask, dtype=bool)
    count = min(max_segments, max(1, round(label_mask.sum() / tokens_per_segment)))
    ranges = place_segments(label_mask, count, length, min_labels, rng)
    if not ranges:
        return None
    last = write_request(out, entry["id"], token_ids, label_mask, ranges)
    return {
        "id": entry["id"],
        "source": "rl",
        "env": entry["env"],
        "group": entry["group"],
        "step": record["run"]["work"].get("step"),
        "prompt_tokens": last,
        "ranges": ranges,
        "labels": int(sum(label_mask[s + 1 : e + 1].sum() for s, e in ranges)),
    }


def sample_rl(args) -> list[dict]:
    traces_dir = Path(args.source).resolve() / "monitors/file/traces"
    with open(traces_dir / "stream.index.jsonl") as f:
        entries = [json.loads(line) for line in f]
    entries = [
        e
        for e in entries
        if e.get("kind") == "train"
        and e.get("ok")
        and e.get("output_tokens")
        and not any(e["env"].startswith(prefix) for prefix in args.exclude_env)
    ]
    entries = list({e["id"]: e for e in entries}.values())  # a resumed run logs some rollouts again
    episodes = collections.defaultdict(list)
    for entry in entries:
        episodes[entry["env"]].append(entry)
    weights = {env: math.sqrt(sum(e["output_tokens"] for e in eps)) for env, eps in episodes.items()}
    budgets = {env: args.tokens * w / sum(weights.values()) for env, w in weights.items()}

    rng = random.Random(args.seed)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for env, eps in sorted(episodes.items()):
            rng.shuffle(eps)
            taken = 0
            for i in range(0, len(eps), args.workers):
                if taken >= budgets[env]:
                    break
                tasks = [
                    (
                        traces_dir / "stream",
                        e,
                        args.out,
                        args.segment_len,
                        args.tokens_per_segment,
                        args.max_segments,
                        args.min_labels,
                        rng.random(),
                    )
                    for e in eps[i : i + args.workers]
                ]
                for row in pool.map(rl_request, tasks):
                    if row is not None and taken < budgets[env]:
                        row["heldout"] = held_out(row["group"], args.heldout)
                        rows.append(row)
                        taken += sum(e - s for s, e in row["ranges"])
            print(f"{env}: {taken / 1e6:.2f}M segment tokens (budget {budgets[env] / 1e6:.2f}M)", flush=True)
    return rows


def load_renderer(spec: str, tokenizer_dir: str, depth):
    from transformers import AutoTokenizer

    path, name = spec.split(":")
    module_spec = importlib.util.spec_from_file_location("specdecode_renderer", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    cls = getattr(module, name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    return cls(tokenizer, cls.config_class(depth=depth))


def sft_subset(task: tuple) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    dataset, revision, subset, files, renderer_spec, tokenizer_dir, out, n_rows, length, min_labels, seed = task
    rng = random.Random(seed)
    fs = HfFileSystem()
    renderers = {}
    rows = []
    for _ in range(4 * n_rows):
        if len(rows) == n_rows:
            break
        path = rng.choice(files)
        with fs.open(f"datasets/{dataset}@{revision}/{path}", "rb") as f:
            parquet = pq.ParquetFile(f)
            group = rng.randrange(parquet.num_row_groups)
            table = parquet.read_row_group(group, columns=["messages", "tools", "message_loss_mask", "depth"])
            index = rng.randrange(table.num_rows)
            request_id = f"sft-{subset}-{path.split('/')[-1].split('.')[0]}-{group}-{index}"
            if any(r["id"] == request_id for r in rows):
                continue
            row = table.slice(index, 1).to_pylist()[0]
        depth = row["depth"]
        if depth not in renderers:
            renderers[depth] = load_renderer(renderer_spec, tokenizer_dir, depth)
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        rendered = renderers[depth].render(row["messages"], tools=tools or None)
        token_ids = np.asarray(rendered.token_ids, dtype=np.int64)
        message_mask = np.asarray(row["message_loss_mask"] or [1] * len(row["messages"]), dtype=bool)
        roles = np.asarray([m["role"] == "assistant" for m in row["messages"]], dtype=bool)
        indices = np.asarray(rendered.message_indices)
        trainable = roles & message_mask
        label_mask = np.asarray(rendered.sampled_mask, dtype=bool) & (indices >= 0) & trainable[np.maximum(indices, 0)]
        ranges = place_segments(label_mask, 1, length, min_labels, rng)
        if not ranges:
            continue
        last = write_request(out, request_id, token_ids, label_mask, ranges)
        rows.append(
            {
                "id": request_id,
                "source": "sft",
                "env": subset,
                "depth": depth,
                "prompt_tokens": last,
                "ranges": ranges,
                "labels": int(sum(label_mask[s + 1 : e + 1].sum() for s, e in ranges)),
            }
        )
    return rows


def sample_sft(args) -> list[dict]:
    from huggingface_hub import HfApi

    files = [
        f
        for f in HfApi().list_repo_files(args.source, repo_type="dataset", revision=args.revision)
        if f.startswith("data/") and f.endswith(".parquet")
    ]
    subsets = collections.defaultdict(list)
    for f in files:
        subsets[f.split("/")[1]].append(f)
    rng = random.Random(args.seed)
    tasks = [
        (
            args.source,
            args.revision,
            subset,
            subset_files,
            args.renderer,
            args.tokenizer,
            args.out,
            args.rows_per_subset,
            args.segment_len,
            args.min_labels,
            rng.random(),
        )
        for subset, subset_files in sorted(subsets.items())
        if not any(pattern in subset for pattern in args.exclude_subset)
    ]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for subset_rows in pool.map(sft_subset, tasks):
            for row in subset_rows:
                row["heldout"] = held_out(row["id"], args.heldout)
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["rl", "sft"])
    parser.add_argument("source", help="RL run dir, or the SFT dataset repo id")
    parser.add_argument("out", type=Path)
    parser.add_argument("--segment-len", type=int, default=2048)
    parser.add_argument("--min-labels", type=float, default=0.25, help="minimum label fraction of a segment")
    parser.add_argument("--heldout", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    rl = parser.add_argument_group("rl")
    rl.add_argument("--tokens", type=float, default=20e6, help="segment tokens to sample in total")
    rl.add_argument("--tokens-per-segment", type=float, default=16384, help="labels per extra segment of a branch")
    rl.add_argument("--max-segments", type=int, default=4)
    rl.add_argument("--exclude-env", nargs="*", default=[], help="env name prefixes to skip")
    sft = parser.add_argument_group("sft")
    sft.add_argument("--revision")
    sft.add_argument("--renderer", help="renderer class as path/to/file.py:Class (with a config_class)")
    sft.add_argument("--tokenizer")
    sft.add_argument("--rows-per-subset", type=int, default=16)
    sft.add_argument("--exclude-subset", nargs="*", default=[], help="substrings of subset names to skip")
    args = parser.parse_args()
    args.out = args.out.resolve()
    (args.out / "requests").mkdir(parents=True, exist_ok=True)

    rows = sample_rl(args) if args.kind == "rl" else sample_sft(args)
    with open(args.out / "manifest.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for split, heldout in (("train", False), ("heldout", True)):
        split_rows = [r for r in rows if r["heldout"] == heldout]
        tokens = sum(e - s for r in split_rows for s, e in r["ranges"])
        prefill = sum(r["prompt_tokens"] for r in split_rows)
        print(f"{split}: {len(split_rows)} requests, {tokens / 1e6:.2f}M segment tokens, {prefill / 1e6:.1f}M prefill")


if __name__ == "__main__":
    main()
