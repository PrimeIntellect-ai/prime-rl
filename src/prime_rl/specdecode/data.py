"""Training examples for a DeepSeek-V4 DSpark draft, from extracted segments.

A segment is a contiguous range of a conversation whose target hidden states were extracted
(`tools/specdecode_segments.py`, `tools/specdecode_extract.py`). Every anchor `p` of a segment becomes one block of
`block_size` draft slots at positions `p .. p + block_size - 1`: the draft sees the target's hidden states at
`p - window .. p - 1` and the block, and slot `j` predicts token `p + 1 + j` against the verifier's hidden state at
`p + j`.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.utils.data import IterableDataset

from prime_rl.specdecode.dspark import DSparkBatch
from prime_rl.trainer.models.kernels.deepseek_v4 import IGNORE_SLOT


def list_segments(data_specs: list[str], heldout: bool) -> list[tuple[Path, Path, int, dict]]:
    """`(request npz, hidden-states file, range index, manifest row)` of every extracted segment."""
    segments = []
    for spec in data_specs:
        segments_dir, hidden_dir = map(Path, spec.split(":"))
        for line in open(segments_dir / "manifest.jsonl"):
            row = json.loads(line)
            hidden = hidden_dir / f"{row['id']}.safetensors"
            if row["heldout"] != heldout or not hidden.exists():
                continue
            npz = segments_dir / "requests" / f"{row['id']}.npz"
            segments += [(npz, hidden, k, row) for k in range(len(row["ranges"]))]
    return segments


def build_segment(segment, block_size: int, window: int, noise_id: int, max_anchors: int, gamma: float, rng):
    """One segment's context rows and anchor blocks, with indices local to the segment (see `collate`)."""
    npz_path, hidden_path, k, _ = segment
    request = np.load(npz_path)
    ranges = request["ranges"]
    start, end = (int(x) for x in ranges[k])
    offset = int((ranges[:k, 1] - ranges[:k, 0]).sum())
    with safe_open(hidden_path, framework="pt") as f:
        rows = slice(offset, offset + end - start)
        hidden = f.get_slice("hidden_states")[rows]
        assert torch.equal(f.get_slice("positions")[rows], torch.arange(start, end))
    ids = torch.from_numpy(request["token_ids"][start : end + 1].astype(np.int64))
    labels_ok = torch.from_numpy(request["label_mask"][start : end + 1])
    num_layers = hidden.shape[1] - 1

    # Anchor p (segment-local a = p - start) needs a full window inside the segment unless the segment opens the
    # conversation, and its first draft token (p + 1) must be a label.
    first = 0 if start == 0 else window
    candidates = [a for a in range(first, end - start) if labels_ok[a + 1]]
    anchors = torch.tensor(sorted(rng.sample(candidates, min(max_anchors, len(candidates)))), dtype=torch.long)
    slots = torch.arange(block_size)
    pos = anchors[:, None] + slots  # segment-local position of each slot's query and of its verifier hidden state
    valid = (pos < end - start) & labels_ok[(pos + 1).clamp(max=end - start)]
    valid = valid.int().cumprod(-1).bool()
    safe = pos.clamp(max=end - start - 1)
    block_ids = torch.full_like(pos, noise_id)
    block_ids[:, 0] = ids[anchors]
    window_idx = anchors[:, None] - window + torch.arange(window)
    return {
        "main_hidden": hidden[:, :num_layers].flatten(1),
        "context_positions": torch.arange(start, end),
        "query_positions": (start + pos).flatten(),
        "window": torch.where(window_idx >= 0, window_idx, IGNORE_SLOT)[:, None, :].expand(-1, block_size, -1),
        "block_ids": block_ids.flatten(),
        "prev_ids": ids[safe].flatten(),
        "labels": ids[safe + 1].flatten(),
        "target_hidden": hidden[safe.flatten(), num_layers],
        "weights": (valid * torch.exp(-slots / gamma)).flatten().float(),
        "slots": slots.expand_as(pos).flatten(),
    }


def collate(parts: list[dict], block_size: int) -> DSparkBatch:
    """Concatenate segments: context rows first, then block slots, with indices shifted to match."""
    n_context = sum(p["main_hidden"].shape[0] for p in parts)
    windows, context_offset, query_offset = [], 0, 0
    for p in parts:
        window = torch.where(p["window"] >= 0, p["window"] + context_offset, IGNORE_SLOT)
        n_anchors = window.shape[0]
        first_slot = n_context + query_offset + torch.arange(n_anchors)[:, None, None] * block_size
        block = (first_slot + torch.arange(block_size)).expand(-1, block_size, -1)
        windows.append(torch.cat([window, block], dim=-1).flatten(0, 1))
        context_offset += p["main_hidden"].shape[0]
        query_offset += n_anchors * block_size
    fields = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "window"}
    indices = torch.cat(windows).to(torch.int32)[None, :, None, :].contiguous()
    return DSparkBatch(**fields, indices=indices)


class SegmentStream(IterableDataset):
    """Endless batches of `segments_per_step` segments: each rank (and DataLoader worker) takes its own share of every
    epoch's shuffled order."""

    def __init__(
        self,
        segments: list,
        *,
        block_size: int,
        noise_id: int,
        window: int,
        segments_per_step: int,
        max_anchors: int,
        gamma: float,
        rank: int,
        world: int,
        seed: int,
    ):
        self.segments, self.block_size, self.noise_id, self.window = segments, block_size, noise_id, window
        self.segments_per_step, self.max_anchors, self.gamma = segments_per_step, max_anchors, gamma
        self.rank, self.world, self.seed = rank, world, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        epoch = 0
        while True:
            order = list(range(len(self.segments)))
            random.Random(self.seed + epoch).shuffle(order)
            mine = order[self.rank :: self.world][worker::workers]
            assert len(mine) >= self.segments_per_step, "too few segments for one step on every rank and worker"
            rng = random.Random(f"{self.seed}-{epoch}-{self.rank}-{worker}")
            for i in range(0, len(mine) - self.segments_per_step + 1, self.segments_per_step):
                parts = [
                    build_segment(
                        self.segments[j], self.block_size, self.window, self.noise_id, self.max_anchors, self.gamma, rng
                    )
                    for j in mine[i : i + self.segments_per_step]
                ]
                yield collate(parts, self.block_size)
            epoch += 1
