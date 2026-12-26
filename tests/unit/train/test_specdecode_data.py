import json
import random

import numpy as np
import torch
from safetensors.torch import save_file

from prime_rl.specdecode.data import build_segment, collate, list_segments
from prime_rl.trainer.models.kernels.deepseek_v4 import IGNORE_SLOT

WINDOW, BLOCK, NOISE = 4, 3, 999


def test_batch_indices_address_window_and_own_block(tmp_path):
    n = 60
    token_ids = np.arange(n) + 100
    label_mask = np.ones(n, dtype=bool)
    label_mask[[0, 25, 50]] = False
    ranges = [(0, 20), (30, 50)]
    (tmp_path / "seg/requests").mkdir(parents=True)
    (tmp_path / "hid").mkdir()
    np.savez(tmp_path / "seg/requests/r.npz", token_ids=token_ids, label_mask=label_mask, ranges=np.array(ranges))
    positions = torch.cat([torch.arange(s, e) for s, e in ranges])
    hidden = positions[:, None, None].float().expand(-1, 3, 2).clone()  # every channel holds the position
    save_file({"hidden_states": hidden, "positions": positions}, tmp_path / "hid/r.safetensors")
    (tmp_path / "seg/manifest.jsonl").write_text(json.dumps({"id": "r", "ranges": ranges, "heldout": False}))

    segments = list_segments([f"{tmp_path}/seg:{tmp_path}/hid"], heldout=False)
    parts = [build_segment(s, BLOCK, WINDOW, NOISE, 100, 4.0, random.Random(0)) for s in segments]
    batch = collate(parts, BLOCK)

    n_context = batch.main_hidden.shape[0]
    indices = batch.indices[0, :, 0]
    for q in range(len(batch.query_positions)):
        slot = int(batch.slots[q])
        anchor = int(batch.query_positions[q]) - slot
        start = 0 if anchor < 30 else 30
        window = [int(batch.context_positions[i]) if i != IGNORE_SLOT else None for i in indices[q, :WINDOW].tolist()]
        assert window == [p if p >= start else None for p in range(anchor - WINDOW, anchor)]
        block = [int(batch.query_positions[i - n_context]) for i in indices[q, WINDOW:].tolist()]
        assert block == list(range(anchor, anchor + BLOCK))
        assert int(batch.block_ids[q]) == (token_ids[anchor] if slot == 0 else NOISE)
        if batch.weights[q] > 0:
            assert int(batch.prev_ids[q]) == token_ids[anchor + slot]
            assert int(batch.labels[q]) == token_ids[anchor + slot + 1]
            assert int(batch.target_hidden[q, 0]) == anchor + slot
            assert all(label_mask[anchor + 1 : anchor + slot + 2])
        else:
            end = 20 if anchor < 30 else 50
            assert anchor + slot >= end or not all(label_mask[anchor + 1 : anchor + slot + 2])
