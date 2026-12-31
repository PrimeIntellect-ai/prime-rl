"""CPU tests for the DFlash drafter (`prime_rl.trainer.draft.dflash`), which has to compute what vLLM serves
(`qwen3_dflash.py`, `dflash/speculator.py`)."""

import torch
import torch.nn.functional as F
from transformers import Qwen3Config

from prime_rl.trainer.draft.dflash import (
    DFlashDraftModel,
    block_labels,
    dflash_attention_mask,
    layer_attention,
    sample_anchors,
)

IGNORE_INDEX = -100


def tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        use_sliding_window=True,
        sliding_window=4,
        max_window_layers=3,
        num_target_layers=4,
        dflash_config={"block_size": 4, "mask_token_id": 47, "target_layer_ids": [0, 2]},
    )


def test_dflash_attention_masks():
    """Query rows are (anchor, slot); key columns are the packed context row, then every block."""
    # With layer_types and no `causal` override, vLLM makes a sliding layer causal.
    assert layer_attention(tiny_config()) == [(4, True), (4, True), (None, False)]

    seq_lens = torch.tensor([5, 6])
    anchors = torch.tensor([1, 3, 7, 9])
    num_tokens, block_size = 11, 3
    sliding = dflash_attention_mask(seq_lens, anchors, block_size, sliding_window=3, causal=True)
    full = dflash_attention_mask(seq_lens, anchors, block_size, sliding_window=None, causal=False)
    assert sliding.shape == full.shape == (4 * block_size, num_tokens + 4 * block_size)

    def keys(mask, anchor_index, slot):
        return mask[anchor_index * block_size + slot].nonzero().flatten().tolist()

    block_cols = [list(range(num_tokens + i * block_size, num_tokens + (i + 1) * block_size)) for i in range(4)]
    for mask in (sliding, full):
        for i, anchor in enumerate(anchors.tolist()):
            doc_start = 0 if anchor < 5 else 5
            for slot in range(block_size):
                context = [k for k in keys(mask, i, slot) if k < num_tokens]
                blocks = [k for k in keys(mask, i, slot) if k >= num_tokens]
                assert all(doc_start <= k < anchor for k in context)  # same document, before the anchor
                assert set(blocks) <= set(block_cols[i])  # own block only
                assert slot + num_tokens + i * block_size in blocks  # a slot always sees itself

    # Doc 1 spans rows 5..10; anchor 9 is at position 4 there. Window 3: query position 4 + slot sees positions > 1 + slot.
    assert keys(sliding, 3, 0) == [7, 8, 20]
    assert keys(sliding, 3, 1) == [8, 20, 21]
    assert keys(sliding, 3, 2) == [20, 21, 22]
    assert keys(full, 3, 0) == [5, 6, 7, 8, 20, 21, 22]
    assert keys(full, 0, 0) == [0, 11, 12, 13]


def test_dflash_anchors_and_block_labels():
    # Doc A: 3 prompt + 3 response tokens. Doc B: 4 prompt tokens, empty response. Doc C: 2 prompt + 4 response.
    seq_lens = torch.tensor([6, 4, 6])
    loss_mask = torch.zeros(1, 16, dtype=torch.bool)
    loss_mask[0, 3:6] = True
    loss_mask[0, 12:16] = True
    input_ids = torch.arange(100, 116).unsqueeze(0)

    # An anchor needs a supervised next token in its own document. The last prompt token qualifies (2 and 11),
    # the last token of a document never does, and doc B gives none.
    valid = [2, 3, 4, 11, 12, 13, 14]
    every = sample_anchors(seq_lens, loss_mask, num_anchors=100, generator=torch.Generator().manual_seed(0))
    assert every.tolist() == valid
    subset = sample_anchors(seq_lens, loss_mask, num_anchors=3, generator=torch.Generator().manual_seed(1))
    again = sample_anchors(seq_lens, loss_mask, num_anchors=3, generator=torch.Generator().manual_seed(1))
    assert subset.tolist() == again.tolist() == sorted(set(subset.tolist()))
    assert len(subset) == 3 and set(subset.tolist()) <= set(valid)
    empty = sample_anchors(seq_lens[1:2], torch.zeros(1, 4, dtype=torch.bool), 8, torch.Generator().manual_seed(0))
    assert empty.numel() == 0

    # Slot 0 (the anchor) is never supervised; slot k is the token k after the anchor while slots 1..k all stay in
    # the document and in the loss mask (see test_dflash_block_labels_stop_at_a_loss_mask_gap).
    labels = block_labels(input_ids, seq_lens, loss_mask, torch.tensor([2, 4, 13]), block_size=4)
    assert labels.tolist() == [
        [IGNORE_INDEX, 103, 104, 105],
        [IGNORE_INDEX, 105, IGNORE_INDEX, IGNORE_INDEX],
        [IGNORE_INDEX, 114, 115, IGNORE_INDEX],
    ]


def test_dflash_block_labels_stop_at_a_loss_mask_gap():
    """NeMo RL's eval mask is a running product over the block: a proposal counts only if every earlier one does,
    since vLLM accepts a prefix. So a loss-mask gap inside a block drops the gap slot and every slot after it, even
    supervised ones."""
    # One document of 10 tokens; rows 2..9 are supervised except row 5, e.g. a tool result inside the response.
    seq_lens = torch.tensor([10])
    loss_mask = torch.zeros(1, 10, dtype=torch.bool)
    loss_mask[0, 2:10] = True
    loss_mask[0, 5] = False
    input_ids = torch.arange(100, 110).unsqueeze(0)

    labels = block_labels(input_ids, seq_lens, loss_mask, torch.tensor([1, 4, 5]), block_size=6)
    assert labels.tolist() == [
        # Rows 2..4 supervised, row 5 the gap; row 6 is in the loss mask but comes after the gap.
        [IGNORE_INDEX, 102, 103, 104, IGNORE_INDEX, IGNORE_INDEX],
        # Slot 1 is the gap, so nothing in the block is supervised.
        [IGNORE_INDEX] * 6,
        # An anchor on the gap starts a fresh block; slot 5 runs past the document end.
        [IGNORE_INDEX, 106, 107, 108, 109, IGNORE_INDEX],
    ]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Neox-style (rotate-half) RoPE in fp32 over [tokens, heads, head_dim]."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    freqs = positions.float()[:, None] * inv_freq[None]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def reference_block(weights, config, target_hidden, input_ids, position_ids, doc_start, anchor, embed_weight):
    """One block drafted the way vLLM serves it: the anchor's document context before it, nothing else."""
    eps, theta = config.rms_norm_eps, config.rope_parameters["rope_theta"]
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    block_size, mask_token_id = config.dflash_config["block_size"], config.dflash_config["mask_token_id"]

    context_positions = position_ids[doc_start:anchor]
    query_positions = position_ids[anchor] + torch.arange(block_size)
    key_positions = torch.cat([context_positions, query_positions])
    context = rms_norm(target_hidden[doc_start:anchor] @ weights["fc.weight"].T, weights["hidden_norm.weight"], eps)
    hidden = embed_weight[torch.tensor([input_ids[anchor].item()] + [mask_token_id] * (block_size - 1))]

    for i, (window, causal) in enumerate([(4, True), (4, True), (None, False)]):
        w = {name.removeprefix(f"layers.{i}."): t for name, t in weights.items() if name.startswith(f"layers.{i}.")}
        x = rms_norm(hidden, w["input_layernorm.weight"], eps)
        q = (x @ w["self_attn.q_proj.weight"].T).view(block_size, heads, head_dim)
        k = torch.cat([context, x]) @ w["self_attn.k_proj.weight"].T
        v = torch.cat([context, x]) @ w["self_attn.v_proj.weight"].T
        q = rope(rms_norm(q, w["self_attn.q_norm.weight"], eps), query_positions, theta)
        k = rope(rms_norm(k.view(-1, kv_heads, head_dim), w["self_attn.k_norm.weight"], eps), key_positions, theta)
        k = k.repeat_interleave(heads // kv_heads, dim=1)
        v = v.view(-1, kv_heads, head_dim).repeat_interleave(heads // kv_heads, dim=1)

        allowed = torch.ones(block_size, len(key_positions), dtype=torch.bool)
        if window is not None:
            allowed &= query_positions[:, None] - key_positions[None, :] < window
        if causal:
            allowed[:, len(context_positions) :] &= torch.ones(block_size, block_size, dtype=torch.bool).tril()
        scores = torch.einsum("qhd,khd->hqk", q, k) * head_dim**-0.5
        probs = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
        attn = torch.einsum("hqk,khd->qhd", probs, v).reshape(block_size, heads * head_dim)
        hidden = hidden + attn @ w["self_attn.o_proj.weight"].T

        x = rms_norm(hidden, w["post_attention_layernorm.weight"], eps)
        mlp = F.silu(x @ w["mlp.gate_proj.weight"].T) * (x @ w["mlp.up_proj.weight"].T)
        hidden = hidden + mlp @ w["mlp.down_proj.weight"].T
    return rms_norm(hidden, weights["norm.weight"], eps)


def test_dflash_forward_matches_reference():
    torch.manual_seed(0)
    config = tiny_config()
    model = DFlashDraftModel(config)
    with torch.no_grad():
        for param in model.parameters():  # random norm weights too, so a skipped norm shows up
            param.copy_(
                torch.empty_like(param).uniform_(0.5, 1.5) if param.dim() == 1 else 0.2 * torch.randn_like(param)
            )

    seq_lens = torch.tensor([9, 11])
    position_ids = torch.cat([torch.arange(9), torch.arange(11)]).unsqueeze(0)
    input_ids = torch.randint(0, 47, (1, 20))
    target_hidden = torch.randn(1, 20, 2 * config.hidden_size)
    embed_weight = torch.randn(config.vocab_size, config.hidden_size)
    # Positions 2 and 7 in doc 0 (the second block runs past the document end), 1 and 7 in doc 1 (windowed).
    anchors = torch.tensor([2, 7, 10, 16])

    with torch.no_grad():
        out = model(
            target_hidden=target_hidden,
            input_ids=input_ids,
            position_ids=position_ids,
            seq_lens=seq_lens,
            anchors=anchors,
            embed_weight=embed_weight,
        )
        weights = model.state_dict()
        expected = torch.stack(
            [
                reference_block(
                    weights, config, target_hidden[0], input_ids[0], position_ids[0], 0 if a < 9 else 9, a, embed_weight
                )
                for a in anchors.tolist()
            ]
        )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
