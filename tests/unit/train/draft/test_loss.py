"""CPU test for the DFlash draft loss (`prime_rl.trainer.draft.loss`)."""

import pytest
import torch
import torch.nn.functional as F

from prime_rl.trainer.draft.loss import draft_loss, draft_loss_denominator

GAMMA = 4.0
IGNORE_INDEX = -100


def reference_loss(hidden, labels, weight, gamma, denominator):
    """Decay-weighted cross-entropy of every block slot, in plain torch over full logits."""
    num_anchors, block_size, _ = hidden.shape
    logits = hidden.float() @ weight.float().T
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none", ignore_index=IGNORE_INDEX)
    slots = torch.arange(block_size, dtype=torch.float32)
    decay = torch.where(slots > 0, torch.exp(-(slots - 1) / gamma), 0.0)
    return (ce.view(num_anchors, block_size) * decay).sum() / denominator


def random_batch(num_anchors=6, block_size=5, hidden_size=16, vocab_size=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(num_anchors, block_size, hidden_size, generator=generator)
    weight = torch.randn(vocab_size, hidden_size, generator=generator)
    labels = torch.randint(0, vocab_size, (num_anchors, block_size), generator=generator)
    labels[torch.rand(num_anchors, block_size, generator=generator) < 0.3] = IGNORE_INDEX
    labels[:, 0] = IGNORE_INDEX
    return hidden, labels, weight


@pytest.mark.parametrize("chunk_size", [1, 4, 1000])
def test_chunked_loss_matches_plain_reference(chunk_size):
    hidden, labels, weight = random_batch()
    denominator = draft_loss_denominator(labels, GAMMA)
    hidden.requires_grad_(True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)

    loss = draft_loss(hidden, labels, weight, GAMMA, denominator, chunk_size=chunk_size)
    expected = reference_loss(reference_hidden, labels, weight, GAMMA, denominator)
    loss.backward()
    expected.backward()

    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad)
