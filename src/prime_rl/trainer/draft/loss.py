"""Cross-entropy of the DFlash drafter's block proposals against the rollout tokens.

Slot k of a block is weighted by exp(-(k - 1) / gamma), so the first proposal weighs 1 and the anchor slot 0, and the
loss is normalized by the decay-weighted count of supervised slots over all data-parallel ranks, as in NeMo RL #3960.
"""

import torch
from torch import Tensor

from prime_rl.trainer.models.layers.lm_head import IGNORE_INDEX, _ChunkedCrossEntropySumFn


def decay_weights(block_size: int, gamma: float, device: torch.device | None = None) -> Tensor:
    slots = torch.arange(block_size, device=device, dtype=torch.float32)
    return torch.where(slots > 0, torch.exp(-(slots - 1) / gamma), 0.0)


def draft_loss_denominator(labels: Tensor, gamma: float) -> Tensor:
    """This rank's decay-weighted count of supervised slots; sum it over data-parallel ranks before `draft_loss`."""
    return ((labels != IGNORE_INDEX) * decay_weights(labels.shape[1], gamma, labels.device)).sum()


def draft_loss(
    hidden: Tensor, labels: Tensor, lm_head_weight: Tensor, gamma: float, denominator: Tensor, chunk_size: int
) -> Tensor:
    """Decay-weighted cross-entropy of `hidden` [anchors, block_size, hidden] through the policy's LM head, which
    gets no gradient, divided by the global `denominator`."""
    weights = decay_weights(labels.shape[1], gamma, hidden.device)
    weight = lm_head_weight.detach()
    by_slot, labels_by_slot = hidden.transpose(0, 1).contiguous(), labels.transpose(0, 1).contiguous()
    # Starts from a zero that depends on `hidden`, so every rank backpropagates through the drafter, with or
    # without supervised slots.
    loss = hidden.sum() * 0.0
    for slot in range(1, labels.shape[1]):
        loss = loss + weights[slot] * _ChunkedCrossEntropySumFn.apply(
            by_slot[slot], weight, labels_by_slot[slot], chunk_size
        )
    scale = torch.where(denominator > 0, 1.0 / denominator.detach(), 0.0)
    return loss * scale
