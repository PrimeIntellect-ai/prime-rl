"""The per-question loss over the option distributions Clef-Flash serves."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ClefLoss:
    loss: Tensor
    """Summed over the labelled questions: cross-entropy plus ``brier_weight`` x Brier score."""
    count: Tensor
    """The number of labelled questions (int64)."""
    ce: Tensor
    """Summed over the labelled questions, without gradients: cross-entropy."""
    brier: Tensor
    """Summed over the labelled questions, without gradients: Brier score."""
    correct: Tensor
    """The labelled questions whose top option is a top option of the target."""


def clef_flash_loss(logits: Tensor, records: list[dict], brier_weight: float) -> ClefLoss:
    """The loss of a micro-batch's records from the head's option logits, concatenated in record order with each
    question's options in the head's order. A question's distribution is the softmax over its own options."""
    counts = [count for record in records for count in record["joint_schema"]["option_counts"]]
    targets = [target for record in records for target in record["targets"]]
    assert logits.shape == (sum(counts),), f"expected {sum(counts)} option logits, got {tuple(logits.shape)}"
    device, width = logits.device, max(counts)
    slots = [q * width + k for q, count in enumerate(counts) for k in range(count)]
    slots = torch.tensor(slots, dtype=torch.long, device=device)
    labelled = [q for q, target in enumerate(targets) if target is not None]
    labelled = torch.tensor(labelled, dtype=torch.long, device=device)
    target = torch.tensor(
        [target + [0.0] * (width - len(target)) for target in targets if target is not None], dtype=torch.float32
    )
    target = target.reshape(-1, width).to(device)

    # Each question's options in a row of the grid, the rest masked out
    grid = logits.new_full((len(counts) * width,), float("-inf"), dtype=torch.float32)
    grid = grid.index_put((slots,), logits.float()).view(len(counts), width)[labelled]
    logp = grid.log_softmax(-1)
    # An option with target 0 adds nothing, even at a logit of -inf (the padding included)
    ce = -torch.where(target > 0, target * logp, 0.0).sum(-1)
    brier = (logp.exp() - target).square().sum(-1)
    # Any top option of the target counts, so a tie scores the same in any option order
    top = grid.argmax(-1, keepdim=True)
    correct = (target.gather(-1, top).squeeze(-1) == target.amax(-1)).float()
    return ClefLoss(
        loss=ce.sum() + brier_weight * brier.sum(),
        count=torch.tensor(len(target), device=device),
        ce=ce.detach().sum(),
        brier=brier.detach().sum(),
        correct=correct.sum(),
    )


def clef_flash_labelled(records: list[dict]) -> int:
    """The number of labelled questions in ``records``."""
    return sum(target is not None for record in records for target in record["targets"])
