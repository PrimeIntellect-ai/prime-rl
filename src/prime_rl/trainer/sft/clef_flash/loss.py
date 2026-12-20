from collections import namedtuple

import torch
from torch import Tensor

ClefLoss = namedtuple("ClefLoss", "loss count ce brier correct")


def clef_flash_loss(logits: Tensor, records: list[dict], brier_weight: float) -> ClefLoss:
    counts = [count for record in records for count in record["joint_schema"]["option_counts"]]
    targets = [target for record in records for target in record["targets"]]
    assert logits.shape == (sum(counts),), f"expected {sum(counts)} option logits, got {tuple(logits.shape)}"
    device, width = logits.device, max(counts)
    slots = torch.tensor([q * width + k for q, count in enumerate(counts) for k in range(count)], device=device)
    labelled = torch.tensor([q for q, t in enumerate(targets) if t is not None], dtype=torch.long, device=device)
    target = torch.tensor([t + [0.0] * (width - len(t)) for t in targets if t is not None], dtype=torch.float32)
    target = target.reshape(-1, width).to(device)
    grid = logits.new_full((len(counts) * width,), float("-inf"), dtype=torch.float32)
    grid = grid.index_put((slots,), logits.float()).view(len(counts), width)[labelled]
    logp = grid.log_softmax(-1)
    # An option with target 0 adds nothing, even at a logit of -inf (the padding included)
    ce = -torch.where(target > 0, target * logp, 0.0).sum(-1).sum()
    brier = (logp.exp() - target).square().sum(-1).sum()
    # Any top option of the target counts, so a tie scores the same in any option order
    correct = (target.gather(-1, grid.argmax(-1, keepdim=True)).squeeze(-1) == target.amax(-1)).float()
    count = torch.tensor(len(target), device=device)
    return ClefLoss(ce + brier_weight * brier, count, ce.detach(), brier.detach(), correct.sum())


def clef_flash_labelled(records: list[dict]) -> int:
    return sum(target is not None for record in records for target in record["targets"])
