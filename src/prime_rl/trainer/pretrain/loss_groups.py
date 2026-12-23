"""Losses per data source: every scored label's group is its source (`TokenDataset.sample`'s ``loss_groups``)."""

import numpy as np
import torch
from torch import Tensor


def group_counts(micro_batches: list[dict], num_groups: int) -> np.ndarray:
    """The scored labels of every group in ``micro_batches``, read on the host."""
    counts = np.zeros(num_groups, dtype=np.int64)
    for micro_batch in micro_batches:
        counts += np.bincount(micro_batch["loss_groups"][micro_batch["loss_mask"]].numpy(), minlength=num_groups)
    return counts


def group_weights(counts: Tensor, shares: Tensor) -> Tensor:
    """The weight of a label of every group, so that the summed weighted loss over all ``counts.sum()`` labels of a
    step is ``counts.sum()`` times the loss of ``data.source.loss_share``: the shares (NaN for a group without one) times
    their groups' mean losses, plus the rest of the shares times the mean loss of the groups without one, over the
    shares of the parts with labels. Without labels a group's weight is 0. Device operations only, so no sync."""
    has_share = ~torch.isnan(shares)
    shares = torch.where(has_share, shares, 0.0)
    rest_labels = torch.where(has_share, 0.0, counts).sum()
    rest_share = 1 - shares.sum()
    part_labels = torch.where(has_share, counts, rest_labels)
    part_share = torch.where(has_share, shares, rest_share)
    present = torch.where(counts > 0, shares, 0.0).sum() + torch.where(rest_labels > 0, rest_share, 0.0)
    return torch.where(counts > 0, part_share * counts.sum() / (part_labels.clamp(min=1) * present), 0.0)
