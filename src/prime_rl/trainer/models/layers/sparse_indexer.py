from torch import nn


class SparseIndexer(nn.Module):
    """A sparse-attention indexer that `freeze_sparse_indexer` freezes. Its forward runs under `torch.no_grad()`."""
