import functools

import torch
from torch import nn

from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention, qkv_head_partitions
from prime_rl.trainer.models.layers.fp32_linear import fp32_output_mm
from prime_rl.trainer.models.layers.sparse_indexer import SparseIndexer

SCORE_WORKSPACE_BYTES = 1024**3
MAX_QUERY_HEADS_PER_KV_HEAD = 16
"""What `prime_kernels.indexed_attention` takes."""


def kv_head_copies(num_query_heads: int, head_dim: int) -> int:
    """How often to repeat the one key/value head, so that each copy serves few enough query heads for the kernel."""
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise NotImplementedError(
            f"Nemotron Shortcut's sparse attention needs a power-of-two head_dim of at least 16, got {head_dim}"
        )
    fewest = -(-num_query_heads // MAX_QUERY_HEADS_PER_KV_HEAD)
    return next(copies for copies in range(fewest, num_query_heads + 1) if num_query_heads % copies == 0)


@torch.library.custom_op("prime_rl::causal_topk_keys", mutates_args=())
def causal_topk_keys(query: torch.Tensor, key: torch.Tensor, document_starts: torch.Tensor, top_k: int) -> torch.Tensor:
    """The positions of the `top_k` keys that score highest with each query, among its document's keys up to itself.

    `query` and `key` are [tokens, head_dim] and `document_starts` holds the first position of each token's document.
    Returns int32 [tokens, top_k], where unused entries hold `tokens`.
    """
    tokens = query.shape[0]
    positions = torch.arange(tokens, device=query.device)
    indices = torch.full((tokens, top_k), tokens, dtype=torch.int32, device=query.device)
    rows_per_chunk = max(1, SCORE_WORKSPACE_BYTES // (tokens * torch.float32.itemsize))
    for rows in positions.split(rows_per_chunk):
        scores = fp32_output_mm(query[rows], key)
        hidden = (positions > rows[:, None]) | (positions < document_starts[rows][:, None])
        top = scores.masked_fill_(hidden, -torch.inf).topk(min(top_k, tokens), dim=-1, sorted=False)
        selected = top.indices.masked_fill(top.values == -torch.inf, tokens)
        indices[rows, : selected.shape[1]] = selected.to(torch.int32)
    return indices


@causal_topk_keys.register_fake
def _(query, key, document_starts, top_k):
    return query.new_empty((query.shape[0], top_k), dtype=torch.int32)


class Nemotron4Indexer(SparseIndexer):
    """Scores every earlier key with one query and key head and keeps the `top_k` best."""

    def __init__(self, hidden_size: int, head_dim: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.q_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, document_starts: torch.Tensor) -> torch.Tensor:
        query, key = self.q_proj(hidden_states[0]), self.k_proj(hidden_states[0])
        return causal_topk_keys(query, key, document_starts, self.top_k).unsqueeze(0)


class Nemotron4SparseAttention(FlashAttention):
    """Attention over the keys an indexer selects for each query, without position encoding.

    A row whose documents all fit in `top_k` tokens selects every key, so it runs plain causal attention.
    """

    supported_fusions = {}

    def __init__(self, config: AttentionConfig, *, index_head_dim: int, index_topk: int, flash_attn_version: int):
        super().__init__(config, flash_attn_version=flash_attn_version)
        self.indexer = Nemotron4Indexer(config.hidden_size, index_head_dim, index_topk)
        self.kv_copies = kv_head_copies(config.num_attention_heads, config.head_dim)
        # Resolve before compilation on GPU trainers; CPU-only FLOP counting needs no kernels.
        if torch.cuda.is_available():
            import prime_kernels

            self.indexed_attention = prime_kernels.load("indexed_attention").indexed_attention

    def muon_head_partitions(self) -> dict[nn.Parameter, tuple[int, ...] | None]:
        partitions: dict[nn.Parameter, tuple[int, ...] | None] = {p: None for p in self.indexer.parameters()}
        return partitions | qkv_head_partitions(self, self.qkv_sizes[1] // self.head_dim, self.head_dim)

    def attention_flops(self, seq_len: int) -> int:
        indexer = self.indexer
        indexer_flops = 2 * indexer.q_proj.out_features * seq_len * seq_len
        attended = super().attention_flops(seq_len) * min(seq_len, indexer.top_k) // seq_len
        return attended + (indexer_flops if seq_len > indexer.top_k else 0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        document_starts: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """`document_starts` is None for a row whose documents all fit in `top_k` tokens."""
        if document_starts is None:
            return super().forward(hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        batch_size, sequence_length, _ = hidden_states.shape
        indices = self.indexer(hidden_states, document_starts)
        query, key, value = (
            states.view(batch_size, sequence_length, -1, self.head_dim) for states in self.project_qkv(hidden_states)
        )
        # Every copy attends as the one head would, and autograd sums their gradients.
        key, value = (states.repeat_interleave(self.kv_copies, dim=2) for states in (key, value))
        out = self.indexed_attention(query, key, value, indices, self.scaling)
        return self.o_proj(out.reshape(batch_size, sequence_length, -1)), None


SPARSE_ATTN_IMPL2CLASS = {
    "flash_attention_2": functools.partial(Nemotron4SparseAttention, flash_attn_version=2),
    "flash_attention_3": functools.partial(Nemotron4SparseAttention, flash_attn_version=3),
    "flash_attention_4": functools.partial(Nemotron4SparseAttention, flash_attn_version=4),
}

__all__ = ["Nemotron4Indexer", "Nemotron4SparseAttention", "SPARSE_ATTN_IMPL2CLASS", "causal_topk_keys"]
