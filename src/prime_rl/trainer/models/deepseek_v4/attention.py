"""
[DeepSeek V4 Attention Layers]

The attention layers in this architecture generally begin with a few sliding-window attention layers
(just the first two layers in V4 Flash) followed by interleaved complex compressed attention
variants involving either Compressed Sparse Attention (CSA) or Heavily Compressed Attention (HCA).
CSA compresses with a smaller window (~4 toks) and adds additional sparsity on top via a "Lightning
Indexer", while HCA uses a more aggressive window (~128 toks) with no additional sparsity. A sketch
of the compressed variants is below, tensors flowing downwards:

                          hidden_states
                                │
                 ┌──────────────┴──────────────┐
                 │                             │
             local KV                   long-range KV
        sliding_window ~ 128        compress hidden states
                 │                   into compact entries
                 │                             │
                 │              ┌──────────────┴──────────────┐
                 │              │        (choose one)         │
                 │              │                             │
                 │             CSA                           HCA
                 │        compress_rate ~ 4          compress_rate ~ 128
                 │     index_topk sparsity via                │
                 │       Lightning Indexer                    │
                 │              │                             │
                 │              └──────────────┬──────────────┘
                 │                             │
               RoPE                          RoPE
         at token positions             at each entry's
                 │                     first token position
                 │                             │
                 └────────── concatenate ──────┘
                                │
                     gather each query's slots, then QKᵀ
                                │
                         softmax + sink
                                │
                        values (= keys) softmax weighting
                                │
                          de-rotate output (undo RoPE on values = keys)
                                │
                    grouped output projection

[Packing Details]

We describe our abstractions and nomenclature for DeepSeek V4 packed sequences below, which are
useful due to the complexities introduced by the compressed attention variants. Ultimately, all
necessary attention data is organized into a `PackedContext` object (directly consumed by attention
layers), built from one `seq_lens` and carrying:

  - `position_ids`: each token's position within its own document.
  - `tok_doc_idx`: which document each token belongs to.
  - `window_indices`: for each query, the indices of the tokens its local window covers, causal
    and clipped at document boundaries, with `IGNORE_SLOT` (-1) marking invalid/masked entries.
  - `compression_layouts`: one `CompressionLayout` per compress rate in the architecture.

The last of those characterizes the token-compression mechanism of DeepSeek V4. We start with it
below.

We pack several documents end to end in a flat token stream. Each compressed attention variant
defines a `compress_rate`: that variant compresses each group of `compress_rate` consecutive tokens
into an individual `entry`. For packed sequence and each `compress_rate` in the architecture, we
build one `CompressionLayout` object whose responsibility is to handle the document-aware bookkeeping
for such packed-document compression.

Take the following illustrative example of two packed documents and `compress_rate = 4`:

  token             0  1  2  3  4  5  6  7  8 │   9 10 11 12 13
                  └───────── doc 0 ─────────┘   └─── doc 1 ───┘
  entry           └─── e0 ───┘└─── e1 ───┘  x   └─── e2 ───┘  x

We've indicated which tokens get pooled into which entries (tokens marked `x` belong to no entry) .
A complete, generic description of the packed and compressed state requires four pieces of data:

  - Which tokens belong to which entries: `entry_tok_idx`.
  - Which document each entry belongs to (for causality): `entry_doc_idx`.
  - Where an entry sits within its own document (useful for RoPE + causality): `entry_local_idx`.
  - Which document each token belongs to (causality, again): `tok_doc_idx`.

For the above example:

  token             0  1  2  3  4  5  6  7  8 │   9 10 11 12 13
                  └───────── doc 0 ─────────┘   └─── doc 1 ───┘
  entry           └─── e0 ───┘└─── e1 ───┘  x   └─── e2 ───┘  x

  entry_tok_idx    [0  1  2  3][4  5  6  7]      [9 10 11 12]
  entry_doc_idx        0           0                 1
  entry_local_idx      0           1                 0
  tok_doc_idx       0  0  0  0  0  0  0  0  0     1  1  1  1  1

The first three depend on the compress rate and are stored on the `CompressionLayout` abstraction
used below. The fourth does not: `tok_doc_idx` describes the token stream alone, so `PackedContext`
holds it once and shares it across rates.

Compression is only part of the story: every attention layer also reads a local sliding window of
the most recent tokens directly, and the compressed entries are how it reaches anything older.
That window is enumerated per document by `window_indices`, and every rotation in the block needs
`position_ids`. Neither belongs to any single compress rate.

`PackedContext.build` takes `seq_lens` and derives every one of its fields from it. Nothing else is
an input, so a position that disagrees with a document boundary or a window slot that spans one
cannot be constructed. It runs once per model forward.

Context parallelism splits the queries across ranks: every field above has one entry per query
token and so covers this rank's `n_queries` tokens, while `compression_layouts` covers all
`total_tokens` of the sequence and its token indices count from the start of the whole sequence.
A rank receives from the ranks before it only the few hundred tokens its own windows and entries
reach back into (`CPHalo`), pools only the entries whose last token it holds (`EntryShard`), and
all-gathers those pooled entries. The entries come back in sequence order, so entry indices stay
global, while window indices count from the first halo token.

[The Index Contract]

All three layer types reach their keys the same way. `SparseAttnInputs` lays out one KV buffer,

    kv_buf[b, n, 0, d]:  the packed token stream, then this layer's compressed entries, and
                         nothing else: an absent key needs no position of its own

and one int32 index tensor addressing that position axis, `sliding_window + picks` slots per
query: the local window first, the picks after. `picks` is the indexer's `index_topk` for CSA,
`max_entries_per_doc` for HCA, and zero for a sliding layer, which reads its window alone. A slot
with nothing to read holds `IGNORE_SLOT` (-1), which the kernel masks on, so a short window and a
surplus pick cost only their loads.
"""

from dataclasses import dataclass, replace
from itertools import accumulate

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch import Tensor, nn

from prime_rl.trainer.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from prime_rl.trainer.models.deepseek_v4.hyperconnections import DeepseekV4UnweightedRMSNorm
from prime_rl.trainer.models.deepseek_v4.rotary import DeepseekV4RotaryEmbedding
from prime_rl.trainer.models.kernels.deepseek_v4 import IGNORE_SLOT
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_compressor_pool import (
    cudnn_pooling_supported,
    dsv4_compressor_pool,
)
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_kv_fake_quant import (
    dsv4_compressed_kv_fake_quant,
    dsv4_swa_kv_fake_quant,
)
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import (
    VLLM_INDEXER_FP8_AMAX_FLOOR,
    dsv4_indexer_q_rope_quant,
    dsv4_q_norm_rope,
    dsv4_rope,
)
from prime_rl.trainer.models.kernels.fp8_indexer import fp8_indexer_prequantized
from prime_rl.trainer.models.layers.attn import quadratic_attention_flops
from prime_rl.trainer.models.layers.grouped_linear import GroupedLinear
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.trainer.models.layers.sparse_indexer import SparseIndexer
from prime_rl.utils.cp import CPContext, gather_for_cp
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens

# Guarded because tilelang ships in the linux-gated `gpu` extra, so some installs lack it.
try:
    from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_sparse_attn import (
        FORWARD_BACKENDS,
        dsv4_sparse_attn,
        sparse_attn_shape_error,
    )
except ImportError:
    FORWARD_BACKENDS = {}
    dsv4_sparse_attn = None  # type: ignore
    sparse_attn_shape_error = None  # type: ignore


def _kernel_blocker(num_heads: int, head_dim: int, backend: str) -> str | None:
    """Why `backend`'s fused kernel cannot run at this shape, or ``None`` if it can."""
    if dsv4_sparse_attn is None:
        return "the tilelang sparse-attention kernel failed to import; install the `gpu` extra"
    # CSA gives every query head the same single KV head, so the kernel's `kv_group` is 1. The
    # shape constraints themselves are stated once, next to the kernels they come from.
    return sparse_attn_shape_error(num_heads, 1, head_dim, backend)


def max_sparse_attn_slots(config: DeepseekV4Config) -> int:
    """The widest slot axis any layer of `config` can hand the kernel, at the longest document it allows."""
    hca_rate = config.compress_rates.get("heavily_compressed_attention")
    hca_picks = config.max_position_embeddings // hca_rate if hca_rate is not None else 0
    return config.sliding_window + max(config.index_topk, hca_picks)


@dataclass(frozen=True)
class CompressionLayout:
    """Per-document compressed-entry layout for one compress rate.

    An entry is one compressed KV vector: a compressor pools a window of `compress_rate`
    consecutive tokens of the packed input sequence, the entry's source tokens, into a single
    `head_dim` vector, and the attention block reads the resulting series as extra keys and values
    along with its local sliding window.
    """

    entry_tok_idx: Tensor  # (n_entries, compress_rate) int64 - token index in the packed sequence, per entry
    entry_doc_idx: Tensor  # (n_entries,) int64 - which document each entry belongs to
    entry_local_idx: Tensor  # (n_entries,) int64 - entry index within its own document
    first_entry_of_doc: Tensor  # (n_docs,) int64 - sequence-global index of each document's first entry
    cu_seqlens: Tensor  # (n_docs + 1,) int32 - first token of each document, then the token count
    cu_entries: Tensor  # (n_docs + 1,) int32 - first entry of each document, then the entry count
    max_entries_per_doc: int  # largest entry count any single document contributes

    @classmethod
    def build(cls, *, cu_seqlens: Tensor, compress_rate: int) -> "CompressionLayout":
        """Lay out the compressed entries of a packed sequence, document by document.

        Document `doc` of length `L_doc` gets `L_doc // compress_rate` entries; its entry `e` covers
        the `compress_rate` source tokens starting at `cu_seqlens[doc] + e * compress_rate`. The
        trailing `L_doc % compress_rate` tokens get no entry, exactly as the unpacked case drops
        its trailing partial window; they stay visible through the local sliding window.

        A packed sequence whose every document is shorter than `compress_rate` yields zero entries,
        which is well-formed: the compressors then contribute nothing beyond their local window.
        """
        device = cu_seqlens.device
        starts = cu_seqlens[:-1].to(torch.int64)
        lengths = cu_seqlens[1:].to(torch.int64) - starts
        counts = lengths // compress_rate

        entry_doc_idx = torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts)
        first_entry_of_doc = counts.cumsum(0) - counts
        entry_local_idx = torch.arange(int(counts.sum()), device=device) - first_entry_of_doc[entry_doc_idx]
        entry_pos = entry_local_idx * compress_rate
        entry_tok_idx = (
            starts[entry_doc_idx, None] + entry_pos[:, None] + torch.arange(compress_rate, device=device)[None, :]
        )
        cu_entries = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        cu_seqlens = cu_seqlens.to(torch.int32)

        # These sizes follow the document lengths, which change from one micro batch to the next.
        # Marked dynamic up front, the compiled layers trace them symbolically on their first
        # compile instead of recompiling once per field as each size first changes.
        for tensor in (entry_tok_idx, entry_doc_idx, entry_local_idx, cu_seqlens, cu_entries):
            torch._dynamo.maybe_mark_dynamic(tensor, 0)
        # Unbacked, unlike the others: a backed dynamic size is assumed to be at least 2, so a row
        # holding a single document would still compile a graph of its own.
        torch._dynamo.decorators.mark_unbacked(first_entry_of_doc, 0)

        return cls(
            entry_tok_idx=entry_tok_idx,
            entry_doc_idx=entry_doc_idx,
            entry_local_idx=entry_local_idx,
            first_entry_of_doc=first_entry_of_doc,
            cu_seqlens=cu_seqlens,
            cu_entries=cu_entries,
            max_entries_per_doc=int(counts.max()),
        )


@dataclass(frozen=True)
class EntryShard:
    """One CP rank's share of one compress rate's entries under halo exchange.

    A rank owns the entries whose last source token it holds. Entries are numbered in order of
    their last source token, so a rank owns one contiguous run of them, at most
    `ceil(n_queries / compress_rate)` long. Every rank pools its run into a buffer of `capacity`
    slots, that bound but at least 2, so the buffers all-gather at one size, and `gathered_row`
    picks the sequence's entries back out of the gathered buffers in order. A padding slot pools
    the first halo row (on the cuDNN path, an output row past `cu_entries[-1]`), and
    `gathered_row` never selects it.
    """

    entry_tok_idx: Tensor  # (capacity, compress_rate) int64 - source token per slot, from this rank's first halo row
    entry_local_idx: Tensor  # (capacity,) int64 - entry index within its own document, 0 on a padding slot
    gathered_row: Tensor  # (n_entries,) int64 - each entry's row in the all-gathered (cp_world_size * capacity) slots
    cu_seqlens: Tensor  # (n_tiles + 1,) int32 - the halo view tiled by its documents, for the cuDNN pooling
    cu_entries: Tensor  # (n_tiles + 1,) int32 - first pooled entry of each tile, then the entry count
    pool_row: Tensor  # (capacity,) int64 - cuDNN pooling output row each capacity slot reads

    @classmethod
    def build(
        cls, *, layout: CompressionLayout, n_queries: int, halo_rows: int, cp_rank: int, cp_world_size: int
    ) -> "EntryShard":
        device = layout.entry_tok_idx.device
        n_entries, compress_rate = layout.entry_tok_idx.shape
        # A size of 1 would compile a graph of its own: torch.compile specializes a dynamic size on it.
        capacity = max(-(-n_queries // compress_rate), 2)

        owner = layout.entry_tok_idx[:, -1] // n_queries
        ranks = torch.arange(cp_world_size + 1, device=device)
        first_owned = torch.searchsorted(owner, ranks)
        slot = torch.arange(capacity, device=device)
        is_owned = slot < first_owned[cp_rank + 1] - first_owned[cp_rank]
        # Appending one row gives a padding slot something to read even when the row has no entries.
        entry = torch.where(is_owned, first_owned[cp_rank] + slot, n_entries)
        entry_tok_idx = torch.cat([layout.entry_tok_idx, layout.entry_tok_idx.new_zeros(1, compress_rate)])[entry]
        halo_start = cp_rank * n_queries - halo_rows
        entry_tok_idx = torch.where(is_owned[:, None], entry_tok_idx - halo_start, 0)
        entry_local_idx = torch.cat([layout.entry_local_idx, layout.entry_local_idx.new_zeros(1)])[entry]
        gathered_row = owner * capacity + torch.arange(n_entries, device=device) - first_owned[owner]

        q_start = cp_rank * n_queries
        n_owned = first_owned[cp_rank + 1] - first_owned[cp_rank]
        doc_start = layout.cu_seqlens[:-1].long()
        doc_end = layout.cu_seqlens[1:].long()
        view_start = max(q_start - halo_rows, 0)
        view_end = q_start + n_queries
        visible = (doc_end > view_start) & (doc_start < view_end)
        clip_start = doc_start.clamp(min=view_start)
        clip_end = doc_end.clamp(max=view_end)
        # The document holding the first owned entry starts its tile `compress_rate` tokens
        # earlier, at the entry before it, so the cuDNN kernel reads that entry's overlapping
        # series from the halo instead of masking it as the tile's first entry.
        first_owned_entry = first_owned[cp_rank]
        if n_entries > 0:
            clamped = first_owned_entry.clamp(max=n_entries - 1)
            pulled_doc = layout.entry_doc_idx[clamped]
            pulled_start = layout.entry_tok_idx[clamped, 0] - compress_rate
            pullback = (n_owned > 0) & (first_owned_entry - layout.first_entry_of_doc[pulled_doc] >= 1)
        else:
            pulled_doc = first_owned_entry.new_zeros(())
            pulled_start = first_owned_entry
            pullback = doc_start.new_zeros((), dtype=torch.bool)
        is_pulled = visible & pullback & (torch.arange(doc_start.shape[0], device=device) == pulled_doc)
        visible_idx = visible.nonzero().squeeze(1)
        starts = torch.where(is_pulled[visible_idx], pulled_start, clip_start[visible_idx])
        ends = clip_end[visible_idx]
        prev_end = torch.cat([starts.new_full((1,), view_start), ends[:-1]])
        gaps = (starts - prev_end).clamp(min=0)
        # No index reaches the zero halo rows before the sequence start: one padding tile covers them.
        before_start = starts.new_full((1,), halo_rows - min(q_start, halo_rows))
        tile_lens = torch.cat([before_start, torch.stack([gaps, ends - starts], dim=1).reshape(-1)])
        tile_lens = tile_lens[tile_lens > 0]
        cu_seqlens = torch.nn.functional.pad(tile_lens.cumsum(0), (1, 0)).to(torch.int32)
        cu_entries = torch.nn.functional.pad((tile_lens // compress_rate).cumsum(0), (1, 0)).to(torch.int32)
        # The tiles pooled in front of the owned run belong to the halo and are read past; the
        # cuDNN output carries `capacity` rows plus them, and `CPHalo.cudnn_pool_size` covers both.
        pool_row = torch.arange(capacity, device=device) + cu_entries[-1] - n_owned

        # `capacity` follows this rank's row length and `n_entries` the document lengths.
        for tensor in (entry_tok_idx, entry_local_idx, gathered_row, cu_seqlens, cu_entries, pool_row):
            torch._dynamo.maybe_mark_dynamic(tensor, 0)
        return cls(
            entry_tok_idx=entry_tok_idx,
            entry_local_idx=entry_local_idx,
            gathered_row=gathered_row,
            cu_seqlens=cu_seqlens,
            cu_entries=cu_entries,
            pool_row=pool_row,
        )


@dataclass(frozen=True)
class CPHalo:
    """What a CP rank needs to attend from its own shard plus the `rows` tokens before it.

    `rows` covers the furthest any query or entry reaches back: a sliding window's
    `sliding_window - 1` tokens, or `2 * compress_rate - 1` for a compressor. A rank's first owned
    entry can start `compress_rate - 1` tokens before its shard, and the window before that entry
    is read too: by the overlapping series of a two-series compressor, and at every rate by the
    cuDNN pooling, which starts the owned run one entry early. Each rank receives those rows of
    every per-token tensor it needs from the ranks before it, as many as hold them when shards are
    shorter than `rows`, so the window keys and the compressor projections are read as
    `rows + n_queries` tokens starting at `cp_rank * n_queries - rows`. Rows before the sequence
    start are zeros.
    """

    rows: int
    cp_rank: int
    cp_world_size: int
    entry_shards: dict[int, EntryShard]  # keyed by compress rate

    def prepend(self, x: Tensor, group_name: str) -> Tensor:
        """`x` (batch, n_queries, ...) with the `rows` tokens before it in front of it.

        One all-to-all around the ring: every rank sends the rank `hops` places after it the tail
        of its shard that lies within `rows` tokens of that rank's shard, so the halo arrives from
        as many earlier ranks as hold it, in sequence order. Rows that wrap past the last rank are
        dropped, and the halo rows before the sequence start are zeros. Every rank's split sizes
        are the same set, symbolic in `n_queries`, so every rank compiles the same graph and issues
        its collectives in the same order, and the exchange neither syncs nor recompiles on the row
        length. The gradient of the received rows flows back to the ranks that sent them.
        """
        n_queries = x.shape[1]

        def rows_from(hops: int) -> int:
            """How many of the shard `hops` ranks back lie within `rows` tokens of this rank's shard."""
            if hops == 0:
                return 0
            return torch.sym_max(0, torch.sym_min(n_queries, self.rows - (hops - 1) * n_queries))

        ranks = range(self.cp_world_size)
        send = [rows_from((rank - self.cp_rank) % self.cp_world_size) for rank in ranks]
        recv = [rows_from((self.cp_rank - rank) % self.cp_world_size) for rank in ranks]
        # Whether a split size is 0 or 1 depends on the row length, and torch.compile guards on both
        # for a tensor of that size. So only the totals, at least `min(n_queries, rows)`, size a
        # tensor: each sent row finds its token from where its destination's block ends.
        tokens = x.movedim(1, 0).flatten(1)
        block_ends = list(accumulate(send))
        sent_row = torch.arange(block_ends[-1], device=x.device)
        block_end = torch.zeros_like(sent_row)
        for end in reversed(block_ends):
            block_end = block_end.masked_fill(sent_row < end, end)
        tails = tokens[sent_row + n_queries - block_end]
        received = funcol.wait_tensor(torch.ops._c10d_functional.all_to_all_single(tails, recv, send, group_name))
        # The ranks before this one sent the halo's last `before` rows, ahead of the wrapped rows.
        before = sum(recv[: self.cp_rank])
        halo = torch.cat([received.new_zeros(self.rows, received.shape[1]), received])[before : before + self.rows]
        return torch.cat([halo.unflatten(1, (x.shape[0], *x.shape[2:])).movedim(0, 1), x], dim=1)

    def cudnn_pool_size(self, compress_rate: int) -> int:
        """Output rows of the cuDNN pooling over the halo view, covering `cu_entries[-1]` and every `pool_row`.

        The shard's `capacity` slots plus the entries pooled in front of the owned run, which lie in
        at most `rows + compress_rate - 1` tokens.
        """
        capacity = self.entry_shards[compress_rate].entry_tok_idx.shape[0]
        return capacity + -(-self.rows // compress_rate)


@dataclass(frozen=True)
class HCAExchange:
    """Give each CP rank a stripe of every shard. A stripe carries its own sliding-window
    halo, while compressed entries already have the same global indices on every rank."""

    query_rows: Tensor
    kv_rows: Tensor
    position_ids: Tensor
    tok_doc_idx: Tensor
    window_indices: Tensor
    world_size: int

    @classmethod
    def build(cls, cu_seqlens: Tensor, n_queries: int, halo: CPHalo, window: int) -> "HCAExchange":
        size = halo.cp_world_size
        # Keep the 32-token scale groups of MXFP8 projections intact, including the last stripe.
        width = -(-n_queries // (size * 32)) * 32
        device = cu_seqlens.device
        query_rows = torch.arange(size * width, device=device).clamp_max(n_queries - 1)
        left = window - 1
        # The first stripe reads the tail of the CP halo. Subsequent stripes overlap
        # their predecessor by the same number of keys.
        kv_rows = torch.arange(size * (width + left), device=device)
        stripe = kv_rows // (width + left)
        # Even a fully padded stripe starts with the last real query's complete window.
        start = (stripe * width).clamp_max(n_queries - 1)
        kv_rows = (start + kv_rows % (width + left) - left).clamp_max(n_queries - 1) + halo.rows

        # Received stripes are in source rank order. Repeat the last token for padding
        # so even a fully padded stripe has valid positions. Drop it on the way back.
        row = torch.arange(size * width, device=device)
        source = row // width
        first = min(halo.cp_rank * width, n_queries - 1)
        local = (first + row % width).clamp_max(n_queries - 1)
        token = source * n_queries + local
        doc = torch.searchsorted(cu_seqlens[1:].to(token.dtype), token, right=True)
        pos = token - cu_seqlens[doc]
        key = source * (width + left) + left + (local - first)
        slots = (key - pos.clamp_max(left))[:, None] + torch.arange(window, device=device)
        indices = torch.where(slots <= key[:, None], slots, IGNORE_SLOT).int()
        for tensor in (query_rows, kv_rows, doc, pos, indices):
            torch._dynamo.maybe_mark_dynamic(tensor, 0)
        return cls(query_rows, kv_rows, pos, doc, indices, size)

    def exchange(self, x: Tensor, group_name: str) -> Tensor:
        # Transposing the source and stripe axes a second time restores the original order.
        tokens = x.transpose(0, 1).contiguous()
        splits = [tokens.shape[0] // self.world_size] * self.world_size
        out = torch.ops._c10d_functional.all_to_all_single(tokens, splits, splits, group_name)
        return funcol.wait_tensor(out).transpose(0, 1).contiguous()


@dataclass(frozen=True)
class PackedContext:
    """Everything an attention layer needs to know about the packed row it is running on.

    The window indices, the positions and the layouts all encode the same document boundaries and
    are only correct together. As separate arguments they can contradict each other: a window
    enumerated without document boundaries spans documents while a layout does not, and a
    sequence-global `position_ids` feeds `causal_threshold` a count that a per-document
    `entry_local_idx` cannot be compared against. `build` derives every field from one `seq_lens`,
    so neither is reachable. It runs once per model forward.

    Context parallelism gives each rank a contiguous run of `n_queries` tokens to use as queries,
    and as keys that run plus the `cp_halo.rows` tokens before it. Every field but
    `compression_layouts` has one entry per query token and covers this rank's run alone, while
    `compression_layouts` covers the whole sequence and counts tokens from its start.
    `window_indices` count from the first halo row, which without CP is the sequence's first token.
    """

    position_ids: Tensor  # (1, n_queries) int64 - token position within its own document
    tok_doc_idx: Tensor  # (n_queries,) int64 - which document each query token belongs to
    window_indices: Tensor  # (n_queries, sliding_window) int32 - key token per window slot, IGNORE_SLOT if unused
    compression_layouts: dict[int, CompressionLayout]  # keyed by compress rate
    cp_halo: CPHalo | None = None  # set under context parallelism
    # CPU int32 (cp_world_size, n_queries): entries each CP rank's queries may read at the indexer's compress rate.
    index_row_lengths: Tensor | None = None
    hca_exchange: HCAExchange | None = None

    @classmethod
    def build(
        cls,
        *,
        rotary_emb: DeepseekV4RotaryEmbedding,
        seq_lens: Tensor,
        device: torch.device,
        cp_rank: int = 0,
        cp_world_size: int = 1,
    ) -> "PackedContext":
        """Derive every field from one `seq_lens`, ensuring mutual consistency.

        `rotary_emb` supplies the sliding window, the compress rates in use and the positions its
        RoPE cache covers, all read from its config. The sequence is as long as `seq_lens` says,
        padding included: both packers fold their padding into the last document.

        `seq_lens` always describes the whole sequence. `cp_rank` and `cp_world_size` say which
        contiguous shard of it this rank holds the queries of. The window keys narrow to the shard
        and its halo, while the entries and the index values addressing them stay global.
        """
        config = rotary_emb.config
        # One host copy: the width and the indexer's row lengths are read from it without further device syncs.
        host_seq_lens = seq_lens.cpu()
        total_tokens = int(host_seq_lens.sum())
        assert total_tokens % cp_world_size == 0, (
            f"{total_tokens} tokens do not split evenly across {cp_world_size} CP ranks"
        )
        # Document-local positions stay below the row's length; the RoPE kernels index the cache unchecked.
        assert total_tokens <= config.max_position_embeddings, (
            f"{total_tokens} tokens exceed the {config.max_position_embeddings} positions of the RoPE cache"
        )
        n_queries = total_tokens // cp_world_size
        q_start = cp_rank * n_queries

        cu_seqlens, _ = get_cu_seqlens_from_seq_lens(seq_lens.to(device=device))
        compress_rates = {
            config.compress_rates[layer_type]
            for layer_type in set(config.layer_types)
            if layer_type in config.compress_rates
        }

        # These fields have one entry per query token, so they cover this rank's tokens only.
        # `cu_seqlens` still spans the whole sequence, so document boundaries stay available.
        tok_idx = torch.arange(q_start, q_start + n_queries, device=device)
        tok_doc_idx = torch.searchsorted(cu_seqlens[1:].to(tok_idx.dtype), tok_idx, right=True)
        # Document-local by construction: a token's position is its distance from its own
        # document's start, which is what `causal_threshold` and the entry rotation count in.
        position_ids = (tok_idx - cu_seqlens[tok_doc_idx])[None]

        compression_layouts = {
            rate: CompressionLayout.build(cu_seqlens=cu_seqlens, compress_rate=rate) for rate in compress_rates
        }
        cp_halo = None
        if cp_world_size > 1:
            halo_rows = max([config.sliding_window - 1, *(2 * rate - 1 for rate in compress_rates)])
            cp_halo = CPHalo(
                rows=halo_rows,
                cp_rank=cp_rank,
                cp_world_size=cp_world_size,
                entry_shards={
                    rate: EntryShard.build(
                        layout=layout,
                        n_queries=n_queries,
                        halo_rows=halo_rows,
                        cp_rank=cp_rank,
                        cp_world_size=cp_world_size,
                    )
                    for rate, layout in compression_layouts.items()
                },
            )
        key_start = q_start - cp_halo.rows if cp_halo is not None else 0

        index_row_lengths = None
        index_rate = config.compress_rates.get("compressed_sparse_attention")
        if index_rate in compress_rates:
            doc_starts = torch.repeat_interleave(host_seq_lens.cumsum(0) - host_seq_lens, host_seq_lens)
            host_positions = torch.arange(total_tokens) - doc_starts
            # Cast after the view: the result then has no `_base` that Dynamo would also have to see as dynamic.
            index_row_lengths = ((host_positions + 1) // index_rate).view(cp_world_size, n_queries).to(torch.int32)
            torch._dynamo.maybe_mark_dynamic(index_row_lengths, 1)

        # A token attends the last `sliding_window` positions (itself included), clipped to its own
        # document.
        window_base = torch.maximum(tok_idx - position_ids[0], tok_idx - config.sliding_window + 1)
        slots = window_base[:, None] + torch.arange(config.sliding_window, device=device)[None, :]
        window_indices = torch.where(slots <= tok_idx[:, None], slots - key_start, IGNORE_SLOT).to(torch.int32)

        # `n_queries` follows this rank's row length. `position_ids` is a view, and dynamo guards its base too.
        torch._dynamo.maybe_mark_dynamic(position_ids, 1)
        torch._dynamo.maybe_mark_dynamic(position_ids._base, 0)
        torch._dynamo.maybe_mark_dynamic(tok_doc_idx, 0)
        torch._dynamo.maybe_mark_dynamic(window_indices, 0)

        hca_exchange = None
        threshold = getattr(config, "balance_hca_min_doc_tokens", None)
        if (
            cp_halo is not None
            and threshold is not None
            and "heavily_compressed_attention" in config.layer_types
            and int(host_seq_lens.max()) >= threshold
        ):
            hca_exchange = HCAExchange.build(cu_seqlens, n_queries, cp_halo, config.sliding_window)
        return cls(
            position_ids=position_ids,
            tok_doc_idx=tok_doc_idx,
            compression_layouts=compression_layouts,
            window_indices=window_indices,
            cp_halo=cp_halo,
            index_row_lengths=index_row_lengths,
            hca_exchange=hca_exchange,
        )


@dataclass(frozen=True)
class SparseAttnInputs:
    """The KV buffer one attention layer gathers from, and the gather indices addressing it.

    `build` constructs the two together so they stay mutually consistent and cannot drift apart.

    With `S` tokens in the packed row and `E` compressed entries for this layer's rate, `E` being
    zero for a layer that reads no entries at all:

        kv_buf[b, n, 0, d]:  n in [0, S)     -> local token stream
                             n in [S, S + E) -> compressed entry (n - S)

    Every index must be a real key in `[0, n_positions)` or `IGNORE_SLOT` (-1), which marks an absent
    key, which `build` enforces.

    Under context parallelism the token half of `kv_buf` is this rank's tokens and the halo before
    them, while `indices` has one entry per query token this rank holds.
    """

    kv_buf: Tensor  # (batch, n_positions, 1, head_dim)
    indices: Tensor  # (batch, n_queries, 1, n_slots) int32 into kv_buf's position axis

    @classmethod
    def build(
        cls,
        *,
        kv: Tensor,  # (batch, 1, n_tokens, head_dim), the rotated token stream
        compressed_kv: Tensor | None = None,  # (batch, 1, n_entries, head_dim)
        top_k_indices: Tensor | None = None,  # (batch, n_queries, n_picks) int64, IGNORE_SLOT (-1) marks a surplus pick
        window_indices: Tensor,  # (n_queries, sliding_window) int32, IGNORE_SLOT marks an invalid slot
    ) -> "SparseAttnInputs":
        """Lay out one layer's gather slots: the local window first, then any compressed picks.

        A layer with no entries passes neither `compressed_kv` nor `top_k_indices`, receiving only
        the local sliding window.
        """
        assert (compressed_kv is None) == (top_k_indices is None), (
            "compressed_kv and top_k_indices describe the same entries: pass both or neither"
        )
        # The two counts differ under CP: the queries are this rank's, while the keys are this
        # rank's tokens and the halo before them.
        batch, _, n_tokens, _ = kv.shape
        n_queries = window_indices.shape[0]
        assert top_k_indices is None or top_k_indices.shape[1] == n_queries, (
            f"top_k_indices covers {top_k_indices.shape[1]} query tokens and window_indices {n_queries}"
        )

        positions = kv if compressed_kv is None else torch.cat([kv, compressed_kv], dim=2)
        kv_buf = positions.transpose(1, 2).contiguous()  # (b, S + E, 1, d)

        window = window_indices[None, :, None, :].expand(batch, n_queries, 1, -1)
        if top_k_indices is None:
            return cls(kv_buf=kv_buf, indices=window.contiguous())

        # A surplus pick is `IGNORE_SLOT` (-1) and stays `IGNORE_SLOT`; a real one names an entry,
        # which sits past the token stream in `kv_buf`, hence the shift by `n_tokens`.
        picks = torch.where(top_k_indices >= 0, top_k_indices + n_tokens, IGNORE_SLOT)
        indices = torch.cat([window, picks[:, :, None, :].to(torch.int32)], dim=-1)
        return cls(kv_buf=kv_buf, indices=indices)


class DeepseekV4Compressor(nn.Module):
    """Softmax-gated pooling of the token stream into one entry per `compress_rate` tokens, per the
    `CompressionLayout` specification. Schematic output:

        `C[e,d] = sum_s softmax_s(gate[e,s,d] + position_bias[s,d]) * kv[e,s,d]`

    `kv` and `gate` are this compressor's own projections of the hidden state, gathered at the
    source tokens of entry `e`'s pooling window, and `d` runs over `head_dim`. Each entry is
    RMSNormed and rotated with the `compress` RoPE at its window's first source position, which
    is what makes it comparable with the attention block's locally rotated KV stream. `forward`
    returns the entries alongside this layer's entry selection: the per-query entry indices the
    attention block gathers, with `IGNORE_SLOT` (-1) marking a slot the query has nothing to read into.

    `n_series` sets the slots `s` the gate ranges over. With `1` a token joins only its own
    window, so windows are disjoint. With `2` the projections emit two `head_dim`-wide series
    `Ca` and `Cb`, and entry `e` pools `Ca` from entry `e - 1`'s tokens together with `Cb` from
    its own, so windows overlap at stride `compress_rate`; a document's first entry has no
    predecessor, so its `Ca` slots are gated with `-inf`.
    """

    rope_layer_type = "compress"

    def __init__(
        self,
        config: DeepseekV4Config,
        head_dim: int,
        compress_rate: int,
        n_series: int,
        rotary_emb: DeepseekV4RotaryEmbedding,
    ):
        super().__init__()
        if n_series not in (1, 2):
            raise ValueError(f"n_series must be 1 or 2, got {n_series}")
        self.compress_rate = compress_rate
        self.head_dim = head_dim
        self.n_series = n_series
        self.kv_proj = nn.Linear(config.hidden_size, n_series * head_dim, bias=False)
        self.gate_proj = nn.Linear(config.hidden_size, n_series * head_dim, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(compress_rate, n_series * head_dim))
        self.kv_norm = RMSNorm(RMSNormConfig(hidden_size=head_dim, eps=config.rms_norm_eps))
        self.rotary_emb = rotary_emb
        self.cudnn_pooling = config.compressor_backend == "cudnn" and cudnn_pooling_supported(compress_rate, head_dim)

    def _overlap_with_previous_window(
        self,
        kv: torch.Tensor,
        gate: torch.Tensor,
        window_kv: torch.Tensor,
        window_gate: torch.Tensor,
        entry_tok_idx: torch.Tensor,
        entry_local_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Widen each entry from `compress_rate` slots to `2 * compress_rate`, the `n_series == 2` case."""
        # Entry `e` reads the `Ca` series of the `compress_rate` tokens before its own, which are
        # entry `e - 1`'s. The first entry of every document has no predecessor, and the tokens
        # before it belong to another document, so both halves are cleared: the gate to `-inf`
        # and the values to zero. Zeroing is not redundant with the gate, because a zero softmax
        # weight against a non-finite value would still yield NaN.
        previous_tok_idx = (entry_tok_idx - self.compress_rate).clamp(min=0)
        is_first_entry_in_doc = (entry_local_idx == 0)[None, :, None, None]
        previous_kv = kv[:, previous_tok_idx, : self.head_dim].masked_fill(is_first_entry_in_doc, 0.0)
        previous_gate = gate[:, previous_tok_idx, : self.head_dim] + self.position_bias[:, : self.head_dim]
        previous_gate = previous_gate.masked_fill(is_first_entry_in_doc, float("-inf"))
        return (
            torch.cat([previous_kv, window_kv[..., self.head_dim :]], dim=2),
            torch.cat([previous_gate, window_gate[..., self.head_dim :]], dim=2),
        )

    def _fetch(self, proj: torch.Tensor, packed: PackedContext, cp_group: dist.ProcessGroup | None) -> torch.Tensor:
        """`proj` at every token the pooling reads: this rank's tokens, after the halo under CP."""
        if packed.cp_halo is None:
            return proj
        return packed.cp_halo.prepend(proj, cp_group.group_name)

    def _pool(self, proj: torch.Tensor, entry_tok_idx: torch.Tensor, entry_local_idx: torch.Tensor) -> torch.Tensor:
        """Pool `proj` `(batch, tokens, 2 * n_series * head_dim)`, its kv and gate projections side by
        side, into one entry per row of `entry_tok_idx`, which indexes its token axis.
        """
        kv, gate = proj.split(self.n_series * self.head_dim, dim=-1)
        window_kv = kv[:, entry_tok_idx]
        window_gate = gate[:, entry_tok_idx] + self.position_bias
        if self.n_series == 2:
            window_kv, window_gate = self._overlap_with_previous_window(
                kv, gate, window_kv, window_gate, entry_tok_idx, entry_local_idx
            )

        # fp32 softmax: in bf16 the gate logits of a wide window collapse onto each other.
        weights = window_gate.softmax(dim=2, dtype=torch.float32).to(window_kv.dtype)
        return (window_kv * weights).sum(dim=2)

    def _pool_cudnn(
        self,
        kv: torch.Tensor,
        gate: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_entries: torch.Tensor,
        out_rows: int,
    ) -> torch.Tensor:
        """Pool `kv` and `gate` `(batch, tokens, n_series * head_dim)` with the cuDNN kernels into
        `(batch, out_rows, head_dim)`.
        """
        return torch.stack(
            [
                dsv4_compressor_pool(
                    kv[b],
                    gate[b],
                    self.position_bias,
                    cu_seqlens,
                    cu_entries,
                    self.compress_rate,
                    self.n_series,
                    out_rows,
                )
                for b in range(kv.shape[0])
            ]
        )

    def compress(
        self,
        hidden_states: torch.Tensor,
        packed: PackedContext,
        cp_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Compress `(batch, seq_len, hidden_size)` to `(batch, n_entries, head_dim)`."""
        if packed.cp_halo is not None:
            shard = packed.cp_halo.entry_shards[self.compress_rate]
            cu_seqlens, cu_entries, pool_row = shard.cu_seqlens, shard.cu_entries, shard.pool_row
            entry_tok_idx, entry_local_idx = shard.entry_tok_idx, shard.entry_local_idx
            out_rows = packed.cp_halo.cudnn_pool_size(self.compress_rate)
        else:
            layout = packed.compression_layouts[self.compress_rate]
            cu_seqlens, cu_entries, pool_row = layout.cu_seqlens, layout.cu_entries, None
            entry_tok_idx, entry_local_idx = layout.entry_tok_idx, layout.entry_local_idx
            out_rows = layout.entry_tok_idx.shape[0]
        kv, gate = self.kv_proj(hidden_states), self.gate_proj(hidden_states)
        if self.cudnn_pooling and hidden_states.dtype == torch.bfloat16:
            # Fetched apart, kv and gate each arrive contiguous, as the kernels read them.
            pooled = self._pool_cudnn(
                self._fetch(kv, packed, cp_group),
                self._fetch(gate, packed, cp_group),
                cu_seqlens,
                cu_entries,
                out_rows,
            )
            if pool_row is not None:
                pooled = pooled[:, pool_row]
        else:
            proj = self._fetch(torch.cat([kv, gate], dim=-1), packed, cp_group)
            pooled = self._pool(proj, entry_tok_idx, entry_local_idx)
        compressed = self.kv_norm(pooled)

        entry_first_tok_pos = entry_local_idx * self.compress_rate
        cos_sin_cache = self.rotary_emb.cos_sin_cache(self.rope_layer_type)
        compressed = dsv4_rope(compressed.unsqueeze(2), cos_sin_cache, entry_first_tok_pos).squeeze(2)
        if packed.cp_halo is not None:
            compressed = gather_for_cp(compressed, cp_group)[:, shard.gathered_row]
        return compressed

    def causal_threshold(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Number of compressed entries that query `t` may read, shaped like `position_ids`.

        Entry `e` pools source tokens up to index `(e + 1) * compress_rate - 1`, so it only
        becomes readable once the query has reached that token.
        """
        return (position_ids + 1) // self.compress_rate

    def init_weights(self, init_std: float) -> None:
        # `init_std` is unused: the projections are initialized by the caller and the
        # position bias starts at zero, i.e. a uniform gate over the pooling window.
        nn.init.zeros_(self.position_bias)


class DeepseekV4Indexer(SparseIndexer):
    """Lightning Indexer: picks the `index_topk` compressed entries each query may read.

    Every query gets `index_topk` picks, the width the kernel pads to. An early query has fewer
    entries whose source tokens all lie at or before it, and its surplus picks come back as
    `IGNORE_SLOT` (-1).
    """

    def __init__(self, config: DeepseekV4Config, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__()
        self.head_dim = config.index_head_dim
        self.num_heads = config.index_n_heads
        self.index_topk = config.index_topk
        self.compressor = DeepseekV4Compressor(
            config,
            self.head_dim,
            config.compress_rates["compressed_sparse_attention"],
            n_series=2,
            rotary_emb=rotary_emb,
        )
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)

    @torch.no_grad()  # Returns non-differentiable integer indices.
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        packed: PackedContext,
        cp_group: dist.ProcessGroup | None = None,
        cp_world_size: int = 1,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        assert batch == 1, f"the indexer needs a packed batch of size 1, got {batch}"
        compressed_kv = self.compressor.compress(hidden_states, packed, cp_group=cp_group)
        n_entries = compressed_kv.shape[1]

        cos_sin_cache = self.compressor.rotary_emb.cos_sin_cache(self.compressor.rope_layer_type)
        q = self.q_b_proj(q_residual).view(batch, seq_len, -1, self.head_dim)
        w = self.weights_proj(hidden_states)

        layout = packed.compression_layouts[self.compressor.compress_rate]
        entry_start = layout.first_entry_of_doc[packed.tok_doc_idx].int()
        entry_stop = (entry_start + self.compressor.causal_threshold(packed.position_ids)[0]).int()

        q_fp8, scaled_w = dsv4_indexer_q_rope_quant(q[0], cos_sin_cache, packed.position_ids, w[0])
        top_k_indices = fp8_indexer_prequantized(
            q_fp8,
            compressed_kv[0],
            scaled_w,
            entry_start,
            entry_stop,
            self.index_topk,
            amax_floor=VLLM_INDEXER_FP8_AMAX_FLOOR,
            cp_group_name=cp_group.group_name if cp_world_size > 1 else None,
            host_row_lengths=packed.index_row_lengths,
        ).unsqueeze(0)

        # Mark indices-to-ignore with IGNORE_SLOT
        in_range = top_k_indices < n_entries
        top_k_indices = torch.where(in_range, top_k_indices, torch.full_like(top_k_indices, IGNORE_SLOT))
        return top_k_indices.long()

    def init_weights(self, init_std: float) -> None:
        self.compressor.init_weights(init_std)


class DeepseekV4CSACompressor(DeepseekV4Compressor):
    """Compressed Sparse Attention compressor: the sparse long-range half of a CSA layer.

    Two series at a fine compress rate, with overlapping windows. A Lightning Indexer scores
    the entries and keeps the `index_topk` best per query, and the returned `top_k_indices` is
    that selection, with `IGNORE_SLOT` (-1) marking a surplus pick. It needs no separate causal term,
    because the indexer only selects entries whose source tokens all lie at or before the query.
    """

    def __init__(self, config: DeepseekV4Config, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__(
            config,
            config.head_dim,
            config.compress_rates["compressed_sparse_attention"],
            n_series=2,
            rotary_emb=rotary_emb,
        )
        self.indexer = DeepseekV4Indexer(config, rotary_emb)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        packed: PackedContext,
        cp_group: dist.ProcessGroup | None = None,
        cp_world_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        compressed_kv = self.compress(hidden_states, packed, cp_group=cp_group)
        # The indexer reads the same layout: it compresses the same source windows at a narrower
        # head dim, so its entry `e` and this compressor's entry `e` are the same window.
        picks = self.indexer(hidden_states, q_residual, packed, cp_group=cp_group, cp_world_size=cp_world_size)
        return compressed_kv.unsqueeze(1), picks

    def init_weights(self, init_std: float) -> None:
        super().init_weights(init_std)
        self.indexer.init_weights(init_std)


class DeepseekV4HCACompressor(DeepseekV4Compressor):
    """Heavily Compressed Attention compressor: the dense long-range half of an HCA layer.

    One series at a coarse compress rate, with disjoint windows. There is no indexer: a query
    reads every entry whose source tokens all lie at or before it. A document's entries are
    numbered consecutively, so that set is the contiguous range starting at the document's first
    entry, and the picks the layer gathers are arithmetic rather than learned. Every document is
    afforded `max_entries_per_doc` picks; a query that has completed fewer entries than that pads
    the rest with `IGNORE_SLOT` (-1), as the indexer's surplus picks do.
    """

    def __init__(self, config: DeepseekV4Config, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__(
            config,
            config.head_dim,
            config.compress_rates["heavily_compressed_attention"],
            n_series=1,
            rotary_emb=rotary_emb,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        packed: PackedContext,
        cp_group: dist.ProcessGroup | None = None,
        cp_world_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`q_residual` is part of the compressor contract but unused: HCA has no indexer."""
        batch = hidden_states.shape[0]
        compressed_kv = self.compress(hidden_states, packed, cp_group=cp_group)

        layout = packed.compression_layouts[self.compress_rate]
        # `threshold` counts entries within the query's own document, so it selects how far into
        # that document's range to read, and the document's own base turns that into an entry index.
        threshold = self.causal_threshold(packed.position_ids).unsqueeze(-1)  # (1, seq_len, 1)
        base = layout.first_entry_of_doc[packed.tok_doc_idx][None, :, None]  # (1, seq_len, 1)
        offsets = torch.arange(layout.max_entries_per_doc, device=hidden_states.device)
        picks = torch.where(offsets < threshold, base + offsets, IGNORE_SLOT)
        return compressed_kv.unsqueeze(1), picks.expand(batch, -1, -1)


COMPRESSOR_CLASSES = {
    "sliding_attention": None,
    "compressed_sparse_attention": DeepseekV4CSACompressor,
    "heavily_compressed_attention": DeepseekV4HCACompressor,
}


class DeepseekV4Attention(nn.Module):
    """DeepSeek-V4 self-attention.

    Four things set it apart from a standard attention block:

    1. Shared-KV multi-query attention. `kv_proj` emits a single `head_dim`-wide vector
       per token that serves as both key and value for every query head.
    2. Partial interleaved RoPE on the trailing `qk_rope_head_dim` channels of each head.
       Because the value carries that rotation too, the conjugate rotation is applied to
       the attention output, which leaves each key's contribution a function of its
       relative distance to the query.
    3. A per-head learnable attention sink.
    4. A grouped low-rank output projection (`o_a_proj` then `o_b_proj`).

    Every layer type runs that same core over its local sliding window. The two compressed
    types additionally own a `compressor` whose output is concatenated onto the local KV,
    which is how a layer sees past the window.
    """

    def __init__(self, config: DeepseekV4Config, layer_idx: int, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        # Rope types are labelled `main` / `compress`, independently of `layer_types`:
        # sliding layers take the plain base, the compressed variants share their
        # compressor's base.
        self.rope_layer_type = "main" if self.layer_type == "sliding_attention" else "compress"
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(RMSNormConfig(hidden_size=config.q_lora_rank, eps=config.rms_norm_eps))
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.q_b_norm = DeepseekV4UnweightedRMSNorm(eps=config.rms_norm_eps, out_dtype=torch.float32)
        self.kv_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = RMSNorm(RMSNormConfig(hidden_size=self.head_dim, eps=config.rms_norm_eps))
        self.o_a_proj = GroupedLinear(
            self.num_heads * self.head_dim // config.o_groups,
            config.o_groups * config.o_lora_rank,
            config.o_groups,
        )
        self.o_b_proj = nn.Linear(config.o_groups * config.o_lora_rank, config.hidden_size, bias=False)
        self.sinks = nn.Parameter(torch.zeros(self.num_heads))
        self.rotary_emb = rotary_emb
        # Raised here rather than from the first forward, where it would surface as an ImportError
        # or a tilelang compile failure a long way from the config that caused it.
        self.dsa_backend = getattr(config, "dsa_backend", "cudnn_flashmla")
        if dsv4_sparse_attn is not None and self.dsa_backend not in FORWARD_BACKENDS:
            raise ValueError(
                f"DeepSeek V4 has no {self.dsa_backend!r} sparse-attention backend, "
                f"expected one of {sorted(FORWARD_BACKENDS)}"
            )
        self.max_slots = max_sparse_attn_slots(config)
        blocker = _kernel_blocker(self.num_heads, self.head_dim, self.dsa_backend)
        if blocker is not None:
            hint = (
                ' Set `model.dsa_backend = "tilelang"` to use the TileLang kernels instead.'
                if self.dsa_backend == "cudnn_flashmla"
                else ""
            )
            raise ValueError(f"DeepSeek V4 cannot run the fused sparse-attention kernel: {blocker}.{hint}")
        assert config.attention_dropout == 0.0, "the fused sparse attention kernel implements no dropout"
        compressor_class = COMPRESSOR_CLASSES[self.layer_type]
        self.compressor = compressor_class(config, rotary_emb) if compressor_class is not None else None
        self.kv_precision = config.kv_precision

        self.cp_context = CPContext()

    def muon_head_partitions(self) -> dict[nn.Parameter, tuple[int, ...] | None]:
        # kv_proj is one key/value head shared by all query heads, q_a_proj and o_b_proj are latent, and the
        # compressor (with its indexer) is not split by attention head. o_a_proj is grouped along its rows.
        whole = [self.q_a_proj, self.kv_proj, self.o_b_proj, self.compressor]
        partitions = {p: None for module in whole if module is not None for p in module.parameters()}
        o_groups = (self.o_a_proj.out_features // self.o_a_proj.n_groups,) * self.o_a_proj.n_groups
        return partitions | {
            self.q_b_proj.weight: (self.head_dim,) * self.num_heads,
            self.o_a_proj.weight: o_groups,
        }

    def attention_flops(self, seq_len: int) -> int:
        # Each query attends the local window plus the compressed entries (CSA: the indexer scores
        # all of them forward only, under no_grad; attention reads `index_topk`).
        attended_tokens = min(seq_len, self.config.sliding_window)
        indexer_flops = 0
        if self.compressor is not None:
            compressed_len = seq_len // self.compressor.compress_rate
            indexer = getattr(self.compressor, "indexer", None)
            if indexer is not None:
                indexer_flops = 2 * indexer.num_heads * indexer.head_dim * seq_len * compressed_len
                compressed_len = min(compressed_len, indexer.index_topk)
            attended_tokens += compressed_len
        return indexer_flops + quadratic_attention_flops(
            num_heads=self.num_heads,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            seq_len=seq_len,
            attended_tokens=attended_tokens,
        )

    def forward(self, hidden_states: torch.Tensor, packed: PackedContext) -> tuple[torch.Tensor, None]:
        """`packed` carries the document boundaries every pathway below is clipped at."""
        # Shape keys in the comments below:
        #
        # - `b`: batch
        # - `t`: token in this rank's query shard
        # - `T`: key token, the halo then this rank's tokens under CP, else `t`
        # - `h`: attention head
        # - `d`: head_dim
        # - `e`: compressed entry
        # - `r`: q_lora_rank
        # - `g`: o_groups
        # - `l`: o_lora_rank
        #
        # `hidden_states` is (b, t, hidden_size).

        cos_sin_cache = self.rotary_emb.cos_sin_cache(self.rope_layer_type)  # (max_position, qk_rope_head_dim)

        kv = self.kv_norm(self.kv_proj(hidden_states))  # (b, t, d)
        kv = kv.view(*kv.shape[:2], 1, self.head_dim)  # (b, t, 1, d)
        kv = dsv4_rope(kv, cos_sin_cache, packed.position_ids)
        if self.kv_precision == "fp8":
            kv = dsv4_swa_kv_fake_quant(kv, self.config.qk_rope_head_dim)
        if packed.cp_halo is not None:
            kv = packed.cp_halo.prepend(kv, self.cp_context.cp_group.group_name)  # (b, halo + t, 1, d)

        q_residual = self.q_a_norm(self.q_a_proj(hidden_states))  # (b, t, r)
        exchange = packed.hca_exchange if self.layer_type == "heavily_compressed_attention" else None
        if exchange is not None:
            # Exchange the low-rank queries before expanding the heads. The compressor
            # still pools from the original contiguous hidden states.
            group_name = self.cp_context.cp_group.group_name
            q_residual = exchange.exchange(q_residual[:, exchange.query_rows], group_name)
            kv = exchange.exchange(kv[:, exchange.kv_rows], group_name)
            # Keep every query-indexed field in stripe order, including the output rotation.
            packed = replace(
                packed,
                position_ids=exchange.position_ids[None],
                tok_doc_idx=exchange.tok_doc_idx,
                window_indices=exchange.window_indices,
                index_row_lengths=None,
            )
        # Keep the query in the sparse kernel's (batch, tokens, heads, dim) layout.
        input_shape = q_residual.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = dsv4_q_norm_rope(
            self.q_b_proj(q_residual).view(*hidden_shape), cos_sin_cache, packed.position_ids, self.q_b_norm.eps
        )  # (b, t, h, d)

        compressed = (
            self.compressor(
                hidden_states,
                q_residual,
                packed,
                cp_group=self.cp_context.cp_group,
                cp_world_size=self.cp_context.cp_world_size,
            )
            if self.compressor is not None
            else None
        )
        compressed_kv, top_k_indices = compressed if compressed is not None else (None, None)
        if self.kv_precision == "fp8" and compressed_kv is not None:
            # Not the sliding-window fake quant: vLLM's compressor store floors the scale, not the amax.
            compressed_kv = dsv4_compressed_kv_fake_quant(compressed_kv, self.config.qk_rope_head_dim)
        kv = kv.transpose(1, 2)  # (b, 1, T, d)
        inputs = SparseAttnInputs.build(
            kv=kv,
            compressed_kv=compressed_kv,
            top_k_indices=top_k_indices,
            window_indices=packed.window_indices,
        )
        attn_output, _ = dsv4_sparse_attn(
            q,
            inputs.kv_buf,
            inputs.indices,
            self.sinks,
            self.scaling,
            backend=self.dsa_backend,
            max_slots=self.max_slots,
        )  # (b, t, h, d)

        # The value stream is the key stream, so it arrived rotated. Rotating the output
        # by the conjugate angle at the query position cancels that out.
        attn_output = dsv4_rope(attn_output, cos_sin_cache, packed.position_ids, inverse=True)

        # (b, t, g, h * d // g) -> (b, t, g, l) -> (b, t, g * l)
        grouped = self.o_a_proj(attn_output.reshape(*input_shape, self.config.o_groups, -1)).flatten(2)
        output = self.o_b_proj(grouped)
        if exchange is not None:
            output = exchange.exchange(output, group_name)[:, : hidden_states.shape[1]]
        return output, None  # (b, t, hidden_size)

    def init_weights(self, init_std: float) -> None:
        # `init_std` is only passed through: the sinks are the only parameter this owns
        # outright and they start at zero.
        nn.init.zeros_(self.sinks)
        if self.compressor is not None:
            self.compressor.init_weights(init_std)


__all__ = [
    "CompressionLayout",
    "DeepseekV4Attention",
    "DeepseekV4CSACompressor",
    "DeepseekV4HCACompressor",
    "DeepseekV4Indexer",
    "PackedContext",
    "SparseAttnInputs",
]
