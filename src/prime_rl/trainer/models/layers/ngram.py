import itertools
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import sympy
import torch
from jaxtyping import Int
from torch import Tensor, nn

from prime_rl.trainer.distributed.ngram_lookup import LocalLookup, NGramLookup
from prime_rl.utils.cp import CPContext, gather_for_cp_wo_grad

LAYOUT_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def consecutive_primes_from(minimum: int, skip: int, count: int) -> list[int]:
    return [sympy.nextprime(minimum - 1, ith=skip + index + 1) for index in range(count)]


class NGramTable(nn.Module):
    """One hashed n-gram embedding table and its hash layout, looked up through a swappable strategy.

    With ``persistent_layout=False`` the layout buffers stay out of the state dict, for checkpoints that carry none.
    With ``deduplicate_lookups``, a row-sharded table fetches each distinct id once (`DeduplicatingRowShardedLookup`).
    """

    def __init__(
        self,
        num_rows: int,
        head_dim: int,
        max_ngram_size: int,
        num_heads: int,
        *,
        persistent_layout: bool = True,
        deduplicate_lookups: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_rows, head_dim))
        for name, length in zip(LAYOUT_BUFFERS, (max_ngram_size, num_heads, num_heads), strict=True):
            self.register_buffer(name, torch.zeros(length, dtype=torch.long), persistent=persistent_layout)
        self.deduplicate_lookups = deduplicate_lookups
        self.lookup: NGramLookup = LocalLookup()

    def set_lookup(self, lookup: NGramLookup) -> None:
        self.lookup = lookup

    def set_layout(self, multipliers: list[int], sizes: list[int], offsets: list[int]) -> None:
        for name, values in zip(LAYOUT_BUFFERS, (multipliers, sizes, offsets), strict=True):
            buffer = getattr(self, name)
            buffer.copy_(buffer.new_tensor(values))

    def init_weights(self, init_std: float) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=init_std)

    def forward(self, plan: Any) -> Any:
        """Start this table's lookup of ``plan`` (`NGramLookup.plan`); `NGramLookup.receive` waits for the rows.

        The lookup reads the weight here, in the module's forward, so FSDP's hooks unshard it and register its
        gradient's reduction."""
        return self.lookup.send(self.weight, plan)


class NGramHasher(nn.Module, ABC):
    """Hash every token's preceding n-grams into row ids of each n-gram table, with per-model override points."""

    def __init__(
        self,
        *,
        max_ngram_size: int,
        heads_per_ngram: int,
        rows_multiple_of: int,
    ) -> None:
        super().__init__()
        self.max_ngram_size = max_ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.num_heads = (max_ngram_size - 1) * heads_per_ngram
        self.rows_multiple_of = rows_multiple_of
        self.cp_context = CPContext()

    def build_layout(self, table_index: int) -> tuple[list[int], list[int], list[int]]:
        sizes = self.head_sizes(table_index)
        offsets = list(itertools.accumulate(sizes[:-1], initial=0))
        return self.table_multipliers(table_index), sizes, offsets

    def num_table_rows(self, table_index: int) -> int:
        total_rows = sum(self.head_sizes(table_index))
        return (total_rows + self.rows_multiple_of - 1) // self.rows_multiple_of * self.rows_multiple_of

    def map_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens

    def segment_starts(self, positions: torch.Tensor, cu_seqlens: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        document_indices = torch.searchsorted(cu_seqlens[1:], positions, right=True)
        return cu_seqlens[:-1][document_indices].long()

    @abstractmethod
    def head_sizes(self, table_index: int) -> list[int]: ...

    @abstractmethod
    def pad_token(self) -> int: ...

    @abstractmethod
    def table_multipliers(self, table_index: int) -> list[int]: ...

    @torch.no_grad()
    def forward(
        self,
        input_ids: Int[Tensor, "batch seq"],
        cu_seqlens: torch.Tensor,
        multipliers: Int[Tensor, "tables max_ngram_size"],
        sizes: Int[Tensor, "tables heads"],
        offsets: Int[Tensor, "tables heads"],
        tok_idx: Int[Tensor, "tokens"] | None = None,
        cp_order: Int[Tensor, "sequence"] | None = None,
    ) -> Int[Tensor, "tokens tables heads"]:
        sequence_tokens, local_positions = self.gather_sequence(input_ids, tok_idx, cp_order)
        ngram_tokens = self.ngram_tokens(sequence_tokens, local_positions, cu_seqlens)
        ngram_hashes = self.hash_ngrams(ngram_tokens, multipliers)
        return self.table_rows(ngram_hashes, sizes, offsets)

    def gather_sequence(
        self,
        input_ids: Int[Tensor, "batch seq"],
        tok_idx: Int[Tensor, "tokens"] | None = None,
        cp_order: Int[Tensor, "sequence"] | None = None,
    ) -> tuple[Int[Tensor, "sequence"], Int[Tensor, "tokens"]]:
        """The whole row's tokens in row order, and the row position of each token this rank holds.

        `tok_idx` and `cp_order` come from a model that knows how the trainer cut the row (its packed context):
        the row positions this rank holds, and the permutation that puts the CP all-gather back in row order
        (None when it already is). Without them the rank holds one contiguous shard.
        """
        cp = self.cp_context
        local_token_count = input_ids.numel()
        if cp.cp_enabled:
            input_ids = gather_for_cp_wo_grad(input_ids, cp.cp_world_size, cp.cp_group)
        sequence = input_ids.reshape(-1).long()
        if cp_order is not None:
            sequence = sequence[cp_order]
        if tok_idx is None:
            local_start = cp.cp_rank * local_token_count
            tok_idx = torch.arange(local_start, local_start + local_token_count, device=sequence.device)
        return sequence, tok_idx

    def ngram_tokens(
        self, sequence_tokens: Int[Tensor, "sequence"], local_positions: Int[Tensor, "tokens"], cu_seqlens: torch.Tensor
    ) -> Int[Tensor, "tokens max_ngram_size"]:
        sequence_positions = torch.arange(sequence_tokens.shape[0], device=sequence_tokens.device)
        segment_starts = self.segment_starts(sequence_positions, cu_seqlens, sequence_tokens)[local_positions]
        source_positions = local_positions[:, None] - torch.arange(self.max_ngram_size, device=sequence_tokens.device)
        source_tokens = self.map_tokens(sequence_tokens)[source_positions.clamp_min(0)]
        return torch.where(source_positions >= segment_starts[:, None], source_tokens, self.pad_token())

    def hash_ngrams(
        self, ngram_tokens: Int[Tensor, "tokens max_ngram_size"], multipliers: Int[Tensor, "tables max_ngram_size"]
    ) -> Int[Tensor, "tokens tables ngram_sizes"]:
        products = ngram_tokens[:, None, :] * multipliers
        rolling_hash = products[..., 0]
        hashes = []
        for token_index in range(1, self.max_ngram_size):
            rolling_hash = rolling_hash ^ products[..., token_index]
            hashes.append(rolling_hash)
        return torch.stack(hashes, dim=-1)

    def table_rows(
        self,
        ngram_hashes: Int[Tensor, "tokens tables ngram_sizes"],
        sizes: Int[Tensor, "tables heads"],
        offsets: Int[Tensor, "tables heads"],
    ) -> Int[Tensor, "tokens tables heads"]:
        head_hashes = ngram_hashes.repeat_interleave(self.heads_per_ngram, dim=-1)
        return torch.remainder(head_hashes, sizes) + offsets


class NGramEmbeddings(nn.Module):
    """The model's n-gram tables, keyed by consuming layer index and hashed together once per forward."""

    def __init__(
        self,
        hasher: NGramHasher,
        table_indices: Mapping[int, int],
        head_dim: int,
        *,
        persistent_layout: bool = True,
        deduplicate_lookups: bool = False,
    ) -> None:
        super().__init__()
        self.hasher = hasher
        self.table_indices = dict(sorted(table_indices.items()))
        self.hash_positions = {layer_index: position for position, layer_index in enumerate(self.table_indices)}
        self.tables = nn.ModuleDict(
            {
                str(layer_index): NGramTable(
                    hasher.num_table_rows(table_index),
                    head_dim,
                    hasher.max_ngram_size,
                    hasher.num_heads,
                    persistent_layout=persistent_layout,
                    deduplicate_lookups=deduplicate_lookups,
                )
                for layer_index, table_index in self.table_indices.items()
            }
        )
        self.reset_layouts()

    def reset_layouts(self) -> None:
        for layer_index, table_index in self.table_indices.items():
            self.tables[str(layer_index)].set_layout(*self.hasher.build_layout(table_index))

    def hash(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        tok_idx: torch.Tensor | None = None,
        cp_order: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not self.tables:
            return None
        tables = [self.tables[str(layer_index)] for layer_index in self.hash_positions]
        multipliers, sizes, offsets = (
            torch.stack([getattr(table, name) for table in tables]) for name in LAYOUT_BUFFERS
        )
        return self.hasher(input_ids, cu_seqlens, multipliers, sizes, offsets, tok_idx, cp_order)

    def start(self, ngram_ids: torch.Tensor | None) -> "NGramRows":
        """Start every table's lookup now, before the first layer; `NGramRows.embed` reads a layer's rows.

        Tables that share a lookup are planned together: a row-sharded mesh then exchanges counts and syncs with the
        host once per forward, and sends every table's ids before any table's rows, so no row gather waits for an
        earlier table's rows and each table's rows travel while the layers before its consumer run. Collectives issued
        later on the mesh's process group (FSDP's, when it shards over the head mesh) can still queue behind them."""
        if ngram_ids is None:
            return NGramRows({})
        groups: dict[int, tuple[NGramLookup, list[int]]] = {}
        for layer_index in self.hash_positions:
            lookup = self.tables[str(layer_index)].lookup
            groups.setdefault(id(lookup), (lookup, []))[1].append(layer_index)
        started = {}
        for lookup, layer_indices in groups.values():
            tables = [self.tables[str(layer_index)] for layer_index in layer_indices]
            ids = [ngram_ids[:, self.hash_positions[layer_index]] for layer_index in layer_indices]
            plans = lookup.plan([table.weight.shape[0] for table in tables], ids)
            for layer_index, table, plan in zip(layer_indices, tables, plans, strict=True):
                started[layer_index] = (lookup, table(plan), plan)
        return NGramRows(started)


@dataclass(frozen=True)
class NGramRows:
    """The lookups `NGramEmbeddings.start` started, keyed by consuming layer index: (lookup, rows in flight, plan),
    or None once the layer has read its rows."""

    started: dict[int, tuple[NGramLookup, Any, Any] | None]

    def embed(self, layer_index: int) -> torch.Tensor | None:
        """The rows of layer ``layer_index``'s table for the forward's n-grams, or None for a layer without a table.

        A layer reads its rows once: clearing its entry here frees the owned and received rows, which the backward
        does not read. A second read raises instead of returning None, which would silently drop the layer's
        n-gram input."""
        if layer_index not in self.started:
            return None
        entry = self.started[layer_index]
        if entry is None:
            raise RuntimeError(f"Layer {layer_index}'s n-gram rows were already read in this forward")
        self.started[layer_index] = None
        lookup, rows, plan = entry
        return lookup.receive(rows, plan).flatten(-2).unsqueeze(0)


__all__ = [
    "LAYOUT_BUFFERS",
    "NGramEmbeddings",
    "consecutive_primes_from",
    "NGramHasher",
    "NGramRows",
    "NGramTable",
]
