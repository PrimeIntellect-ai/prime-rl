import torch

from prime_rl.trainer.models.layers.ngram import NGramHasher, consecutive_primes_from
from prime_rl.trainer.models.qwen3_8_flash_next.configuration_qwen3_8_flash_next import Qwen3_8FlashNextTextConfig

INT64_MAX = torch.iinfo(torch.int64).max
MASK64 = 2**64 - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EB
NGRAM_LAYER_PRIME = 10007
NGRAM_HASH_SEED = 1234


def splitmix64(value: int) -> int:
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_MULTIPLIER_1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_MULTIPLIER_2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _resolve_eos_token_id(eos_token_id: int | list[int] | tuple[int, ...] | None) -> int:
    if isinstance(eos_token_id, (list, tuple)):
        if not eos_token_id:
            raise ValueError("Qwen3_8FlashNextNGramHasher requires a non-empty eos_token_id")
        eos_token_id = eos_token_id[0]
    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
        raise ValueError(f"Qwen3_8FlashNextNGramHasher requires an integer eos_token_id, got {eos_token_id!r}")
    return eos_token_id


def _is_unset_eos_token_id(eos_token_id: int | list[int] | tuple[int, ...] | None) -> bool:
    return eos_token_id is None or (isinstance(eos_token_id, (list, tuple)) and not eos_token_id)


def _has_ple_tables(config: Qwen3_8FlashNextTextConfig) -> bool:
    return any(layer_id - 1 < config.num_hidden_layers for layer_id in config.ple_layer_ids)


class Qwen3_8FlashNextNGramHasher(NGramHasher):
    def __init__(self, config: Qwen3_8FlashNextTextConfig) -> None:
        super().__init__(
            max_ngram_size=config.ngram_size,
            heads_per_ngram=config.heads_per_ngram,
            rows_multiple_of=config.make_ngram_vocab_size_divisible_by,
        )
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.token_vocab_size = config.vocab_size
        self._raw_eos_token_id = config.eos_token_id
        self.eos_token_id: int | None = (
            None
            if not _has_ple_tables(config) and _is_unset_eos_token_id(config.eos_token_id)
            else _resolve_eos_token_id(config.eos_token_id)
        )
        seed = getattr(config, "seed", None)
        self.seed = NGRAM_HASH_SEED if seed is None else seed

    def _require_eos_token_id(self) -> int:
        if self.eos_token_id is None:
            return _resolve_eos_token_id(self._raw_eos_token_id)
        return self.eos_token_id

    def head_sizes(self, table_index: int) -> list[int]:
        return consecutive_primes_from(self.ngram_vocab_size_base, table_index * self.num_heads, self.num_heads)

    def table_multipliers(self, table_index: int) -> list[int]:
        max_multiplier = INT64_MAX // self.token_vocab_size
        multiplier_bound = max(1, max_multiplier // 2)
        table_seed = self.seed + NGRAM_LAYER_PRIME * table_index
        return [
            2 * (splitmix64(table_seed + SPLITMIX_GAMMA * (index + 1)) % multiplier_bound) + 1
            for index in range(self.max_ngram_size)
        ]

    def pad_token(self) -> int:
        return self._require_eos_token_id()

    def segment_starts(self, positions: torch.Tensor, cu_seqlens: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        eos_token_id = self._require_eos_token_id()
        document_starts = super().segment_starts(positions, cu_seqlens, tokens)
        eos_positions = torch.where(tokens == eos_token_id, positions, -1)
        latest_eos = torch.cummax(eos_positions, dim=0).values
        previous_eos = torch.cat((latest_eos.new_full((1,), -1), latest_eos[:-1]))
        return torch.maximum(document_starts, previous_eos + 1)


__all__ = ["Qwen3_8FlashNextNGramHasher"]
