import torch
from torch import nn

from prime_rl.trainer.models.kernels.fp8_utils import e4m3_round_trip
from prime_rl.trainer.models.layers.attn import qkv_head_partitions, quadratic_attention_flops
from prime_rl.trainer.models.layers.norms import ZeroCenteredRMSNorm
from prime_rl.trainer.models.qwen3_8_flash_next.indexer import SparseAttentionIndexer
from prime_rl.trainer.models.qwen3_8_flash_next.rotary_embedding import apply_rotary_embedding
from prime_rl.utils.cp import CPContext, gather_for_cp


class IndexedGatedAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        norm_eps: float,
        indexer_num_heads: int,
        indexer_head_dim: int,
        indexer_token_budget: int,
        indexer_compression_ratio: int,
        kv_precision: str = "bf16",
    ) -> None:
        super().__init__()
        self.kv_precision = kv_precision
        self.num_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(head_dim, norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(head_dim, norm_eps)
        self.indexer = SparseAttentionIndexer(
            hidden_size=hidden_size,
            num_query_heads=indexer_num_heads,
            head_dim=indexer_head_dim,
            token_budget=indexer_token_budget,
            compression_ratio=indexer_compression_ratio,
            norm_eps=norm_eps,
        )

        self.cp_context = CPContext()
        # Resolve before compilation on GPU trainers; CPU-only FLOP counting needs no kernels.
        if torch.cuda.is_available():
            import prime_kernels

            self.indexed_attention = prime_kernels.load("indexed_attention").indexed_attention

    def muon_head_partitions(self) -> dict[nn.Parameter, tuple[int, ...] | None]:
        # The sparse indexer stays whole (and is frozen during training)
        partitions: dict[nn.Parameter, tuple[int, ...] | None] = {p: None for p in self.indexer.parameters()}
        return partitions | qkv_head_partitions(self, self.num_key_value_heads, self.head_dim)

    def attention_flops(self, seq_len: int) -> int:
        # The indexer scores every compressed block, forward only (no_grad); attention reads `token_budget` tokens.
        indexer = self.indexer
        num_blocks = seq_len // indexer.compression_ratio
        indexer_flops = 2 * indexer.num_query_heads * indexer.head_dim * seq_len * num_blocks
        return indexer_flops + quadratic_attention_flops(
            num_heads=self.num_heads,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            seq_len=seq_len,
            attended_tokens=min(seq_len, indexer.token_budget),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        document_starts: torch.Tensor,
        document_ends: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        cos, sin = position_embeddings
        if not self.cp_context.cp_enabled:
            full_position_embeddings = position_embeddings
        else:
            full_cos_sin = gather_for_cp(torch.cat((cos, sin), dim=-1), self.cp_context.cp_group)
            full_position_embeddings = full_cos_sin.chunk(2, dim=-1)

        indices = self.indexer(hidden_states, full_position_embeddings, document_starts, document_ends)
        query_and_gate = self.q_proj(hidden_states).view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim * 2,
        )
        query_states, output_gate = query_and_gate.chunk(2, dim=-1)
        key_states = self.k_proj(hidden_states).view(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        )
        value_states = self.v_proj(hidden_states).view(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        )

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        query_states = apply_rotary_embedding(query_states, cos, sin)

        if self.cp_context.cp_enabled:
            key_value_states = gather_for_cp(
                torch.cat((key_states, value_states), dim=-1),
                self.cp_context.cp_group,
            )
            key_states, value_states = key_value_states.chunk(2, dim=-1)
        full_cos, full_sin = full_position_embeddings
        key_states = apply_rotary_embedding(key_states, full_cos, full_sin)
        if self.kv_precision == "fp8":
            # vLLM's FP8 KV cache: queries, keys (after norm and RoPE) and values as unscaled e4m3. The indexer keeps
            # its bf16 keys.
            query_states = e4m3_round_trip(query_states, query_states.dtype)
            key_states = e4m3_round_trip(key_states, key_states.dtype)
            value_states = e4m3_round_trip(value_states, value_states.dtype)

        attention_output = self.indexed_attention(
            query_states,
            key_states,
            value_states,
            indices,
            self.scale,
        ).reshape(batch_size, sequence_length, -1)
        attention_output = attention_output * output_gate.reshape(batch_size, sequence_length, -1).sigmoid()
        return self.o_proj(attention_output)


__all__ = ["IndexedGatedAttention"]
