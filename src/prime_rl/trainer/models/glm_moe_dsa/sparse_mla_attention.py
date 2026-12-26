from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.components.trainer.model import DSABackend
from prime_rl.trainer.models.kernels import cudnn_flashmla_error
from prime_rl.trainer.models.kernels.fp8_indexer import fp8_indexer
from prime_rl.trainer.models.kernels.fp8_utils import e4m3_round_trip
from prime_rl.trainer.models.layers.attn import quadratic_attention_flops
from prime_rl.trainer.models.layers.norms import LayerNorm, RMSNorm, RMSNormConfig
from prime_rl.trainer.models.layers.rotary_emb import rotate_half
from prime_rl.trainer.models.layers.sparse_indexer import SparseIndexer
from prime_rl.utils.cp import CPContext, gather_for_cp

try:
    from prime_rl.trainer.models.kernels.sparse_mla_fwd import sparse_mla
except ImportError:
    sparse_mla = None  # type: ignore


@dataclass(frozen=True)
class SparseMlaAttentionArgs:
    hidden_size: int
    num_attention_heads: int
    kv_lora_rank: int
    q_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    qk_head_dim: int
    v_head_dim: int
    attention_bias: bool
    rms_norm_eps: float
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    dsa_backend: DSABackend
    fp8_kv: bool = False
    use_index_cache: bool = False
    skip_topk: bool = False


def apply_rope_interleave_single(
    t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    b, h, s, d = t.shape
    t = t.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    return (t * cos) + (rotate_half(t) * sin)


class Indexer(SparseIndexer):
    def __init__(self, args: SparseMlaAttentionArgs):
        super().__init__()
        self.n_head = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.wq_b = nn.Linear(args.q_lora_rank, self.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=args.attention_bias)
        self.k_norm = LayerNorm(dim=self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_head, bias=False)
        self.weight_scale = (self.head_dim**-0.5) * (self.n_head**-0.5)

    @torch.no_grad()
    def compute_sparse_indices(
        self,
        hidden_states_local: torch.Tensor,
        q_latent_local: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        index_topk: int,
        position_embeddings_full: tuple[torch.Tensor, torch.Tensor],
        cp_group: dist.ProcessGroup | None,
        cp_world_size: int,
        cp_rank: int,
    ) -> torch.Tensor:
        assert index_topk % 64 == 0, f"index_topk must be divisible by 64 (block_I), got {index_topk}"

        s_local = hidden_states_local.shape[1]

        q_idx = self.wq_b(q_latent_local[0]).view(s_local, self.n_head, self.head_dim)
        k_idx_local = self.k_norm(self.wk(hidden_states_local[0]))
        w = self.weights_proj(hidden_states_local[0])

        if cp_world_size > 1:
            k_idx = gather_for_cp(k_idx_local.unsqueeze(0), cp_group).squeeze(0)
        else:
            k_idx = k_idx_local

        cos_full, sin_full = position_embeddings_full
        if cp_world_size > 1:
            cos_local = cos_full[:, cp_rank * s_local : (cp_rank + 1) * s_local, :]
            sin_local = sin_full[:, cp_rank * s_local : (cp_rank + 1) * s_local, :]
        else:
            cos_local, sin_local = cos_full, sin_full

        q_pe = q_idx[..., : self.rope_dim]
        q_nope = q_idx[..., self.rope_dim :]
        k_pe = k_idx[..., : self.rope_dim]
        k_nope = k_idx[..., self.rope_dim :]

        q_pe = q_pe.unsqueeze(0).transpose(1, 2)  # [1, H, S_local, rope_dim]
        q_pe = apply_rope_interleave_single(q_pe, cos_local, sin_local)
        q_pe = q_pe.transpose(1, 2).squeeze(0)

        k_pe = k_pe.unsqueeze(0).unsqueeze(1)  # [1, 1, S_full, rope_dim]
        k_pe = apply_rope_interleave_single(k_pe, cos_full, sin_full)
        k_pe = k_pe.squeeze(1).squeeze(0)

        q_idx = torch.cat([q_pe, q_nope], dim=-1)
        k_idx = torch.cat([k_pe, k_nope], dim=-1)

        cp_group_name = cp_group.group_name if cp_world_size > 1 and cp_group is not None else None
        indices = fp8_indexer(q_idx, k_idx, w, ks, ke, index_topk, self.weight_scale, cp_group_name=cp_group_name)
        # indices shape: [S_local, topk] in K's coordinate space (sentinel = s_full)
        # KV passed to sparse MLA has length s_full + 1 (sentinel zeros at index s_full).
        return indices.view(1, s_local, 1, index_topk)


class GlmMoeDsaAttention(nn.Module):
    def __init__(self, args: SparseMlaAttentionArgs):
        super().__init__()
        self.args = args
        self.num_heads = args.num_attention_heads
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_head_dim = args.qk_head_dim
        self.v_head_dim = args.v_head_dim

        self.q_a_proj = nn.Linear(args.hidden_size, args.q_lora_rank, bias=args.attention_bias)
        self.q_a_layernorm = RMSNorm(RMSNormConfig(hidden_size=args.q_lora_rank, eps=args.rms_norm_eps))
        self.q_b_proj = nn.Linear(args.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            args.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=args.attention_bias,
        )
        self.kv_a_layernorm = RMSNorm(RMSNormConfig(hidden_size=self.kv_lora_rank, eps=args.rms_norm_eps))
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, args.hidden_size, bias=args.attention_bias)
        # IndexShare (GLM-5.2): layers that reuse cached indices carry no indexer weights.
        self.indexer = Indexer(args) if not args.skip_topk else None
        self.use_index_cache = args.use_index_cache
        self.skip_topk = args.skip_topk
        self.scaling = self.qk_head_dim ** (-0.5)
        if args.dsa_backend == "cudnn_flashmla" and (
            error := cudnn_flashmla_error(self.num_heads, 1, self.kv_lora_rank)
        ):
            raise ValueError(
                f'GLM DSA sparse attention cannot run the cudnn_flashmla backend: {error}. Set `model.dsa_backend = "tilelang"` to use the TileLang kernels instead.'
            )

        self.cp_context = CPContext()

    def muon_head_partitions(self) -> dict[nn.Parameter, tuple[int, ...] | None]:
        # Split q_b_proj per head; kv_b_proj, down-projections, indexer, and o_proj stay whole (DeepSeek-V4.1)
        partitions: dict[nn.Parameter, tuple[int, ...] | None] = (
            {p: None for p in self.indexer.parameters()} if self.indexer is not None else {}
        )
        return partitions | {
            self.q_b_proj.weight: (self.qk_head_dim,) * self.num_heads,
            self.kv_b_proj.weight: None,
            self.q_a_proj.weight: None,
            self.kv_a_proj_with_mqa.weight: None,
            self.o_proj.weight: None,
        }

    def attention_flops(self, seq_len: int) -> int:
        # MLA counted un-absorbed (qk = nope + rope); sparse attention attends `index_topk` tokens, and
        # the indexer scores every token with its own heads, forward only (it runs under no_grad).
        flops = quadratic_attention_flops(
            num_heads=self.num_heads,
            qk_head_dim=self.qk_head_dim,
            v_head_dim=self.v_head_dim,
            seq_len=seq_len,
            attended_tokens=min(seq_len, self.args.index_topk),
        )
        if self.indexer is not None:
            flops += 2 * self.args.index_n_heads * self.args.index_head_dim * seq_len * seq_len
        return flops

    def mla_latents(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_rope = compressed_kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        if not self.args.fp8_kv:
            return q_latent, self.kv_a_layernorm(k_compressed), k_rope
        # vLLM's FP8 cache insert casts the fp32 RMSNorm output to e4m3, without a bf16 step in between.
        k_fp32 = k_compressed.float()
        k_fp32 = k_fp32 * torch.rsqrt(k_fp32.square().mean(-1, keepdim=True) + self.kv_a_layernorm.variance_epsilon)
        k_compressed_normed = e4m3_round_trip(k_fp32 * self.kv_a_layernorm.weight.float(), k_compressed.dtype)
        return q_latent, k_compressed_normed, k_rope

    def _rope_input(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() if self.args.fp8_kv else x

    def mla_up_proj(
        self,
        q_latent_local: torch.Tensor,
        k_compressed_normed_full: torch.Tensor,
        k_rope_full: torch.Tensor,
        position_embeddings_full: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, s_local, _ = q_latent_local.shape
        s_full = k_compressed_normed_full.shape[1]

        q_full = self.q_b_proj(q_latent_local).view(batch_size, s_local, self.num_heads, self.qk_head_dim)
        q_nope, q_rope = q_full.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        cos_full, sin_full = position_embeddings_full
        if self.cp_context.cp_enabled:
            cp_rank = self.cp_context.cp_rank
            cos_local = cos_full[:, cp_rank * s_local : (cp_rank + 1) * s_local, :]
            sin_local = sin_full[:, cp_rank * s_local : (cp_rank + 1) * s_local, :]
        else:
            cos_local, sin_local = cos_full, sin_full

        q_rope_r = q_rope.transpose(1, 2)  # [B, H, S_local, rope_dim]
        q_rope_r = apply_rope_interleave_single(self._rope_input(q_rope_r), cos_local, sin_local)
        q_rope = q_rope_r.transpose(1, 2)

        k_rope_r = k_rope_full.unsqueeze(1)  # [B, 1, S_full, rope_dim]
        k_rope_r = apply_rope_interleave_single(self._rope_input(k_rope_r), cos_full, sin_full)
        k_rope_full = k_rope_r.squeeze(1)

        kv_b_w = self.kv_b_proj.weight.view(self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
        w_k_nope = kv_b_w[:, : self.qk_nope_head_dim, :]
        w_v = kv_b_w[:, self.qk_nope_head_dim :, :]
        q_absorbed = torch.einsum("bshd,hdk->bshk", q_nope, w_k_nope)

        if self.args.fp8_kv:
            # vLLM's SM10x FP8 attention reads unscaled e4m3 queries and keys; it casts the RoPE parts from fp32.
            q_absorbed = e4m3_round_trip(q_absorbed, q_absorbed.dtype)
            q_rope = e4m3_round_trip(q_rope, q_absorbed.dtype)
            k_rope_full = e4m3_round_trip(k_rope_full, k_compressed_normed_full.dtype)

        sparse_q = torch.cat([q_absorbed, q_rope], dim=-1)
        sparse_kv = torch.cat([k_compressed_normed_full, k_rope_full], dim=-1).unsqueeze(2)

        sentinel = torch.zeros(batch_size, 1, 1, sparse_kv.shape[-1], dtype=sparse_kv.dtype, device=sparse_kv.device)
        sparse_kv = torch.cat([sparse_kv, sentinel], dim=1)
        assert sparse_kv.shape[1] == s_full + 1
        return sparse_q, sparse_kv, w_v

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor | None = None,
        ke: torch.Tensor | None = None,
        cached_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q_latent, k_compressed_normed, k_rope = self.mla_latents(hidden_states)

        if self.cp_context.cp_enabled:
            k_compressed_normed = gather_for_cp(k_compressed_normed, self.cp_context.cp_group)
            k_rope = gather_for_cp(k_rope, self.cp_context.cp_group)

        indices = cached_indices
        if not self.skip_topk:
            indices = self.indexer.compute_sparse_indices(
                hidden_states_local=hidden_states,
                q_latent_local=q_latent,
                ks=ks,
                ke=ke,
                index_topk=self.args.index_topk,
                position_embeddings_full=position_embeddings,
                cp_group=self.cp_context.cp_group,
                cp_world_size=self.cp_context.cp_world_size,
                cp_rank=self.cp_context.cp_rank,
            )

        sparse_q, sparse_kv, w_v = self.mla_up_proj(
            q_latent_local=q_latent,
            k_compressed_normed_full=k_compressed_normed,
            k_rope_full=k_rope,
            position_embeddings_full=position_embeddings,
        )

        assert sparse_mla is not None
        out, _ = sparse_mla(sparse_q, sparse_kv, indices, self.args.dsa_backend, self.scaling)
        out = torch.einsum("bshk,hdk->bshd", out, w_v)
        batch_size, total_tokens = out.shape[:2]
        out = out.reshape(batch_size, total_tokens, -1)
        cached_indices = indices if self.use_index_cache else None
        return self.o_proj(out), cached_indices
