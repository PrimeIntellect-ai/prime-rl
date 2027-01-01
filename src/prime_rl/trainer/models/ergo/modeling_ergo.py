from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, TextModelOutput
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import ExpertOutputRMSNorm, GroupedExperts, MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.norms import Norm
from prime_rl.trainer.models.layers.rotary_emb import RotaryEmbedding, RotaryEmbeddingConfig
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens

from .configuration_ergo import ErgoConfig
from .converting_ergo import conversion_chain, is_hf_state_dict, is_prime_state_dict

if TYPE_CHECKING:
    from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput

KEEP_IN_FP32_SUFFIXES = (
    "model.embed_tokens.weight",
    "model.norm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "attention_residual_gate.weight",
    "feedforward_residual_gate.weight",
    "mlp.router.selection_bias",
    "mlp.experts.output_norm.weight",
    "mlp.shared_expert.norm.weight",
)


class ErgoRMSNorm(Norm):
    """RMSNorm computed and scaled in fp32, then rounded to its input's dtype."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        normalized = F.rms_norm(hidden_states.float(), self.weight.shape, self.weight.float(), self.eps)
        return normalized.to(hidden_states.dtype)


class ErgoRotaryEmbedding(RotaryEmbedding):
    """RoPE angles for neighbouring pairs, in float64: float32 loses their phase at long-context positions."""

    @torch.no_grad()
    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        freqs = position_ids[..., None].double() * self.inv_freq.to(x.device).double()
        angles = freqs.repeat_interleave(2, dim=-1)
        return angles.cos().float(), angles.sin().float()


def apply_rotary_neighbours(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each neighbouring pair of ``x``, shaped ``[batch, tokens, heads, head_dim]``, in fp32."""
    x_fp32 = x.float()
    first, second = x_fp32[..., ::2], x_fp32[..., 1::2]
    turned = torch.stack((-second, first), dim=-1).flatten(-2)
    return (x_fp32 * cos[:, :, None] + turned * sin[:, :, None]).to(x.dtype)


class ErgoAttention(FlashAttention):
    """QK-normed attention. Sliding-window layers use RoPE on neighbouring pairs; full-attention layers use none."""

    def __init__(self, config: ErgoConfig, layer_idx: int) -> None:
        flash_attn_version = {
            "flash_attention_2": 2,
            "flash_attention_3": 3,
            "flash_attention_4": 4,
        }[config._attn_implementation]
        super().__init__(
            AttentionConfig(
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                is_causal=True,
                attention_bias=False,
                use_qk_norm=False,
                rms_norm_eps=config.rms_norm_eps,
            ),
            flash_attn_version=flash_attn_version,
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.is_local = config.layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.local_attention_window if self.is_local else None

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: torch.LongTensor,
        max_seqlen: int,
    ) -> tuple[Tensor, None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, key_states, value_states = self.project_qkv(hidden_states)
        # Called via `.forward(...)` because these norms are in `fp32_modules()` and their FSDP hooks must stay out of
        # the compiled decoder layer.
        query_states = self.q_norm.forward(query_states.view(hidden_shape))
        key_states = self.k_norm.forward(key_states.view(hidden_shape))
        value_states = value_states.view(hidden_shape)

        if self.is_local:
            cos, sin = position_embeddings
            query_states = apply_rotary_neighbours(query_states, cos, sin)
            key_states = apply_rotary_neighbours(key_states, cos, sin)

        attn_output = self._compute_attention(
            query_states[0], key_states[0], value_states[0], cu_seqlens, max_seqlen
        ).reshape(*input_shape, -1)
        return self.o_proj(attn_output), None


class ErgoResidualGate(nn.Module):
    """Mixes a block's output into the residual stream as ``g * output + sqrt(1 - g**2) * residual``, with a learned
    ``g = sigmoid(weight)`` per channel."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, output: Tensor, residual: Tensor) -> Tensor:
        weight = self.weight.float()
        let_in = weight.sigmoid()
        # sqrt(1 - g**2), written to stay accurate when g is close to 1
        keep = torch.sqrt(1.0 + let_in) * torch.exp(-0.5 * F.softplus(weight))
        return let_in * output + keep * residual


class ErgoSharedExpert(FeedForward):
    """The expert every token visits: a non-gated ReLU^2 MLP followed by an RMSNorm."""

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__(
            dim=config.hidden_size,
            hidden_dim=config.shared_intermediate_size,
            expert_type="non_gated",
            activation="relu2",
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x: Tensor, routed_experts: Tensor | None = None) -> Tensor:
        return self.norm.forward(super().forward(x, routed_experts))


class ErgoDecoderLayer(nn.Module):
    """The residual stream stays in fp32; attention and the MLP run in the dtype of their weights."""

    def __init__(self, config: ErgoConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = ErgoAttention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "dense":
            self.mlp: nn.Module = FeedForward(
                dim=config.hidden_size,
                hidden_dim=config.first_dense_intermediate_size,
                expert_type="non_gated",
                activation="relu2",
            )
        else:
            router = TokenChoiceTopKRouter(
                dim=config.hidden_size,
                num_experts=config.num_experts,
                top_k=config.num_experts_per_tok,
                score_func="sigmoid",
                route_norm=True,
                route_scale=config.moe_routed_scaling_factor,
                selection_bias=True,
                topk_sorted=False,
            )
            experts = GroupedExperts(
                dim=config.hidden_size,
                hidden_dim=config.moe_intermediate_size,
                num_experts=config.num_experts,
                expert_type="non_gated",
                activation="relu2",
                output_norm=True,
                output_norm_eps=config.rms_norm_eps,
            )
            self.mlp = MoE(
                router=router,
                experts=experts,
                shared_expert=ErgoSharedExpert(config),
                score_before_experts=False,
                load_balance_coeff=config.load_balance_coeff,
            )
        self.input_layernorm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention_residual_gate = ErgoResidualGate(config.hidden_size)
        self.feedforward_residual_gate = ErgoResidualGate(config.hidden_size)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: torch.LongTensor,
        max_seqlen: int,
        routed_experts: Tensor | None = None,
    ) -> Tensor:
        block_dtype = self.self_attn.o_proj.weight.dtype

        residual = hidden_states
        hidden_states = self.input_layernorm.forward(hidden_states).to(block_dtype)
        hidden_states, _ = self.self_attn(hidden_states, position_embeddings, cu_seqlens, max_seqlen)
        hidden_states = self.post_attention_layernorm.forward(hidden_states.float())
        hidden_states = self.attention_residual_gate.forward(hidden_states, residual)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm.forward(hidden_states).to(block_dtype)
        hidden_states = self.mlp(hidden_states, routed_experts=routed_experts)
        hidden_states = self.post_feedforward_layernorm.forward(hidden_states.float())
        return self.feedforward_residual_gate.forward(hidden_states, residual)


class ErgoPreTrainedModel(PreTrainedModelPrimeRL):
    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_hf_state_dict(state_dict)

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_prime_state_dict(state_dict)

    @classmethod
    def conversion_chain(cls, config):
        return conversion_chain(config)

    @classmethod
    def convert_adapter_to_hf(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        raise NotImplementedError("LoRA adapter export to vLLM is not supported for Ergo")

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name: str) -> bool:
        return name.endswith(KEEP_IN_FP32_SUFFIXES)

    def fp32_modules(self) -> list[nn.Module]:
        return [
            module
            for module in self.modules()
            if isinstance(module, (nn.Embedding, ErgoRMSNorm, ErgoResidualGate, ExpertOutputRMSNorm))
        ]

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, ErgoResidualGate):
            nn.init.zeros_(module.weight)


class ErgoModel(ErgoPreTrainedModel):
    def __init__(self, config: ErgoConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=torch.float32)
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(
            RotaryEmbeddingConfig(
                max_position_embeddings=config.max_position_embeddings,
                rope_type="default",
                model_config=config,
            )
        )
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: Tensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds.float()
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)

        cu_seqlens, max_seqlen = get_cu_seqlens_from_seq_lens(
            seq_lens.to(device=hidden_states.device),
            total_tokens=None if seq_lens_are_pre_shard else hidden_states.shape[1],
        )
        torch._dynamo.mark_dynamic(cu_seqlens, 0)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            routed_experts_layer = (
                routed_experts[:, :, layer_idx, :].contiguous() if routed_experts is not None else None
            )
            hidden_states = decoder_layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                routed_experts=routed_experts_layer,
            )

        # Under FSDP2 mixed precision, layers have already resharded back to FP32 masters here while lm_head runs in BF16.
        if self.layers and isinstance(self.layers[0], FSDPModule):
            block_dtype = torch.bfloat16
        elif self.layers:
            block_dtype = self.layers[0].self_attn.o_proj.weight.dtype
        else:
            block_dtype = hidden_states.dtype
        hidden_states = self.norm(hidden_states).to(block_dtype)
        return TextModelOutput(last_hidden_state=hidden_states)


class ErgoForCausalLM(ErgoPreTrainedModel):
    supports_tied_word_embeddings = False

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__(config)
        self.model = ErgoModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> ErgoModel:
        return self.model

    def set_decoder(self, decoder: ErgoModel) -> None:
        self.model = decoder

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: Tensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | Tensor = 0,
        temperature: Tensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> PrimeLmOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            routed_experts=routed_experts,
            seq_lens=seq_lens,
            seq_lens_are_pre_shard=seq_lens_are_pre_shard,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return self.lm_head(
            hidden_states[:, slice_indices, :],
            labels[:, slice_indices] if labels is not None else None,
            temperature=temperature,
        )

    def init_buffers_post_meta(self) -> None:
        rotary_emb = self.model.rotary_emb
        inv_freq, rotary_emb.attention_scaling = rotary_emb.rope_init_fn(rotary_emb.config, rotary_emb.inv_freq.device)
        rotary_emb.inv_freq.copy_(inv_freq)
        for module in self.modules():
            if isinstance(module, MoE):
                module.tokens_per_expert.zero_()
                module.routing_confidence_sum.zero_()


__all__ = [
    "ErgoAttention",
    "ErgoDecoderLayer",
    "ErgoForCausalLM",
    "ErgoModel",
    "ErgoPreTrainedModel",
    "ErgoRMSNorm",
    "ErgoResidualGate",
    "ErgoRotaryEmbedding",
    "ErgoSharedExpert",
]
