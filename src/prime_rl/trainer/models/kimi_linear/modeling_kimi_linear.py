"""Kimi Linear text model.

Layers alternate Kimi Delta Attention (KDA) with multi-head latent attention (MLA) without positional encoding: the
checkpoint lists which layers are which. All but the first `first_k_dense_replace` layers use a sigmoid-routed MoE
with a shared expert.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, TextModelOutput
from prime_rl.trainer.models.kimi_linear.configuration_kimi_linear import KimiLinearConfig
from prime_rl.trainer.models.kimi_linear.converting_kimi_linear import (
    conversion_chain,
    is_hf_state_dict,
    is_prime_state_dict,
)
from prime_rl.trainer.models.layers.attn import FlashAttention, quadratic_attention_flops
from prime_rl.trainer.models.layers.fla_ops import FlaVarlen, prepare_fla_varlen
from prime_rl.trainer.models.layers.kimi_delta_attention import KimiDeltaAttention, KimiDeltaAttentionDecay
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput, TokenSupport, VanillaOutputLinear
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens

_FLASH_ATTN_VERSIONS = {"flash_attention_2": 2, "flash_attention_3": 3, "flash_attention_4": 4}


def _check_supported(config: KimiLinearConfig) -> None:
    assert config.hidden_act == "silu", f"hidden_act={config.hidden_act!r} is not supported"
    assert config.q_lora_rank is None, "Kimi Linear MLA projects queries without a low-rank factorization"
    assert config.mla_use_nope, "Kimi Linear MLA uses no RoPE"
    assert config.num_key_value_heads == config.num_attention_heads
    assert not config.use_grouped_topk or config.num_expert_group == config.topk_group == 1, (
        "grouped top-k routing over several expert groups is not supported"
    )


class KimiMlaAttention(nn.Module):
    """Kimi Linear's multi-head latent attention, without positional encoding.

    The query and the compressed KV latent come from separate projections, and the latent expands to per-head keys
    and values. The key's `qk_rope_head_dim` tail is shared across heads and, as in the checkpoint's own model,
    carries no rotary embedding. Attention runs through `FlashAttention._compute_attention`, which context
    parallelism swaps for its Ulysses version.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        norm_eps: float,
        flash_attn_version: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.is_causal = True

        self.q_proj = nn.Linear(hidden_size, num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(RMSNormConfig(hidden_size=kv_lora_rank, eps=norm_eps))
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False)
        self.o_proj = nn.Linear(num_heads * v_head_dim, hidden_size, bias=False)

        self._flash_attn_version = flash_attn_version
        self.func = FlashAttention._funcs[flash_attn_version]

    def attention_flops(self, seq_len: int) -> int:
        return quadratic_attention_flops(
            num_heads=self.num_heads, qk_head_dim=self.qk_head_dim, v_head_dim=self.v_head_dim, seq_len=seq_len
        )

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.qk_head_dim)

        kv_latent, key_shared = self.kv_a_proj_with_mqa(hidden_states).split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        key_value = self.kv_b_proj(self.kv_a_layernorm(kv_latent)).view(
            batch_size, sequence_length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        key_nope, value = key_value.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        key_shared = key_shared.view(batch_size, sequence_length, 1, self.qk_rope_head_dim)
        key = torch.cat((key_nope, key_shared.expand(-1, -1, self.num_heads, -1)), dim=-1)

        # FA2 needs value heads as wide as query/key heads; FA3 and FA4 take the narrower value directly.
        if self._flash_attn_version == 2 and self.v_head_dim != self.qk_head_dim:
            value = F.pad(value, [0, self.qk_head_dim - self.v_head_dim])
        # The softmax scale defaults to qk_head_dim ** -0.5, the checkpoint's.
        attn_output = FlashAttention._compute_attention(self, query[0], key[0], value[0], cu_seqlens, max_seqlen)
        attn_output = attn_output[..., : self.v_head_dim].reshape(
            batch_size, sequence_length, self.num_heads * self.v_head_dim
        )
        return self.o_proj(attn_output)


class KimiLinearDecoderLayer(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int) -> None:
        super().__init__()
        # Token mixer: KDA (linear) or MLA, as the checkpoint's `linear_attn_config` lists the layer.
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            linear_attn_config = config.linear_attn_config
            self.self_attn = KimiDeltaAttention(
                hidden_size=config.hidden_size,
                num_heads=linear_attn_config["num_heads"],
                head_dim=linear_attn_config["head_dim"],
                conv_kernel_size=linear_attn_config["short_conv_kernel_size"],
                gate_lower_bound=linear_attn_config.get("gate_lower_bound"),
                norm_eps=config.rms_norm_eps,
            )
        else:
            self.self_attn = KimiMlaAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                kv_lora_rank=config.kv_lora_rank,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                norm_eps=config.rms_norm_eps,
                flash_attn_version=_FLASH_ATTN_VERSIONS[config._attn_implementation],
            )

        # Channel mixer: MoE with a shared expert, except the first `first_k_dense_replace` layers, which are dense.
        if config.mlp_layer_types[layer_idx] == "sparse":
            router = TokenChoiceTopKRouter(
                dim=config.hidden_size,
                num_experts=config.num_experts,
                top_k=config.num_experts_per_token,
                score_func=config.moe_router_activation_func,
                route_norm=config.moe_renormalize,
                route_scale=config.routed_scaling_factor,
                selection_bias=True,
            )
            experts = GroupedExperts(
                dim=config.hidden_size,
                hidden_dim=config.moe_intermediate_size,
                num_experts=config.num_experts,
                activation=config.hidden_act,
            )
            shared_expert = (
                FeedForward(
                    dim=config.hidden_size,
                    hidden_dim=config.moe_intermediate_size * config.num_shared_experts,
                    activation=config.hidden_act,
                )
                if config.num_shared_experts
                else None
            )
            self.mlp = MoE(
                router=router,
                experts=experts,
                shared_expert=shared_expert,
                # HF scales each expert's output by its routing weight after `w2`.
                score_before_experts=False,
                load_balance_coeff=1e-3,
            )
        else:
            self.mlp = FeedForward(
                dim=config.hidden_size,
                hidden_dim=config.intermediate_size,
                activation=config.hidden_act,
            )

        self.input_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_attention_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        fla_varlen: FlaVarlen,
        max_seqlen: int,
        routed_experts: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            # KDA resets its recurrent state at each packed-document boundary.
            hidden_states = self.self_attn(hidden_states, fla_varlen)
        else:
            hidden_states = self.self_attn(hidden_states, cu_seqlens, max_seqlen)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states, routed_experts=routed_experts)


class KimiLinearPreTrainedModel(PreTrainedModelPrimeRL):
    config: KimiLinearConfig

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name: str) -> bool:
        return name.endswith(("self_attn.decay.A_log", "self_attn.decay.dt_bias"))

    def fp32_modules(self) -> list[nn.Module]:
        # The checkpoint stores KDA's decay in FP32, and vLLM computes it in FP32.
        return [module for module in self.modules() if isinstance(module, KimiDeltaAttentionDecay)]

    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_hf_state_dict(state_dict)

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_prime_state_dict(state_dict)

    @classmethod
    def conversion_chain(cls, config):
        return conversion_chain(config)

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, KimiDeltaAttentionDecay):
            module.reset_parameters()


class KimiLinearModel(KimiLinearPreTrainedModel):
    def __init__(self, config: KimiLinearConfig) -> None:
        super().__init__(config)
        _check_supported(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            KimiLinearDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, embeddings: nn.Embedding) -> None:
        self.embed_tokens = embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        """
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Unused: the model has no positional encoding, and document boundaries come from `seq_lens`.
        routed_experts (`torch.LongTensor` of shape `(batch_size, sequence_length, num_hidden_layers, num_experts_per_token)`, *optional*):
            Routed experts for each token in the sequence. Only used for router replay.
        seq_lens (`torch.LongTensor` of shape `(num_documents,)`):
            Per-document lengths of the packed row. KDA's recurrence and MLA's causal ranges restart at each
            document boundary.
        seq_lens_are_pre_shard (`bool`, *optional*, defaults to `False`):
            Whether `seq_lens` holds the whole row's boundaries; required under context parallelism.
        """
        inputs_embeds = self.embed_tokens(input_ids)
        cu_seqlens, max_seqlen = get_cu_seqlens_from_seq_lens(
            seq_lens.to(inputs_embeds.device),
            total_tokens=None if seq_lens_are_pre_shard else inputs_embeds.shape[1],
        )
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        fla_varlen = prepare_fla_varlen(cu_seqlens, self.cp_context)

        hidden_states = inputs_embeds
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_routed_experts = routed_experts[:, :, layer_idx] if routed_experts is not None else None
            hidden_states = decoder_layer(
                hidden_states=hidden_states,
                cu_seqlens=cu_seqlens,
                fla_varlen=fla_varlen,
                max_seqlen=max_seqlen,
                routed_experts=layer_routed_experts,
            )
        return TextModelOutput(last_hidden_state=self.norm(hidden_states))


class KimiLinearForCausalLM(KimiLinearPreTrainedModel):
    def __init__(self, config: KimiLinearConfig) -> None:
        super().__init__(config)
        self.model = KimiLinearModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = VanillaOutputLinear(config.hidden_size, config.vocab_size)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        temperature: torch.Tensor | None = None,
        support: TokenSupport | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
        **kwargs,
    ) -> PrimeLmOutput:
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            routed_experts=routed_experts,
            seq_lens=seq_lens,
            seq_lens_are_pre_shard=seq_lens_are_pre_shard,
        )
        if isinstance(logits_to_keep, int):
            slice_indices = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_indices = logits_to_keep
        return self.lm_head(
            outputs.last_hidden_state[:, slice_indices],
            labels[:, slice_indices] if labels is not None else None,
            temperature=temperature[:, slice_indices] if temperature is not None else None,
            support=support,
        )

    def init_buffers_post_meta(self) -> None:
        for module in self.modules():
            if isinstance(module, MoE):
                module.tokens_per_expert.zero_()
                module.routing_confidence_sum.zero_()
                if module.router.selection_bias is not None:
                    module.router.selection_bias.zero_()


__all__ = [
    "KimiLinearDecoderLayer",
    "KimiLinearForCausalLM",
    "KimiLinearModel",
    "KimiLinearPreTrainedModel",
]
