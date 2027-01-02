"""Nemotron Shortcut text model (`nemotron4`).

The residual state is a stack of streams. Every branch reads a sigmoid-weighted sum of them and writes its output back to
each with its own weight. A layer holds one mixer (Gated DeltaProduct linear attention or attention without position
encoding), a dense MLP, or a mixer with a latent MoE. In the last kind the routed experts read the streams from before the
mixer writes, and the shared expert those after. The checkpoint's vision tower and MTP head are not modelled.
"""

import torch
from torch import Tensor, nn

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, TextModelOutput
from prime_rl.trainer.models.layers.activations import ActivationDispatch, SoftClampedRelu2
from prime_rl.trainer.models.layers.attn import ATTN_IMPL2CLASS, AttentionConfig
from prime_rl.trainer.models.layers.fla_ops import FlaVarlen, prepare_fla_varlen
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput, TokenSupport, VanillaOutputLinear
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.trainer.models.nemotron4.configuration_nemotron4 import (
    GDP_LAYER_TYPES,
    SHORTCUT_MOE_LAYER_TYPES,
    Nemotron4Config,
    Nemotron4TextConfig,
)
from prime_rl.trainer.models.nemotron4.converting_nemotron4 import (
    conversion_chain,
    is_hf_state_dict,
    is_prime_state_dict,
)
from prime_rl.trainer.models.nemotron4.linear_attention import GatedDeltaProduct, GatedDeltaProductDecay
from prime_rl.trainer.models.nemotron4.sparse_attention import SPARSE_ATTN_IMPL2CLASS
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens


class WideResidualRead(nn.Module):
    """Mixes the streams `[..., num_streams, hidden_size]` down to one."""

    def __init__(self, num_streams: int) -> None:
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(num_streams))

    def forward(self, streams: Tensor) -> Tensor:
        return read_streams(streams, self.logit)


def read_streams(streams: Tensor, logit: Tensor) -> Tensor:
    return torch.matmul(torch.sigmoid(logit.float()).to(streams.dtype), streams)


class WideResidualConnection(nn.Module):
    """A branch's read from and write to the streams."""

    def __init__(self, config: Nemotron4TextConfig) -> None:
        super().__init__()
        num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        self.read_logit = nn.Parameter(torch.zeros(num_streams))
        self.write_logit = nn.Parameter(torch.zeros(num_streams))
        self.retention_logit = (
            nn.Parameter(torch.zeros(num_streams)) if config.wide_residual_learned_retention else None
        )

    def read(self, streams: Tensor) -> Tensor:
        return read_streams(streams, self.read_logit)

    def write(self, streams: Tensor, update: Tensor) -> Tensor:
        """`X_k = retention_k * X_k + 2 * sigmoid(write_k) * update` for every stream k."""
        write = (2.0 * torch.sigmoid(self.write_logit.float())).to(streams.dtype).unsqueeze(-1)
        if self.retention_logit is not None:
            retention = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
            streams = streams * retention.to(streams.dtype).unsqueeze(-1)
        return torch.addcmul(streams, update.to(streams.dtype).unsqueeze(-2), write)


class Nemotron4MoE(MoE):
    """The routed experts, in a latent space smaller than the hidden size. The router reads the full hidden state."""

    def __init__(self, config: Nemotron4TextConfig, activation) -> None:
        super().__init__(
            router=TokenChoiceTopKRouter(
                dim=config.hidden_size,
                num_experts=config.n_routed_experts,
                top_k=config.num_experts_per_tok,
                score_func="sigmoid",
                route_norm=config.num_experts_per_tok > 1,
                route_scale=config.routed_scaling_factor,
                selection_bias=True,
                selection_bias_space=config.moe_router_bias_space,
                topk_sorted=False,
            ),
            experts=GroupedExperts(
                dim=config.moe_latent_size,
                hidden_dim=config.moe_intermediate_size,
                num_experts=config.n_routed_experts,
                expert_type="non_gated",
                activation=activation,
            ),
            shared_expert=None,
            score_before_experts=False,
            load_balance_coeff=config.load_balance_coeff,
        )
        self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.fc2_norm = make_norm(config, config.moe_latent_size) if config.moe_use_norm_before_up_proj else None
        self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)

    def prepare_expert_input(self, x: Tensor) -> Tensor:
        return self.fc1_latent_proj(x)

    def prepare_expert_output(self, x: Tensor) -> Tensor:
        return self.fc2_latent_proj(x if self.fc2_norm is None else self.fc2_norm(x))


def make_norm(config: Nemotron4TextConfig, size: int | None = None) -> RMSNorm:
    return RMSNorm(RMSNormConfig(hidden_size=size or config.hidden_size, eps=config.rms_norm_eps))


def make_attention(config: Nemotron4TextConfig) -> nn.Module:
    attention_config = AttentionConfig(
        hidden_size=config.hidden_size,
        head_dim=config.head_dim,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        is_causal=True,
        attention_bias=False,
        use_qk_norm=False,
        rms_norm_eps=config.rms_norm_eps,
    )
    if config.index_topk is None:
        return ATTN_IMPL2CLASS[config._attn_implementation](attention_config)
    return SPARSE_ATTN_IMPL2CLASS[config._attn_implementation](
        attention_config, index_head_dim=config.index_head_dim, index_topk=config.index_topk
    )


class Nemotron4DecoderLayer(nn.Module):
    def __init__(self, config: Nemotron4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.is_moe = self.layer_type in SHORTCUT_MOE_LAYER_TYPES
        self.is_gdp = self.layer_type in GDP_LAYER_TYPES
        self.is_sparse = config.index_topk is not None
        activation = (
            ActivationDispatch[config.mlp_hidden_act]
            if config.activation_clamp_value is None
            else SoftClampedRelu2(config.activation_clamp_value)
        )

        self.input_layernorm = make_norm(config)
        if self.is_gdp:
            self.mixer = GatedDeltaProduct(
                hidden_size=config.hidden_size,
                num_heads=config.gdp_num_heads,
                key_head_dim=config.gdp_key_head_dim,
                value_head_dim=config.gdp_head_dim,
                num_householder=config.gdp_num_householder,
                conv_kernel_size=config.gdp_conv_kernel,
                norm_eps=config.gdp_norm_eps,
                log_decay_limit=config.gdp_g_clamp_value,
            )
        elif self.layer_type != "mlp":
            self.self_attn = make_attention(config)

        if not self.is_moe:
            self.residual_connection = WideResidualConnection(config)
            if self.layer_type == "mlp":
                self.mlp = FeedForward(
                    config.hidden_size, config.intermediate_size, expert_type="non_gated", activation=activation
                )
            return

        self.shortcut_read = WideResidualRead(config.wide_residual_num_streams)
        self.shortcut_input_layernorm = make_norm(config)
        self.mixer_residual_connection = WideResidualConnection(config)
        self.pre_moe_layernorm = make_norm(config)
        self.mlp = Nemotron4MoE(config, activation)
        self.shared_expert = (
            FeedForward(
                config.hidden_size,
                config.moe_shared_expert_intermediate_size,
                expert_type="non_gated",
                activation=activation,
            )
            if config.moe_shared_expert_intermediate_size is not None
            else None
        )
        self.shortcut_post_norm = make_norm(config) if config.moe_shortcut_post_norm else None
        self.moe_residual_connection = WideResidualConnection(config)

    def mix(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        fla_varlen: FlaVarlen,
        step_varlen: FlaVarlen,
        document_starts: Tensor | None,
    ) -> Tensor:
        if self.is_gdp:
            return self.mixer(hidden_states, fla_varlen, step_varlen)
        if self.is_sparse:
            return self.self_attn(hidden_states, cu_seqlens, max_seqlen, document_starts)[0]
        return self.self_attn(hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)[0]

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        fla_varlen: FlaVarlen,
        step_varlen: FlaVarlen,
        document_starts: Tensor | None = None,
        routed_experts: Tensor | None = None,
    ) -> Tensor:
        """`hidden_states` holds the residual streams, `[batch, seq, num_streams, hidden_size]`."""
        streams = hidden_states
        dtype = self.input_layernorm.weight.dtype
        mix_args = (cu_seqlens, max_seqlen, fla_varlen, step_varlen, document_starts)
        if not self.is_moe:
            branch_input = self.input_layernorm(self.residual_connection.read(streams).to(dtype))
            if self.layer_type == "mlp":
                return self.residual_connection.write(streams, self.mlp(branch_input))
            return self.residual_connection.write(streams, self.mix(branch_input, *mix_args))

        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams).to(dtype))
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams).to(dtype))
        streams = self.mixer_residual_connection.write(streams, self.mix(mixer_input, *mix_args))

        shared_input = self.pre_moe_layernorm(self.moe_residual_connection.read(streams).to(dtype))
        moe_output = self.mlp(routed_input, routed_experts=routed_experts)
        if self.shared_expert is not None:
            moe_output = self.shared_expert(shared_input) + moe_output
        if self.shortcut_post_norm is not None:
            moe_output = self.shortcut_post_norm(moe_output)
        return self.moe_residual_connection.write(streams, moe_output)


class Nemotron4PreTrainedModel(PreTrainedModelPrimeRL):
    config: Nemotron4Config | Nemotron4TextConfig
    adapter_key_renames = {
        r"\.mlp\.router\.gate\.": ".moe.gate.",
        r"\.mlp\.(experts|fc1_latent_proj|fc2_latent_proj)\.": r".moe.\1.",
        r"\.shared_expert\.": ".moe.shared_experts.",
    }

    @classmethod
    def cp_blocker(cls, config, cp: int) -> str | None:
        return "context parallelism is not implemented for Nemotron Shortcut"

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name: str) -> bool:
        return name.endswith(("mixer.decay.A_log", "mixer.decay.dt_bias", "mlp.router.selection_bias"))

    def fp32_modules(self) -> list[nn.Module]:
        return [module for module in self.modules() if isinstance(module, GatedDeltaProductDecay)]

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
        if isinstance(module, GatedDeltaProductDecay):
            module.reset_parameters()
        elif isinstance(module, (WideResidualRead, WideResidualConnection)):
            for parameter in module.parameters():
                nn.init.zeros_(parameter)


def _check_supported(config: Nemotron4TextConfig) -> None:
    if config.gdp_num_groups != config.gdp_num_heads:
        raise NotImplementedError("Nemotron Shortcut needs gdp_num_groups == gdp_num_heads")
    if config.mlp_hidden_act != "relu2":
        raise NotImplementedError(f"Nemotron Shortcut needs mlp_hidden_act 'relu2', got {config.mlp_hidden_act!r}")
    if config.index_topk is not None and config.num_key_value_heads != 1:
        raise NotImplementedError("Nemotron Shortcut's sparse attention needs one key/value head")


class Nemotron4TextModel(Nemotron4PreTrainedModel):
    def __init__(self, config: Nemotron4TextConfig) -> None:
        super().__init__(config)
        _check_supported(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Nemotron4DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.residual_readout = WideResidualRead(config.wide_residual_num_streams)
        self.norm = make_norm(config)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        """`position_ids` is unused: positions enter the model only through the recurrence. The convolution, the
        recurrence and attention all restart at each document boundary of `seq_lens`."""
        inputs_embeds = self.embed_tokens(input_ids)
        cu_seqlens, max_seqlen = get_cu_seqlens_from_seq_lens(
            seq_lens.to(inputs_embeds.device), total_tokens=inputs_embeds.shape[1]
        )
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        fla_varlen = prepare_fla_varlen(cu_seqlens, self.cp_context)
        step_varlen = prepare_fla_varlen(cu_seqlens * self.config.gdp_num_householder, self.cp_context)
        document_starts = None
        if self.config.index_topk is not None and max_seqlen > self.config.index_topk:
            document_starts = torch.repeat_interleave(cu_seqlens[:-1], cu_seqlens.diff())

        streams = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.wide_residual_num_streams, -1)
        streams = streams.to(torch.float32 if self.config.residual_in_fp32 else streams.dtype).contiguous()
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_routed_experts = routed_experts[:, :, layer_idx].contiguous() if routed_experts is not None else None
            streams = decoder_layer(
                hidden_states=streams,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                fla_varlen=fla_varlen,
                step_varlen=step_varlen,
                document_starts=document_starts,
                routed_experts=layer_routed_experts,
            )
        hidden_states = self.residual_readout(streams).to(self.norm.weight.dtype)
        return TextModelOutput(last_hidden_state=self.norm(hidden_states))


class Nemotron4Model(nn.Module):
    def __init__(self, config: Nemotron4Config) -> None:
        super().__init__()
        self.language_model = Nemotron4TextModel(config.text_config)

    def forward(self, **kwargs) -> TextModelOutput:
        return self.language_model(**kwargs)


class Nemotron4ForCausalLM(Nemotron4PreTrainedModel):
    supports_tied_word_embeddings = True

    def __init__(self, config: Nemotron4Config | Nemotron4TextConfig) -> None:
        super().__init__(config)
        text_config = getattr(config, "text_config", config)
        self.model = Nemotron4Model(config) if hasattr(config, "text_config") else Nemotron4TextModel(config)
        self.lm_head = VanillaOutputLinear(text_config.hidden_size, text_config.vocab_size)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return getattr(self.model, "language_model", self.model).embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        temperature: Tensor | None = None,
        support: TokenSupport | None = None,
        routed_experts: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> PrimeLmOutput:
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            routed_experts=routed_experts,
            seq_lens=seq_lens,
            seq_lens_are_pre_shard=seq_lens_are_pre_shard,
        )
        return self.lm_head(outputs.last_hidden_state, labels, temperature=temperature, support=support)

    def init_buffers_post_meta(self) -> None:
        for module in self.modules():
            if isinstance(module, MoE):
                module.tokens_per_expert.zero_()
                module.routing_confidence_sum.zero_()


__all__ = [
    "Nemotron4DecoderLayer",
    "Nemotron4ForCausalLM",
    "Nemotron4MoE",
    "Nemotron4Model",
    "Nemotron4PreTrainedModel",
    "Nemotron4TextModel",
]
