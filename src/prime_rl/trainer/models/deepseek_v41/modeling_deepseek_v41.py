"""DeepSeek-V4.1 decoder stack, model and causal-LM head.

The residual is `hc_mult` parallel streams `(batch, seq, hc_mult, hidden)` as in V4, but the
streams are collapsed one sublayer late: each sublayer's mHC gates come from the streams entering
it, its `post`/`comb` gates write its own output back, and its `pre` gate collapses the streams
for the next sublayer. The first attention reads stream 0, and the last FFN's `pre` gate produces
the final hidden state, so there is no separate head collapse.

Engram lookups are added into the streams at the start of the `engram_layer_ids` layers. The
n-gram tables are the model's shared `NGramEmbeddings`, looked up outside the checkpointed blocks
(a row-sharded lookup is a pair of all-to-alls with data-dependent split sizes); only the gate
that mixes the rows into the streams runs inside them.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, TextModelOutput
from prime_rl.trainer.models.deepseek_v4.dequantize import dequantize_weight
from prime_rl.trainer.models.deepseek_v4.moe import DeepseekV4MoE
from prime_rl.trainer.models.deepseek_v4.rotary import DeepseekV4RotaryEmbedding
from prime_rl.trainer.models.deepseek_v41.attention import DeepseekV41Attention, PackedContext, SharedAttnState
from prime_rl.trainer.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from prime_rl.trainer.models.deepseek_v41.converting_deepseek_v41 import (
    conversion_chain,
    is_hf_state_dict,
    is_prime_state_dict,
)
from prime_rl.trainer.models.deepseek_v41.engram import DeepseekV41Engram, DeepseekV41NGramHasher
from prime_rl.trainer.models.deepseek_v41.hyperconnections import (
    DeepseekV41HyperConnection,
    collapse_streams,
    identity_pre_mix,
)
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput
from prime_rl.trainer.models.layers.moe import MoE
from prime_rl.trainer.models.layers.ngram import NGramEmbeddings, NGramTable
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig


class DeepseekV41DecoderLayer(nn.Module):
    """One hyper-connected block: attention then MoE, each between delayed mHC gates.

    Takes and returns the residual streams, the `pre` gate collapsing them for this block's
    attention, and the shared attention state (as a flat tuple, so FSDP and activation
    checkpointing see every tensor). An engram layer first gates its n-gram rows into the streams.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = DeepseekV41Attention(config, layer_idx, rotary_emb)
        self.mlp = DeepseekV4MoE(config, layer_idx)
        self.input_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_attention_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        self.engram = DeepseekV41Engram(config) if layer_idx in config.active_engram_layer_ids else None

    def forward(
        self,
        mhc_states: Tensor,
        pre_mix: Tensor,
        compressed_kv: Tensor | None,
        index_k: Tensor | None,
        top_k_indices: Tensor | None,
        candidates: Tensor | None,
        engram_rows: Tensor | None = None,
        routed_experts: Tensor | None = None,
        *,
        packed: PackedContext,
    ) -> tuple[Tensor | None, ...]:
        state = SharedAttnState(compressed_kv, index_k, top_k_indices, candidates)
        if self.engram is not None:
            mhc_states = self.engram(mhc_states, engram_rows)

        attn_pre, post, comb, attn_in = self.attn_hc.gates_and_collapse(mhc_states, pre_mix)
        dtype = mhc_states.dtype
        attn_out, state = self.self_attn(self.input_layernorm(attn_in).to(dtype), packed=packed, state=state)
        mhc_states = self.attn_hc.update_states(post, comb, attn_out, mhc_states)

        ffn_pre, post, comb, ffn_in = self.ffn_hc.gates_and_collapse(mhc_states, attn_pre)
        mlp_out = self.mlp(self.post_attention_layernorm(ffn_in).to(dtype), routed_experts=routed_experts)
        mhc_states = self.ffn_hc.update_states(post, comb, mlp_out, mhc_states)
        return (mhc_states, ffn_pre, *state.as_tuple())


# fp32 in the published checkpoint. Mirrors V4's list, with `e_score_correction_bias` under the
# `selection_bias` name prime-rl's router keeps it as; V4.1 has no `hc_head`.
KEEP_IN_FP32_MODULES = ("attn_hc", "ffn_hc", "sinks", "selection_bias")


class DeepseekV41PreTrainedModel(PreTrainedModelPrimeRL):
    config: DeepseekV41Config | DeepseekV41TextConfig
    # Its conversion renames the engram tables without a chunked op, so a trainable table could not be broadcast,
    # and vLLM serves them in fp8, which a trained bf16 table would not match.
    requires_frozen_engram_tables = True

    @classmethod
    def cp_blocker(cls, config, cp: int) -> str | None:
        # CP all-gathers the keys, entries and token ids inside the model and keeps every head, so
        # no head constraint. The trainer already requires the row to split evenly across ranks.
        return None

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        init_std = self.config.get_text_config().initializer_range
        if isinstance(module, (DeepseekV41Attention, DeepseekV41HyperConnection, DeepseekV41Engram, NGramTable)):
            module.init_weights(init_std)
        elif isinstance(module, DeepseekV4MoE):
            module.init_weights(init_std, module.tokens_per_expert.device)
        elif isinstance(module, DeepseekV4RotaryEmbedding):
            module.init_buffers_post_meta()

    def fp32_modules(self) -> list[nn.Module]:
        # vLLM computes the hyper-connections in FP32. V4.1 has no hyper-head: the last FFN's `pre`
        # gate, an output of an FP32 module, collapses the streams.
        return [module for module in self.modules() if isinstance(module, DeepseekV41HyperConnection)]

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name: str) -> bool:
        return any(module_name in name for module_name in KEEP_IN_FP32_MODULES)

    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_hf_state_dict(state_dict)

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_prime_state_dict(state_dict)

    @classmethod
    def conversion_chain(cls, config):
        return conversion_chain(config)

    def convert_to_prime(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        """Dequantize the fp8 engram tables to bf16, then rename.

        Expects the bf16 checkpoint (`PrimeIntellect/DeepSeek-V4.1-Flash-bf16`), where everything
        except the engram tables is already bf16. The tables stay fp8 there because vLLM serves them
        only in fp8.
        """
        for key in [k for k in state_dict if k.endswith(".scale")]:
            weight_key = key.removesuffix(".scale") + ".weight"
            if not key.endswith(".engram.embed.scale"):
                raise ValueError(
                    f"{weight_key} is quantized; load the bf16 checkpoint PrimeIntellect/DeepSeek-V4.1-Flash-bf16"
                )
            state_dict[weight_key] = dequantize_weight(state_dict[weight_key], state_dict.pop(key))
        return super().convert_to_prime(state_dict)


class DeepseekV41Model(DeepseekV41PreTrainedModel):
    def __init__(self, config: DeepseekV41TextConfig, tokenizer_path: str | None = None):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # Shared by every attention layer instead of passing RoPE tensors through forward, which FSDP casts to bf16.
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(config, layer_idx, self.rotary_emb)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.ngram = NGramEmbeddings(
            DeepseekV41NGramHasher(config, tokenizer_path),
            table_indices={
                layer_idx: config.engram_layer_ids.index(layer_idx) for layer_idx in config.active_engram_layer_ids
            },
            head_dim=config.engram_head_dim,
            persistent_layout=False,
            deduplicate_lookups=True,
        )
        self.norm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_init()

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        routed_experts: Tensor | None = None,
        *,
        seq_lens: Tensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        """
        input_ids (`torch.LongTensor` of shape `(1, sequence_length)`):
            One packed row of token ids, this rank's shard of it under context parallelism. Besides
            the embedding, the engram hash reads them.
        position_ids (`torch.LongTensor` of shape `(1, sequence_length)`, *optional*):
            Each token's position within its own document. Only checked: every position is derived
            from `seq_lens`, so the two cannot disagree.
        routed_experts (`torch.LongTensor` of shape `(1, sequence_length, num_hidden_layers, num_experts_per_tok)`, *optional*):
            Routed experts for each token in the sequence. Only used for router replay.
        seq_lens (`torch.LongTensor` of shape `(num_documents,)`):
            Per-document lengths of the whole packed row. Clips the sliding window, the compressed
            entries, the indexer's picks and the engram look-back at document boundaries.
        seq_lens_are_pre_shard (`bool`, *optional*, defaults to `False`):
            Whether `seq_lens` holds pre-CP-shard (global) document boundaries. V4.1 shards the
            queries alone and keeps every key, entry and index value global, so it needs the whole
            row's boundaries: this must be set exactly when context parallelism is on.
        """
        cp_rank, cp_world_size = self.cp_context.cp_rank, self.cp_context.cp_world_size
        assert seq_lens_are_pre_shard == (cp_world_size > 1), (
            f"seq_lens_are_pre_shard={seq_lens_are_pre_shard} disagrees with cp_world_size={cp_world_size}"
        )
        inputs_embeds = self.embed_tokens(input_ids)
        packed = PackedContext.build(
            config=self.config,
            seq_lens=seq_lens,
            device=inputs_embeds.device,
            cp_rank=cp_rank,
            cp_world_size=cp_world_size,
        )
        assert packed.position_ids.shape[1] == inputs_embeds.shape[1], (
            f"seq_lens covers {packed.position_ids.shape[1]} tokens per CP rank, but this rank holds "
            f"{inputs_embeds.shape[1]}"
        )
        if position_ids is not None:
            packed.check_position_ids(position_ids)

        ngram_rows = self.ngram.start(self.ngram.hash(input_ids, packed.cu_seqlens))

        mhc_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        pre_mix = identity_pre_mix(mhc_states)
        shared: tuple[Tensor | None, ...] = SharedAttnState().as_tuple()
        for layer_idx, decoder_layer in enumerate(self.layers):
            routed_experts_layer = (
                routed_experts[:, :, layer_idx, :].contiguous() if routed_experts is not None else None
            )
            compressed_kv, index_k, top_k_indices, candidates = shared
            # Every input with this rank's row length must be dynamic, or the layer pins the length to a constant.
            # Inputs that need no grad reach the compiled layer as they are, so marking them works; the rest are
            # named in DYNAMIC_TENSOR_ARG_DIMS (trainer/model.py), which marks them by keyword.
            for tensor, dim in ((routed_experts_layer, 1), (top_k_indices, 1), (candidates, 0)):
                if tensor is not None:
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            mhc_states, pre_mix, *shared = decoder_layer(
                mhc_states=mhc_states,
                pre_mix=pre_mix,
                compressed_kv=compressed_kv,
                index_k=index_k,
                top_k_indices=top_k_indices,
                candidates=candidates,
                engram_rows=ngram_rows.embed(layer_idx),
                routed_experts=routed_experts_layer,
                packed=packed,
            )
        hidden_states = self.norm(collapse_streams(mhc_states, pre_mix)).to(mhc_states.dtype)
        return TextModelOutput(last_hidden_state=hidden_states)


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel):
    supports_tied_word_embeddings = True

    def __init__(self, config: DeepseekV41Config | DeepseekV41TextConfig):
        super().__init__(config)
        # The published config nests the text model beside a vision tower that is not trained, so
        # the composite config only contributes its `text_config`. The engram hash is built from the
        # checkpoint's tokenizer, which sits next to the config.
        text_config = config.get_text_config()
        self.model = DeepseekV41Model(text_config, tokenizer_path=config.name_or_path)
        self.vocab_size = text_config.vocab_size
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
        self.post_init()

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = decoder

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        labels: Tensor | None = None,
        logits_to_keep: int | Tensor = 0,
        temperature: Tensor | None = None,
        routed_experts: Tensor | None = None,
        *,
        seq_lens: Tensor,
        seq_lens_are_pre_shard: bool = False,
        **kwargs,
    ) -> PrimeLmOutput:
        """
        labels (`torch.LongTensor` of shape `(1, sequence_length)`, *optional*):
            Labels used by PrimeRL's wrapped LM head to optionally compute per-token logprobs/entropy.
        temperature (`torch.Tensor` of shape `(1, sequence_length)`, *optional*):
            Per-token temperatures for logprobs/entropy computation when `labels` are given.
        seq_lens (`torch.LongTensor` of shape `(num_documents,)`):
            Per-document lengths of the packed row. Required, so a caller that forgets it fails
            instead of silently getting a window that spans neighbouring documents.
        """
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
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
        # Rebuilt here are the buffers no checkpoint carries: the shared rotary tables, the engram
        # token map and hash layouts and `tokens_per_expert`. The router's `selection_bias` comes from
        # the checkpoint.
        self.model.ngram.hasher.init_buffers_post_meta()
        self.model.ngram.reset_layouts()
        for module in self.modules():
            if isinstance(module, DeepseekV4RotaryEmbedding):
                module.init_buffers_post_meta()
            elif isinstance(module, MoE) and module.tokens_per_expert.device.type != "meta":
                module.tokens_per_expert.zero_()


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41PreTrainedModel",
]
