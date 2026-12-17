# Ported from vLLM v0.36.0rc0 (Apache-2.0, Copyright contributors to the vLLM project):
# - vllm/model_executor/models/nemotron_decision.py: NemotronForDecision and NemotronDecisionAttention, which runs the
#   Ministral 3 backbone in both directions and reads the final prompt position with the vocabulary head.
# - vllm/model_executor/models/config.py: NemotronDecisionConfig.verify_and_update_model_config (lines 1424-1440), the
#   bidirectional reads and the Llama 4 query scaling of the RoPE parameters.
# The attention and its query scale follow transformers 5.20.2's Ministral3Attention (get_llama_4_attn_scale). Left
# out, as only a server uses them: the packed read (nemotron_packed_layout.py), which reads a request's questions in
# one forward under the checkpoint's other attention layout, and the weight name mapping of the base diffusion
# checkpoint, whose decision checkpoints store Llama's names.
"""Nemotron 3.5 Decision: a Ministral 3 backbone that attends in both directions within each read, and reads its answer
from the LM head at the read's final (mask) token."""

import functools
from typing import Optional

import torch
from torch import Tensor, nn
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from prime_rl.trainer.models.base import TextModelOutput
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.trainer.models.layers.rotary_emb import RotaryEmbedding, RotaryEmbeddingConfig, apply_rotary_pos_emb
from prime_rl.trainer.models.llama.modeling_llama import LlamaForCausalLM, LlamaPreTrainedModel
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens

FLASH_ATTN_VERSIONS = {"flash_attention_2": 2, "flash_attention_3": 3, "flash_attention_4": 4}

# The files next to config.json that vLLM reads the prompt from (NemotronDecisionPrompt)
DECISION_CONFIG = "decision.json"
DECISION_TEMPLATE = "decision_template.jinja"


def llama_4_query_scale(config: Ministral3Config, position_ids: Tensor, dtype: torch.dtype) -> Tensor | None:
    """Each position's query scale, ``[1, seq, 1, 1]`` in ``dtype``, as Ministral 3 multiplies its rotated queries by,
    or None without ``llama_4_scaling_beta``. It is 1 up to the RoPE's original context length."""
    beta = config.rope_parameters.get("llama_4_scaling_beta")
    if beta is None:
        return None
    original = config.rope_parameters["original_max_position_embeddings"]
    scale = 1 + beta * torch.log(1 + torch.floor(position_ids / original))
    return scale[..., None, None].to(dtype)


class NemotronDecisionAttention(FlashAttention):
    """FlashAttention in both directions within each segment, with Ministral 3's query scale applied after RoPE."""

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: torch.LongTensor,
        max_seqlen: int,
        query_scale: Tensor | None,
    ) -> tuple[Tensor, None]:
        hidden_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        query_states, key_states, value_states = self.project_qkv(hidden_states)
        query_states = query_states.view(hidden_shape).transpose(1, 2)
        key_states = key_states.view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states, key_states = query_states.transpose(1, 2), key_states.transpose(1, 2)
        if query_scale is not None:
            query_states = query_states * query_scale
        value_states = value_states.view(hidden_shape)
        out = self._compute_attention(query_states[0], key_states[0], value_states[0], cu_seqlens, max_seqlen)
        return self.o_proj(out.contiguous().view(1, out.shape[0], -1)), None


class NemotronDecisionDecoderLayer(nn.Module):
    def __init__(self, config: Ministral3Config):
        super().__init__()
        attn_config = AttentionConfig(
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            is_causal=False,
            attention_bias=False,
            use_qk_norm=False,
            rms_norm_eps=config.rms_norm_eps,
        )
        attention = functools.partial(
            NemotronDecisionAttention, flash_attn_version=FLASH_ATTN_VERSIONS[config._attn_implementation]
        )
        self.self_attn = attention(attn_config)
        self.mlp = FeedForward(
            dim=config.hidden_size, hidden_dim=config.intermediate_size, activation=config.hidden_act, bias=False
        )
        self.input_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_attention_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: torch.LongTensor,
        max_seqlen: int,
        query_scale: Tensor | None,
    ) -> Tensor:
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, cu_seqlens, max_seqlen, query_scale
        )
        hidden_states = hidden_states + attended
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class NemotronDecisionModel(LlamaPreTrainedModel):
    config: Ministral3Config

    def __init__(self, config: Ministral3Config):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([NemotronDecisionDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.rotary_emb = RotaryEmbedding(
            RotaryEmbeddingConfig(
                max_position_embeddings=config.max_position_embeddings,
                rope_type=config.rope_parameters["rope_type"],
                model_config=config,
            )
        )
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        """Each segment of ``seq_lens`` is one read, which attends to itself in both directions."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        cu_seqlens, max_seqlen = get_cu_seqlens_from_seq_lens(
            seq_lens.to(device=inputs_embeds.device),
            total_tokens=None if seq_lens_are_pre_shard else inputs_embeds.shape[1],
        )
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        query_scale = llama_4_query_scale(self.config, position_ids, hidden_states.dtype)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(hidden_states, position_embeddings, cu_seqlens, max_seqlen, query_scale)
        return TextModelOutput(last_hidden_state=self.norm(hidden_states))


class NemotronForDecision(LlamaForCausalLM):
    """The name vLLM serves a ``ministral3`` checkpoint with ``is_causal: false`` by. Llama's weight names, forward and
    buffers, with the backbone above. prime-rl implements ``ministral3`` only as this model, so a causal config is
    refused. Step directories and the export copy the files vLLM reads the prompt from."""

    supports_tied_word_embeddings = False
    copied_files = (DECISION_CONFIG, DECISION_TEMPLATE)

    def __init__(self, config: Ministral3Config):
        if getattr(config, "is_causal", True) is not False:
            raise ValueError(
                f"{config.architectures} is a causal Ministral 3: prime-rl implements ministral3 only as "
                "NemotronForDecision, whose config.json sets is_causal to false"
            )
        if config.tie_word_embeddings:
            raise ValueError("NemotronForDecision has an untied LM head, as vLLM serves it")
        # LlamaForCausalLM's own __init__ would build a causal Llama backbone
        LlamaPreTrainedModel.__init__(self, config)
        self.model = NemotronDecisionModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


__all__ = ["NemotronForDecision", "NemotronDecisionModel"]
