"""DFlash draft model trained alongside the policy, in the layout vLLM serves z-lab's DFlash drafters.

A block starts at an anchor token and continues with `mask_token_id`; slot k predicts the token k places after the
anchor. Every layer attends the anchor's document context before it, projected from the target's layer outputs, and
the block itself.
"""

import shutil
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm, rotate_half

from prime_rl.transports.weights.base import FINISHED_MARKER

IGNORE_INDEX = -100
# vLLM resolves these to other layouts (anchor-first, all-sliding, overridden causality); only the default is trained.
UNSUPPORTED_DFLASH_KEYS = ("causal", "use_swa", "swa_window_size", "sample_from_anchor")


def hidden_state_indices(target_layer_ids: list[int], num_target_layers: int) -> list[int]:
    """HF `hidden_states` indices of z-lab target layer ids: id i is the output of decoder layer i."""
    out_of_range = [i for i in target_layer_ids if not 0 <= i < num_target_layers]
    if out_of_range:
        raise ValueError(f"Target layer ids {out_of_range} are outside the target's {num_target_layers} layers")
    return [i + 1 for i in target_layer_ids]


def layer_attention(config: Qwen3Config) -> list[tuple[int | None, bool]]:
    """(sliding window, causal within the block) of each layer, as vLLM resolves a config without overrides."""
    overrides = [key for key in UNSUPPORTED_DFLASH_KEYS if key in config.dflash_config]
    if getattr(config, "is_causal", None) is not None:
        overrides.append("is_causal")
    if overrides:
        raise ValueError(f"DFlash config sets {overrides}, which the trainer does not support")
    attention = []
    for layer_type in config.layer_types:
        if layer_type == "sliding_attention":
            if config.sliding_window is None:
                raise ValueError("A sliding_attention layer needs sliding_window")
            attention.append((config.sliding_window, True))
        elif layer_type == "full_attention":
            attention.append((None, False))
        else:
            raise ValueError(f"Unknown DFlash layer type {layer_type!r}")
    return attention


def _documents(seq_lens: Tensor) -> tuple[Tensor, Tensor]:
    """Document index and position within its document of every token of a packed row."""
    doc = torch.repeat_interleave(torch.arange(len(seq_lens), device=seq_lens.device), seq_lens)
    starts = seq_lens.cumsum(0) - seq_lens
    return doc, torch.arange(len(doc), device=seq_lens.device) - starts[doc]


def _mask_mod(
    seq_lens: Tensor, anchors: Tensor, block_size: int, sliding_window: int | None, causal: bool
) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
    """Queries are (anchor, slot) pairs; keys are the packed row's tokens, then every block's slots."""
    doc, position = _documents(seq_lens)
    num_tokens = len(doc)
    anchor = anchors.repeat_interleave(block_size)
    block = torch.arange(len(anchors), device=anchors.device).repeat_interleave(block_size)
    slot = torch.arange(block_size, device=anchors.device).repeat(len(anchors))

    def mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        token = kv_idx.clamp(max=num_tokens - 1)
        sees_context = (kv_idx < num_tokens) & (doc[token] == doc[anchor[q_idx]]) & (token < anchor[q_idx])
        if sliding_window is not None:
            sees_context &= position[anchor[q_idx]] + slot[q_idx] - position[token] < sliding_window
        key = (kv_idx - num_tokens).clamp(min=0)
        sees_block = (kv_idx >= num_tokens) & (key // block_size == block[q_idx])
        if causal:
            sees_block &= key % block_size <= slot[q_idx]
        return sees_context | sees_block

    return mask_mod


def dflash_attention_mask(
    seq_lens: Tensor, anchors: Tensor, block_size: int, sliding_window: int | None, causal: bool
) -> Tensor:
    """Dense form of a layer's block mask: True where an (anchor, slot) query may attend a key."""
    num_queries = len(anchors) * block_size
    q_idx = torch.arange(num_queries, device=anchors.device)[:, None]
    kv_idx = torch.arange(int(seq_lens.sum()) + num_queries, device=anchors.device)[None]
    return _mask_mod(seq_lens, anchors, block_size, sliding_window, causal)(None, None, q_idx, kv_idx)


def dflash_block_mask(
    seq_lens: Tensor, anchors: Tensor, block_size: int, sliding_window: int | None, causal: bool
) -> BlockMask:
    """Flex-attention form of a layer's block mask."""
    num_queries = len(anchors) * block_size
    return create_block_mask(
        _mask_mod(seq_lens, anchors, block_size, sliding_window, causal),
        None,
        None,
        num_queries,
        int(seq_lens.sum()) + num_queries,
        device=anchors.device,
    )


def sample_anchors(seq_lens: Tensor, loss_mask: Tensor, num_anchors: int, generator: torch.Generator) -> Tensor:
    """Sorted row indices of up to `num_anchors` tokens whose next token is supervised and in the same document."""
    doc, _ = _documents(seq_lens)
    candidates = ((doc[1:] == doc[:-1]) & loss_mask[0, 1:]).nonzero().flatten()
    if len(candidates) > num_anchors:
        keep = torch.randperm(len(candidates), generator=generator)[:num_anchors].to(candidates.device)
        candidates = candidates[keep].sort().values
    return candidates


def block_labels(input_ids: Tensor, seq_lens: Tensor, loss_mask: Tensor, anchors: Tensor, block_size: int) -> Tensor:
    """Slot k's label is the token k places after the anchor while every token from slot 1 to k is in the anchor's
    document and the loss mask: after the first unsupervised slot, the rest of the block is ignored too, as NeMo
    RL's running-product eval mask does. The anchor slot is ignored."""
    doc, _ = _documents(seq_lens)
    rows = anchors[:, None] + torch.arange(block_size, device=anchors.device)
    token = rows.clamp(max=len(doc) - 1)
    supervised = (rows < len(doc)) & (doc[token] == doc[anchors, None]) & loss_mask[0, token]
    supervised[:, 0] = True
    supervised = supervised.int().cumprod(dim=1).bool()
    supervised[:, 0] = False
    return torch.where(supervised, input_ids[0, token], IGNORE_INDEX)


class DFlashAttention(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_heads, self.head_dim = config.num_attention_heads, config.head_dim
        q_size, kv_size = self.num_heads * self.head_dim, config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_size, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self, hidden_states: Tensor, context: Tensor, cos: Tensor, sin: Tensor, mask: BlockMask | Tensor
    ) -> Tensor:
        num_queries = hidden_states.shape[1]
        keys = torch.cat([context, hidden_states], dim=1)
        q = self.q_norm(self.q_proj(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))).transpose(1, 2)
        k = self.k_norm(self.k_proj(keys).unflatten(-1, (-1, self.head_dim))).transpose(1, 2)
        v = self.v_proj(keys).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        q = q * cos[..., -num_queries:, :] + rotate_half(q) * sin[..., -num_queries:, :]
        k = k * cos + rotate_half(k) * sin
        if isinstance(mask, BlockMask):
            out = flex_attention(q, k, v, block_mask=mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).flatten(2))


class DFlashDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DFlashAttention(config)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)

    def forward(
        self, hidden_states: Tensor, context: Tensor, cos: Tensor, sin: Tensor, mask: BlockMask | Tensor
    ) -> Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), context, cos, sin, mask)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DFlashDraftModel(nn.Module):
    """Tensor names follow z-lab's checkpoints. Embedding and LM head are the policy's, passed in, as vLLM shares
    the target's."""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError(f"Unsupported DFlash rope_type {config.rope_parameters['rope_type']!r}")
        self.config = config
        self.block_size = config.dflash_config["block_size"]
        self.mask_token_id = config.dflash_config["mask_token_id"]
        self.target_layer_ids = config.dflash_config["target_layer_ids"]
        self.hidden_state_indices = hidden_state_indices(self.target_layer_ids, config.num_target_layers)
        self.attention = layer_attention(config)
        self.layers = nn.ModuleList(DFlashDecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def rotary(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """cos and sin, computed in fp32 on every call so a bf16 cast or meta init cannot touch them."""
        exponents = torch.arange(0, self.config.head_dim, 2, device=positions.device, dtype=torch.float32)
        inv_freq = self.config.rope_parameters["rope_theta"] ** (-exponents / self.config.head_dim)
        freqs = positions.float()[:, None] * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]

    def forward(
        self,
        target_hidden: Tensor,
        input_ids: Tensor,
        position_ids: Tensor,
        seq_lens: Tensor,
        anchors: Tensor,
        embed_weight: Tensor,
    ) -> Tensor:
        """Final-normed hidden states [anchors, block_size, hidden] of a packed row's blocks.

        `target_hidden` [1, T, len(target_layer_ids) * hidden] holds the target's layer outputs in
        `target_layer_ids` order. Positions restart at 0 in each document of `seq_lens`. Neither `target_hidden`
        nor `embed_weight` gets a gradient: both belong to the policy."""
        target_hidden = target_hidden.detach()
        embed_weight = embed_weight.detach()
        slots = torch.arange(self.block_size, device=anchors.device)
        block_ids = torch.full((len(anchors), self.block_size), self.mask_token_id, device=anchors.device)
        block_ids[:, 0] = input_ids[0, anchors]
        hidden_states = F.embedding(block_ids.flatten(), embed_weight)[None]
        context = self.hidden_norm(self.fc(target_hidden))
        positions = torch.cat([position_ids[0], (position_ids[0, anchors, None] + slots).flatten()])
        cos, sin = self.rotary(positions, hidden_states.dtype)
        # Flex attention has no CPU backward; off CUDA, dense SDPA over the same mask.
        build_mask = dflash_block_mask if hidden_states.is_cuda else dflash_attention_mask
        masks = {
            attention: build_mask(seq_lens, anchors, self.block_size, *attention) for attention in set(self.attention)
        }
        for layer, attention in zip(self.layers, self.attention):
            hidden_states = layer(hidden_states, context, cos, sin, masks[attention])
        return self.norm(hidden_states).view(len(anchors), self.block_size, -1)


def export_dflash_draft(model: DFlashDraftModel, directory: Path, served_config: Path) -> None:
    """Write the drafter as vLLM loads it: bf16 safetensors under z-lab's names, next to the served draft's
    config.json copied unchanged so the swap check sees the same architecture. Every rank calls it: the tensors of
    an FSDP-sharded drafter are gathered one at a time, and rank 0 writes. `directory` appears whole, with a
    `.finished` marker, or not at all; a directory already there, left by a run that resumed before it, is
    replaced."""
    writes = not dist.is_initialized() or dist.get_rank() == 0
    state_dict = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        if writes:
            state_dict[name] = tensor.detach().to("cpu", torch.bfloat16).contiguous()
    if not writes:
        return
    staging = directory.with_name(f".{directory.name}.tmp")
    shutil.rmtree(staging, ignore_errors=True)  # left by a crashed export
    staging.mkdir(parents=True)
    save_file(state_dict, staging / "model.safetensors", metadata={"format": "pt"})
    shutil.copyfile(served_config, staging / "config.json")
    (staging / FINISHED_MARKER).touch()
    if directory.exists():
        shutil.rmtree(directory)
    staging.rename(directory)
