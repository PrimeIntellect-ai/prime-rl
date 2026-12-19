"""DeepSeek-V4 DSpark draft head, for training.

The draft DeepSeek ships in DeepSeek-V4-Flash-DSpark (`mtp.{0,1,2}.*`) is a stack of DeepSeek-V4 blocks that drafts a
block of tokens in one pass. Its context is `main_x = main_norm(main_proj(concat of the target's hidden states after
the dspark target layers, each the mean of the hyper-connection streams))`, read through each stage's own `wkv` as a
sliding window of KV. The block is `[last accepted token, noise, ...]`: every query attends to the `sliding_window`
context positions before the block and to the whole block (non-causal). The last stage collapses the streams
(`hc_head`), applies its `norm` and the target's LM head, and adds a Markov bias from the previous token; a confidence
head predicts each draft token's acceptance. vLLM serves it as `DSparkDraftModel`.

Training follows DeepSpec's DSpark recipe: cross-entropy on the target's tokens plus the L1 distance between the
draft's and the verifier's distributions, weighted `exp(-slot / gamma)`, and a confidence head fit to the expected
acceptance `1 - TV`. The Markov head is teacher-forced with the true previous token.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from prime_rl.trainer.models.deepseek_v4.converting_deepseek_v4 import _layer_ops
from prime_rl.trainer.models.deepseek_v4.hyperconnections import (
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
    DeepseekV4UnweightedRMSNorm,
)
from prime_rl.trainer.models.deepseek_v4.moe import DeepseekV4MoE
from prime_rl.trainer.models.deepseek_v4.rotary import DeepseekV4RotaryEmbedding
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_kv_fake_quant import dsv4_swa_kv_fake_quant
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_rope import dsv4_q_norm_rope, dsv4_rope
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_sparse_attn import dsv4_sparse_attn
from prime_rl.trainer.models.layers.grouped_linear import GroupedLinear
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig

# Checkpoint names of the head-stack parameters, which live on the first (`main_*`) or last stage.
HEAD_NAMES = {
    "main_proj.weight": "main_proj.weight",
    "main_norm.weight": "main_norm.weight",
    "norm.weight": "norm.weight",
    "hc_head_fn": "hc_head.hc_fn",
    "hc_head_base": "hc_head.hc_base",
    "hc_head_scale": "hc_head.hc_scale",
    "markov_head.markov_w1.weight": "markov_head.markov_w1.weight",
    "markov_head.markov_w2.weight": "markov_head.markov_w2.weight",
    "confidence_head.proj.weight": "confidence_head.proj.weight",
}


class DSparkAttention(nn.Module):
    """A DeepSeek-V4 sliding-window attention whose keys are the context window of `main_x` plus the whole block."""

    def __init__(self, config: DeepseekV4Config, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(RMSNormConfig(hidden_size=config.q_lora_rank, eps=config.rms_norm_eps))
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.q_b_norm = DeepseekV4UnweightedRMSNorm(eps=config.rms_norm_eps, out_dtype=torch.float32)
        self.kv_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = RMSNorm(RMSNormConfig(hidden_size=self.head_dim, eps=config.rms_norm_eps))
        self.o_a_proj = GroupedLinear(
            self.num_heads * self.head_dim // config.o_groups, config.o_groups * config.o_lora_rank, config.o_groups
        )
        self.o_b_proj = nn.Linear(config.o_groups * config.o_lora_rank, config.hidden_size, bias=False)
        self.sinks = nn.Parameter(torch.zeros(self.num_heads))
        self.rotary_emb = rotary_emb

    def _kv(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        kv = self.kv_norm(self.kv_proj(x)).view(-1, 1, self.head_dim)
        kv = dsv4_rope(kv, self.rotary_emb.cos_sin_cache("main"), positions)
        if self.config.kv_precision == "fp8":
            kv = dsv4_swa_kv_fake_quant(kv, self.config.qk_rope_head_dim)
        return kv

    def forward(self, x: torch.Tensor, batch: "DSparkBatch") -> torch.Tensor:
        """`x` is the block's `(n_queries, hidden)`; `batch.indices` addresses `[context KV; block KV]`."""
        cos_sin = self.rotary_emb.cos_sin_cache("main")
        kv_buf = torch.cat([self._kv(batch.main_x, batch.context_positions), self._kv(x, batch.query_positions)])
        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x))).view(-1, self.num_heads, self.head_dim)
        q = dsv4_q_norm_rope(q, cos_sin, batch.query_positions, self.q_b_norm.eps)
        out, _ = dsv4_sparse_attn(
            q[None].contiguous(),
            kv_buf[None].contiguous(),
            batch.indices,
            self.sinks,
            self.scaling,
            backend=self.config.dsa_backend,
            max_slots=batch.indices.shape[-1],
        )
        out = dsv4_rope(out[0], cos_sin, batch.query_positions, inverse=True)
        grouped = self.o_a_proj(out.reshape(out.shape[0], self.config.o_groups, -1)).flatten(1)
        return self.o_b_proj(grouped)


class DSparkLayer(nn.Module):
    """One DSpark stage: a DeepSeek-V4 block (mHC, attention, mHC, MoE) whose attention reads the context window."""

    def __init__(self, config: DeepseekV4Config, layer_idx: int, rotary_emb: DeepseekV4RotaryEmbedding):
        super().__init__()
        self.self_attn = DSparkAttention(config, rotary_emb)
        self.mlp = DeepseekV4MoE(config, layer_idx)
        self.input_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.post_attention_layernorm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps))
        self.attn_hc = DeepseekV4HyperConnection(config)
        self.ffn_hc = DeepseekV4HyperConnection(config)

    def forward(self, mhc_states: torch.Tensor, batch: "DSparkBatch") -> torch.Tensor:
        # `mhc_states` is (1, n_queries, hc_mult, hidden).
        post, comb, collapsed = self.attn_hc(mhc_states)
        attn_output = self.self_attn(self.input_layernorm(collapsed)[0], batch)[None]
        mhc_states = self.attn_hc.update_states(post, comb, attn_output, mhc_states)
        post, comb, collapsed = self.ffn_hc(mhc_states)
        mlp_output = self.mlp(self.post_attention_layernorm(collapsed))
        return self.ffn_hc.update_states(post, comb, mlp_output, mhc_states)


class MarkovHead(nn.Module):
    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)


class ConfidenceHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        # In FP32, as DeepSeek and vLLM compute it.
        return F.linear(torch.cat([hidden, markov_embed], dim=-1).float(), self.proj.weight.float())[:, 0]


class DSparkBatch:
    """One step's anchors, flattened to `n_queries = n_anchors * block_size` block slots.

    Context: `main_hidden` (n_context, len(target_layers) * hidden) at `context_positions`. Each anchor's block sits at
    `query_positions`; `indices` (1, n_queries, 1, window + block) addresses `[context KV; block KV]` with
    `IGNORE_SLOT` where a window reaches before its segment. Per slot: `block_ids` (the anchor token, then noise),
    `prev_ids` (the true previous token, for the Markov head), `labels`, `target_hidden` (the verifier's final-norm
    input at that slot) and `weights` (0 where a slot is not supervised).
    """

    def __init__(self, **tensors: torch.Tensor):
        self.main_x: torch.Tensor | None = None
        for name, tensor in tensors.items():
            setattr(self, name, tensor)

    def to(self, device: torch.device) -> "DSparkBatch":
        return DSparkBatch(**{k: v.to(device, non_blocking=True) for k, v in vars(self).items() if v is not None})

    def pin_memory(self) -> "DSparkBatch":
        return DSparkBatch(**{k: v.pin_memory() for k, v in vars(self).items() if v is not None})


class DSparkDraft(nn.Module):
    def __init__(self, config: DeepseekV4Config, draft_config: dict):
        super().__init__()
        self.config = config
        self.block_size = draft_config["dspark_block_size"]
        self.noise_token_id = draft_config["dspark_noise_token_id"]
        self.target_layer_ids = draft_config["dspark_target_layer_ids"]
        self.num_stages = draft_config.get("n_mtp_layers", 3)
        hidden = config.hidden_size
        rank = draft_config["dspark_markov_rank"]
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        self.main_proj = nn.Linear(hidden * len(self.target_layer_ids), hidden, bias=False)
        self.main_norm = RMSNorm(RMSNormConfig(hidden_size=hidden, eps=config.rms_norm_eps))
        self.layers = nn.ModuleList(
            DSparkLayer(config, config.num_hidden_layers + i, self.rotary_emb) for i in range(self.num_stages)
        )
        self.hc_head = DeepseekV4HyperHead(config)
        self.norm = RMSNorm(RMSNormConfig(hidden_size=hidden, eps=config.rms_norm_eps))
        self.markov_head = MarkovHead(config.vocab_size, rank)
        self.confidence_head = ConfidenceHead(hidden + rank)
        # The target's embedding, LM head and final norm, frozen: vLLM aliases the target's at serving.
        self.register_buffer("embed", torch.empty(config.vocab_size, hidden, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("lm_head", torch.empty(config.vocab_size, hidden, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("target_norm", torch.empty(hidden), persistent=False)

    def fp32_modules(self) -> list[nn.Module]:
        """The modules whose parameters stay FP32 in the forward: the hyper-connections and `hc_head`. Each runs once per
        forward on every rank, so it can be its own FSDP unit; the per-chunk heads stay in the root unit, where the
        ranks' different chunk counts issue no collectives."""
        return [m for m in self.modules() if isinstance(m, (DeepseekV4HyperConnection, DeepseekV4HyperHead))]

    def forward(self, batch: DSparkBatch, **loss_kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The loss and its terms, summed over the batch's slots (see `dspark_loss`). The loss runs inside the forward,
        so that FSDP keeps the head parameters gathered for it."""
        batch.main_x = self.main_norm(self.main_proj(batch.main_hidden))
        x = F.embedding(batch.block_ids, self.embed)
        mhc_states = x[None, :, None, :].expand(-1, -1, self.config.hc_mult, -1).contiguous()
        for layer in self.layers:
            mhc_states = layer(mhc_states, batch)
        return dspark_loss(self, self.hc_head(mhc_states)[0], batch, **loss_kwargs)


def _target_logits(model: DSparkDraft, target_hidden: torch.Tensor) -> torch.Tensor:
    normed = F.rms_norm(
        target_hidden.float(), (target_hidden.shape[-1],), model.target_norm.float(), model.config.rms_norm_eps
    )
    return F.linear(normed.to(model.lm_head.dtype), model.lm_head).float()


def _chunk_loss(
    model: DSparkDraft,
    hidden: torch.Tensor,
    prev_ids: torch.Tensor,
    labels: torch.Tensor,
    target_hidden: torch.Tensor,
    weights: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
    confidence_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    markov_embed = model.markov_head.markov_w1(prev_ids)
    draft_logits = (
        F.linear(model.norm(hidden), model.lm_head).float() + model.markov_head.markov_w2(markov_embed).float()
    )
    with torch.no_grad():
        target_probs = torch.softmax(_target_logits(model, target_hidden), dim=-1)
    draft_logprobs = torch.log_softmax(draft_logits, dim=-1)
    ce = -draft_logprobs.gather(-1, labels[:, None])[:, 0]
    l1 = (draft_logprobs.exp() - target_probs).abs().sum(-1)
    accept = (1.0 - 0.5 * l1).clamp(0.0, 1.0).detach()
    # vLLM drafts greedily by default: a slot is then accepted with the verifier's probability of the draft's argmax.
    greedy_accept = target_probs.gather(-1, draft_logits.argmax(-1, keepdim=True))[:, 0]
    confidence = model.confidence_head(hidden, markov_embed)
    bce = F.binary_cross_entropy_with_logits(confidence, accept, reduction="none")
    loss = (weights * (ce_alpha * ce + l1_alpha * l1 + confidence_alpha * bce)).sum()
    stats = torch.stack([(weights * ce).sum(), (weights * l1).sum(), (weights * bce).sum()])
    return loss, stats.detach(), torch.stack([accept, greedy_accept])


def dspark_loss(
    model: DSparkDraft,
    hidden: torch.Tensor,
    batch: DSparkBatch,
    *,
    ce_alpha: float = 0.1,
    l1_alpha: float = 0.9,
    confidence_alpha: float = 1.0,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted sums over the batch's slots (divide by `batch.weights.sum()` for the mean), chunked so that only one
    chunk's vocab-sized logits are alive. Returns the loss, the `[ce, l1, bce]` sums and each slot's expected
    acceptance under probabilistic (`1 - TV`) and greedy drafting, `(2, n_queries)`, for logging."""
    total = hidden.new_zeros((), dtype=torch.float32)
    stats = hidden.new_zeros(3, dtype=torch.float32)
    accepts = []
    for start in range(0, hidden.shape[0], chunk_size):
        rows = slice(start, start + chunk_size)
        loss, chunk_stats, accept = checkpoint(
            _chunk_loss,
            model,
            hidden[rows],
            batch.prev_ids[rows],
            batch.labels[rows],
            batch.target_hidden[rows],
            batch.weights[rows],
            ce_alpha,
            l1_alpha,
            confidence_alpha,
            use_reentrant=False,
        )
        total = total + loss
        stats = stats + chunk_stats
        accepts.append(accept.detach())
    return total, stats, torch.cat(accepts, dim=1)


def _draft_ops(num_stages: int) -> list:
    return [op for i in range(num_stages) for op in _layer_ops(i, "sliding_attention")]


def load_draft(model: DSparkDraft, draft_dir: Path, target_dir: Path) -> dict[str, torch.dtype]:
    """Load `mtp.*` from a draft directory (as `specdecode_dspark_init.py` writes it), and the target's embedding,
    LM head and final norm. Returns the checkpoint's dtype of every `mtp.*` tensor."""
    state, dtypes = {}, {}
    for path in sorted(draft_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                stage, rest = name.removeprefix("mtp.").split(".", 1)
                key = HEAD_NAMES.get(rest, f"layers.{stage}.{rest}")
                state[key] = f.get_tensor(name)
                dtypes[name] = state[key].dtype
    state = apply_hf_to_prime(state, _draft_ops(model.num_stages))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected draft weights: {unexpected}"
    assert all(".tokens_per_expert" in k or "routing_confidence" in k for k in missing), f"missing: {missing}"

    index = json.loads((target_dir / "model.safetensors.index.json").read_text())["weight_map"]
    for name, buffer in (
        ("embed.weight", model.embed),
        ("head.weight", model.lm_head),
        ("norm.weight", model.target_norm),
    ):
        with safe_open(target_dir / index[name], framework="pt") as f:
            buffer.copy_(f.get_tensor(name))
    return dtypes


def draft_state_dict(model_state: dict[str, torch.Tensor], num_stages: int) -> dict[str, torch.Tensor]:
    """Model parameters (full, unsharded) back to DeepSeek's `mtp.*` checkpoint names."""
    state = {
        k: v for k, v in model_state.items() if not k.startswith(("embed", "lm_head", "target_norm", "rotary_emb"))
    }
    head = {}
    for ckpt_name, name in HEAD_NAMES.items():
        stage = 0 if ckpt_name.startswith("main_") else num_stages - 1
        head[f"mtp.{stage}.{ckpt_name}"] = state.pop(name)
    state = {k: v for k, v in state.items() if "tokens_per_expert" not in k and "routing_confidence" not in k}
    layers = apply_prime_to_hf(state, _draft_ops(num_stages))
    out = {f"mtp.{k.removeprefix('layers.')}": v for k, v in layers.items()}
    return {**out, **head}


def save_draft(state: dict[str, torch.Tensor], out_dir: Path, draft_config: dict, shard_bytes: int = 5 << 30) -> None:
    """Write a vLLM-loadable draft directory: `config.json` plus `mtp.*` safetensors shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(draft_config, indent=2))
    shards, current, size = [], {}, 0
    for name in sorted(state):
        nbytes = state[name].numel() * state[name].element_size()
        if current and size + nbytes > shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name] = state[name].contiguous()
        size += nbytes
    shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards):
        filename = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, out_dir / filename, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, filename))
    total = sum(t.numel() * t.element_size() for t in state.values())
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
