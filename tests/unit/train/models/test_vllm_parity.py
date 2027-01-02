"""Forward parity of the trainer's models with vLLM's.

For the same weights, vLLM must give the same per-token logprobs as prime-rl: RL samples with vLLM and trains with
prime-rl, so any difference becomes trainer/inference mismatch.

- Each case writes only a tiny config.json. The trainer builds its model from it and draws seeded random weights, which
  reach an in-process vLLM engine (`load_format="dummy"`) through prime-rl's weight-update path.
- Metrics, over the same two conversations on both sides: the largest |logprob difference| and the mean mismatch KL.
- MoE cases first require that at least 85% of (token, MoE layer) pairs pick the same top-k experts, then compare
  logprobs with the trainer replaying vLLM's routing. A looped model routes once per layer visit, and replays by visit.
- Tolerances are 2.4-3.5x the clean value measured on Hopper and SM120 (Hopper only where SM120 lacks the kernels),
  and at least 0.02 and 1e-5. vLLM picks other kernels on SM100: the cases that miss these tolerances there name the
  cause in `known_bug_sm100`, or set `sm100_tolerance` where the trainer models the cause only approximately.
- Adding an arch is one `Case`: a tiny config with every layer kind of the arch and the architecture vLLM serves it as.
"""

import dataclasses
import gc
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaConfig, PretrainedConfig, Qwen3Config
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.inputs import TokensPrompt
from vllm.plugins import load_general_plugins

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.inference.vllm.models.inkling2.configs import Inkling2LoopMMConfig, Inkling2MMConfig
from prime_rl.inference.vllm.worker.weight_transfer import get_weight_model, load_weights_checkpoint_layerwise
from prime_rl.trainer.model import forward, get_model, resolve_auto_attn
from prime_rl.trainer.models.afmoe import AfmoeConfig
from prime_rl.trainer.models.deepseek_v4 import DeepseekV4Config
from prime_rl.trainer.models.deepseek_v4.moe import DeepseekV4HashRouter
from prime_rl.trainer.models.deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from prime_rl.trainer.models.dequantize import dequantize_weight
from prime_rl.trainer.models.fusions import apply_model_fusions
from prime_rl.trainer.models.glm4_moe import Glm4MoeConfig
from prime_rl.trainer.models.glm5_next import Glm5NextTextConfig
from prime_rl.trainer.models.glm_moe_dsa import GlmMoeDsaConfig
from prime_rl.trainer.models.gpt_oss import GptOssConfig
from prime_rl.trainer.models.laguna import LagunaConfig
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.models.layers.moe import TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.models.minimax_m2 import MiniMaxM2Config
from prime_rl.trainer.models.muse_glimmer import MuseGlimmerTextConfig
from prime_rl.trainer.models.nemotron4 import Nemotron4Config, Nemotron4TextConfig
from prime_rl.trainer.models.nemotron_h import NemotronHConfig
from prime_rl.trainer.models.qwen3_5 import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from prime_rl.trainer.models.qwen3_8_flash_next import Qwen3_8FlashNextTextConfig
from prime_rl.trainer.models.qwen3_moe import Qwen3MoeConfig
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.weights import convert_state_dict_to_hf, resolve_wire_dtype

pytestmark = [pytest.mark.gpu]

TOKENIZER = "Qwen/Qwen3-0.6B"
NUM_ROWS = 2
IS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
MIN_ROUTE_AGREEMENT = 0.85
"""Share of (token, MoE layer) pairs whose top-k expert sets agree. Near-tie flips cost up to 6%."""

# Every model reads the same rows, tokenized with TOKENIZER
TINY_DIMS = dict(
    vocab_size=151936,
    hidden_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    max_position_embeddings=4096,
)
# vLLM's gated delta net kernel on Hopper takes head_dim 128 only
LINEAR_ATTENTION_DIMS = dict(
    layer_types=["linear_attention", "full_attention"],
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
)

ENGINE_ARGS = dict(
    load_format="dummy",
    skip_tokenizer_init=True,
    enforce_eager=True,
    dtype="bfloat16",
    max_model_len=512,
    max_num_batched_tokens=1024,
    max_num_seqs=NUM_ROWS,
    kv_cache_memory_bytes=256 * 2**20,
    gpu_memory_utilization=0.05,
    enable_flashinfer_autotune=False,
)


@dataclass(frozen=True)
class Case:
    name: str
    config: PretrainedConfig
    """The tiny config, with the architecture vLLM serves it as."""
    max_abs: float
    """Largest per-token logprob difference allowed, at least 2x the largest measured."""
    mismatch_kl: float
    """Mean per-token mismatch KL allowed (the trainer's `mismatch_kl` metric), at least 2x the largest measured."""
    model: dict = field(default_factory=dict)
    """TrainerModelConfig fields on top of the trainer defaults."""
    engine: dict = field(default_factory=dict)
    """vLLM engine arguments on top of ENGINE_ARGS."""
    post_init: Callable[[torch.nn.Module], None] | None = None
    """Runs after `randomize`, for weights and buffers whose random values need a structure or scale."""
    serve_format: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None
    """Rewrites the broadcast HF weights for weights vLLM loads only in its checkpoint's format."""
    min_route_agreement: float = MIN_ROUTE_AGREEMENT
    """Share of (token, MoE layer visit) pairs that must pick the same top-k experts."""
    tiny: bool = False
    known_bug: str | None = None
    """Why the case fails today. It runs as a strict xfail, so a fix shows up as a failure until this is removed."""
    known_bug_sm100: str | None = None
    """`known_bug` of a case that fails on SM100 only."""
    sm100_tolerance: tuple[float, float] | None = None
    """`(max_abs, mismatch_kl)` on SM100, at least 2x the largest measured over 5 seeds. There vLLM keeps the KV cache in
    FP8, which the trainer rounds from inputs that differ in their last bits, so some values round the other way."""
    sm100_only: bool = False
    needs_sm100: str | None = None
    """Why vLLM cannot run the case on other GPUs, where it is skipped."""
    conversations_per_row: int = 2


@torch.no_grad()
def hash_routing_table(model: torch.nn.Module) -> None:
    """DeepSeek-V4's hash-routed layers read every token's experts from `tid2eid`: distinct experts per token."""
    for module in model.modules():
        if isinstance(module, DeepseekV4HashRouter):
            vocab_size, top_k = module.tid2eid.shape
            module.tid2eid.copy_(torch.rand(vocab_size, module.num_experts, device="cuda").argsort(dim=-1)[:, :top_k])


ENGRAM_QUANT_BLOCK = 32


def quantize_engram_table(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An engram table as the DeepSeek-V4.1 checkpoint stores it: fp8 e4m3 rows with a power-of-two (e8m0) scale per
    block of 32 channels."""
    blocks = table.float().unflatten(-1, (-1, ENGRAM_QUANT_BLOCK))
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.ceil(torch.log2(amax / torch.finfo(torch.float8_e4m3fn).max)))
    weight = (blocks / scale).to(torch.float8_e4m3fn).flatten(-2)
    return weight, scale.squeeze(-1).to(torch.float8_e8m0fnu)


@torch.no_grad()
def fp8_engram_tables(model: torch.nn.Module) -> None:
    """At std 0.02, DeepSeek-V4.1's engram rows barely move the output, so that rows looked up from the wrong hash
    buckets would pass. Draw them at unit scale. vLLM serves the tables in fp8, so the trainer reads the same values,
    dequantized as from the checkpoint."""
    for module in model.modules():
        if isinstance(module, NGramTable):
            module.weight.normal_(0.0, 1.0)
            module.weight.copy_(dequantize_weight(*quantize_engram_table(module.weight)))


def serve_engram_tables_in_fp8(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for key in [key for key in state_dict if key.endswith(".engram.embed.weight")]:
        state_dict[key], state_dict[key.removesuffix(".weight") + ".scale"] = quantize_engram_table(state_dict[key])
    return state_dict


@torch.no_grad()
def scale_latent_projections(model: torch.nn.Module) -> None:
    """At std 0.02, Nemotron's latent MoE projections shrink the routed experts' output far below the shared
    expert's, hiding the routed experts. Draw them variance-preserving."""
    for name, param in model.named_parameters():
        if name.endswith(("fc1_latent_proj.weight", "fc2_latent_proj.weight")):
            param.normal_(0.0, param.shape[1] ** -0.5)


@torch.no_grad()
def weigh_sinks(model: torch.nn.Module) -> None:
    """At the generic init, gpt-oss' query and key biases swamp its attention sinks. Draw the biases like the weights
    and put the sinks near log(sliding_window), so they take a sizable share of the attention."""
    for name, param in model.named_parameters():
        if name.endswith(("qkv_proj.bias", "q_proj.bias", "k_proj.bias", "v_proj.bias")):
            param.normal_(0.0, 0.02)
        elif name.endswith("self_attn.sinks"):
            param.uniform_(2.0, 4.0)


@torch.no_grad()
def shape_inkling2(model: torch.nn.Module) -> None:
    """At std 0.02, Inkling 2's attention sinks, relative bias, short-conv taps and multi-query block-residual queries
    barely move the output, and neither do the gates of a looped model's messages. Draw them large enough to matter,
    and the relative projection large enough to clip."""
    for name, param in model.named_parameters():
        if name.endswith("sink_proj.weight"):
            param.normal_(0.0, 0.2)
        elif ".controllers." in name:
            param.normal_(0.0, 0.5 * param.shape[1] ** -0.5)
        elif name.endswith("r_proj.weight"):
            param.normal_(0.0, 0.15)
        elif name.endswith("rel_logits_proj"):
            param.normal_(0.0, 0.25)
        elif name.endswith(("conv1d.weight", "static_weight")):
            param.normal_(0.0, 0.5)
        elif name.startswith(("model.attn_res.", "model.middle_cycle_cross_pass_")) and param.ndim == 2:
            param.normal_(0.0, 1.0)


def qwen3_8_flash_next_config() -> Qwen3_8FlashNextTextConfig:
    """Layers 0 and 1 are GatedDeltaNet with n-gram per-layer embeddings, before and after a pending hyper-connection
    combine, layer 2 indexed attention with its indexer. Every layer is MoE inside the hyper-connections. vLLM's
    kernels fix head_dim 256 with a 64-wide RoPE part, the indexer's head_dim 128 and its budget, and 24 query heads
    over 2 KV heads keep the trainer's indexed-attention planning small."""
    config = Qwen3_8FlashNextTextConfig(
        vocab_size=151936,
        hidden_size=256,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        max_position_embeddings=4096,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[1, 2],
        ple_embed_dim=128,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        split_ngram_parts=3,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        bos_token_id=None,
        # The n-gram hashes reset at EOS, which the rows contain
        eos_token_id=151645,
        architectures=["Qwen4ExpForCausalLM"],
    )
    # The trainer's config class drops output_gate_type, which vLLM's GatedDeltaNet reads; the trainer gates with sigmoid
    config.output_gate_type = "sigmoid"
    # It also keeps a top-level mrope_section, from which vLLM would serve the text model with M-RoPE positions
    del config.mrope_section
    return config


NEMOTRON_NEEDS_SM100 = "vLLM 0.35's kernels for Nemotron Shortcut need Blackwell; Hopper: vllm-project/vllm#76507"

# The model supports expert parallelism only with this backend, and vLLM can pick another one on Blackwell
NEMOTRON4_ENGINE = {"language_model_only": True, "all2all_backend": "allgather_reducescatter"}


def nemotron4_config(**overrides) -> Nemotron4Config:
    """One layer of each kind. FlashInfer's kernels fix GDP's 64-wide values and 128-wide keys. vLLM serves only the
    multimodal architecture, whose vision fields the text model does not read."""
    return Nemotron4Config(
        text_config=Nemotron4TextConfig(
            **dict(
                vocab_size=151936,
                hidden_size=256,
                intermediate_size=512,
                layer_types=["linear_attention", "mlp", "full_attention", "shortcut_moe_gdp", "shortcut_moe_attn"],
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=64,
                max_position_embeddings=4096,
                activation_clamp_value=4.0,
                gdp_num_heads=4,
                gdp_num_groups=4,
                gdp_head_dim=64,
                gdp_key_head_dim=128,
                gdp_num_householder=3,
                n_routed_experts=8,
                num_experts_per_tok=2,
                moe_intermediate_size=128,
                moe_latent_size=128,
                moe_shared_expert_intermediate_size=256,
                routed_scaling_factor=2.5,
            )
            | overrides
        ),
        architectures=["Nemotron4ForConditionalGeneration"],
        image_token_id=151655,
        spatial_merge_size=2,
        vision_feature_layer=-1,
        multimodal_projector_bias=False,
        projector_hidden_act="gelu",
        projector_norm_eps=1e-5,
    )


CASES = [
    Case(
        "qwen3",
        Qwen3Config(**TINY_DIMS, intermediate_size=512, tie_word_embeddings=True, architectures=["Qwen3ForCausalLM"]),
        max_abs=0.02,
        mismatch_kl=1e-5,
        tiny=True,
    ),
    Case(
        "qwen3_moe",
        Qwen3MoeConfig(
            **TINY_DIMS,
            moe_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            architectures=["Qwen3MoeForCausalLM"],
        ),
        max_abs=0.02,
        mismatch_kl=1e-5,
        tiny=True,
    ),
    Case(
        "llama",
        LlamaConfig(**TINY_DIMS, intermediate_size=512, tie_word_embeddings=False, architectures=["LlamaForCausalLM"]),
        max_abs=0.02,
        mismatch_kl=1e-5,
    ),
    Case(
        "glm4_moe",
        Glm4MoeConfig(
            **TINY_DIMS,
            intermediate_size=512,
            moe_intermediate_size=128,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            first_k_dense_replace=1,
            routed_scaling_factor=2.5,
            attention_bias=True,
            use_qk_norm=True,
            architectures=["Glm4MoeForCausalLM"],
        ),
        max_abs=0.02,
        mismatch_kl=1e-5,
    ),
    Case(
        "qwen3_5",
        Qwen3_5TextConfig(
            **TINY_DIMS, **LINEAR_ATTENTION_DIMS, intermediate_size=512, architectures=["Qwen3_5ForCausalLM"]
        ),
        max_abs=0.12,
        mismatch_kl=2e-4,
    ),
    Case(
        "qwen3_5_moe",
        Qwen3_5MoeTextConfig(
            **TINY_DIMS,
            **LINEAR_ATTENTION_DIMS,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            architectures=["Qwen3_5MoeForCausalLM"],
        ),
        max_abs=0.18,
        mismatch_kl=3.5e-4,
    ),
    Case(
        "afmoe",
        # Layer 0 is sliding-window attention with a dense MLP, layer 1 full attention (no RoPE) with MoE. vLLM reads
        # n_group and topk_group, which the Trinity checkpoints carry.
        AfmoeConfig(
            **TINY_DIMS,
            intermediate_size=512,
            moe_intermediate_size=128,
            num_dense_layers=1,
            num_experts=8,
            num_experts_per_tok=2,
            num_shared_experts=1,
            score_func="sigmoid",
            route_norm=True,
            route_scale=2.5,
            global_attn_every_n_layers=2,
            sliding_window=32,
            mup_enabled=True,
            n_group=1,
            topk_group=1,
            architectures=["AfmoeForCausalLM"],
        ),
        max_abs=0.03,
        mismatch_kl=1.5e-5,
    ),
    Case(
        "laguna",
        # Layer 0 is full attention (YaRN, partial RoPE) with a dense MLP, layer 1 sliding-window attention with more
        # heads and MoE
        LagunaConfig(
            **TINY_DIMS,
            intermediate_size=512,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            layer_types=["full_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
            num_attention_heads_per_layer=[4, 8],
            sliding_window=32,
            gating="per-head",
            moe_routed_scaling_factor=2.5,
            rope_parameters={
                "full_attention": {
                    "rope_type": "yarn",
                    "rope_theta": 500000.0,
                    "factor": 8.0,
                    "original_max_position_embeddings": 512,
                    "beta_fast": 64.0,
                    "beta_slow": 1.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            },
            architectures=["LagunaForCausalLM"],
        ),
        max_abs=0.03,
        mismatch_kl=2e-5,
    ),
    Case(
        "minimax_m2",
        MiniMaxM2Config(
            **TINY_DIMS,
            intermediate_size=128,
            num_local_experts=8,
            num_experts_per_tok=2,
            rotary_dim=32,
            scoring_func="sigmoid",
            use_routing_bias=True,
            use_qk_norm=True,
            qk_norm_type="per_layer",
            architectures=["MiniMaxM2ForCausalLM"],
        ),
        max_abs=0.03,
        mismatch_kl=2e-5,
    ),
    Case(
        "deepseek_v4",
        # One layer of each attention type: sliding, compressed sparse (with the indexer) and heavily compressed. Layer 0
        # is hash-routed. Kernels fix head_dim 512 with a 64-wide RoPE part, 64 heads, the compress rates 4 and 128,
        # and on SM100 a multiple of 64 for index_topk. The rows are long enough to have more compressed entries than
        # index_topk, so the indexer selects.
        DeepseekV4Config(
            vocab_size=151936,
            hidden_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=64,
            num_key_value_heads=1,
            head_dim=512,
            partial_rotary_factor=64 / 512,
            q_lora_rank=128,
            o_groups=8,
            o_lora_rank=128,
            max_position_embeddings=1024,
            sliding_window=64,
            layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
            compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
            index_n_heads=64,
            index_head_dim=128,
            index_topk=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            num_hash_layers=1,
            architectures=["DeepseekV4ForCausalLM"],
        ),
        max_abs=0.06,
        mismatch_kl=7e-5,
        post_init=hash_routing_table,
        conversations_per_row=4,
    ),
    Case(
        "deepseek_v41",
        # One layer of each kind: sliding window, a ratio-2 KV and index source behind an engram, a ratio-2 consumer, a
        # ratio-1 source that ranks candidate blocks, a second engram, and a ratio-1 index source scoring inside those
        # candidates. Kernels fix head_dim 512 with a 64-wide RoPE part, 64 heads and the index head_dim 128, and the
        # fp8 engram rows a multiple of 32 channels. index_topk is below the entries a row has, and the candidate
        # blocks hold fewer entries than a row, so the indexers select and the candidate filter binds.
        DeepseekV41Config(
            text_config=DeepseekV41TextConfig(
                vocab_size=151936,
                hidden_size=256,
                moe_intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=64,
                head_dim=512,
                q_lora_rank=128,
                o_lora_rank=128,
                max_position_embeddings=512,
                sliding_window=64,
                compress_ratios=[0, 2, 2, 1, 1, 1],
                kv_source_layer_ids=[1, 3],
                index_source_layer_ids=[1, 3, 5],
                candidate_source_layer_id=3,
                # vLLM's sparse candidate scoring (on by default) needs at least 64 candidate entries.
                candidate_topk_blocks=8,
                candidate_block_size=8,
                index_head_dim=128,
                index_topk=16,
                n_routed_experts=8,
                num_experts_per_tok=2,
                engram_layer_ids=[1, 4],
                engram_num_embeddings=[4062, 4152],
                engram_max_ngram_size=3,
                engram_vocab_size=1000,
                engram_n_heads=2,
                engram_head_dim=64,
                engram_pad_token_id=151643,
                # TOKENIZER's ids, normalized
                engram_compressed_vocab_size=107457,
            ),
            architectures=["DeepseekV41ForCausalLM"],
        ),
        max_abs=0.08,
        mismatch_kl=5e-5,
        model={"freeze_engram_tables": True},
        # The checkpoint's architecture is multimodal; without a tokenizer vLLM cannot build its image processor
        engine={"language_model_only": True},
        post_init=fp8_engram_tables,
        serve_format=serve_engram_tables_in_fp8,
        known_bug_sm100="the trainer does not model the NVFP4 KV cache vLLM serves V4.1 with on SM100",
    ),
    Case(
        "glm_moe_dsa",
        # GLM-5: sparse MLA with the lightning indexer, a dense layer, then MoE layers; layer 2 reuses layer 1's
        # selection (IndexShare). Kernels fix kv_lora_rank 512 with a 64-wide RoPE part and 64 heads, on SM100 a
        # qk_nope_head_dim of 128 or 192, and vLLM's sparse MLA a multiple of 128 for index_topk. It is below the row
        # lengths, so the indexer selects for later tokens.
        GlmMoeDsaConfig(
            vocab_size=151936,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            num_hidden_layers=3,
            first_k_dense_replace=1,
            num_attention_heads=64,
            num_key_value_heads=64,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_nope_head_dim=128,
            v_head_dim=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            n_group=1,
            topk_group=1,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=128,
            indexer_types=["full", "full", "shared"],
            index_topk_freq=2,
            index_skip_topk_offset=2,
            max_position_embeddings=4096,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
            pad_token_id=151643,
            architectures=["GlmMoeDsaForCausalLM"],
        ),
        max_abs=0.03,
        mismatch_kl=1e-5,
        tiny=True,
        sm100_tolerance=(0.06, 2.5e-5),
    ),
    Case(
        "glm5_next",
        # GLM-5.3 Flash: layer 0 is Kimi Delta Attention with a dense MLP, layer 1 sparse MLA with the k-pool indexer and
        # MoE, both inside hyper-connections. Kernels fix the KDA head_dim 128, 64 MLA heads with kv_lora_rank 512 and
        # no RoPE, and the indexer's 32 heads of 128. swiglu_limit is low enough for the clamp to act. mhc, mla_use_nope,
        # topk_method, moe_router_dtype and indexer_rope_interleave come from the real config.json, for vLLM.
        Glm5NextTextConfig(
            vocab_size=151936,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            num_hidden_layers=2,
            layer_types=["linear_attention", "deepseek_sparse_attention"],
            mlp_layer_types=["dense", "sparse"],
            linear_attn_config={"num_heads": 2, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
            num_attention_heads=64,
            num_key_value_heads=64,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=2048,
            index_kpool=4,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            swiglu_limit=0.5,
            hc_mult=4,
            max_position_embeddings=4096,
            num_nextn_predict_layers=0,
            pad_token_id=None,
            mhc=True,
            mla_use_nope=True,
            topk_method="noaux_tc",
            moe_router_dtype="float32",
            indexer_rope_interleave=True,
            architectures=["Glm5NextForCausalLM"],
        ),
        max_abs=0.03,
        mismatch_kl=1e-5,
        # Prompts shorter than index_topk otherwise take a dense prefill on Hopper, away from the sparse MLA kernel
        engine=dict(attention_config={"sparse_mla_force_mqa": True}),
        sm100_tolerance=(0.06, 9e-5),
    ),
    Case(
        "qwen3_8_flash_next",
        qwen3_8_flash_next_config(),
        max_abs=0.04,
        mismatch_kl=3e-5,
    ),
    Case(
        "nemotron_h",
        # Mamba-2, latent MoE with a shared expert, and attention layers
        NemotronHConfig(
            vocab_size=151936,
            hidden_size=256,
            hybrid_override_pattern="ME*E",
            max_position_embeddings=4096,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            mamba_num_heads=8,
            mamba_head_dim=64,
            ssm_state_size=64,
            n_groups=2,
            conv_kernel=4,
            chunk_size=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            moe_intermediate_size=128,
            moe_shared_expert_intermediate_size=256,
            moe_latent_size=128,
            routed_scaling_factor=2.5,
            architectures=["NemotronHForCausalLM"],
        ),
        max_abs=0.02,
        mismatch_kl=1e-5,
        post_init=scale_latent_projections,
    ),
    Case(
        "nemotron4",
        nemotron4_config(),
        max_abs=0.02,
        mismatch_kl=1e-5,
        engine=NEMOTRON4_ENGINE,
        post_init=scale_latent_projections,
        needs_sm100=NEMOTRON_NEEDS_SM100,
    ),
    Case(
        "nemotron4-sparse",
        # Attention over the 512 best keys, the fewest vLLM serves, of rows twice as long, with more query heads than the
        # trainer's kernel takes per KV head, the router's bias on its logits, a decay clamp low enough to act, and FP32
        # residual streams. The core's kernels fix head_dim 256 and the indexer's head_dim 128.
        nemotron4_config(
            num_attention_heads=32,
            head_dim=256,
            index_topk=512,
            index_head_dim=128,
            moe_router_bias_space="logit",
            gdp_g_clamp_value=0.5,
            residual_in_fp32=True,
        ),
        # Mostly near-tied keys that the two sides pick differently: with dense attention the case meets 0.02 and 1e-5
        max_abs=0.1,
        mismatch_kl=3e-5,
        engine={**NEMOTRON4_ENGINE, "max_model_len": 2048, "max_num_batched_tokens": 4096},
        post_init=scale_latent_projections,
        needs_sm100=NEMOTRON_NEEDS_SM100,
        conversations_per_row=12,
    ),
    Case(
        "muse_glimmer",
        # Layer 0 is sliding-window attention with RoPE, layer 1 full attention without
        MuseGlimmerTextConfig(
            **TINY_DIMS,
            intermediate_size=512,
            sliding_window=32,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            layer_rope_theta=[500000.0, 0],
            architectures=["MuseGlimmerForCausalLM"],
        ),
        max_abs=0.02,
        mismatch_kl=1e-5,
    ),
    Case(
        "inkling2",
        # Layers 0 and 2 are sliding-window attention with static short convs, layer 1 global attention with dynamic
        # ones and log scaling. Layer 2 starts the second block of attention residuals. The relative attention kernels
        # take an extent that is a power of 2 and a multiple of 128, so the window and the relative extent are 128.
        Inkling2MMConfig(
            text_config=dict(
                vocab_size=151936,
                hidden_size=256,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                d_rel=16,
                rel_extent=128,
                sliding_window_size=128,
                n_layers_per_attn_res_block=2,
                log_scaling_n_floor=64,
                n_routed_experts=8,
                num_experts_per_tok=2,
                intermediate_size=128,
            ),
            architectures=["Inkling2ForConditionalGeneration"],
        ),
        max_abs=0.05,
        mismatch_kl=2e-5,
        # vLLM's Inkling renderer, its default for this architecture, needs the tokenizer the test skips.
        engine={"tokenizer_mode": "hf"},
        post_init=shape_inkling2,
    ),
    Case(
        "inkling2_loop",
        # Layers 2 to 5 run three times. The loop core covers two blocks of attention residuals, so a later pass
        # reads two of them. It holds sliding-window layers that start a block (2, 4) and one that does not (5),
        # and a global layer (3); layers 6 and 7 run after the last pass.
        Inkling2LoopMMConfig(
            text_config=dict(
                vocab_size=151936,
                hidden_size=256,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                d_rel=16,
                rel_extent=128,
                sliding_window_size=128,
                local_layer_ids=[0, 1, 2, 4, 5, 6],
                n_layers_per_attn_res_block=2,
                log_scaling_n_floor=64,
                n_routed_experts=8,
                num_experts_per_tok=2,
                intermediate_size=128,
                loop_config=dict(core_start=2, core_end=6, num_passes=3, gate_rank=16, is_varloop=False),
            ),
            architectures=["Inkling2LoopForConditionalGeneration"],
        ),
        max_abs=0.15,
        mismatch_kl=1e-4,
        engine={"tokenizer_mode": "hf"},
        post_init=shape_inkling2,
        # A flipped route changes the input of every later visit, so agreement falls with depth: 0.87 over these
        # 16 layer visits, and 0.86 for a 16-layer model without a loop.
        min_route_agreement=0.7,
    ),
    Case(
        "gpt_oss",
        # Layer 0 is sliding-window attention, layer 1 full attention, both with sinks
        GptOssConfig(
            **TINY_DIMS,
            intermediate_size=128,
            num_local_experts=8,
            num_experts_per_tok=2,
            sliding_window=32,
            architectures=["GptOssForCausalLM"],
        ),
        max_abs=0.02,
        mismatch_kl=1e-5,
        post_init=weigh_sinks,
    ),
]


def with_bf16_kv(name: str) -> Case:
    """The case `name` on SM100 with vLLM's KV cache and the trainer in bf16, at the tolerances of other GPUs. FP8 KV
    rounding widens `sm100_tolerance` past what a regression elsewhere in the model moves."""
    case = next(case for case in CASES if case.name == name)
    return dataclasses.replace(
        case,
        name=f"{name}-bf16_kv",
        model={**case.model, "kv_precision": "bf16"},
        engine={**case.engine, "kv_cache_dtype": "bfloat16"},
        tiny=False,
        sm100_tolerance=None,
        sm100_only=True,
    )


CASES += [with_bf16_kv("glm_moe_dsa"), with_bf16_kv("glm5_next")]


@torch.no_grad()
def randomize(model: torch.nn.Module) -> None:
    """Seeded random weights. Norm gains, biases and other vectors are drawn away from their usual 1 or 0, so that a
    dropped or misnamed one shows in the logprobs."""
    torch.manual_seed(0)
    for param in model.parameters():
        if param.ndim < 2:
            param.uniform_(0.5, 1.5)
        else:
            param.normal_(0.0, 0.02)
    for name, buffer in model.named_buffers():
        # The routers' selection-only bias is a buffer, which the weight broadcast sends too
        if name.endswith("router.selection_bias"):
            buffer.normal_(0.0, 0.05)


def build_trainer_model(model_dir: Path, case: Case) -> torch.nn.Module:
    """The trainer's model, unsharded on one GPU, with fp32 master weights."""
    config = TrainerModelConfig(name=model_dir.as_posix(), compile=None, ac=None, **case.model)
    resolve_auto_attn(config)
    model = get_model(config, dtype=torch.float32)
    apply_model_fusions(model, config.fusions.enabled)
    inject_prime_lm_head(model, chunk_size=config.fused_lm_head_token_chunk_size)
    model.to_empty(device="cuda")
    model.tie_weights()
    model.init_buffers_post_meta()
    randomize(model)
    if case.post_init is not None:
        case.post_init(model)
    return model


def broadcast_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The weights the trainer broadcasts: parameters in their wire dtype, buffers as they are, converted to the
    checkpoint format vLLM loads."""
    keep_in_fp32 = model.keep_in_fp32_for_weight_transfer
    params = {
        name: param.detach().to(resolve_wire_dtype(keep_in_fp32, name, torch.bfloat16))
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    state_dict = {name: params.get(name, tensor) for name, tensor in model.state_dict().items()}
    return convert_state_dict_to_hf(model, state_dict)


@torch.no_grad()
def trainer_logprobs(
    model: torch.nn.Module, rows: list[list[int]], routed_experts: torch.Tensor | None = None
) -> list[torch.Tensor]:
    """The trainer's per-token logprobs of the rows, packed into one micro batch."""
    seq_lens = [len(row) for row in rows]
    input_ids = torch.tensor([sum(rows, [])], device="cuda")
    position_ids = torch.cat([torch.arange(seq_len) for seq_len in seq_lens]).unsqueeze(0).cuda()
    labels = torch.cat([torch.tensor(row[1:] + [0]) for row in rows]).unsqueeze(0).cuda()
    out = forward(
        model,
        input_ids,
        position_ids,
        seq_lens=torch.tensor(seq_lens),
        labels=labels,
        temperature=torch.ones_like(input_ids, dtype=torch.float32),
        routed_experts=routed_experts,
    )
    # The last position of each row predicts the next row's first token
    return [row_logprobs[:-1] for row_logprobs in out["logprobs"][0].cpu().split(seq_lens)]


def moe_routers(model: torch.nn.Module) -> dict[int, TokenChoiceTopKRouter]:
    return {
        int(re.search(r"layers\.(\d+)\.", name).group(1)): module
        for name, module in model.named_modules()
        if isinstance(module, TokenChoiceTopKRouter)
    }


def trainer_routing(model: torch.nn.Module, rows: list[list[int]]) -> dict[int, torch.Tensor]:
    """The experts the trainer's own routers pick for every token, by layer visit: a looped model runs some layers
    several times, and routes anew each time."""
    routes = {}
    visits_of_layer = getattr(get_language_model(model).config, "layer_visit_ids", lambda layer: (layer,))

    def record(layer: int):
        visits = iter(visits_of_layer(layer))

        def hook(module, args, output):
            routes[next(visits)] = output[1].cpu()

        return hook

    hooks = [router.register_forward_hook(record(layer)) for layer, router in moe_routers(model).items()]
    trainer_logprobs(model, rows)
    for hook in hooks:
        hook.remove()
    return routes


def route_agreement(routes: dict[int, torch.Tensor], vllm_routes: torch.Tensor) -> float:
    """Share of (token, MoE layer visit) pairs for which both forwards pick the same top-k experts."""
    same = [
        (experts.sort(dim=-1).values == vllm_routes[:, visit].sort(dim=-1).values).all(dim=-1)
        for visit, experts in routes.items()
    ]
    return torch.cat(same).float().mean().item()


def trainer_config_classes() -> dict[str, type[PretrainedConfig]]:
    return {
        model_type: config_class
        for model_type, config_class in CONFIG_MAPPING._extra_content.items()
        if config_class.__module__.startswith("prime_rl.trainer.")
    }


@pytest.fixture(scope="module")
def plugin_configs() -> dict[str, type[PretrainedConfig]]:
    """Loads vLLM's general plugins, which register out-of-tree models such as Inkling 2, and returns the config
    classes they register. vLLM loads them once per process, and their config classes can share a model type with the
    trainer's, which stay registered outside `stock_configs`."""
    configs = trainer_config_classes()
    load_general_plugins()
    plugin_configs = {
        model_type: config_class
        for model_type, config_class in CONFIG_MAPPING._extra_content.items()
        if config_class.__module__.startswith("prime_rl.inference.")
    }
    CONFIG_MAPPING._extra_content.update(configs)
    return plugin_configs


@contextmanager
def stock_configs(plugin_configs: dict[str, type[PretrainedConfig]]) -> Iterator[None]:
    """Parse configs with the classes transformers ships and vLLM's plugins register, as a vLLM server does.
    Importing the trainer's models registers its own config classes over them, and those lack attributes that vLLM
    reads."""
    trainer_configs = trainer_config_classes()
    for model_type in trainer_configs:
        del CONFIG_MAPPING._extra_content[model_type]
    CONFIG_MAPPING._extra_content.update(plugin_configs)
    try:
        yield
    finally:
        CONFIG_MAPPING._extra_content.update(trainer_configs)


def load_weights(worker, state_dict: dict[str, torch.Tensor]) -> None:
    """The inference worker's weight update, fed from memory instead of a broadcast."""
    model = get_weight_model(worker.model_runner, "model")
    load_weights_checkpoint_layerwise(
        model, iter(state_dict.items()), worker.model_runner.model_config, worker.vllm_config
    )


def vllm_logprobs(
    model_dir: Path,
    case: Case,
    state_dict: dict[str, torch.Tensor],
    rows: list[list[int]],
    moe: bool,
    plugin_configs: dict[str, type[PretrainedConfig]],
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """vLLM's prompt logprobs of the rows from the trainer's weights, and for MoE models the experts it routed every
    token to, as [tokens, layers, top_k]."""
    architecture = case.config.architectures[0]
    # Registering the class in this process skips vLLM's inspection of the architecture in a subprocess (about 10 s
    # without a warm vLLM cache)
    ModelRegistry.register_model(architecture, ModelRegistry.models[architecture].load_model_cls())
    # vLLM runs a dozen full garbage collections while it starts, each about 0.6 s over this process's heap. Frozen
    # objects are skipped; cleanup_dist_env_and_memory unfreezes them.
    gc.freeze()
    with stock_configs(plugin_configs):
        llm = LLM(model=model_dir.as_posix(), **{**ENGINE_ARGS, "enable_return_routed_experts": moe, **case.engine})
    try:
        llm.collective_rpc(load_weights, args=(state_dict,))
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=row) for row in rows],
            SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False),
            use_tqdm=False,
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()
    # The first token has no logprob
    logprobs = [
        torch.tensor([output.prompt_logprobs[i][token].logprob for i, token in enumerate(row) if i > 0])
        for row, output in zip(rows, outputs)
    ]
    if not moe:
        return logprobs, None
    routes = np.concatenate([output.outputs[0].routed_experts for output in outputs])
    return logprobs, torch.from_numpy(routes).long()


@pytest.fixture(scope="module")
def conversations() -> list[list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    num_conversations = NUM_ROWS * max(case.conversations_per_row for case in CASES)
    dataset = load_dataset("PrimeIntellect/Reverse-Text-SFT", split=f"train[:{num_conversations}]")
    return [tokenizer.apply_chat_template(row["prompt"] + row["completion"], return_dict=False) for row in dataset]


@pytest.fixture
def rows(case: Case, conversations: list[list[int]]) -> list[list[int]]:
    """Rows of Reverse-Text-SFT conversations. Two conversations per row give 201 and 175 tokens: longer than the
    sliding windows, and long enough for DeepSeek-V4's heavily compressed attention (128 tokens per entry)."""
    size = case.conversations_per_row
    return [sum(conversations[i * size : (i + 1) * size], []) for i in range(NUM_ROWS)]


def case_param(case: Case):
    marks = [pytest.mark.tiny] if case.tiny else []
    if case.sm100_only:
        marks.append(pytest.mark.skipif(not IS_SM100, reason="runs the kernels vLLM picks on SM100"))
    if case.needs_sm100 is not None:
        marks.append(pytest.mark.skipif(not IS_SM100, reason=case.needs_sm100))
    known_bug = case.known_bug or (case.known_bug_sm100 if IS_SM100 else None)
    if known_bug is not None:
        marks.append(pytest.mark.xfail(reason=known_bug, strict=True))
    return pytest.param(case, id=case.name, marks=marks)


@pytest.mark.parametrize("case", [case_param(case) for case in CASES])
def test_matches_vllm(
    case: Case,
    rows: list[list[int]],
    plugin_configs: dict[str, type[PretrainedConfig]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Keep the engine in this process, so the trainer's weights reach it through a function call
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    case.config.save_pretrained(tmp_path)
    # Beside the config, as in a published checkpoint: DeepSeek-V4.1's engram hash reads it from there on both sides
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(tmp_path)
    model = build_trainer_model(tmp_path, case)
    state_dict = broadcast_state_dict(model)
    if case.serve_format is not None:
        state_dict = case.serve_format(state_dict)
    # FSDP computes in bf16 from the fp32 master weights, except in the model's fp32 modules
    fp32_params = {param for module in model.fp32_modules() for param in module.parameters()}
    for param in model.parameters():
        if param not in fp32_params:
            param.data = param.data.bfloat16()
    moe = bool(moe_routers(model))
    vllm, vllm_routes = vllm_logprobs(tmp_path, case, state_dict, rows, moe, plugin_configs)

    if moe:
        agreement = route_agreement(trainer_routing(model, rows), vllm_routes)
        assert agreement >= case.min_route_agreement, f"top-k experts agree on {agreement:.0%} of tokens"
    trainer = trainer_logprobs(model, rows, vllm_routes.unsqueeze(0).cuda() if moe else None)

    log_ratio = torch.cat(trainer) - torch.cat(vllm)
    max_abs = log_ratio.abs().max().item()
    mismatch_kl = (torch.expm1(log_ratio) - log_ratio).mean().item()
    max_abs_tolerance, mismatch_kl_tolerance = (
        case.sm100_tolerance if IS_SM100 and case.sm100_tolerance is not None else (case.max_abs, case.mismatch_kl)
    )
    assert max_abs <= max_abs_tolerance, f"max |logprob diff| {max_abs:.2e} > {max_abs_tolerance:.0e}"
    assert mismatch_kl <= mismatch_kl_tolerance, f"mismatch KL {mismatch_kl:.2e} > {mismatch_kl_tolerance:.0e}"
