import importlib.metadata
import importlib.util
import os
import shutil
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

# Disable transformers hub kernel interception. Installed hub kernels can otherwise replace
# modules with implementations that have incompatible CUDA requirements.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import fla.utils
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn as nn
from huggingface_hub import snapshot_download
from jaxtyping import Int
from torch import Tensor
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, ShardPlacementResult
from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
from torch.distributed.tensor import DTensor, Shard
from transformers import AutoConfig, AutoTokenizer, GenerationConfig, PretrainedConfig
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.blocks.model import TokenizerConfig
from prime_rl.configs.components.trainer.model import (
    MODULE_TARGET_SEPARATOR,
    ActivationCheckpointConfig,
    CompileConfig,
    FP8Config,
    MXFP8Config,
    TrainerModelConfig,
)
from prime_rl.configs.components.trainer.moe import (
    DeepGemmFP8MoEComputeConfig,
    MXFP8MoEComputeConfig,
    NVFP4MoEComputeConfig,
)
from prime_rl.trainer.activation_checkpointing import (
    TokenChunkedCheckpointWrapper,
    get_activation_checkpoint_wrapper,
    unmatched_module_patterns,
)
from prime_rl.trainer.lora import apply_lora_to_model, freeze_all_except_lora, strip_lora_from_state_dict
from prime_rl.trainer.models import (
    PreTrainedModelPrimeRL,
    PrimeLmOutput,
    cast_float_and_contiguous,
    custom_causal_lm_from_config,
    get_custom_causal_lm_cls,
    get_custom_vlm_cls,
    supports_custom_impl,
)
from prime_rl.trainer.models.deepseek_v4.attention import DeepseekV4Indexer
from prime_rl.trainer.models.deepseek_v41.attention import DeepseekV41Indexer
from prime_rl.trainer.models.fusions import (
    apply_model_fusions,
    get_fsdp_shard_placement_fn,
    write_back_loaded_packed_parameters,
)
from prime_rl.trainer.models.glm_moe_dsa.sparse_mla_attention import Indexer
from prime_rl.trainer.models.layers.expert_compute import DeepGemmFP8ExpertCompute, MXFP8ExpertCompute
from prime_rl.trainer.models.layers.fp8_linear import Float8BlockwiseLinear, replace_linear_with_fp8_blockwise_linear
from prime_rl.trainer.models.layers.fp8_weights import (
    all_gather_dense_weight_in_fp8,
    all_gather_expert_weights_in_fp8,
)
from prime_rl.trainer.models.layers.lm_head import TokenSupport, inject_prime_lm_head
from prime_rl.trainer.models.layers.moe import GroupedExperts, MoE
from prime_rl.trainer.models.layers.mxfp8_linear import MXFP8Linear, replace_linear_with_mxfp8_linear
from prime_rl.trainer.models.layers.mxfp8_weights import (
    all_gather_expert_weights_in_mxfp8,
    all_gather_linear_weight_in_mxfp8,
    all_gather_mega_moe_weights_in_mxfp8,
    link_phased_shards,
)
from prime_rl.trainer.models.layers.ngram import NGramTable
from prime_rl.trainer.models.qwen3_8_flash_next.indexer import SparseAttentionIndexer
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.ngram_runtime import configure_ngram_runtime
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.trainer.utils import get_dcp_group
from prime_rl.trainer.vlm import get_language_model, get_vision_encoder
from prime_rl.trainer.world import get_world, wait_for_master
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import has_step_dir_name, is_checkpoint_step_dir
from prime_rl.utils.weights import (
    load_state_dict,
    load_state_dict_keys,
    save_state_dict,
)

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# The one-time HF <-> PrimeRL conversion runs on the master alone and can take hours for large models.
CONVERSION_TIMEOUT_S = 4 * 3600

# We increase the torch.compile recompile limit and cache size as we found this
# necessary for training INTELLECT-3 with Muon.
torch._dynamo.config.recompile_limit = 16  # default: 8
torch._dynamo.config.cache_size_limit = 64  # default: 8


def freeze_vision_encoder(vision_encoder: nn.Module) -> None:
    logger = get_logger()
    num_frozen = 0
    for param in vision_encoder.parameters():
        param.requires_grad = False
        num_frozen += 1
    logger.info(f"Froze {num_frozen} parameters in vision encoder")


def iter_moe_blocks(model: nn.Module) -> Iterator[MoE]:
    """Yield the MoE MLP of each decoder layer, skipping dense layers."""
    for layer in get_language_model(model).layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MoE):
            yield mlp


def freeze_moe_router(model: nn.Module) -> None:
    """Freeze MoE router parameters to maintain stable routing during training."""
    logger = get_logger()
    num_frozen = 0
    for moe in iter_moe_blocks(model):
        for param in moe.router.parameters():
            param.requires_grad = False
            num_frozen += 1

    # No-op for non-MoE models: freeze_moe_router=True is the RL default.
    if num_frozen > 0:
        logger.info(f"Froze {num_frozen} MoE router parameters")


def get_fp32_modules(model: nn.Module) -> list[nn.Module]:
    """The model's modules whose parameters stay FP32 in the forward (see `PreTrainedModelPrimeRL.fp32_modules`)."""
    return model.fp32_modules() if isinstance(model, PreTrainedModelPrimeRL) else []


def get_full_offload_dtype_policy(model: nn.Module) -> dict[int, tuple[torch.dtype, torch.dtype]]:
    """Return persistent parameter and reduced-gradient dtypes for full offload."""
    # FSDP casts reduced gradients back to the persistent sharded-parameter dtype.
    policy = {id(param): (torch.bfloat16, torch.bfloat16) for param in model.parameters() if param.is_floating_point()}
    for module in get_fp32_modules(model):
        for param in module.parameters():
            policy[id(param)] = (torch.float32, torch.float32)
    return policy


def freeze_sparse_indexer(model: nn.Module) -> None:
    """Freeze sparse-attention indexer parameters.

    An indexer forward runs under `torch.no_grad()`, so its params never receive a gradient
    and cannot be trained. Left with requires_grad=True they stay stateless in the optimizer,
    which breaks strict checkpoint resume: DCP materializes optimizer state for every
    requires_grad param at load time, but the stateless params were never saved -> "Missing
    key in checkpoint state_dict". Freezing them keeps the saved and loaded optimizer state
    symmetric.
    """
    # TODO: no model here trains its indexer. DeepSeek's auxiliary KL objective, which supervises
    # the top-k selection, is unimplemented, so these params are frozen rather than learned.
    logger = get_logger()
    num_frozen = 0

    for module in model.modules():
        if isinstance(module, (Indexer, DeepseekV4Indexer, DeepseekV41Indexer, SparseAttentionIndexer)):
            for param in module.parameters():
                param.requires_grad = False
                num_frozen += 1

    if num_frozen > 0:
        logger.info(f"Froze {num_frozen} sparse indexer parameters")


def freeze_engram_tables(model: nn.Module) -> None:
    """Freeze the n-gram tables (DeepSeek-V4.1's engram tables), keeping their consumers trainable.

    A frozen table needs no fp32 master, so it is kept in bf16, the dtype its rows are looked up in.
    """
    tables = [module for module in model.modules() if isinstance(module, NGramTable)]
    for table in tables:
        table.weight = nn.Parameter(table.weight.to(torch.bfloat16), requires_grad=False)
    if tables:
        get_logger().info(f"Froze {len(tables)} n-gram tables")


def apply_force_balanced_routing(model: nn.Module) -> None:
    """Force MoE token-choice routers into round-robin assignment for fake-data smoke tests."""
    logger = get_logger()
    num_routers = 0
    for moe in iter_moe_blocks(model):
        moe.router.force_balanced = True
        num_routers += 1

    if num_routers == 0:
        raise ValueError("No MoE routers found to force-balance. Is this a MoE model?")

    logger.warning(
        f"Forced balanced routing on {num_routers} MoE layers (debug.force_balanced_routing=True). "
        "Expert assignment is round-robin; gradient flow through the router is broken."
    )


def is_tt_moe_model(model: nn.Module) -> bool:
    config = getattr(model.config, "text_config", model.config)
    return hasattr(config, "num_experts") or hasattr(config, "n_routed_experts")


def compute_max_vio_and_routing_confidence(
    tokens_per_expert: Tensor, routing_confidence_sum: Tensor, top_k: int
) -> tuple[Tensor, Tensor]:
    """Max violation and routing confidence of one MoE layer's expert counts (last dimension) and confidence sum.
    Leading dimensions are batch dimensions."""
    num_routed_tokens = tokens_per_expert.sum(dim=-1) / top_k
    loads = tokens_per_expert.sort(dim=-1, descending=True).values[..., top_k:]
    balanced_load = loads.mean(dim=-1)
    max_vio = (loads.amax(dim=-1) - balanced_load) / balanced_load
    return max_vio, routing_confidence_sum / num_routed_tokens


def take_moe_routing_stats(model: nn.Module) -> Tensor:
    """This rank's routing counts since the last call, as `[num_moe_layers, num_experts + 1]` (tokens per expert,
    then the routing confidence sum), and reset them."""
    block_mlps = list(iter_moe_blocks(model))
    if not block_mlps:
        return torch.empty(0, 0)
    stats = torch.stack(
        [
            torch.cat((block_mlp.tokens_per_expert, block_mlp.routing_confidence_sum.reshape(1)))
            for block_mlp in block_mlps
        ]
    )
    for block_mlp in block_mlps:
        block_mlp.tokens_per_expert.zero_()
        block_mlp.routing_confidence_sum.zero_()
    return stats


def add_routing_stats(
    sums: dict[str, Tensor],
    maxes: dict[str, Tensor],
    routing_stats: list[Tensor],
    top_ks: list[int],
    ep_group: dist.ProcessGroup | None,
) -> None:
    """Add the step's expert counts, and the max violation and routing confidence of every micro-batch's
    `take_moe_routing_stats` snapshot over the EP group's tokens, to the statistics to reduce; with EP, also every
    micro-batch's EP imbalance per layer."""
    routing = torch.stack(routing_stats)
    sums["expert_counts"] = routing[..., :-1].sum(dim=0)
    if ep_group is not None:
        dist.all_reduce(routing, group=ep_group)
    per_layer = [
        compute_max_vio_and_routing_confidence(layer[..., :-1], layer[..., -1], top_k)
        for layer, top_k in zip(routing.unbind(dim=1), top_ks, strict=True)
    ]
    max_vio, routing_confidence = (torch.stack(stats, dim=1) for stats in zip(*per_layer))
    maxes["max_vio"] = max_vio.amax(dim=-1)
    sums["routing_confidence"] = routing_confidence.mean(dim=-1)
    if ep_group is not None:
        # Every rank of an EP group holds the same imbalances. A layer waits for the busiest rank of its EP group and,
        # through its FSDP collectives, for the slowest group: the max over DP groups, with the DP mean beside it.
        rank_imbalance = compute_ep_imbalance(routing[..., :-1], dist.get_world_size(ep_group))
        maxes["ep_imbalance/rank"] = sums["ep_imbalance/rank_dp_mean"] = rank_imbalance


def get_global_moe_stats(
    model: nn.Module,
    routing_stats: list[Tensor],
    ep_group: dist.ProcessGroup | None,
    dp_cp_group: dist.ProcessGroup,
) -> tuple[dict[str, Tensor], Tensor]:
    """Reduce each micro step's `take_moe_routing_stats` across EP, then DP and CP ranks, into one value per micro step,
    or with EP, also one EP imbalance per micro step and layer.

    Also returns this rank's unreduced per-layer expert counts summed over the micro steps, for `get_expert_load_stats`.
    """
    stats = torch.stack(routing_stats)
    tokens_per_expert = stats[..., :-1].sum(dim=0)
    if stats.numel() == 0:
        return {}, tokens_per_expert
    if ep_group is not None:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=ep_group)

    per_layer_max_vio = []
    per_layer_routing_confidence = []
    for layer_stats, block_mlp in zip(stats.unbind(dim=1), iter_moe_blocks(model)):
        max_vio, routing_confidence = compute_max_vio_and_routing_confidence(
            layer_stats[:, :-1], layer_stats[:, -1], block_mlp.router.top_k
        )
        per_layer_max_vio.append(max_vio)
        per_layer_routing_confidence.append(routing_confidence)

    max_stats = [torch.stack(per_layer_max_vio, dim=1).amax(dim=1, keepdim=True)]
    mean_stats = [torch.stack(per_layer_routing_confidence, dim=1).mean(dim=1, keepdim=True)]
    if ep_group is not None:
        # Every rank of an EP group holds the same `[micro_steps, layers]` imbalances. A layer waits for the busiest
        # rank of its EP group and, through its FSDP collectives, for the slowest group: take the max over DP groups,
        # with the DP mean beside it.
        rank_imbalance = compute_ep_imbalance(stats[..., :-1], dist.get_world_size(ep_group))
        max_stats.append(rank_imbalance)
        mean_stats.append(rank_imbalance)
    max_stats, mean_stats = torch.cat(max_stats, dim=1), torch.cat(mean_stats, dim=1)
    dist.all_reduce(max_stats, op=dist.ReduceOp.MAX, group=dp_cp_group)
    dist.all_reduce(mean_stats, op=dist.ReduceOp.SUM, group=dp_cp_group)
    mean_stats /= dist.get_world_size(dp_cp_group)

    moe_stats = {"max_vio": max_stats[:, 0], "routing_confidence": mean_stats[:, 0]}
    if ep_group is not None:
        moe_stats["ep_imbalance/rank"] = max_stats[:, 1:]
        moe_stats["ep_imbalance/rank_dp_mean"] = mean_stats[:, 1:]
    return moe_stats, tokens_per_expert


def compute_ep_imbalance(tokens_per_expert: Tensor, ep: int) -> Tensor:
    """The busiest EP rank's load over the mean rank load, from `[..., num_experts]` counts summed over the EP group.

    EP rank r holds experts [r * num_experts / ep, (r + 1) * num_experts / ep) and runs the grouped GEMMs of every
    route to them, padding routes included (they run through the GEMMs too).
    """
    rank_routes = tokens_per_expert.unflatten(-1, (ep, -1)).sum(dim=-1)
    return rank_routes.amax(dim=-1) / rank_routes.mean(dim=-1)


def compute_expert_load_stats(tokens_per_expert: Tensor) -> dict[str, Tensor]:
    """Per-layer expert-load balance from `[num_moe_layers, num_experts]` token counts, as mean and max over layers.

    `cv` is std/mean of the expert loads, `max_mean` the busiest expert's load over the mean load, and `cold_frac`
    the fraction of experts receiving under 0.1x the mean load (the MiMo-V2.6 definition).
    """
    mean_load = tokens_per_expert.mean(dim=1)
    per_layer = {
        "cv": tokens_per_expert.std(dim=1, correction=0) / mean_load,
        "max_mean": tokens_per_expert.amax(dim=1) / mean_load,
        "cold_frac": (tokens_per_expert < 0.1 * mean_load[:, None]).float().mean(dim=1),
    }
    stats = {}
    for name, values in per_layer.items():
        stats[f"expert_load/{name}/mean"] = values.mean()
        stats[f"expert_load/{name}/max"] = values.max()
    return stats


def get_expert_load_stats(tokens_per_expert: Tensor, group: dist.ProcessGroup) -> dict[str, float]:
    """Sum a step's per-layer expert counts across the group (every rank routes distinct tokens) and compute load stats."""
    if tokens_per_expert.numel() == 0:
        return {}
    dist.all_reduce(tokens_per_expert, op=dist.ReduceOp.SUM, group=group)
    return {name: value.item() for name, value in compute_expert_load_stats(tokens_per_expert).items()}


def get_model(config: TrainerModelConfig, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    logger = get_logger()
    logger.debug(
        f"Loading model config (name={config.name}, attn={config.attn}, trust_remote_code={config.trust_remote_code})"
    )

    model_config = cast(
        PretrainedConfig,
        AutoConfig.from_pretrained(
            config.name, attn_implementation=config.attn, trust_remote_code=config.trust_remote_code
        ),
    )
    model_config.use_cache = False

    if config.vlm is not None:
        logger.info(f"Detected vision-language model: {config.name}")

    for subconfig_key in getattr(model_config, "sub_configs", {}):
        subconfig = getattr(model_config, subconfig_key, None)
        if subconfig is not None and hasattr(subconfig, "use_cache"):
            subconfig.use_cache = False
    model_config.dsa_backend = config.dsa_backend
    if model_config.model_type == "deepseek_v4":
        model_config.kv_precision = config.dsv4_kv_precision
        model_config.compressor_backend = config.dsv4_compressor_backend
    if model_config.model_type in ("deepseek_v41", "deepseek_v41_text"):
        text_config = model_config.get_text_config()
        text_config.kv_precision = config.dsv4_kv_precision
        text_config.dsa_backend = config.dsa_backend
    # Auto-enable IndexShare from the model's own indexer schedule (e.g. GLM-5.2). The model
    # reads `indexer_types` directly: shared layers reuse cached indices and carry no indexer weights.
    indexer_types = getattr(model_config, "indexer_types", None)
    if indexer_types and any(t == "shared" for t in indexer_types):
        model_config.use_index_cache = True
        logger.info(
            f"Auto-enabled IndexShare from indexer_types schedule "
            f"({sum(t == 'full' for t in indexer_types)}/{len(indexer_types)} full layers)"
        )

    # Ensure pad_token_id is set (some models like Qwen3MoE don't have it).
    # In transformers v5, token IDs moved from PretrainedConfig to GenerationConfig.
    if not hasattr(model_config, "pad_token_id") or model_config.pad_token_id is None:
        gen_config = GenerationConfig.from_model_config(model_config)
        # Use `is not None` instead of truthiness: token ID 0 is valid.
        pad_token_id = next(
            (
                v
                for v in [gen_config.pad_token_id, gen_config.eos_token_id, getattr(model_config, "eos_token_id", None)]
                if v is not None
            ),
            None,
        )
        # Some HF configs (e.g. Llama 3.2) set pad_token_id to a list, which
        # crashes both huggingface_hub's strict setter and transformers'
        # GenerationConfig.validate(). Unwrap before assigning.
        if isinstance(pad_token_id, list):
            pad_token_id = pad_token_id[0]
        model_config.pad_token_id = pad_token_id

    # Handle list pad_token_id that was already set on the config (not from our
    # fallback above, but directly in the model's config.json).
    if isinstance(getattr(model_config, "pad_token_id", None), list):
        model_config.pad_token_id = model_config.pad_token_id[0]

    # NOTE: For VLM models, we do NOT propagate dtype to sub_configs.
    # The model should load in its default dtype (bf16) to match vLLM inference.
    # The FSDP MixedPrecisionPolicy handles compute dtype separately.

    logger.debug(f"Loaded model config ({model_config.to_dict()})")

    if config.debug.num_layers is not None:
        # VLM configs nest num_hidden_layers under text_config
        target_config = getattr(model_config, "text_config", model_config)
        num_hidden_layers = min(config.debug.num_layers, target_config.num_hidden_layers)
        logger.warning(
            f"Setting the number of layers to {config.debug.num_layers} in the model config. This means {target_config.num_hidden_layers - num_hidden_layers} layers will not be loaded."
        )
        target_config.num_hidden_layers = num_hidden_layers
        if getattr(target_config, "layer_types", None) is not None:
            target_config.layer_types = target_config.layer_types[:num_hidden_layers]

    custom_vlm_cls = get_custom_vlm_cls(model_config)
    if custom_vlm_cls is None and not supports_custom_impl(model_config):
        raise ValueError(
            f"{model_config.model_type!r} has no PrimeRL model implementation. "
            "The trainer only supports the architectures in prime_rl.trainer.models."
        )

    # Queried here so a misconfigured job dies at setup rather than at the first forward.
    model_cls = custom_vlm_cls or get_custom_causal_lm_cls(model_config)
    if model_cls.requires_frozen_engram_tables and not config.freeze_engram_tables:
        raise ValueError(
            f"{model_config.model_type!r} trains only with frozen n-gram tables: set model.freeze_engram_tables = true. "
            "Its weight transfer has no chunked conversion for a trainable table, and vLLM serves the tables in fp8."
        )
    if config.cp > 1:
        cp_blocker = model_cls.cp_blocker(model_config, config.cp)
        if cp_blocker is not None:
            raise ValueError(f"{model_config.model_type!r} cannot train with context parallelism: {cp_blocker}")

    if config.vlm is not None and custom_vlm_cls is None:
        raise ValueError(
            f"VLM training requires a registered PrimeRL VLM implementation; {model_config.model_type!r} has none."
        )

    with torch.device("meta"):
        model_cls = custom_vlm_cls or get_custom_causal_lm_cls(model_config)

        load_model_start_time = time.perf_counter()
        logger.info(f"Loading model {config.name} using {model_cls.__name__} to meta device")
        if custom_vlm_cls is not None:
            model = custom_vlm_cls.from_config(model_config, dtype=dtype)
        else:
            model = custom_causal_lm_from_config(model_config, dtype=dtype)
        logger.debug(f"Loaded model {config.name} in {format_time(time.perf_counter() - load_model_start_time)}")

    assert model.lm_head.weight.dtype == dtype, (
        f"LM head dtype wasnt loaded correctly {model.lm_head.weight.dtype} != {dtype}"
    )
    return model


def use_resumed_model_files(model: TrainerModelConfig, tokenizer: TokenizerConfig, step_dir: Path) -> None:
    """A run started from a checkpoint step directory resumes with the config.json and tokenizer of the step directory
    it resumes, which holds copies (``ModelFiles``), so the source may be gone by then. The source is recognized by its
    name, since it may no longer exist."""
    if not has_step_dir_name(model.name) or not (step_dir / "config.json").exists():
        return
    if tokenizer.name == model.name:
        tokenizer.name = str(step_dir)
    model.name = str(step_dir)


def check_ckpt_dir(config: TrainerModelConfig) -> None:
    """A checkpoint step directory supplies the architecture with its config.json."""
    if is_checkpoint_step_dir(config.name) and not (Path(config.name) / "config.json").exists():
        raise FileNotFoundError(
            f"Checkpoint step directory {config.name} has no config.json, so the architecture is unknown; copy the "
            "model's config.json and tokenizer files into it"
        )


def setup_tokenizer(config: TokenizerConfig, model_name: str) -> PreTrainedTokenizer:
    logger = get_logger()
    # The tokenizer name defaults to the model name, a folder of which may hold only a config.json (transformers then
    # loads an empty tokenizer).
    model_dir = Path(model_name)
    tokenizer_files = ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")
    if config.name == model_name and model_dir.is_dir() and not any((model_dir / f).exists() for f in tokenizer_files):
        raise FileNotFoundError(f"No tokenizer at model.name {model_name}; set tokenizer.name")
    tokenizer = AutoTokenizer.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    if config.chat_template is not None:
        path = Path(config.chat_template)
        if path.is_file():
            logger.info(f"Loading custom chat template from file: {path}")
            tokenizer.chat_template = path.read_text()
            logger.debug(f"Chat template content:\n{tokenizer.chat_template}")
        else:
            logger.info("Using inline custom chat template")
            tokenizer.chat_template = config.chat_template
    tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def _expert_shard_placement_fn(
    experts: nn.Module,
    expert_mesh_info: FSDPMeshInfo,
    shard_placement_fn: Callable[[nn.Parameter], Shard | None],
) -> Callable[[nn.Parameter], ShardPlacementResult | Shard | None]:
    """Shards the expert parameters over the EP-complement mesh and everything else over the block's mesh."""
    expert_params = set(experts.parameters())

    def placement_fn(parameter: nn.Parameter) -> ShardPlacementResult | Shard | None:
        placement = shard_placement_fn(parameter)
        if parameter in expert_params:
            return ShardPlacementResult(placement=placement, mesh_info=expert_mesh_info)
        return placement

    return placement_fn


def setup_fsdp(model: nn.Module, config: TrainerModelConfig, parallel_dims: ParallelDims):
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=DTYPE_MAP[config.reduce_dtype])
    offload_policy: OffloadPolicy = OffloadPolicy()

    fused_shard_placement_fn = get_fsdp_shard_placement_fn(model) if config.fusions.shard_fused_on_dim1 else None
    hsdp_mesh = parallel_dims.get_mesh("hsdp")
    shard_size = parallel_dims.get_mesh("dp_shard_cp").size()

    def shard_placement_fn(parameter: nn.Parameter) -> Shard | None:
        # Qwen's single-row shared-expert gates need equal shards for Muon's all-to-all.
        if parameter.ndim == 2 and parameter.shape[0] == 1 and parameter.shape[1] % shard_size == 0:
            return Shard(1)
        return fused_shard_placement_fn(parameter) if fused_shard_placement_fn is not None else None

    fsdp_config = {
        "mp_policy": mp_policy,
        "offload_policy": offload_policy,
        "reshard_after_forward": config.reshard_after_forward,
        "shard_placement_fn": shard_placement_fn,
    }

    expert_mesh_info: FSDPMeshInfo | None = None
    if parallel_dims.ep_enabled:
        dp_mod_ep_mesh_dim_names = []
        if parallel_dims.dp_replicate_enabled:
            dp_mod_ep_mesh_dim_names.append("dp_replicate")
        dp_mod_ep_mesh_dim_names.append("dp_shard_mod_ep")

        dp_mod_ep_mesh = parallel_dims.world_mesh[tuple(dp_mod_ep_mesh_dim_names)]
        expert_mesh_info = _get_mesh_info(dp_mod_ep_mesh)
        assert isinstance(expert_mesh_info, FSDPMeshInfo)

    if config.vlm is not None:
        vision_encoder = get_vision_encoder(model)
        if vision_encoder is None:
            raise ValueError(f"VLM model {config.name} has no recognized vision encoder")

        fully_shard(vision_encoder, mesh=hsdp_mesh, **fsdp_config)
        get_logger().info(f"Applied FSDP to vision encoder (frozen={config.vlm.freeze_vision_encoder})")

    ignored_params = set()
    for table in [module for module in model.modules() if isinstance(module, NGramTable)]:
        if config.freeze_engram_tables:
            # A frozen table has no gradient to reduce, and FSDP would copy its whole local shard every step. Keyed on
            # the flag, not `requires_grad`: LoRA also freezes the tables, which then keep FSDP's bf16 cast.
            ignored_params.add(table.weight)
            continue
        if isinstance(table.weight, DTensor):
            table_mesh = (
                parallel_dims.world_mesh["dp_replicate", "dp_shard_mod_head"]
                if parallel_dims.dp_replicate_enabled
                else parallel_dims.get_mesh("dp_shard_mod_head")
            )
        else:
            table_mesh = hsdp_mesh
        fully_shard(table, mesh=table_mesh, **fsdp_config)
        table.set_gradient_divide_factor(parallel_dims.fsdp_gradient_divide_factor)

    language_model = get_language_model(model)
    transformer_layers = language_model.layers

    # Parameters kept in FP32 skip the BF16 cast: each module holding them is its own unit, gathered before the language
    # model runs, so the compiled decoder layers only read them. The final backward callback reduces their gradients
    # and frees them; a forward without grad frees them at its end.
    fp32_modules = get_fp32_modules(model)
    for module in fp32_modules:
        fully_shard(
            module,
            mesh=hsdp_mesh,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
            offload_policy=offload_policy,
            shard_placement_fn=shard_placement_fn,
        )
    if fp32_modules:

        def unshard_fp32_modules(module: nn.Module, args: tuple) -> None:
            for fp32_module in fp32_modules:
                fp32_module.unshard()

        def reshard_fp32_modules(module: nn.Module, args: tuple, output) -> None:
            if not torch.is_grad_enabled():
                for fp32_module in fp32_modules:
                    fp32_module.reshard()

        language_model.register_forward_pre_hook(unshard_fp32_modules)
        language_model.register_forward_hook(reshard_fp32_modules)

    for transformer_block in transformer_layers:
        block_mlp = getattr(transformer_block, "mlp", None)
        block_fsdp_config = fsdp_config
        if expert_mesh_info is not None and isinstance(block_mlp, MoE):
            # The experts shard over the EP-complement mesh but stay in the block's FSDP unit: a nested
            # unit would put dynamo-disabled FSDP hooks inside the compiled block and break fullgraph.
            block_fsdp_config = {
                **fsdp_config,
                "shard_placement_fn": _expert_shard_placement_fn(
                    block_mlp.experts, expert_mesh_info, shard_placement_fn
                ),
            }

        fully_shard(
            transformer_block,
            mesh=hsdp_mesh,
            **block_fsdp_config,
        )
        if expert_mesh_info is not None and isinstance(block_mlp, MoE):
            # Expert gradients reduce over the EP-complement mesh only, so they divide by the full
            # data-parallel size. That is already the dense parameters' default divisor.
            transformer_block.set_gradient_divide_factor(parallel_dims.fsdp_gradient_divide_factor)

    shard_norm_and_lm_head = hasattr(model, "config") and not model.config.tie_word_embeddings
    final_module = (
        getattr(language_model, "norm", None)
        or getattr(language_model, "norm_f", None)
        or getattr(language_model, "hyper_connection_mixer", None)
    )

    if shard_norm_and_lm_head:
        # This optimization breaks weight tying
        embed_module = getattr(language_model, "embed_tokens", None) or getattr(language_model, "embeddings", None)
        fully_shard(
            embed_module,
            mesh=hsdp_mesh,
            **fsdp_config,
        )
        fully_shard(
            [model.lm_head, final_module],
            mesh=hsdp_mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=False,
            shard_placement_fn=shard_placement_fn,
        )
    else:
        get_logger().warning("Model uses tied word embeddings, so skipping the last-layer no-reshard optimization.")

    fully_shard(
        model,
        mesh=hsdp_mesh,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
        reshard_after_forward=config.reshard_after_forward,
        shard_placement_fn=shard_placement_fn,
        ignored_params=ignored_params or None,
    )
    model.set_reduce_scatter_max_input_buffers(config.reduce_scatter_max_input_buffers)

    if not parallel_dims.ep_enabled:
        return

    # if EP is enabled, d2h syncs in the dispatch/combine can interfere with FSDP prefetch, that's why we set it below manually
    # the rest of the function handles only that

    transformer_blocks = list(language_model.layers)
    next_transformer_blocks = transformer_blocks[1:] + [None]

    embed_module = getattr(language_model, "embed_tokens", None) or getattr(language_model, "embeddings", None)
    if embed_module is not None and len(language_model.layers) > 0:
        if shard_norm_and_lm_head:
            embed_module.set_modules_to_forward_prefetch([transformer_blocks[0]])

    for transformer_block, next_transformer_block in zip(transformer_blocks, next_transformer_blocks):
        if next_transformer_block is not None:
            next_mlp = getattr(next_transformer_block, "mlp", None)
            prefetch_modules = [next_transformer_block]
            if isinstance(next_mlp, MoE) and isinstance(next_mlp.router, FSDPModule):
                prefetch_modules.append(next_mlp.router)
            transformer_block.set_modules_to_forward_prefetch(prefetch_modules)
        elif final_module is not None and model.lm_head is not None:
            if shard_norm_and_lm_head:
                transformer_block.set_modules_to_forward_prefetch([final_module, model.lm_head])

    # backward
    reversed_transformer_blocks = list(reversed(language_model.layers))
    prev_transformer_blocks = reversed_transformer_blocks[1:] + [None]

    if final_module is not None and model.lm_head is not None and len(language_model.layers) > 0:
        last_transformer_block = reversed_transformer_blocks[0]
        prefetch_modules = [last_transformer_block]
        last_mlp = getattr(last_transformer_block, "mlp", None)
        if isinstance(last_mlp, MoE) and isinstance(last_mlp.router, FSDPModule):
            prefetch_modules.append(last_mlp.router)

        if shard_norm_and_lm_head:
            model.lm_head.set_modules_to_backward_prefetch(prefetch_modules)
        else:
            model.set_modules_to_backward_prefetch(prefetch_modules)

    for transformer_block, prev_transformer_block in zip(reversed_transformer_blocks, prev_transformer_blocks):
        if prev_transformer_block is not None:
            prev_mlp = getattr(prev_transformer_block, "mlp", None)
            prefetch_modules = [prev_transformer_block]
            if isinstance(prev_mlp, MoE) and isinstance(prev_mlp.router, FSDPModule):
                prefetch_modules.append(prev_mlp.router)
            transformer_block.set_modules_to_backward_prefetch(prefetch_modules)
        elif embed_module is not None:
            if shard_norm_and_lm_head:
                transformer_block.set_modules_to_backward_prefetch([embed_module])


@torch.no_grad()
def initialize_from_scratch(model: nn.Module, seed: int) -> None:
    """Initialize the weights with the model's own init (``initialize_weights``, which applies its
    ``_init_weights``), seeded with ``seed``. Floating parameters and buffers are NaN-filled first, so any the init misses
    raises."""
    get_logger().info(f"Initializing the weights from scratch (seed {seed})")
    model.to_empty(device="cuda")
    torch.distributed.barrier()

    def floating_tensors() -> dict[str, Tensor]:
        tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        return {
            name: tensor.to_local() if isinstance(tensor, DTensor) else tensor
            for name, tensor in tensors.items()
            if tensor.is_floating_point()
        }

    for tensor in floating_tensors().values():
        tensor.fill_(float("nan"))
    model.init_buffers_post_meta()
    torch.manual_seed(seed)
    model.initialize_weights()
    uninitialized = [name for name, tensor in floating_tensors().items() if tensor.isnan().any()]
    if uninitialized:
        more = f", +{len(uninitialized) - 3} more" if len(uninitialized) > 3 else ""
        raise RuntimeError(
            f'{model.config.model_type!r} does not support model.init.type = "scratch": its init does not reach '
            f"{', '.join(uninitialized[:3])}{more}"
        )


def load_dcp_from_hf(model: nn.Module, config: TrainerModelConfig):
    device = "cuda"
    model.to_empty(device=device)
    torch.distributed.barrier()

    # Must run before any weight loading: reinit can zero persistent buffers that ship in checkpoints
    model.init_buffers_post_meta()

    logger = get_logger()
    if not Path(config.name).exists():
        snapshot_path = Path(snapshot_download(repo_id=config.name, repo_type="model"))
    else:
        logger.info(
            f"Loading model weights from path {config.name}, skipping snapshot download. If this is not expected, please remove the directory {config.name} and run again"
        )
        snapshot_path = Path(config.name)

    # Dynamically convert between different weight formats if needed.
    # All ranks read just the key names (cheap) to determine the path independently.
    # Only master loads the full state dict when conversion is actually needed.
    source_path = snapshot_path
    convert_dir = config.conversion_dir or source_path
    snapshot_keys = dict.fromkeys(load_state_dict_keys(source_path))
    model_keys = dict.fromkeys(model.state_dict().keys())

    if source_path.name == "prime" and not (source_path / ".prime-v1").is_file():
        raise RuntimeError(f"PrimeRL conversion cache {source_path} is missing the required .prime-v1 marker")

    snapshot_is_hf = model.is_hf_state_dict(snapshot_keys)
    snapshot_is_prime = model.is_prime_state_dict(snapshot_keys)

    if snapshot_is_hf and not snapshot_is_prime and model.is_prime_state_dict(model_keys):
        logger.warning(
            "Found HF weight format in snapshot state dict and PrimeRL weight format in model state dict. Trying to auto-convert..."
        )
        snapshot_path = convert_dir / "prime"
        if not (snapshot_path / ".prime-v1").is_file() and get_world().is_master:
            # The marker is written last, so a cache without it is left over from an interrupted conversion
            if snapshot_path.exists():
                logger.warning(f"Removing incomplete PrimeRL conversion cache {snapshot_path} and converting again")
                shutil.rmtree(snapshot_path)
            logger.debug(
                f"Converting snapshot state dict to PrimeRL format and saving to {snapshot_path} on master rank. This is a one-time operation."
            )
            snapshot_state_dict = load_state_dict(source_path)
            model.convert_to_prime(snapshot_state_dict)
            save_state_dict(snapshot_state_dict, snapshot_path)
            (snapshot_path / ".prime-v1").touch()
            del snapshot_state_dict

    elif snapshot_is_prime and not snapshot_is_hf and model.is_hf_state_dict(model_keys):
        logger.warning(
            "Found PrimeRL weight format in snapshot state dict and HF weight format in model state dict. Trying to auto-convert..."
        )
        snapshot_path = convert_dir / "hf"
        if not snapshot_path.exists() and get_world().is_master:
            logger.debug(
                f"Converting snapshot state dict to HF format and saving to {snapshot_path} on master rank. This is a one-time operation."
            )
            snapshot_state_dict = load_state_dict(source_path)
            model.convert_to_hf(snapshot_state_dict)
            save_state_dict(snapshot_state_dict, snapshot_path)
            del snapshot_state_dict

    # All ranks wait for master rank to finish conversion
    wait_for_master(f"model_conversion:{config.name}", timeout=CONVERSION_TIMEOUT_S)
    if snapshot_path.name == "prime" and not (snapshot_path / ".prime-v1").is_file():
        raise RuntimeError(f"PrimeRL conversion cache {snapshot_path} is missing the required .prime-v1 marker")

    logger.info(f"Loading weights using HF DCP from {snapshot_path}")
    load_dcp_start_time = time.perf_counter()
    state_dict = model.state_dict()
    state_dict = strip_lora_from_state_dict(state_dict)
    if model.config.tie_word_embeddings:
        # Tied checkpoints ship no lm_head weight: the head loads through the input embedding it shares.
        assert model.lm_head.weight is model.get_input_embeddings().weight, (
            f"{type(model).__name__} sets tie_word_embeddings but its lm_head does not share the input embedding weight"
        )
        state_dict.pop("lm_head.weight")
    dcp_load(
        state_dict,
        storage_reader=HuggingFaceStorageReader(path=snapshot_path.as_posix()),
        process_group=get_dcp_group(),
    )
    write_back_loaded_packed_parameters(model, state_dict)

    logger.debug(f"Loaded weights using HF DCP in {format_time(time.perf_counter() - load_dcp_start_time)}")


def reshard_module(model: nn.Module):
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def apply_ac(model: nn.Module, ac_config: ActivationCheckpointConfig):
    # FLA's metadata cache must not skip operations during checkpoint replay.
    fla.utils.FLA_DISABLE_TENSOR_CACHE = True
    language_model = get_language_model(model)
    matched_module_targets: set[str] = set()
    wrap_block = get_activation_checkpoint_wrapper(ac_config, matched_module_targets)
    checkpointed_blocks = []

    for layer_id, (layer_name, transformer_block) in enumerate(language_model.layers.named_children()):
        if layer_id % ac_config.freq != 0:
            continue

        language_model.layers.register_module(layer_name, wrap_block(transformer_block))
        checkpointed_blocks.append(transformer_block)

    if ac_config.mode == "selective" and ac_config.targets is not None:
        unmatched = unmatched_module_patterns(ac_config.targets, checkpointed_blocks)
        if unmatched:
            raise ValueError(f"Activation checkpointing module patterns match no checkpointed submodule: {unmatched}")

        module_targets = [target for target in ac_config.targets if MODULE_TARGET_SEPARATOR in target]
        if module_targets:

            def check_module_targets_after_first_training_forward(_module, _args, _output) -> None:
                if not torch.is_grad_enabled():
                    return
                check_once.remove()
                untraced = [target for target in module_targets if target not in matched_module_targets]
                if untraced:
                    raise ValueError(f"Activation checkpointing targets matched no traced operation: {untraced}")

            check_once = language_model.register_forward_hook(check_module_targets_after_first_training_forward)

    get_logger().info(
        f"Applied {ac_config.mode} activation checkpointing to {len(checkpointed_blocks)} layers (freq={ac_config.freq})"
    )


# Int args whose value changes between calls. torch.compile treats an int arg as a constant and recompiles
# whenever it changes, and every other rank waits in collectives until that rank finishes recompiling. Listed
# here, an arg is symbolic from the first compile instead.
DYNAMIC_INT_ARGS = (
    # Longest document in the packed row. FlashAttention uses it to size the attention launch grid.
    "max_seqlen",
    # DeepSeek V4: largest compressed-entry count of any document in the row. Sizes the HCA picks.
    "max_entries_per_doc",
)

# Tensor args, as (name, dim), whose dim changes between calls. Marking the tensor itself does not reach a compiled
# layer: FSDP2's pre-forward hook hands the layer a new view of its input, without the mark. A dynamic source names
# the arg instead, so callers must pass these args by keyword.
DYNAMIC_TENSOR_ARG_DIMS = (
    # DeepSeek V4, GLM5-next: decoder layer input, (batch, seq, hc_mult, hidden). seq follows this rank's row length.
    ("mhc_states", 1),
    # Decoder layer input, (batch, seq, ...), and its rotary (cos, sin), each (batch, seq, rotary_dim), for every model
    # that passes them to its layers by keyword.
    ("hidden_states", 1),
    ("position_embeddings", 1),
    # Qwen3.8: per-layer n-gram embedding, (batch, seq, ngram_dim).
    ("ngram_embedding", 1),
    # DeepSeek V4.1: the collapse gate (batch, seq, hc_mult), the engram rows (batch, seq, engram_dim), and the shared
    # attention state's compressed entries (1, 1, entries, head_dim) and index keys (entries, index_head_dim), whose
    # entry count follows the row length.
    ("pre_mix", 1),
    ("engram_rows", 1),
    ("compressed_kv", 2),
    ("index_k", 0),
    # GLM5-next: PoolLayout tensors, one entry per pool slot or per local query, so they follow the row length too.
    ("pool_start_tokens", 0),
    ("query_tokens", 0),
    ("query_positions", 0),
    ("first_pool", 0),
    ("visible_pools", 0),
    # GLM5-next, Qwen3.5, Qwen3.8 (FlaVarlen fields) and Nemotron-H (by keyword): FLA chunk indices, (chunks, 2), one
    # entry per 64-token chunk of each document of this rank.
    ("chunk_indices", 0),
    # GLM5-next, Qwen3.5, Qwen3.8: FlaVarlen's document boundaries on this rank, (documents + 1,).
    ("local_cu_seqlens", 0),
    # Qwen3.8: each token's document start and end, one entry per token of the full row across CP ranks.
    ("document_starts", 0),
    ("document_ends", 0),
)


def mark_dynamic_args() -> None:
    """Add DYNAMIC_INT_ARGS and DYNAMIC_TENSOR_ARG_DIMS to torch.compiler.config.dynamic_sources, keeping its entries."""
    sources = [source for source in torch.compiler.config.dynamic_sources.split(",") if source]
    patterns = []
    for arg in DYNAMIC_INT_ARGS:
        # Matches the arg passed directly (L['max_seqlen']), through a wrapper's kwargs (L['kwargs']['max_seqlen']),
        # or as an attribute of an arg (L['kwargs']['packed'].compression_layouts[4].max_entries_per_doc).
        patterns.append(rf".*(\['{arg}'\]|\.{arg}$)")
    for arg, dim in DYNAMIC_TENSOR_ARG_DIMS:
        # Matches the arg (L['kwargs']['mhc_states']) or an attribute of an arg (L['kwargs']['pool_layout'].query_tokens).
        # Unanchored, so it also matches the FSDP view's base (L['kwargs']['mhc_states']._base), which is guarded too.
        patterns.append(rf".*(\['{arg}'\]|\.{arg}):{dim}")
    for pattern in patterns:
        if pattern not in sources:
            sources.append(pattern)
    torch.compiler.config.dynamic_sources = ",".join(sources)


def load_lazy_modules() -> None:
    """Finish loading the lazily imported modules in ``sys.modules``.

    FLA reads ``sys.modules`` inside compiled code, so Dynamo wraps the whole dict and checks every module's type.
    That check loads a lazy module (wandb's ``azure.storage.blob``), which grows ``sys.modules`` mid-iteration
    and crashes the trace with "dictionary changed size during iteration".
    """
    for module in list(sys.modules.values()):
        module_type = type(module)
        if (
            issubclass(module_type, types.ModuleType)
            and module_type.__getattribute__ is not types.ModuleType.__getattribute__
        ):
            getattr(module, "__name__", None)


def apply_compile(model: nn.Module, compile_config: CompileConfig):
    torch._dynamo.config.capture_scalar_outputs = True
    # Ops whose output shape depends on input data (DeepEP dispatch) would otherwise graph-break. A graph break
    # inside an activation-checkpointed block makes Dynamo run the whole block eagerly.
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    load_lazy_modules()
    mark_dynamic_args()
    language_model = get_language_model(model)
    for layer in language_model.layers:
        if isinstance(layer, TokenChunkedCheckpointWrapper):
            layer.compile_chunk(fullgraph=compile_config.fullgraph, mode=compile_config.mode)
        else:
            # Doing it in-place avoids mangled fqn which can break checkpoint loading
            layer.compile(fullgraph=compile_config.fullgraph, mode=compile_config.mode)
    get_logger().info(
        f"Compiled {len(language_model.layers)} layers (fullgraph={compile_config.fullgraph}, mode={compile_config.mode})"
    )


def apply_quantization(model: nn.Module, config: TrainerModelConfig) -> None:
    """Swap dense linear modules to the configured low-precision path.

    Routed-expert compute is configured independently by ``model.moe.compute``.
    """
    quant = config.quantization
    if quant is None:
        return

    ignore_modules = quant.ignore_patterns + quant.extra_ignore_patterns
    if isinstance(quant, FP8Config):
        capability = torch.cuda.get_device_capability()
        if capability[0] not in (9, 10):
            raise ValueError(
                f"FP8 blockwise quantization (DeepGEMM) requires SM90 or SM100, but device is SM{capability[0]}{capability[1]}."
            )
        replace_linear_with_fp8_blockwise_linear(model, ignore_modules=ignore_modules)
    elif isinstance(quant, MXFP8Config):
        capability = torch.cuda.get_device_capability()
        if capability[0] < 10:
            raise ValueError(
                f"MXFP8 quantization requires Blackwell (SM100+), but device is SM{capability[0]}{capability[1]}."
            )
        replace_linear_with_mxfp8_linear(model, recipe=quant.recipe, ignore_modules=ignore_modules)


def apply_quantized_all_gather(model: nn.Module, config: TrainerModelConfig, parallel_dims: ParallelDims) -> None:
    """Make FSDP all-gather the quantized weights as their quantized casts where ``quantized_all_gather`` is set
    (`quantized_weights`). Call before ``fully_shard``."""
    logger = get_logger()
    quant = config.quantization
    if isinstance(quant, FP8Config) and quant.quantized_all_gather:
        shard_size = parallel_dims.get_mesh("dp_shard_cp").size()
        # Fused projections leave their source linears in place with no weight
        linears = [
            module for module in model.modules() if type(module) is Float8BlockwiseLinear and module.weight is not None
        ]
        gathered = sum(all_gather_dense_weight_in_fp8(linear, shard_size) for linear in linears)
        logger.info(
            f"FSDP all-gathers {gathered}/{len(linears)} FP8 linear weights in FP8 (the others' rows do not split into "
            f"whole 128-row blocks over {shard_size} FSDP ranks)"
        )
    if isinstance(config.moe.compute, DeepGemmFP8MoEComputeConfig) and config.moe.compute.quantized_all_gather:
        shard_size = parallel_dims.get_mesh("dp_shard_mod_ep" if parallel_dims.ep_enabled else "dp_shard_cp").size()
        experts = [
            module
            for module in model.modules()
            if isinstance(module, GroupedExperts) and isinstance(module.compute, DeepGemmFP8ExpertCompute)
        ]
        for module in experts:
            all_gather_expert_weights_in_fp8(module, shard_size)
        logger.info(f"FSDP all-gathers the weights of {len(experts)} FP8 routed-expert groups in FP8")
    if isinstance(quant, MXFP8Config) and quant.quantized_all_gather:
        shard_size = parallel_dims.get_mesh("dp_shard_cp").size()
        linears = [module for module in model.modules() if type(module) is MXFP8Linear and module.weight is not None]
        gathered = sum(all_gather_linear_weight_in_mxfp8(linear, shard_size) for linear in linears)
        logger.info(
            f"FSDP all-gathers {gathered}/{len(linears)} MXFP8 linear weights in MXFP8 (the others' rows do not split "
            f"into whole 32-row blocks over {shard_size} FSDP ranks)"
        )
    compute = config.moe.compute
    if isinstance(compute, (MXFP8MoEComputeConfig, NVFP4MoEComputeConfig)) and compute.quantized_all_gather:
        from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute
        from prime_rl.trainer.models.layers.nvfp4_weights import all_gather_expert_weights_in_nvfp4

        if isinstance(compute, MXFP8MoEComputeConfig):
            name, compute_cls, wrap = "MXFP8", MXFP8ExpertCompute, all_gather_expert_weights_in_mxfp8
        else:
            name, compute_cls, wrap = "NVFP4", NVFP4ExpertCompute, all_gather_expert_weights_in_nvfp4
        shard_size = parallel_dims.get_mesh("dp_shard_mod_ep" if parallel_dims.ep_enabled else "dp_shard_cp").size()
        experts = [
            module
            for module in model.modules()
            if isinstance(module, GroupedExperts) and isinstance(module.compute, compute_cls)
        ]
        for module in experts:
            wrap(module, shard_size)
        logger.info(f"FSDP all-gathers the weights of {len(experts)} {name} routed-expert groups in {name}")
    if getattr(config.moe.dispatch, "quantized_all_gather", False):
        from prime_rl.trainer.models.layers.llep_mega_moe import LLEPMegaMoEExpertCompute
        from prime_rl.trainer.models.layers.mega_moe import MegaMoEExpertCompute

        shard_size = parallel_dims.get_mesh("dp_shard_mod_ep" if parallel_dims.ep_enabled else "dp_shard_cp").size()
        experts = [
            module
            for module in model.modules()
            if isinstance(module, GroupedExperts)
            and isinstance(module.compute, (MegaMoEExpertCompute, LLEPMegaMoEExpertCompute))
        ]
        for module in experts:
            all_gather_mega_moe_weights_in_mxfp8(module, shard_size)
        logger.info(f"FSDP all-gathers the weights of {len(experts)} MXFP8 Mega MoE expert groups in MXFP8")


def configure_trainable_parameters(model: nn.Module, config: TrainerModelConfig) -> nn.Module | None:
    """Apply LoRA and identify any vision encoder that must remain frozen."""
    frozen_vision_encoder = None
    if config.vlm is not None and config.vlm.freeze_vision_encoder:
        frozen_vision_encoder = get_vision_encoder(model)
    elif config.vlm is None:
        frozen_vision_encoder = get_vision_encoder(model)
        if frozen_vision_encoder is not None:
            get_logger().info("Training a VLM checkpoint on text-only data; freezing the vision encoder")

    if config.lora is not None:
        apply_lora_to_model(model, config.lora)
    return frozen_vision_encoder


def _reset_runtime_moe_buffers(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, MoE) and module.tokens_per_expert.device.type != "meta":
            module.tokens_per_expert.zero_()
            module.routing_confidence_sum.zero_()


def _is_flash_attn_3_available() -> bool:
    if importlib.util.find_spec("flash_attn_interface") is None or not torch.cuda.is_available():
        return False
    try:
        importlib.metadata.distribution("flash-attn-3")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _validate_flash_attn_4_installed() -> None:
    """Validate that flash-attn-cute is installed and not overwritten by flash-attn.

    Both flash-attn and flash-attn-cute ship a `flash_attn.cute` sub-package.
    When both extras are installed, the older stub from flash-attn can shadow the
    real implementation.  We detect this by checking the line count of the interface
    module (the real one is >1000 lines).
    """
    import flash_attn.cute.interface as fa4_interface

    with open(fa4_interface.__file__, "r") as f:
        num_lines = sum(1 for _ in f)

    if num_lines < 1000:
        raise ValueError(
            "flash-attn-cute has probably been overwritten by flash-attn, "
            "run `scripts/fix-flash-attn-cute.sh` to fix this behaviour."
        )


def resolve_auto_attn(config: TrainerModelConfig) -> None:
    """Resolve ``attn='auto'`` to a concrete flash attention implementation based on GPU architecture.

    FA4 on datacenter Blackwell (SM10x/SM11x, e.g. B200, B300), FA3 on Hopper (SM90), FA2
    otherwise. FA4 is built around the tcgen05/TMEM instructions of the SM10x/SM11x families.
    Workstation Blackwell (SM12x, e.g. RTX PRO 6000) lacks them, so it gets FA2.
    """
    if config.attn != "auto":
        return
    major, minor = torch.cuda.get_device_capability()
    if major in (10, 11):
        resolved = "flash_attention_4"
    elif major == 9:
        resolved = "flash_attention_3"
    else:
        resolved = "flash_attention_2"
    logger = get_logger()
    logger.info(f"Auto-resolved attn='auto' to '{resolved}' (SM{major}{minor})")
    config.attn = resolved


def setup_model(
    config: TrainerModelConfig,
    parallel_dims: ParallelDims,
    loading_from_checkpoint_later: bool = False,
) -> nn.Module:
    resolve_auto_attn(config)

    if config.attn == "flash_attention_3" and not _is_flash_attn_3_available():
        raise ValueError(
            "Flash attention 3 is only supported if the flash_attn_3 package is installed. Install with `uv pip install 'flash-attn-3 @ git+https://github.com/Dao-AILab/flash-attention.git@main#subdirectory=hopper' --no-build-isolation`"
        )

    if config.attn == "flash_attention_4":
        _validate_flash_attn_4_installed()

    logger = get_logger()

    # Build on the meta device; weights are materialized after FSDP sharding.
    model = get_model(config, dtype=DTYPE_MAP[config.optimization_dtype])

    if config.fusions.enabled and config.lora is not None:
        logger.warning("Skipping runtime model fusions because LoRA targets the unfused projections")
    elif config.fusions.enabled:
        applied = apply_model_fusions(model, config.fusions.enabled)
        logger.info(f"Applied runtime model fusions: {applied}")

    lm_head_chunk_size: int | None = None
    if isinstance(config.fused_lm_head_token_chunk_size, int):
        lm_head_chunk_size = config.fused_lm_head_token_chunk_size

    inject_prime_lm_head(model, chunk_size=lm_head_chunk_size)

    apply_quantization(model, config)

    frozen_vision_encoder = configure_trainable_parameters(model, config)

    if config.freeze_moe_router:
        freeze_moe_router(model)

    if config.freeze_engram_tables:
        freeze_engram_tables(model)

    # A sparse-attention indexer runs its forward under torch.no_grad(), so it is never
    # trainable. Freeze it so optimizer state stays symmetric across checkpoint save/resume.
    # No-op for models without a sparse indexer.
    freeze_sparse_indexer(model)

    if config.debug.force_balanced_routing:
        apply_force_balanced_routing(model)

    configure_moe_runtime(model, config, parallel_dims)
    configure_ngram_runtime(model, parallel_dims)
    if parallel_dims.ep_enabled:
        # EP replaces params with DTensors that default to requires_grad=True,
        # re-freeze base params that LoRA froze earlier.
        if config.lora is not None:
            freeze_all_except_lora(model)

    if frozen_vision_encoder is not None:
        freeze_vision_encoder(frozen_vision_encoder)

    # FP32 masters, so that the checkpoint's FP32 values survive loading whatever the optimization dtype
    for module in get_fp32_modules(model):
        module.to(torch.float32)

    apply_quantized_all_gather(model, config, parallel_dims)

    # the right order is AC -> Compile -> FSDP
    if config.ac is not None:
        if config.ac.token_chunk_size is not None and parallel_dims.ep not in (1, parallel_dims.cp):
            # Every chunk runs the EP all-to-alls. An EP group wider than CP spans ranks holding different rows,
            # whose chunk counts can differ, so one rank would wait on a collective its peers never start.
            raise ValueError(
                f"model.ac.token_chunk_size requires ep == 1 or ep == cp, got ep={parallel_dims.ep}, cp={parallel_dims.cp}"
            )
        apply_ac(model, config.ac)
    if config.compile is not None:
        apply_compile(model, config.compile)

    setup_fsdp(model, config, parallel_dims)
    link_phased_shards(model)

    if loading_from_checkpoint_later:
        logger.warning(
            "Skipping loading weights. Initializing an empty model on device, loading from checkpoint later."
        )
        device = "cuda"
        model.to_empty(device=device)
        torch.distributed.barrier()
        model.init_buffers_post_meta()
    elif config.init.type == "scratch":
        initialize_from_scratch(model, config.init.seed)
    else:
        load_dcp_from_hf(model, config)

    _reset_runtime_moe_buffers(model)
    return model


def forward(
    model: nn.Module,
    input_ids: Int[Tensor, "batch seq"],
    position_ids: Int[Tensor, "batch seq"],
    *,
    seq_lens: Int[Tensor, "segments"],
    labels: Int[Tensor, "batch seq"] | None = None,
    temperature: Tensor | None = None,
    routed_experts: Int[Tensor, "batch seq layers topk"] | None = None,
    support: TokenSupport | None = None,
    mm_kwargs: dict[str, Tensor] | None = None,
    mm_token_type_ids: Int[Tensor, "batch seq"] | None = None,
    # True when seq_lens holds the full pre-CP-shard document boundaries
    # (kept global because documents can straddle the shard cut).
    seq_lens_are_pre_shard: bool = False,
) -> PrimeLmOutput:
    kwargs = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "labels": labels,
        "temperature": temperature,
        "support": support,
    }

    if mm_kwargs:
        kwargs.update(mm_kwargs)
        if mm_token_type_ids is not None:
            kwargs["mm_token_type_ids"] = mm_token_type_ids

    kwargs["seq_lens"] = seq_lens
    kwargs["seq_lens_are_pre_shard"] = seq_lens_are_pre_shard

    if routed_experts is not None:
        kwargs["routed_experts"] = routed_experts

    return cast_float_and_contiguous(model(**kwargs))
