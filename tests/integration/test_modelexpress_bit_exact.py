"""Compare every MX install with a fresh vLLM load of the same checkpoint."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, PretrainedConfig, ProcessorMixin
from transformers.models.pixtral import (
    PixtralImageProcessor,
    PixtralProcessor,
    PixtralVisionConfig,
    PixtralVisionModel,
)

from prime_rl.utils.weights import convert_state_dict_to_hf
from tests.unit.train.models.test_vllm_parity import (
    CASES,
    ENGINE_ARGS,
    TOKENIZER,
    Case,
    build_trainer_model,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a trainer GPU and an inference GPU"),
]

TOOL = Path(__file__).parents[2] / "tools" / "check_weight_update_bit_exact.py"
TIMEOUT = 4800

# The engine cold-loads the checkpoint, so the parity test's dummy load and tokenizer-free engine do not apply
ENGINE = {key: value for key, value in ENGINE_ARGS.items() if key not in ("load_format", "skip_tokenizer_init")}
# vLLM checks that a cold load fills every parameter, including the alignment padding of these models' fused linears
# (Inkling 2's attention projection, Qwen3.8 Flash Next's hyper-connection projections), which no checkpoint holds, and
# DeepSeek-V4.1's image tokens, which its text-only checkpoint lacks
UNCHECKED_COLD_LOAD = {"inkling2", "inkling2_loop", "qwen3_8_flash_next", "deepseek_v41"}
# Tensors that vLLM keeps in fp32 and the trainer rounds to bf16, on load (Inkling 2) or on the wire (Nemotron-H): the
# checkpoint holds bf16 values, so that it equals the trainer's weights
BF16_VALUES = {
    **dict.fromkeys(("inkling2", "inkling2_loop"), r"attn_res\.|middle_cycle_cross_pass_"),
    "nemotron_h": r"mixer\.(A_log|D)$",
}

# Checkpoint tensors that the trainer never changes nor sends: the engine keeps the ones it loaded
FROZEN = {
    "deepseek_v41": r"\.engram\.embed\.|^(vision|aligner|image_)|\.bias_vl$",
    "nemotron4": r"^model\.(vision_tower|multi_modal_projector|video_patch_conv)\.",
}

# These expectations belong to the fixtures, so changing a production dtype declaration cannot
# also change the oracle. Unlisted tensors travel in BF16.
ROUTER_BIAS = r"mlp\.router\.selection_bias$"
WIRE_FP32 = {
    **dict.fromkeys(("afmoe", "glm4_moe", "glm_moe_dsa", "laguna", "minimax_m2"), ROUTER_BIAS),
    **dict.fromkeys(("qwen3_5", "qwen3_5_moe"), r"linear_attn\.A_log$"),
    "deepseek_v4": r"attn_hc|ffn_hc|hc_head|sinks|position_bias|selection_bias|norm",
    "deepseek_v41": r"attn_hc|ffn_hc|sinks|selection_bias",
    "glm5_next": rf"hc\.(fn|base|scale)$|self_attn\.decay\.(A_log|dt_bias)$|{ROUTER_BIAS}",
    "inkling2": rf"attn_res\.|middle_cycle_cross_pass_|{ROUTER_BIAS}",
    "nemotron4": rf"mixer\.decay\.(A_log|dt_bias)$|{ROUTER_BIAS}",
    "nemotron_h": ROUTER_BIAS,
}
# Variants of a model, on other kernels or with another layer pattern, send the same tensors
WIRE_FP32.update(
    {
        "inkling2_loop": WIRE_FP32["inkling2"],
        "glm_moe_dsa-bf16_kv": WIRE_FP32["glm_moe_dsa"],
        "glm5_next-bf16_kv": WIRE_FP32["glm5_next"],
        "nemotron4-sparse": WIRE_FP32["nemotron4"],
    }
)

# Four trainer GPUs to four inference GPUs: the trainer's fields, the engine's arguments. MX plans a transfer from both
# layouts, so each pair splits, joins or replicates the tensors differently.
DENSE_LAYOUTS = {
    "fsdp4-tp4": ({}, {"tensor_parallel_size": 4}),
    "fsdp4-dp4": ({}, {"data_parallel_size": 4}),
    "hsdp2-tp2_dp2": ({"dp_replicate": 2}, {"tensor_parallel_size": 2, "data_parallel_size": 2}),
}
MOE_LAYOUTS = {
    "fsdp4-tp4": ({"ep": 1}, {"tensor_parallel_size": 4}),
    "ep4-dp4_ep": ({"ep": 4}, {"data_parallel_size": 4, "enable_expert_parallel": True}),
    "ep2-tp2_dp2_ep": (
        {"ep": 2},
        {"tensor_parallel_size": 2, "data_parallel_size": 2, "enable_expert_parallel": True},
    ),
    "hsdp2_ep2-tp4_ep": (
        {"dp_replicate": 2, "ep": 2},
        {"tensor_parallel_size": 4, "enable_expert_parallel": True},
    ),
    "ep4-dp4_ep-quantized": (
        {"ep": 4},
        {"data_parallel_size": 4, "enable_expert_parallel": True, "quantization": "online"},
    ),
}
# vLLM cannot split these tiny configs over four ranks: some layers have only two heads
MAX_TP2 = {
    "glm5_next",
    "gpt_oss",
    "inkling2",
    "inkling2_loop",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_8_flash_next",
    "nemotron_h",
}
# Not weights: buffers that forward passes write sparse attention indices and n-gram lookups to, and kernel pointers
SCRATCH = r"\.(topk_indices_buffer|topk_indices|valid_counts|workspace|_prefetch_ids|_prefetch_buffer|staged_rows)$"
# vLLM 0.35 serves this model with tensor parallelism wrongly even without an update: compiled engines return logprobs
# that are not finite, and eager ones answer the same request differently. Its tensors are still compared.
UNSTABLE_TP_FORWARD = {"minimax_m2"}
# vLLM 0.35 cannot start this model compiled with tensor parallelism on Blackwell: its fused all-reduce and RMS norm
# requires a norm weight, which this model lacks
# With two tensor-parallel ranks, Mamba's input projection in this tiny config of Nemotron-H is 644 wide. PyTorch may pad
# it to a multiple of 8 if a benchmark says so, and then vLLM's next compiled graph fails on the stride
EAGER_TP = {"muse_glimmer", "nemotron_h"}
# vLLM 0.35 serves the MXFP8 experts of these models with Marlin on Blackwell, whose kernels fail to load there with
# CUDA 13.0 ("PTX was compiled with an unsupported toolchain")
NO_MXFP8 = {"gpt_oss", "inkling2", "inkling2_loop"}
# vLLM takes quantized experts of this model only from a quantized checkpoint
NO_ONLINE_QUANTIZATION = {"nemotron4"}


# The trainer cannot merge adapters into these models
NO_LORA: set[str] = set()
MERGED_LORA = {"lora": {"rank": 8, "alpha": 16, "merge_for_inference": True}}
STAGING = ["--staging-buffer-bytes", str(256 * 2**20), "--staging-buffers-count", "2"]


def on_sm100() -> bool:
    return torch.cuda.get_device_capability()[0] == 10


def serveable_config(config: PretrainedConfig) -> PretrainedConfig:
    """The case's config, with what this GPU's kernels require."""
    config = copy.deepcopy(config)
    if on_sm100() and config.architectures[0] == "DeepseekV4ForCausalLM":
        # The SM100 sparse decode kernel takes index_topk in multiples of 64
        config.index_topk = -(-config.index_topk // 64) * 64
    if on_sm100() and config.architectures[0] == "DeepseekV41ForCausalLM":
        # FlashInfer's sparse attention kernel fixes the window
        config.text_config.sliding_window = 128
    return config


def engine_args(case: Case, config: PretrainedConfig) -> dict:
    engine = {**ENGINE, **case.engine}
    if on_sm100() and config.architectures[0] == "GlmMoeDsaForCausalLM" and config.qk_nope_head_dim not in (128, 192):
        # vLLM serves GLM-5 with an fp8 KV cache on SM100, which only FlashInfer's sparse MLA kernel takes, and only at
        # the production head dims
        engine.setdefault("kv_cache_dtype", "bfloat16")
    if on_sm100() and case.name == "deepseek_v41":
        # vLLM's default there, FlashMLA's mega attention with an NVFP4 KV cache, only takes quantized weights
        engine["attention_backend"] = "FLASHINFER_MLA_SPARSE_DSV41"
        engine["kv_cache_dtype"] = "bfloat16"
    if case.name in UNCHECKED_COLD_LOAD:
        engine["model_loader_extra_config"] = {"enable_weights_track": False}
    return engine


def write_checkpoint(
    case: Case, config: PretrainedConfig, model_dir: Path, processor: ProcessorMixin | None = None
) -> None:
    """Write the reference input with fixture-defined wire precision."""
    config.save_pretrained(model_dir)
    # Before the model, which DeepSeek-V4.1 builds with a map of the tokenizer's ids
    (processor or AutoTokenizer.from_pretrained(TOKENIZER)).save_pretrained(model_dir)
    model = build_trainer_model(model_dir, case)
    keep_fp32 = re.compile(WIRE_FP32.get(case.name, r"(?!)")).search
    parameters = {
        name: tensor.detach().to(torch.float32 if keep_fp32(name) else torch.bfloat16)
        for name, tensor in model.named_parameters(remove_duplicate=False)
        if tensor.is_floating_point()
    }
    state_dict = convert_state_dict_to_hf(
        model, {name: parameters.get(name, tensor) for name, tensor in model.state_dict().items()}
    )
    if case.serve_format is not None:
        state_dict = case.serve_format(state_dict)
    state_dict = {name: tensor.contiguous().cpu() for name, tensor in state_dict.items()}
    for name, tensor in state_dict.items():
        if case.name in BF16_VALUES and re.search(BF16_VALUES[case.name], name):
            state_dict[name] = tensor.bfloat16().float()
    save_file(state_dict, model_dir / "model.safetensors", metadata={"format": "pt"})
    del model, state_dict
    torch.cuda.empty_cache()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_modelexpress_update_is_bit_exact(case: Case, tmp_path: Path):
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}])


@pytest.mark.parametrize("case", [case for case in CASES if case.name not in NO_LORA], ids=lambda case: case.name)
def test_modelexpress_merged_lora_update_is_bit_exact(case: Case, tmp_path: Path):
    """Every version has other adapters on the same base weights. The cold loads read the merged weights as the
    filesystem transport writes them."""
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}], model_override=MERGED_LORA)


def with_vision_tower(case: Case) -> Case:
    """DeepSeek-V4.1 as its recipe serves it, with the vision weights of the published checkpoint."""
    config = copy.deepcopy(case.config)
    width, inner, merge = 64, 128, 3
    config.vision_config = {
        "num_hidden_layers": 1,
        "hidden_size": width,
        "num_attention_heads": 4,
        "intermediate_size": inner,
        "patch_size": 14,
        "downsample_ratio": merge,
    }
    hidden = config.text_config.hidden_size
    shapes = {
        "vision.patch_embed.proj.weight": (width, 3 * 14**2),
        "vision.patch_embed.proj.bias": (width,),
        "vision.blocks.0.norm1.weight": (width,),
        "vision.blocks.0.attn.wqkv.weight": (3 * width, width),
        "vision.blocks.0.attn.wqkv.bias": (3 * width,),
        "vision.blocks.0.attn.wo.weight": (width, width),
        "vision.blocks.0.attn.wo.bias": (width,),
        "vision.blocks.0.norm2.weight": (width,),
        "vision.blocks.0.mlp.w1.weight": (2 * inner, width),
        "vision.blocks.0.mlp.w2.weight": (width, inner),
        "vision.norm.weight": (width,),
        "aligner.w1.weight": (hidden, width * merge**2),
        "aligner.w1.bias": (hidden,),
        "aligner.w2.weight": (hidden, hidden),
        "aligner.w2.bias": (hidden,),
        **{f"image_{name}": (hidden,) for name in ("start", "end", "newline")},
    }

    def serve_format(state_dict: dict) -> dict:
        state_dict = case.serve_format(state_dict)
        gates = [name for name in state_dict if name.endswith(".gate.bias")]
        assert gates
        vision = shapes | {f"{name}_vl": tuple(state_dict[name].shape) for name in gates}
        generator = torch.Generator().manual_seed(0)
        for name, shape in vision.items():
            is_fp32 = name.startswith("image_") or name.endswith("bias_vl")
            state_dict[name] = torch.randn(shape, generator=generator).to(torch.float32 if is_fp32 else torch.bfloat16)
        return state_dict

    engine = {"limit_mm_per_prompt": {"image": 1}, "skip_mm_profiling": True}
    return replace(case, config=config, engine=engine, serve_format=serve_format)


def test_modelexpress_update_keeps_the_vision_weights(tmp_path: Path):
    """The trainer drops the vision weights of DeepSeek-V4.1, so no update has them."""
    case = with_vision_tower(next(case for case in CASES if case.name == "deepseek_v41"))
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}])


def nemotron4_with_vision_tower() -> tuple[Case, ProcessorMixin]:
    """Nemotron Shortcut served with images and videos, and the processor that vLLM then needs."""
    case = next(case for case in CASES if case.name == "nemotron4")
    config = copy.deepcopy(case.config)
    vision_config = PixtralVisionConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4, patch_size=14, image_size=56
    )
    config.vision_config = vision_config.to_dict()
    config.video_temporal_patch_size = 2
    width, hidden, merge = vision_config.hidden_size, config.text_config.hidden_size, config.spatial_merge_size
    shapes = {
        **{
            f"vision_tower.{name}": tensor.shape
            for name, tensor in PixtralVisionModel(vision_config).state_dict().items()
        },
        "video_patch_conv.weight": (width, 2 * 3, 14, 14),
        "multi_modal_projector.norm.weight": (width,),
        "multi_modal_projector.patch_merger.merging_layer.weight": (width, width * merge**2),
        "multi_modal_projector.linear_1.weight": (hidden, width),
        "multi_modal_projector.linear_2.weight": (hidden, hidden),
    }

    def serve_format(state_dict: dict) -> dict:
        generator = torch.Generator().manual_seed(0)
        vision = {f"model.{name}": torch.randn(shape, generator=generator).bfloat16() for name, shape in shapes.items()}
        return state_dict | vision

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    image_token = tokenizer.convert_ids_to_tokens(config.image_token_id)
    processor = PixtralProcessor(
        PixtralImageProcessor(patch_size=14, size={"longest_edge": 56}),
        tokenizer,
        patch_size=14,
        spatial_merge_size=merge,
        image_token=image_token,
        image_break_token=image_token,
        image_end_token=image_token,
    )
    engine = {"limit_mm_per_prompt": {"image": 1, "video": 1}, "skip_mm_profiling": True}
    return replace(case, config=config, engine=engine, serve_format=serve_format), processor


def test_modelexpress_update_keeps_the_vision_weights_of_nemotron4(tmp_path: Path):
    """The trainer has no vision tower, so an engine that serves one keeps the weights it loaded."""
    case, processor = nemotron4_with_vision_tower()
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}], processor=processor)


def test_modelexpress_update_is_bit_exact_from_a_restarted_trainer(tmp_path: Path):
    """The trainer dies between announcing a version and publishing it. Another one takes over and offers the version
    again, to engines that have planned their updates from the first one's shards."""
    case = next(case for case in CASES if case.name == "qwen3_moe")
    args = [*STAGING, "--forward", "--trainer-dies-at", "2"]
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}], extra_args=args)


SPARSE_CASES = ["llama", "qwen3_moe", "glm_moe_dsa", "deepseek_v4", "deepseek_v41"]


@pytest.mark.parametrize("name", SPARSE_CASES)
def test_sparse_update_is_bit_exact_after_every_optimizer_step(name: str, tmp_path: Path):
    """The engine reads only what each step changed, and must hold what a cold load of the trained weights gives."""
    case = next(case for case in CASES if case.name == name)
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}], extra_args=["--sparse", "--forward"])


ONLINE_FP8 = "mxfp8" if on_sm100() else "fp8_per_block"
QUANTIZED = {
    "qwen3_moe": {"quantization": "online", "quantization_config": {"moe": ONLINE_FP8}},
    "llama": {"quantization": ONLINE_FP8},
    # Its linear layers have biases, which stay in bf16
    "glm4_moe": {"quantization": ONLINE_FP8},
}


@pytest.mark.parametrize("name", QUANTIZED)
def test_sparse_update_of_a_quantized_engine_is_bit_exact(name: str, tmp_path: Path, monkeypatch):
    """On Hopper with DeepGEMM, as in the recipes. The layouts below use other kernels."""
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM_E8M0", "0")
    case = next(case for case in CASES if case.name == name)
    engines = [{"gpus": "1", "vllm": QUANTIZED[name], "config": {"use_deep_gemm": not on_sm100()}}]
    run_check(case, tmp_path, trainer_gpus="0", engines=engines, extra_args=["--sparse"])


@pytest.mark.skipif(torch.cuda.device_count() < 3, reason="needs one trainer GPU and two inference GPUs")
def test_an_engine_that_restarted_catches_up_from_the_log_of_sparse_updates(tmp_path: Path):
    case = next(case for case in CASES if case.name == "qwen3_moe")
    engines = [{"gpus": "1"}, {"gpus": "2"}]
    run_check(case, tmp_path, trainer_gpus="0", engines=engines, extra_args=["--sparse", "--engine-restarts-at", "2"])


def test_sparse_update_is_bit_exact_from_a_restarted_trainer(tmp_path: Path):
    """The new trainer does not know what the engine holds, so the engine reads all weights once, and then changes."""
    case = next(case for case in CASES if case.name == "qwen3_moe")
    args = ["--sparse", "--forward", "--trainer-dies-at", "2"]
    run_check(case, tmp_path, trainer_gpus="0", engines=[{"gpus": "1"}], extra_args=args)


TP2, DP2 = {"tensor_parallel_size": 2}, {"data_parallel_size": 2}
EP = {"enable_expert_parallel": True}
# Two engines in a layout take the updates of the same run
SPARSE_LAYOUTS = {
    "llama-fsdp4-tp4": ({}, [{"tensor_parallel_size": 4}]),
    "llama-hsdp2-tp2_dp2": ({"dp_replicate": 2}, [TP2 | DP2]),
    "llama-cp2-tp2-dp2": ({"cp": 2}, [TP2, DP2]),
    "qwen3_moe-ep2-tp2_dp2_ep": ({"ep": 2}, [TP2 | DP2 | EP]),
    "qwen3_moe-cp2_ep4-tp2_ep-dp2_ep": ({"cp": 2, "ep": 4}, [TP2 | EP, DP2 | EP]),
    "glm_moe_dsa-hsdp2_ep2-tp4_ep": ({"dp_replicate": 2, "ep": 2}, [{"tensor_parallel_size": 4} | EP]),
    "deepseek_v4-cp2_ep2-dp4_ep": ({"cp": 2, "ep": 2}, [{"data_parallel_size": 4} | EP]),
    # Their checkpoints fuse experts, or their loaders compute weights
    "deepseek_v4-ep2-tp4_ep": ({"ep": 2}, [{"tensor_parallel_size": 4} | EP]),
    "qwen3_5_moe-ep4-tp2-tp2_ep": ({"ep": 4}, [TP2, TP2 | EP]),
    "gpt_oss-ep2-tp2-dp2_ep": ({"ep": 2}, [TP2, DP2 | EP]),
    "inkling2-ep4-tp2-tp2_ep": ({"ep": 4}, [TP2, TP2 | EP]),
    "nemotron_h-ep2-tp2-tp2_ep": ({"ep": 2}, [TP2, TP2 | EP]),
    # In the engines' own format
    "qwen3_moe-ep4-dp4_ep_quantized": ({"ep": 4}, [{"data_parallel_size": 4} | EP | QUANTIZED["qwen3_moe"]]),
    "qwen3_moe-ep2-dp2_ep-dp2_ep_quantized": ({"ep": 2}, [DP2 | EP, DP2 | EP | QUANTIZED["qwen3_moe"]]),
    # Each trainer rank has 64 rows of a matrix, half a block of the FP8 weights that share a scale
    "llama-fsdp4-dp2-dp2_quantized": ({}, [DP2, DP2 | QUANTIZED["llama"]]),
}


def sparse_layout_params():
    """The layouts above, and every architecture from four trainer GPUs to a data parallel engine."""
    for layout, (model, engines) in SPARSE_LAYOUTS.items():
        case = next(case for case in CASES if case.name == layout.partition("-")[0])
        yield pytest.param(case, model, engines, id=layout)
    for case in CASES:
        # Variants of a case without a dash
        if "-" in case.name:
            continue
        is_moe = any("expert" in key and value for key, value in case.config.get_text_config().to_dict().items())
        layout = "ep4-dp4_ep" if is_moe else "fsdp4-dp4"
        model, engine = (MOE_LAYOUTS if is_moe else DENSE_LAYOUTS)[layout]
        yield pytest.param(case, model, [engine], id=f"{case.name}-{layout}")


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs four trainer GPUs and four inference GPUs")
@pytest.mark.parametrize(("case", "model", "engines"), sparse_layout_params())
def test_sparse_update_is_bit_exact_across_layouts(case: Case, model: dict, engines: list[dict], tmp_path: Path):
    gpus = ["4,5,6,7"] if len(engines) == 1 else ["4,5", "6,7"]
    engines = [
        {"enforce_eager": case.name in EAGER_TP and engine.get("tensor_parallel_size", 1) > 1, **engine}
        for engine in engines
    ]
    run_check(
        case,
        tmp_path,
        trainer_gpus="0,1,2,3",
        engines=[{"gpus": x, "vllm": engine} for x, engine in zip(gpus, engines)],
        model_override=model,
        extra_args=["--sparse", "--forward"],
    )


def layout_params():
    for case in CASES:
        is_moe = any("expert" in key and value for key, value in case.config.get_text_config().to_dict().items())
        for layout, (model, engine) in (MOE_LAYOUTS if is_moe else DENSE_LAYOUTS).items():
            if "moe_backend" in case.engine.get("kernel_config", {}) and engine.get("quantization"):
                continue  # The backend these cases force has no MXFP8 kernels
            if case.name.split("-")[0] in NO_ONLINE_QUANTIZATION and engine.get("quantization"):
                continue
            if case.name.split("-")[0] in MAX_TP2 and engine.get("tensor_parallel_size") == 4:
                layout = layout.replace("tp4", "tp2_dp2")
                engine = {**engine, "tensor_parallel_size": 2, "data_parallel_size": 2}
            yield pytest.param(case, model, engine, id=f"{case.name}-{layout}")


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs four trainer GPUs and four inference GPUs")
@pytest.mark.parametrize(("case", "model", "engine"), layout_params())
def test_modelexpress_update_is_bit_exact_across_layouts(case: Case, model: dict, engine: dict, tmp_path: Path):
    """Bounded staging and compiled engines, as in production, and a forward pass after every update."""
    if engine.get("quantization") == "online":
        if on_sm100() and case.name in NO_MXFP8:
            pytest.skip("vLLM cannot load this model's MXFP8 experts")
        engine = {**engine, "quantization_config": {"moe": "mxfp8" if on_sm100() else "fp8_per_block"}}
    has_tp = engine.get("tensor_parallel_size", 1) > 1
    run_check(
        case,
        tmp_path,
        trainer_gpus="0,1,2,3",
        engines=[{"gpus": "4,5,6,7", "vllm": {"enforce_eager": has_tp and case.name in EAGER_TP, **engine}}],
        model_override=model,
        extra_args=STAGING + ([] if has_tp and case.name in UNSTABLE_TP_FORWARD else ["--forward"]),
    )


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs four trainer GPUs and four inference GPUs")
@pytest.mark.parametrize("name", ["llama", "qwen3_moe", "gpt_oss"])
def test_modelexpress_merged_lora_update_is_bit_exact_across_layouts(name: str, tmp_path: Path):
    is_moe = name != "llama"
    run_check(
        next(case for case in CASES if case.name == name),
        tmp_path,
        trainer_gpus="0,1,2,3",
        engines=[
            {
                "gpus": "4,5,6,7",
                "vllm": {
                    "enforce_eager": False,
                    "tensor_parallel_size": 2,
                    "data_parallel_size": 2,
                    **({"enable_expert_parallel": True} if is_moe else {}),
                },
            }
        ],
        model_override={**MERGED_LORA, **({"ep": 2} if is_moe else {})},
        extra_args=[*STAGING, "--forward"],
    )


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs four trainer GPUs and four inference GPUs")
@pytest.mark.parametrize("name", ["llama", "qwen3_moe"])
def test_modelexpress_update_is_bit_exact_from_a_restarted_trainer_across_layouts(name: str, tmp_path: Path):
    is_moe = name != "llama"
    engine = {"enforce_eager": False, "tensor_parallel_size": 2, "data_parallel_size": 2}
    run_check(
        next(case for case in CASES if case.name == name),
        tmp_path,
        trainer_gpus="0,1,2,3",
        engines=[{"gpus": "4,5,6,7", "vllm": {**engine, **({"enable_expert_parallel": True} if is_moe else {})}}],
        model_override={"ep": 2} if is_moe else {},
        extra_args=[*STAGING, "--forward", "--trainer-dies-at", "2"],
    )


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs four trainer GPUs and four inference GPUs")
@pytest.mark.parametrize(
    ("name", "update"),
    [
        *((name, "full") for name in ("llama", "qwen3_moe", "deepseek_v4", "glm_moe_dsa")),
        *((name, "sparse") for name in ("llama", "qwen3_moe", "deepseek_v4", "deepseek_v41", "glm_moe_dsa")),
    ],
)
def test_modelexpress_update_is_bit_exact_on_prefill_and_decode(name: str, update: str, tmp_path: Path):
    """One update installs into a prefill and a decode engine with different layouts and NIXL connectors."""
    is_moe = name != "llama"
    prefill = {"enforce_eager": False, "tensor_parallel_size": 2}
    decode = {"enforce_eager": False, "data_parallel_size": 2}
    if is_moe:
        decode["enable_expert_parallel"] = True
    run_check(
        next(case for case in CASES if case.name == name),
        tmp_path,
        trainer_gpus="0,1,2,3",
        engines=[
            {"gpus": "4,5", "role": "prefill", "vllm": prefill, "config": {"pd_kv_transfer": {}}},
            {"gpus": "6,7", "role": "decode", "vllm": decode, "config": {"pd_kv_transfer": {}}},
        ],
        model_override={"ep": 2} if is_moe else {},
        extra_args=[*(["--sparse"] if update == "sparse" else STAGING), "--forward"],
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs two trainer GPUs and two inference GPUs")
def test_modelexpress_update_is_bit_exact_with_a_shared_host_table(tmp_path: Path):
    """The replicas map one n-gram table in CPU memory. The first one writes it in place, for all of them."""
    run_check(
        next(case for case in CASES if case.name == "qwen3_8_flash_next"),
        tmp_path,
        trainer_gpus="0,1",
        engines=[
            {
                "gpus": "2,3",
                "vllm": {
                    "enforce_eager": False,
                    "data_parallel_size": 2,
                    "engram_config": {"cpu_offload": True, "dp_shared_memory": True},
                },
            }
        ],
        extra_args=[*STAGING, "--forward"],
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4 or not on_sm100(), reason="needs four Blackwell GPUs")
def test_modelexpress_distributed_quantized_update_is_bit_exact(tmp_path: Path, monkeypatch):
    case = next(case for case in CASES if case.name == "deepseek_v4")
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM_E8M0", "0")
    run_check(
        case,
        tmp_path,
        trainer_gpus="0,1",
        engines=[
            {
                "gpus": "2,3",
                "vllm": {
                    "enforce_eager": False,
                    "data_parallel_size": 2,
                    "enable_expert_parallel": True,
                    "quantization": "mxfp8",
                    "quantization_config": {"ignore": ["*.wo_a", "*.indexer.*"]},
                    "kv_cache_dtype": "fp8",
                    "block_size": 256,
                },
            }
        ],
        model_override={"ep": 2},
        extra_args=[*STAGING, "--forward"],
    )


def run_check(
    case: Case,
    tmp_path: Path,
    *,
    trainer_gpus: str,
    engines: list[dict],
    model_override: dict | None = None,
    extra_args: list[str] | None = None,
    processor: ProcessorMixin | None = None,
):
    """``engines``: the checker's ``--engine`` values. Their ``vllm`` arguments extend the case's."""
    if case.needs_sm100 is not None and not on_sm100():
        pytest.skip(case.needs_sm100)
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    config = serveable_config(case.config)
    if on_sm100() and case.name == "deepseek_v41":
        # The trainer does not model the NVFP4 KV cache that vLLM serves V4.1 with on SM100
        case = replace(case, model={**case.model, "kv_precision": "bf16"})
    # As in its recipe: at this model's size, vLLM's fallback for DeepGEMM's hyper-connection kernel does not run
    use_deep_gemm = case.name == "deepseek_v41"
    engines = [
        {
            **engine,
            "vllm": {**engine_args(case, config), **engine.get("vllm", {})},
            "config": {"use_deep_gemm": use_deep_gemm, **engine.get("config", {})},
        }
        for engine in engines
    ]
    write_checkpoint(case, config, model_dir, processor)
    command = [
        sys.executable,
        TOOL.as_posix(),
        model_dir.as_posix(),
        run_dir.as_posix(),
        *(f"--engine={json.dumps(engine)}" for engine in engines),
        "--parallel-cold-loads",
        "--frozen",
        FROZEN.get(case.name, r"(?!)"),
        "--model",
        json.dumps({**case.model, **(model_override or {})}),
        "--trainer-gpus",
        trainer_gpus,
        "--ignore",
        SCRATCH,
        "--wire-fp32",
        WIRE_FP32.get(case.name, r"(?!)"),
        "--bf16-values",
        BF16_VALUES.get(case.name, r"(?!)"),
        *(extra_args or []),
    ]
    result = subprocess.run(command, env=os.environ, capture_output=True, text=True, timeout=TIMEOUT)
    report_path = run_dir / "report.json"
    assert report_path.exists(), f"No report (exit code {result.returncode}):\n{result.stdout[-5000:]}"
    report = json.loads(report_path.read_text())
    if report["failures"] and "PYTEST_OUTPUT_DIR" in os.environ:
        # CI uploads the logs in this folder
        shutil.copytree(run_dir / "logs", Path(os.environ["PYTEST_OUTPUT_DIR"], tmp_path.name), dirs_exist_ok=True)
    assert not report["failures"], "\n".join(report["failures"])
    assert result.returncode == 0, result.stdout[-5000:]
