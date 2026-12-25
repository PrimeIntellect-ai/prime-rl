"""Stitch Kimi-K3's MoonViT-V2 vision tower onto a text model, with a fresh projector.

The output is an HF directory that the trainer loads as a ``stitched_vlm``: the text model's shards and tokenizer
as they are, K3's ``vision_tower.*`` weights renamed to ``model.visual.*``, and a seeded projector
(``model.multi_modal_projector.*``) whose output starts at the scale of the text model's token embeddings.

Usage (from the prime-rl repo):
    uv run python tools/stitch_vlm.py <text_model> <kimi_k3> <output_dir> [--projector-hidden-size 4096]

``<text_model>`` and ``<kimi_k3>`` are local directories or HF repos; from K3 only the config, the preprocessor
config, the index and the shards holding the vision tower are read (about 0.9 GB).
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from prime_rl.trainer.models.moonvit import MoonViTConfig
from prime_rl.trainer.models.stitched_vlm import StitchedVLMConfig
from prime_rl.trainer.models.stitched_vlm.modeling_stitched_vlm import VisionProjector

K3_PREFIX = "vision_tower."
VISION_SHARD = "model-vision.safetensors"
# The parts of K3's vision_config that MoonViT implements, with the only values it supports.
K3_FIXED = {
    "norm_type": "rmsnorm",
    "mlp_type": "mlp2",
    "activation_func": "gelu_pytorch_tanh",
    "attn_bias": False,
    "linear_bias": False,
    "patch_embed_proj_bias": False,
    "pos_emb_type": "divided_fixed",
    "pos_emb_interpolation_mode": "bilinear",
    "merge_type": "sd2_tpool",
}


def resolve(name: str, allow_patterns: list[str] | None = None) -> Path:
    path = Path(name)
    return path if path.is_dir() else Path(snapshot_download(name, allow_patterns=allow_patterns))


def k3_vision_config(k3_dir: Path) -> MoonViTConfig:
    vision = json.loads((k3_dir / "config.json").read_text())["vision_config"]
    media = json.loads((k3_dir / "preprocessor_config.json").read_text())["media_proc_cfg"]
    unsupported = {key: vision.get(key) for key, value in K3_FIXED.items() if vision.get(key) != value}
    if unsupported or vision["init_pos_emb_height"] != vision["init_pos_emb_width"]:
        raise ValueError(f"K3 vision config differs from what MoonViT implements: {unsupported}")
    merge = vision["merge_kernel_size"]
    if merge[0] != merge[1] or media["merge_kernel_size"] != merge[0] or media["patch_size"] != vision["patch_size"]:
        raise ValueError(f"Unsupported merge or patch setup: {merge}, {media}")
    return MoonViTConfig(
        hidden_size=vision["vt_hidden_size"],
        intermediate_size=vision["vt_intermediate_size"],
        num_hidden_layers=vision["vt_num_hidden_layers"],
        num_attention_heads=vision["vt_num_attention_heads"],
        head_dim=vision["qkv_hidden_size"] // vision["vt_num_attention_heads"],
        patch_size=vision["patch_size"],
        merge_kernel_size=merge[0],
        pos_emb_size=vision["init_pos_emb_height"],
        max_patches=media["in_patch_limit"],
        max_patches_per_side=media["patch_limit_on_one_side"],
    )


# A text model that is itself a VLM keeps its language model under this prefix, beside its own vision tower.
NATIVE_VLM_PREFIX = "model.language_model."


def text_key(key: str, native_vlm: bool) -> str | None:
    """The stitched checkpoint's name of a text checkpoint key: the language model's keys as a text model has them,
    None for the keys a native VLM's own vision tower (and multi-token-prediction head) take."""
    if not native_vlm:
        return key
    if key.startswith(NATIVE_VLM_PREFIX):
        return "model." + key.removeprefix(NATIVE_VLM_PREFIX)
    return key if key.startswith("lm_head.") else None


def text_weight_map(text_dir: Path) -> dict[str, str]:
    index = text_dir / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(text_dir / "model.safetensors", "pt") as f:
        return {key: "model.safetensors" for key in f.keys()}


def embedding_rms(text_dir: Path, weight_map: dict[str, str], key: str) -> float:
    """Median per-dimension RMS of the token embedding rows."""
    with safe_open(text_dir / weight_map[key], "pt") as f:
        embeddings = f.get_tensor(key).float()
    return (embeddings.norm(dim=-1) / embeddings.shape[1] ** 0.5).median().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text_model")
    parser.add_argument("kimi_k3")
    parser.add_argument("output_dir")
    parser.add_argument("--projector-hidden-size", type=int, default=4096)
    parser.add_argument("--max-patches", type=int, default=None, help="Image budget in patches (default: K3's)")
    parser.add_argument("--image-token", default="<|image_pad|>")
    parser.add_argument("--image-start-token", default="<|vision_start|>")
    parser.add_argument("--image-end-token", default="<|vision_end|>")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    text_dir = resolve(args.text_model)
    k3_dir = resolve(args.kimi_k3, ["config.json", "preprocessor_config.json", "model.safetensors.index.json"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)

    vision_config = k3_vision_config(k3_dir)
    if args.max_patches is not None:
        vision_config.max_patches = args.max_patches
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(text_dir)
    token_ids = [
        tokenizer.convert_tokens_to_ids(t) for t in (args.image_token, args.image_start_token, args.image_end_token)
    ]
    if tokenizer.unk_token_id in token_ids or len(set(token_ids)) != 3:
        raise ValueError(f"The image tokens must be three distinct tokens of the text model's vocabulary: {token_ids}")
    text_config = json.loads((text_dir / "config.json").read_text())
    # A VLM's language model alone: its own vision tower is replaced by K3's.
    native_vlm = "text_config" in text_config and "vision_config" in text_config
    if native_vlm:
        text_config = {
            **text_config["text_config"],
            "tie_word_embeddings": text_config.get("tie_word_embeddings", False),
        }
    config = StitchedVLMConfig(
        text_config=text_config,
        vision_config=vision_config,
        projector_hidden_size=args.projector_hidden_size,
        image_token_id=token_ids[0],
        image_start_token_id=token_ids[1],
        image_end_token_id=token_ids[2],
        architectures=["StitchedVLM"],
    )

    # K3's tower, renamed.
    k3_map = json.loads((k3_dir / "model.safetensors.index.json").read_text())["weight_map"]
    k3_shards = sorted({shard for key, shard in k3_map.items() if key.startswith(K3_PREFIX)})
    k3_dir = resolve(args.kimi_k3, k3_shards) if not Path(args.kimi_k3).is_dir() else k3_dir
    tensors = {}
    for shard in k3_shards:
        with safe_open(k3_dir / shard, "pt") as f:
            for key in f.keys():
                if key.startswith(K3_PREFIX):
                    tensors["model.visual." + key.removeprefix(K3_PREFIX)] = f.get_tensor(key)

    # A fresh projector, its output at the scale of the token embeddings.
    weight_map = text_weight_map(text_dir)
    torch.manual_seed(args.seed)
    projector = VisionProjector(config)
    embed_key = (NATIVE_VLM_PREFIX if native_vlm else "model.") + "embed_tokens.weight"
    projector.reset_parameters(embedding_rms(text_dir, weight_map, embed_key))
    for name, param in projector.state_dict().items():
        tensors[f"model.multi_modal_projector.{name}"] = param.contiguous()
    save_file(tensors, out / VISION_SHARD, metadata={"format": "pt"})

    if native_vlm:
        # Rewrite the shards with the language model's keys only.
        text_map = {}
        for shard in sorted(set(weight_map.values())):
            with safe_open(text_dir / shard, "pt") as f:
                kept = {text_key(key, True): f.get_tensor(key) for key in f.keys() if text_key(key, True)}
            if kept:
                save_file(kept, out / shard, metadata={"format": "pt"})
                text_map.update(dict.fromkeys(kept, shard))
        weight_map = text_map
    else:
        for shard in sorted(set(weight_map.values())):
            shutil.copy(text_dir / shard, out / shard)
    weight_map.update(dict.fromkeys(tensors, VISION_SHARD))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    for path in text_dir.iterdir():
        if (
            path.is_file()
            and path.suffix != ".safetensors"
            and path.name not in ("config.json", "model.safetensors.index.json")
            # A native VLM's own image and video processors do not apply to K3's tower.
            and not (native_vlm and path.name.endswith("preprocessor_config.json"))
        ):
            shutil.copy(path, out / path.name)
    # A stitched_vlm maps to no tokenizer class, so name the one the text model resolves to: its tokenizer_config.json
    # may name an older class (Qwen3.5/3.6 name Qwen2Tokenizer, whose pre-tokenizer splits combining marks).
    tokenizer_config = out / "tokenizer_config.json"
    if tokenizer_config.exists():
        values = json.loads(tokenizer_config.read_text())
        values["tokenizer_class"] = type(tokenizer).__name__
        tokenizer_config.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n")
    config.save_pretrained(out)
    print(f"Stitched {args.text_model} + K3 MoonViT-V2 ({len(tensors)} vision tensors) into {out}")


if __name__ == "__main__":
    main()
