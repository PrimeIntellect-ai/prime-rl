"""Build a vLLM-loadable DeepSeek-V4 DSpark draft directory for a DeepSeek-V4-Flash target.

Reads the draft head (`mtp.*`) from DeepSeek's DSpark checkpoint (deepseek-ai/DeepSeek-V4-Flash-DSpark), dequantizes
its fp8 / MXFP4 weights to bf16, and writes them next to a config.json that is the target's config plus the `dspark_*`
fields. vLLM loads such a directory as `DSparkDraftModel` when the speculative model path contains "dspark"; the
draft aliases the target's embedding and LM head, so only `mtp.*` is written.

    uv run python tools/specdecode_dspark_init.py <dspark checkpoint dir> <target dir> <out dir (name contains dspark)>
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from prime_rl.trainer.models.dequantize import dequantize_weight

DSPARK_KEYS = ("dspark_block_size", "dspark_noise_token_id", "dspark_target_layer_ids", "dspark_markov_rank")


def draft_config(source_config: dict, target_config: dict, num_stages: int) -> dict:
    config = dict(target_config)
    config.update({key: source_config[key] for key in DSPARK_KEYS})
    config["n_mtp_layers"] = num_stages
    return config


def load_draft_tensors(src: Path) -> dict[str, torch.Tensor]:
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    raw = {}
    for shard in sorted({file for name, file in weight_map.items() if name.startswith("mtp.")}):
        with safe_open(src / shard, framework="pt") as f:
            raw.update({name: f.get_tensor(name) for name in f.keys() if name.startswith("mtp.")})
    tensors = {}
    for name, tensor in raw.items():
        if name.endswith(".scale"):
            continue
        scale = raw.get(name.removesuffix(".weight") + ".scale")
        tensors[name] = tensor if scale is None else dequantize_weight(tensor, scale)
    return tensors


def save_sharded(tensors: dict[str, torch.Tensor], out: Path, shard_bytes: int = 5 << 30) -> None:
    shards, current, size = [], {}, 0
    for name in sorted(tensors):
        nbytes = tensors[name].numel() * tensors[name].element_size()
        if current and size + nbytes > shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name] = tensors[name].contiguous()
        size += nbytes
    shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards):
        filename = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, out / filename, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, filename))
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, help="DeepSeek DSpark checkpoint dir (config.json, index, mtp shards)")
    parser.add_argument("target", type=Path, help="target model dir whose config.json the draft extends")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert "dspark" in args.out.name.lower(), "vLLM selects the DSpark drafter by 'dspark' in the model path"

    tensors = load_draft_tensors(args.src)
    num_stages = 1 + max(int(name.split(".")[1]) for name in tensors)
    config = draft_config(
        json.loads((args.src / "config.json").read_text()),
        json.loads((args.target / "config.json").read_text()),
        num_stages,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    save_sharded(tensors, args.out)
    dtypes = sorted({str(t.dtype) for t in tensors.values()})
    print(f"{len(tensors)} tensors, {num_stages} stages, dtypes {dtypes} -> {args.out}")


if __name__ == "__main__":
    main()
