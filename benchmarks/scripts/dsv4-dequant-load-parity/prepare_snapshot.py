"""Download only the shards a model truncated to its first layers needs, into a local snapshot with a matching index.

uv run python benchmarks/scripts/dsv4-dequant-load-parity/prepare_snapshot.py deepseek-ai/DeepSeek-V4-Flash-0731 5 OUT
"""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

INDEX = "model.safetensors.index.json"
UNLOADED_PREFIXES = ("mtp.", "vision.", "aligner.", "image_")
LAYER_KEY = re.compile(r"layers\.(\d+)\.")


def needed(key: str, num_layers: int) -> bool:
    """Whether a model truncated to `num_layers` layers loads `key`."""
    if match := LAYER_KEY.match(key):
        return int(match.group(1)) < num_layers
    return not key.startswith(UNLOADED_PREFIXES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("num_layers", type=int)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    top_level_files = [
        name for name in list_repo_files(args.repo) if "/" not in name and not name.endswith(".safetensors")
    ]
    for name in top_level_files:
        if name != INDEX:
            (args.out_dir / name).unlink(missing_ok=True)
            (args.out_dir / name).symlink_to(hf_hub_download(args.repo, name))

    index = json.loads(Path(hf_hub_download(args.repo, INDEX)).read_text())
    shards = sorted({shard for key, shard in index["weight_map"].items() if needed(key, args.num_layers)})
    for shard in shards:
        print(f"downloading {shard}", flush=True)
        (args.out_dir / shard).unlink(missing_ok=True)
        (args.out_dir / shard).symlink_to(hf_hub_download(args.repo, shard))

    kept = set(shards)
    index["weight_map"] = {key: shard for key, shard in index["weight_map"].items() if shard in kept}
    (args.out_dir / INDEX).write_text(json.dumps(index, indent=2))
    print(f"{len(shards)} shards, {len(index['weight_map'])} keys in {args.out_dir}")


if __name__ == "__main__":
    main()
