"""Pre-compile every published recipe under `recipes/` into `{deployment, components}` JSON.

Uses the exact same `RLConfig` / `SFTConfig` validation and `dump_components`
serialization that `prime` CLI runs locally, so the platform can launch hosted
recipes via `NormalizedConfig` without calling the deprecated `prime-rl-validator`
service.

Usage:
    uv run --project packages/prime-rl-configs python scripts/export_recipe_components.py
    uv run --project packages/prime-rl-configs python scripts/export_recipe_components.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any, get_args

from prime_rl.configs.base import dump_components
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig

RECIPES_DIR = Path("recipes")
OUTPUT_PATH = RECIPES_DIR / "compiled.json"
GPU_ORDER = ("h200", "b200", "b300", "h100")
DATA_ORDER = ("swe", "math", "tool-use")
SELF_HOSTED_KEYS = frozenset({"slurm", "output_dir"})
ALLOWED_RL_COMPONENTS = ("trainer", "orchestrator", "router", "prefill", "decode")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _ordered(names: list[str], preferred: tuple[str, ...]) -> list[str]:
    rank = {n: i for i, n in enumerate(preferred)}
    return sorted(names, key=lambda n: (rank.get(n, len(preferred)), n))


def _discover_gpu_overlays(folder: Path, mode: str) -> list[str]:
    scoped_dir = folder / "gpu" / mode
    if scoped_dir.is_dir():
        names = [p.stem for p in scoped_dir.glob("*.toml")]
    else:
        flat_dir = folder / "gpu"
        names = [p.stem for p in flat_dir.glob("*.toml")] if flat_dir.is_dir() else []
    return _ordered(names, GPU_ORDER)


def _gpu_path(folder: Path, key: str, mode: str) -> Path:
    scoped = folder / "gpu" / mode / f"{key}.toml"
    return scoped if scoped.is_file() else folder / "gpu" / f"{key}.toml"


def _discover_data_overlays(mode: str) -> list[tuple[str, Path]]:
    data_dir = RECIPES_DIR / "data" / mode
    if not data_dir.is_dir():
        return []
    stems = [p.stem for p in data_dir.glob("*.toml") if p.stem != "fake"]
    return [(s, data_dir / f"{s}.toml") for s in _ordered(stems, DATA_ORDER)]


def _defer_environments(orch: dict[str, Any]) -> dict[str, Any]:
    saved: dict[str, Any] = {}
    train = orch.get("train")
    if isinstance(train, dict) and "source" in train:
        saved["train_source"] = train.pop("source")
    if "eval" in orch:
        saved["eval"] = orch.pop("eval")
    return saved


def _model_class(annotation: Any, attribute: str) -> Any:
    return next(
        (cls for cls in get_args(annotation) or (annotation,) if hasattr(cls, attribute)),
        None,
    )


def _inherit_group_defaults(model: Any, orch: dict[str, Any], saved: dict[str, Any]) -> None:
    from pydantic import TypeAdapter

    jsonable = TypeAdapter(Any).dump_python
    groups = getattr(model.model_fields["orchestrator"].annotation, "model_fields", {})
    for name, key in (("train", "train_source"), ("eval", "eval")):
        if key not in saved or name not in groups:
            continue
        group = _model_class(groups[name].annotation, "inherit_group_defaults")
        if group is None:
            continue
        hook = group.inherit_group_defaults
        if name == "train":
            block = hook({**deepcopy(orch.get("train") or {}), "source": saved[key]})
            saved[key] = jsonable(block["source"], mode="json")
        else:
            saved[key] = jsonable(hook(deepcopy(saved[key])), mode="json")


def _restore_environments(orch: dict[str, Any], saved: dict[str, Any]) -> None:
    if "train_source" in saved:
        orch.setdefault("train", {})["source"] = saved["train_source"]
    if "eval" in saved:
        orch["eval"] = saved["eval"]


def _compile_stack(paths: list[Path], mode: str) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    for path in paths:
        merged = _deep_merge(merged, tomllib.loads(path.read_text()))

    for key in SELF_HOSTED_KEYS:
        merged.pop(key, None)
    # Deterministic hosted output path (hosted_adaptation overwrites to /data/outputs).
    merged["output_dir"] = "/data/outputs"

    if (merged.get("deployment") or {}).get("type") == "multi_node" and "slurm" not in merged:
        merged["slurm"] = {}

    if mode == "sft":
        cfg = SFTConfig.model_validate(merged)
        built = dump_components(cfg)
        components = {"trainer": built["trainer"]}
    else:
        orch_raw = merged.get("orchestrator") or {}
        deferred = _defer_environments(orch_raw)
        cfg = RLConfig.model_validate(merged)
        built = dump_components(cfg)
        components = {k: built[k] for k in ALLOWED_RL_COMPONENTS if k in built}
        if "engine" in built:
            components["inference"] = built["engine"]
        _inherit_group_defaults(RLConfig, orch_raw, deferred)
        if "orchestrator" in components:
            _restore_environments(components["orchestrator"], deferred)

    for comp in components.values():
        if isinstance(comp, dict):
            if "output_dir" in comp:
                comp["output_dir"] = "/data/outputs"
            if isinstance(comp.get("run"), dict):
                comp["run"] = {"dir": "recipe", "name": "recipe"}

    if "router" in components and "inference" not in components:
        return None

    return {
        "mode": mode,
        "deployment": cfg.deployment.model_dump(mode="json"),
        "components": components,
    }


def build_compiled_recipes() -> dict[str, dict[str, Any]]:
    rl_data = _discover_data_overlays("rl")
    sft_data = _discover_data_overlays("sft")
    compiled: dict[str, dict[str, Any]] = {}

    folders = sorted(
        p
        for p in RECIPES_DIR.iterdir()
        if p.is_dir() and p.name != "data" and ((p / "rl.toml").is_file() or (p / "sft.toml").is_file())
    )

    for folder in folders:
        name = folder.name
        rl_toml = folder / "rl.toml"
        sft_toml = folder / "sft.toml"

        if rl_toml.is_file():
            rl_gpus = _discover_gpu_overlays(folder, "rl")
            multi_rl = len(rl_gpus) > 1
            for key in rl_gpus:
                gpu_file = _gpu_path(folder, key, "rl")
                if rl_data:
                    for data_key, data_path in rl_data:
                        variant_id = f"{data_key}-{key}" if multi_rl else data_key
                        if (entry := _compile_stack([rl_toml, gpu_file, data_path], "rl")) is not None:
                            compiled[f"{name}/{variant_id}"] = entry
                else:
                    variant_id = f"rl-{key}" if multi_rl else "rl"
                    if (entry := _compile_stack([rl_toml, gpu_file], "rl")) is not None:
                        compiled[f"{name}/{variant_id}"] = entry

        if sft_toml.is_file():
            raw_sft_gpus = _discover_gpu_overlays(folder, "sft")
            sft_gpus = [
                key
                for key in raw_sft_gpus
                if "not tested as sft" not in _gpu_path(folder, key, "sft").read_text().lower()
            ]
            multi_sft = len(sft_gpus) > 1
            sft_data_path = sft_data[0][1] if sft_data else None
            for key in sft_gpus:
                gpu_file = _gpu_path(folder, key, "sft")
                stack = [sft_toml, gpu_file] + ([sft_data_path] if sft_data_path else [])
                variant_id = f"sft-{key}" if multi_sft else "sft"
                if (entry := _compile_stack(stack, "sft")) is not None:
                    compiled[f"{name}/{variant_id}"] = entry

    return compiled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if recipes/compiled.json is out of date.",
    )
    args = parser.parse_args()

    compiled = build_compiled_recipes()
    rendered = json.dumps(compiled, indent=2, sort_keys=True, allow_nan=False) + "\n"

    if args.check:
        if not OUTPUT_PATH.is_file() or OUTPUT_PATH.read_text() != rendered:
            print(
                f"{OUTPUT_PATH} is out of date. Run: uv run --project packages/prime-rl-configs python scripts/export_recipe_components.py",
                file=sys.stderr,
            )
            return 1
        print(f"{OUTPUT_PATH} is up to date ({len(compiled)} variants).")
        return 0

    OUTPUT_PATH.write_text(rendered)
    print(f"Wrote {OUTPUT_PATH} ({len(compiled)} variants, {len(rendered):,} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
