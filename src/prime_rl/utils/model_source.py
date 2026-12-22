"""Where a model's weights come from: an HF model, or a trainer checkpoint step.

Every checkpoint step holds a ``manifest.json``. A full step holds all of the model's weights. A LoRA step holds only
its adapter, and its manifest names the base the adapter applies to: an HF model or another checkpoint step. A model
source follows these references to the HF model or full step at the root, with the LoRA steps on top of it."""

import functools
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import obstore
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from obstore.exceptions import NotFoundError
from obstore.store import from_url

from prime_rl.configs.blocks.ckpt import is_remote_url, split_remote_step_url
from prime_rl.utils.pathing import has_step_dir_name

STEP_MANIFEST = "manifest.json"
# TODO(0.17.0): remove with the LoRA steps of the previous format, which kept their manifest in adapter/
ADAPTER_MANIFEST = "adapter/manifest.json"


def read_step_file(step_dir: str | Path, name: str) -> bytes | None:
    """The file ``name`` of a checkpoint step directory, local or an object store URL, or None if it has none."""
    if is_remote_url(step_dir):
        parent_url, step = split_remote_step_url(str(step_dir))
        try:
            return bytes(obstore.get(from_url(parent_url), f"step_{step}/{name}").bytes())
        except (FileNotFoundError, NotFoundError):
            return None
    path = Path(step_dir) / name
    return path.read_bytes() if path.is_file() else None


def parse_step_manifest(read: Callable[[str], bytes | None]) -> dict[str, Any] | None:
    """The manifest of a checkpoint step whose files ``read`` returns by name, or None for a step saved before steps
    had one. A LoRA step of the previous format (``adapter/manifest.json``) reads as one of this format, without an
    ``id``, and with ``holds_base`` when its trainer checkpoint holds the base."""
    # TODO(0.17.0): fail on a missing manifest, and drop the None cases in base_identity, resolve_model_source and
    # model_root
    if (raw := read(STEP_MANIFEST)) is not None:
        return json.loads(raw)
    # TODO(0.17.0): remove with the LoRA steps of the previous format
    if (raw := read(ADAPTER_MANIFEST)) is None:
        return None
    previous = json.loads(raw)
    base = previous["base_model"]
    return {
        "id": None,
        "kind": "lora",
        "holds_base": not previous["adapter_only"],
        "step": previous["step"],
        "base": {"type": "hf", "name": base["name"], "files": base["files"]},
        "lora": {key: previous[key] for key in ("rank", "alpha", "target_modules", "dtype", "layout")},
    }


def read_step_manifest(step_dir: str | Path) -> dict[str, Any] | None:
    """The manifest of a checkpoint step directory, as ``parse_step_manifest`` reads it."""
    return parse_step_manifest(lambda name: read_step_file(step_dir, name))


def is_step_name(name: str) -> bool:
    """Whether ``name`` names a checkpoint step rather than an HF model: an object store URL or a missing path named
    like a step (``.../step_<N>``), or a local step directory, which holds ``trainer/``. A local HF model directory
    named like a step, such as a filesystem weight broadcast, is an HF model."""
    if not has_step_dir_name(name):
        return False
    path = Path(name)
    return is_remote_url(name) or not path.exists() or (path / "trainer").is_dir()


def portable_name(name: str) -> str:
    """``name`` as a manifest records it: a local path made absolute, so that a run started elsewhere finds it."""
    return name if is_remote_url(name) or not Path(name).exists() else str(Path(name).resolve())


def _sha256(path: Path) -> str:
    # The HF cache names the blob of a large (LFS) file by its SHA-256, so a cached file needs no hashing
    target = path.resolve()
    if path.is_symlink() and re.fullmatch(r"[0-9a-f]{64}", target.name):
        return target.name
    with target.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def safetensors_paths(save_dir: Path) -> list[Path]:
    """Return safetensors shard paths, respecting ``model.safetensors.index.json`` when present."""
    index_path = save_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return sorted(save_dir.glob("*.safetensors"))
    listed = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    missing = [name for name in listed if not (save_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"{index_path} lists missing safetensors files: {missing}")
    return [save_dir / name for name in listed]


def _hf_model_dir(name: str) -> Path:
    if Path(name).exists():
        return Path(name)
    try:
        return Path(snapshot_download(repo_id=name, repo_type="model", local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo_id=name, repo_type="model"))


@functools.cache
def base_identity(name: str) -> dict[str, Any]:
    """How a LoRA step's manifest identifies its base: a checkpoint step by the ``id`` of its manifest, which a new save
    of the step changes, and an HF model (a Hub id or a local directory) by the SHA-256 of each safetensors file that
    its weights load from, which only a change of the weights changes. Cached, since hashing a local directory reads
    the whole base."""
    if is_step_name(name):
        manifest = read_step_manifest(name)
        return {"type": "step", "name": name, "id": None if manifest is None else manifest["id"]}
    model_dir = _hf_model_dir(name)
    files = {path.relative_to(model_dir).as_posix(): _sha256(path) for path in safetensors_paths(model_dir)}
    return {"type": "hf", "name": name, "files": files}


def check_base(recorded: dict[str, Any], name: str, source: str) -> None:
    """Raise unless ``name`` is the base that ``source`` was trained on, which its manifest records as ``recorded``."""
    # TODO(0.17.0): remove; a previous-format manifest identifies a Hub base by its commit, which is not checked, so
    # only its name is
    if recorded["type"] == "hf" and recorded["files"] is None:
        if recorded["name"] != name:
            raise ValueError(f"{source} was trained on {recorded['name']}, but the base is {name}")
        return
    current = base_identity(name)
    if recorded["type"] != current["type"]:
        kinds = {"step": "the checkpoint step", "hf": "the HF model"}
        raise ValueError(
            f"{source} was trained on {kinds[recorded['type']]} {recorded['name']}, but {name} is "
            f"{kinds[current['type']]}"
        )
    if recorded["type"] == "step" and recorded["id"] != current["id"]:
        raise ValueError(
            f"{source} was trained on the checkpoint step {recorded['name']} with id {recorded['id']}, but {name} has "
            f"id {current['id']}: it is another step, or the step was saved again"
        )
    if recorded["type"] == "hf" and recorded["files"] != current["files"]:
        raise ValueError(
            f"{source} was trained on {recorded['name']}, but the safetensors files of {name} differ from it: it is "
            "another model, or its Hub repository has new weights"
        )


@dataclass(frozen=True)
class LoRAStep:
    """A LoRA checkpoint step whose adapter merges into the weights of its base."""

    step_dir: str
    scaling: float
    """``alpha / rank`` of the adapter."""


@dataclass(frozen=True)
class ModelSource:
    root: str
    """The HF model or full checkpoint step that the weights start from."""
    root_is_step: bool
    adapters: tuple[LoRAStep, ...] = ()
    """The LoRA steps whose adapters merge into the root's weights, innermost first."""


def resolve_model_source(name: str) -> ModelSource:
    """The source of the weights of ``name`` (a configured ``model.name``). It checks that every LoRA step's base is
    still the one the step was trained on."""
    if not is_step_name(name):
        return ModelSource(name, root_is_step=False)
    manifest = read_step_manifest(name)
    if manifest is None or manifest["kind"] == "full":
        return ModelSource(name, root_is_step=True)
    base = manifest["base"]
    check_base(base, base["name"], name)
    source = resolve_model_source(base["name"])
    lora = manifest["lora"]
    return replace(source, adapters=(*source.adapters, LoRAStep(name, lora["alpha"] / lora["rank"])))


def model_root(name: str) -> str:
    """The HF model or full checkpoint step at the root of ``name``'s source, without checking the bases on the way."""
    while is_step_name(name) and (manifest := read_step_manifest(name)) is not None and manifest["kind"] == "lora":
        name = manifest["base"]["name"]
    return name
