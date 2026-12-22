"""Merge multiple LoRA adapters trained on the same base model into a single PEFT adapter.

Reads exported PEFT adapter directories (``adapter_model.safetensors`` + ``adapter_config.json``)
and validates ``prime-rl`` checkpoint manifests when present (both ``adapter/manifest.json`` and
step-level ``manifest.json`` layouts). Supports:
- Standard 2D linear adapters (``LoRALinear``)
- Per-expert 2D MoE adapters (``LoRAGroupedExperts``)
- vLLM 3D stacked MoE adapters (``LoRAGptOssGroupedExperts``, where ``lora_A`` is
  ``(num_experts * r, in)`` and ``lora_B`` is ``(out, r * num_experts)`` with experts fast-varying)

Merge methods:
- ``block_spd`` (default): Conformal determinant-normalized Block-SPD K-FAC normal equations with
  optional update-norm balancing (``--delta-norm-balance``). Without ``--hessians``, reduces to
  weighted averaging scaled by ``--lam`` (optionally norm-balanced).
- ``ties``: Trimmed-sign majority-vote merging.
- ``task_arithmetic``: Weighted sum scaled by ``--lam``.
- ``linear``: Convex weighted average.

Collecting calibration block Hessians for ``--hessians`` (streaming, O(num_blocks * k^2) memory)::

    from pathlib import Path
    import torch
    from tools.merge_adapters import BlockHessianCollector, save_block_hessians

    with BlockHessianCollector(model, target_modules=["q_proj", "o_proj", "down_proj"]) as collector:
        for batch in calibration_batches:
            collector.set_mask(batch.get("attention_mask"))
            with torch.no_grad():
                model(**batch)
    save_block_hessians(collector.finalize(), Path("hessians_env1.safetensors"))
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

MergeMethod = Literal["block_spd", "ties", "task_arithmetic", "linear"]
_PEFT_MODEL_PREFIX = "base_model.model."
_REGEX_METACHARS = frozenset({".", "*", "+", "?", "^", "$", "[", "]", "{", "}", "|", "(", ")", "\\"})


@dataclass(frozen=True)
class LoadedAdapter:
    path: Path
    state_dict: dict[str, Tensor]
    config: dict[str, Any]
    manifest: dict[str, Any] | None
    weight: float = 1.0


def load_adapter_dir(path: Path, *, weight: float = 1.0) -> LoadedAdapter:
    """Load an exported PEFT adapter directory and any adjacent ``prime-rl`` ``manifest.json``."""
    weights_path = path / "adapter_model.safetensors"
    config_path = path / "adapter_config.json"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing {weights_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing {config_path}")

    manifest: dict[str, Any] | None = None
    for candidate in (path / "manifest.json", path.parent / "adapter" / "manifest.json", path.parent / "manifest.json"):
        if candidate.exists():
            manifest = json.loads(candidate.read_text())
            break
    config = json.loads(config_path.read_text())
    state_dict = load_file(str(weights_path), device="cpu")
    return LoadedAdapter(path=path, state_dict=state_dict, config=config, manifest=manifest, weight=weight)


def _manifest_identity(manifest: dict[str, Any], path: Path) -> tuple[Any, Any]:
    """Extract ``(base_identity, layout)`` from either ``adapter/manifest.json`` or step ``manifest.json``."""
    kind = manifest.get("kind")
    if kind is not None and kind != "lora":
        raise ValueError(f"Expected a LoRA adapter manifest for {path}, got kind={kind!r}")
    base = manifest["base"] if "base" in manifest else manifest.get("base_model")
    lora_section = manifest.get("lora")
    layout = lora_section.get("layout") if isinstance(lora_section, dict) else manifest.get("layout")
    return base, layout


def validate_compatible_adapters(adapters: list[LoadedAdapter]) -> dict[str, Any]:
    """Ensure all adapters share the same base model, target modules, key set, and manifest layout."""
    if len(adapters) < 2:
        raise ValueError("Merging requires at least two adapters")

    ref = adapters[0]
    ref_base = ref.config.get("base_model_name_or_path")
    ref_targets = sorted(ref.config.get("target_modules", []))
    ref_keys = set(ref.state_dict.keys())
    ref_manifest_id = _manifest_identity(ref.manifest, ref.path) if ref.manifest is not None else None

    for other in adapters[1:]:
        if other.config.get("base_model_name_or_path") != ref_base:
            raise ValueError(
                f"Base model mismatch: {ref.path} uses {ref_base!r}, "
                f"but {other.path} uses {other.config.get('base_model_name_or_path')!r}"
            )
        if sorted(other.config.get("target_modules", [])) != ref_targets:
            raise ValueError(
                f"Target module mismatch: {ref.path} targets {ref_targets}, "
                f"but {other.path} targets {sorted(other.config.get('target_modules', []))}"
            )
        if set(other.state_dict.keys()) != ref_keys:
            missing = sorted(ref_keys - set(other.state_dict.keys()))
            extra = sorted(set(other.state_dict.keys()) - ref_keys)
            raise ValueError(
                f"Adapter key mismatch between {ref.path} and {other.path}: missing={missing[:3]}, extra={extra[:3]}"
            )
        other_manifest_id = _manifest_identity(other.manifest, other.path) if other.manifest is not None else None
        if ref_manifest_id is not None and other_manifest_id is not None:
            if ref_manifest_id[0] != other_manifest_id[0]:
                raise ValueError(f"Manifest base_model identity mismatch between {ref.path} and {other.path}")
            if ref_manifest_id[1] != other_manifest_id[1]:
                raise ValueError(f"Manifest layout mismatch: {ref_manifest_id[1]!r} vs {other_manifest_id[1]!r}")

    return dict(ref.config)


def _pair_lora_keys(state_dict: dict[str, Tensor]) -> list[tuple[str, str, str]]:
    """Return sorted ``(prefix, lora_A_key, lora_B_key)`` triples."""
    pairs: list[tuple[str, str, str]] = []
    for key in sorted(state_dict):
        if ".lora_A." in key:
            b_key = key.replace(".lora_A.", ".lora_B.")
            prefix = key.split(".lora_A.")[0]
        elif key.endswith("_lora_A"):
            b_key = key[:-7] + "_lora_B"
            prefix = key[:-7]
        elif key.endswith(".lora_A"):
            b_key = key[:-7] + ".lora_B"
            prefix = key[:-7]
        else:
            continue
        if b_key not in state_dict:
            raise KeyError(f"Found {key} without matching {b_key}")
        pairs.append((prefix, key, b_key))
    return pairs


def select_block_size(in_dim: int, *, max_block_size: int = 128) -> int:
    """Return the largest power-of-two ``<= max_block_size`` that evenly divides ``in_dim``."""
    if in_dim <= 0:
        raise ValueError(f"in_dim must be positive, got {in_dim}")
    if max_block_size <= 0:
        raise ValueError(f"max_block_size must be positive, got {max_block_size}")
    k = 1 << (max_block_size.bit_length() - 1)
    while k > 1 and (k > in_dim or in_dim % k != 0):
        k >>= 1
    return k


def compute_block_hessian(
    activations: Tensor,
    *,
    block_size: int | None = None,
    max_block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Estimate block-diagonal input covariance ``(num_blocks, k, k)`` from calibration activations ``(..., in_dim)``."""
    x = (
        activations.detach().to(device="cpu", dtype=torch.float64)
        if activations.device.type == "mps"
        else activations.detach().to(torch.float64)
    )
    x = x.reshape(-1, x.shape[-1])
    n, in_dim = x.shape
    if n == 0:
        raise ValueError("activations must be non-empty")
    k = select_block_size(in_dim, max_block_size=max_block_size) if block_size is None else block_size
    if k <= 0 or in_dim % k != 0:
        raise ValueError(f"in_dim={in_dim} is not divisible by block_size={k}")
    num_blocks = in_dim // k
    xb = x.reshape(n, num_blocks, k)
    cov = torch.einsum("nbi,nbj->bij", xb, xb) / float(n)
    return cov.to(device="cpu", dtype=dtype)


def _matches_module_pattern(name: str, pattern: str) -> bool:
    if any(ch in _REGEX_METACHARS for ch in pattern):
        return re.search(pattern, name) is not None
    return pattern in name.split(".")


def _is_lora_linear_wrapper(module: nn.Module) -> bool:
    base = getattr(module, "base_layer", None)
    return isinstance(base, nn.Linear) and hasattr(module, "lora_A")


class BlockHessianCollector:
    """Streaming forward-pre-hook collector for per-layer block-diagonal input Hessians.

    Accumulates ``X^T X`` in ``float64`` on CPU across calibration batches so peak memory stays
    ``O(num_blocks * k^2)`` per adapted linear layer regardless of calibration token count.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: Iterable[str] | None = None,
        prefixes: Iterable[str] | None = None,
        block_size: int | None = None,
        max_block_size: int = 128,
    ) -> None:
        self._model = model
        self._target_modules = list(target_modules) if target_modules is not None else None
        self._prefixes = set(prefixes) if prefixes is not None else None
        self._block_size = block_size
        self._max_block_size = max_block_size
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._grams: dict[str, Tensor] = {}
        self._counts: dict[str, int] = {}
        self._mask: Tensor | None = None

    def set_mask(self, mask: Tensor | None) -> None:
        """Set an optional boolean/binary token mask ``(B, S)`` or ``(T,)`` for the next forward pass."""
        self._mask = mask

    def _should_hook(self, name: str, module: nn.Module, wrapped_prefixes: list[str]) -> bool:
        if any(name.startswith(f"{p}.") for p in wrapped_prefixes):
            return False
        if _is_lora_linear_wrapper(module):
            wrapped_prefixes.append(name)
        elif not isinstance(module, nn.Linear):
            return False

        if self._prefixes is not None:
            bare = name.removeprefix(_PEFT_MODEL_PREFIX)
            return name in self._prefixes or bare in self._prefixes or f"{_PEFT_MODEL_PREFIX}{bare}" in self._prefixes
        if self._target_modules is not None:
            return any(_matches_module_pattern(name, pat) for pat in self._target_modules)
        return True

    def _make_hook(self, name: str):
        def _hook(_module: nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], Tensor):
                return
            x = args[0].detach()
            if self._mask is not None:
                m = self._mask.bool()
                if x.ndim >= 2 and tuple(m.shape) == tuple(x.shape[:-1]):
                    x = x[m.to(device=x.device)]
                elif x.ndim == 2 and m.numel() == x.shape[0]:
                    x = x[m.reshape(-1).to(device=x.device)]
                else:
                    raise ValueError(
                        f"Mask shape {tuple(m.shape)} is incompatible with activation shape {tuple(x.shape)} at {name}"
                    )
            x2d = x.reshape(-1, x.shape[-1])
            n, in_dim = x2d.shape
            if n == 0:
                return
            k = (
                select_block_size(in_dim, max_block_size=self._max_block_size)
                if self._block_size is None
                else self._block_size
            )
            if k <= 0 or in_dim % k != 0:
                raise ValueError(f"Layer {name}: in_dim={in_dim} is not divisible by block_size={k}")
            num_blocks = in_dim // k
            if x2d.device.type == "mps":
                xb = x2d.to(device="cpu", dtype=torch.float64).reshape(n, num_blocks, k)
            else:
                xb = x2d.to(torch.float64).reshape(n, num_blocks, k)
            gram = torch.einsum("nbi,nbj->bij", xb, xb).to(device="cpu", dtype=torch.float64)
            if name not in self._grams:
                self._grams[name] = gram
                self._counts[name] = n
            else:
                self._grams[name] = self._grams[name] + gram
                self._counts[name] += n

        return _hook

    def __enter__(self) -> BlockHessianCollector:
        wrapped_prefixes: list[str] = []
        for name, module in self._model.named_modules():
            if not name:
                continue
            if self._should_hook(name, module, wrapped_prefixes):
                self._handles.append(module.register_forward_pre_hook(self._make_hook(name)))
        if not self._handles:
            raise ValueError("BlockHessianCollector matched zero target linear modules on the model")
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._mask = None

    def finalize(self, *, dtype: torch.dtype = torch.bfloat16) -> dict[str, Tensor]:
        """Return normalized per-layer block Hessians ``(num_blocks, k, k)`` cast to ``dtype``."""
        if not self._grams:
            raise RuntimeError("No activations were recorded; run at least one forward pass before finalize()")
        return {
            name: (gram / float(self._counts[name])).to(device="cpu", dtype=dtype).contiguous()
            for name, gram in self._grams.items()
        }


def save_block_hessians(hessians: dict[str, Tensor], path: Path) -> None:
    """Save collected block Hessians to a safetensors file compatible with ``--hessians``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().to(device="cpu").contiguous() for k, v in hessians.items()},
        str(path),
        metadata={"format": "pt"},
    )


def _lookup_hessian(hessian_map: dict[str, Tensor], prefix: str) -> Tensor | None:
    if prefix in hessian_map:
        return hessian_map[prefix]
    if prefix.startswith(_PEFT_MODEL_PREFIX):
        bare = prefix.removeprefix(_PEFT_MODEL_PREFIX)
        if bare in hessian_map:
            return hessian_map[bare]
    else:
        prefixed = f"{_PEFT_MODEL_PREFIX}{prefix}"
        if prefixed in hessian_map:
            return hessian_map[prefixed]
    return None


def _sanitize_block_hessian(
    H: Tensor,
    *,
    rel_cond_floor: float = 1e-4,
    eps: float = 1e-8,
) -> Tensor:
    """Symmetrize and enforce positive-definiteness with a scale-adaptive eigenvalue floor."""
    if not torch.isfinite(H).all():
        raise ValueError("Block Hessian contains non-finite values (NaN or Inf)")
    H_f64 = 0.5 * (H.to(torch.float64) + H.to(torch.float64).transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(H_f64)
    lam_max = evals[..., -1:].clamp(min=eps)
    floor = (rel_cond_floor * lam_max).clamp(min=eps)
    clamped = torch.maximum(evals, floor)
    return (evecs * clamped.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def _conformal_sl_normalize(H: Tensor, *, eps: float = 1e-12) -> Tensor:
    """Normalize a layer's block Hessian ``(B, k, k)`` by its per-task geometric-mean determinant.

    Preserves inter-block relative curvature across the layer while guaranteeing exact invariance
    to scalar rollout-count / loss-scale multiplication (``H -> c * H``).
    """
    k = H.shape[-1]
    sign, logabsdet = torch.linalg.slogdet(H)
    if torch.any(sign <= 0):
        H = _sanitize_block_hessian(H)
        _, logabsdet = torch.linalg.slogdet(H)
    scale = torch.exp(-logabsdet.mean() / float(k)).clamp(min=eps)
    return H * scale


def merge_deltas_block_spd(
    deltas: list[Tensor],
    *,
    weights: list[float] | None = None,
    block_hessians: list[Tensor] | None = None,
    lam: float = 1.0,
    delta_norm_balance: bool = False,
    rel_cond_floor: float = 1e-4,
) -> Tensor:
    """Merge 2D weight deltas ``[out, in]`` via conformal ``SL_+`` Block-SPD normal equations."""
    m = len(deltas)
    if m == 0:
        raise ValueError("deltas must be non-empty")
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"lam must be finite and > 0, got {lam}")

    w = [1.0 / m] * m if weights is None else list(weights)
    if any(not math.isfinite(wi) or wi < 0.0 for wi in w) or sum(w) <= 0.0:
        raise ValueError("weights must be finite, non-negative, and sum to > 0")
    w_sum = sum(w)
    w = [wi / w_sum for wi in w]

    d_list = [d.to(torch.float64) for d in deltas]
    if delta_norm_balance and m > 1:
        norms = torch.tensor([float(torch.linalg.norm(d)) for d in d_list], dtype=torch.float64)
        nz = norms[norms > 1e-12]
        if nz.numel() > 0:
            target_norm = float(torch.exp(torch.log(nz).mean()).item())
            d_list = [d * (target_norm / float(n)) if float(n) > 1e-12 else d for d, n in zip(d_list, norms)]

    out_dim, in_dim = d_list[0].shape
    if block_hessians is None:
        merged = sum(wi * di for wi, di in zip(w, d_list))
        return (lam * merged).to(deltas[0].dtype)

    if len(block_hessians) != m:
        raise ValueError(f"Expected {m} block_hessians, got {len(block_hessians)}")

    H_norm = [
        _conformal_sl_normalize(_sanitize_block_hessian(H, rel_cond_floor=rel_cond_floor)) for H in block_hessians
    ]
    n_blocks, k, k2 = H_norm[0].shape
    if k != k2 or n_blocks * k != in_dim:
        raise ValueError(f"Block Hessian shape {tuple(H_norm[0].shape)} does not tile in_dim={in_dim}")

    H_sum = torch.zeros((n_blocks, k, k), dtype=torch.float64)
    rhs = torch.zeros((n_blocks, k, out_dim), dtype=torch.float64)
    for wi, Hi, di in zip(w, H_norm, d_list):
        di_blk = di.reshape(out_dim, n_blocks, k).permute(1, 2, 0).contiguous()
        H_sum = H_sum + wi * Hi
        rhs = rhs + wi * torch.bmm(Hi, di_blk)

    sol = torch.linalg.solve(H_sum, rhs)
    merged = sol.permute(2, 0, 1).reshape(out_dim, in_dim)
    return (lam * merged).to(deltas[0].dtype)


def merge_deltas_ties(
    deltas: list[Tensor],
    *,
    weights: list[float] | None = None,
    density: float = 0.5,
    lam: float = 1.0,
) -> Tensor:
    """TIES merging (trim small magnitudes, elect majority sign, disjoint mean)."""
    if not math.isfinite(density) or density <= 0.0 or density > 1.0:
        raise ValueError(f"ties density must be in (0, 1], got {density}")
    m = len(deltas)
    w = [1.0 / m] * m if weights is None else list(weights)
    w_sum = sum(w)
    w = [wi / w_sum for wi in w]

    trimmed: list[Tensor] = []
    for d in deltas:
        d64 = d.to(torch.float64)
        if density < 1.0:
            k = max(1, int(round(density * d64.numel())))
            thresh = torch.topk(d64.abs().reshape(-1), k).values[-1]
            d64 = torch.where(d64.abs() >= thresh, d64, torch.zeros_like(d64))
        trimmed.append(d64)

    stacked = torch.stack(trimmed, dim=0)
    w_t = torch.tensor(w, dtype=torch.float64).view(m, *([1] * (stacked.ndim - 1)))
    elected_sign = torch.sign((stacked * w_t).sum(dim=0))
    agree = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    num = (stacked * w_t * agree).sum(dim=0)
    den = (w_t * agree).sum(dim=0).clamp(min=1e-12)
    merged = torch.where(agree.any(dim=0), num / den, torch.zeros_like(num))
    return (lam * merged).to(deltas[0].dtype)


def refactorize_lora_2d(delta: Tensor, *, rank: int, alpha: float) -> tuple[Tensor, Tensor]:
    """Factorize a merged 2D delta ``[out, in]`` into balanced ``(lora_A [r, in], lora_B [out, r])``."""
    scaling = float(alpha) / float(rank)
    target = delta.to(torch.float64) / scaling
    U, S, Vh = torch.linalg.svd(target, full_matrices=False)
    r = min(rank, S.numel())
    sqrt_s = torch.sqrt(S[:r].clamp(min=0.0))
    lora_B = torch.zeros((delta.shape[0], rank), dtype=torch.float64)
    lora_A = torch.zeros((rank, delta.shape[1]), dtype=torch.float64)
    lora_B[:, :r] = U[:, :r] * sqrt_s.unsqueeze(0)
    lora_A[:r, :] = sqrt_s.unsqueeze(1) * Vh[:r, :]
    return lora_A.to(delta.dtype), lora_B.to(delta.dtype)


def _unpack_vllm_3d_moe(lora_a: Tensor, lora_b: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Unpack ``LoRAGptOssGroupedExperts`` vLLM 3D stacked tensors into ``([E, r, in], [E, out, r])``.

    Matches ``LoRAGptOssGroupedExperts.adapter_state_dict``:
    - ``lora_A``: ``(E * r, in)`` -> ``(E, r, in)``
    - ``lora_B``: ``(out, r * E)`` -> ``(out, r, E)`` -> ``(E, out, r)`` (experts fast-varying)
    """
    num_experts = lora_a.shape[0] // rank
    a_3d = lora_a.reshape(num_experts, rank, lora_a.shape[1])
    b_3d = lora_b.reshape(lora_b.shape[0], rank, num_experts).permute(2, 0, 1).contiguous()
    return a_3d, b_3d


def _pack_vllm_3d_moe(a_3d: Tensor, b_3d: Tensor) -> tuple[Tensor, Tensor]:
    """Pack ``([E, r, in], [E, out, r])`` back into vLLM 3D stacked MoE layout."""
    lora_a = a_3d.reshape(-1, a_3d.shape[-1]).contiguous()
    lora_b = b_3d.permute(1, 2, 0).contiguous().reshape(b_3d.shape[1], -1)
    return lora_a, lora_b


def _dispatch_merge_2d(
    deltas: list[Tensor],
    *,
    method: MergeMethod,
    weights: list[float],
    block_hessians: list[Tensor] | None,
    lam: float,
    delta_norm_balance: bool,
    ties_density: float,
    rel_cond_floor: float,
) -> Tensor:
    if method == "block_spd":
        return merge_deltas_block_spd(
            deltas,
            weights=weights,
            block_hessians=block_hessians,
            lam=lam,
            delta_norm_balance=delta_norm_balance,
            rel_cond_floor=rel_cond_floor,
        )
    if method == "ties":
        return merge_deltas_ties(deltas, weights=weights, density=ties_density, lam=lam)
    if method == "task_arithmetic":
        w_sum = sum(weights)
        norm_w = [wi / w_sum for wi in weights]
        merged = sum(wi * d.to(torch.float64) for wi, d in zip(norm_w, deltas))
        return (lam * merged).to(deltas[0].dtype)
    if method == "linear":
        w_sum = sum(weights)
        norm_w = [wi / w_sum for wi in weights]
        merged = sum(wi * d.to(torch.float64) for wi, d in zip(norm_w, deltas))
        return merged.to(deltas[0].dtype)
    raise ValueError(f"Unknown merge method: {method!r}")


def merge_adapters(
    adapters: list[LoadedAdapter],
    *,
    method: MergeMethod = "block_spd",
    rank: int | None = None,
    alpha: float | None = None,
    lam: float = 1.0,
    delta_norm_balance: bool = False,
    ties_density: float = 0.5,
    hessians: list[dict[str, Tensor]] | None = None,
    rel_cond_floor: float = 1e-4,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Merge multiple LoRA adapters into a single PEFT state dict and config."""
    out_config = validate_compatible_adapters(adapters)
    out_rank = int(rank if rank is not None else out_config["r"])
    out_alpha = float(alpha if alpha is not None else out_config["lora_alpha"])
    if out_rank <= 0:
        raise ValueError(f"rank must be positive, got {out_rank}")
    if not math.isfinite(out_alpha) or out_alpha <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {out_alpha}")
    if hessians is not None and len(hessians) != len(adapters):
        raise ValueError(f"Expected {len(adapters)} Hessian maps, got {len(hessians)}")
    out_config["r"] = out_rank
    out_config["lora_alpha"] = out_alpha

    weights = [a.weight for a in adapters]
    ref_pairs = _pair_lora_keys(adapters[0].state_dict)
    merged_state: dict[str, Tensor] = {}
    matched_hessian_layers = 0

    for prefix, a_key, b_key in ref_pairs:
        a0 = adapters[0].state_dict[a_key]
        b0 = adapters[0].state_dict[b_key]
        r0 = int(adapters[0].config["r"])

        # Detect vLLM 3D stacked MoE format (LoRAGptOssGroupedExperts): A is (E*r, in), B is (out, r*E)
        is_vllm_3d_moe = a0.ndim == 2 and a0.shape[0] > r0 and a0.shape[0] % r0 == 0 and b0.shape[1] == a0.shape[0]
        is_raw_3d_moe = a0.ndim == 3

        resolved_h = [_lookup_hessian(h, prefix) for h in hessians] if hessians is not None else None
        has_layer_h = resolved_h is not None and all(h is not None for h in resolved_h)
        if has_layer_h:
            matched_hessian_layers += 1

        if not is_vllm_3d_moe and not is_raw_3d_moe:
            deltas = []
            for a in adapters:
                scale_i = float(a.config["lora_alpha"]) / float(a.config["r"])
                A_i = a.state_dict[a_key].to(torch.float64)
                B_i = a.state_dict[b_key].to(torch.float64)
                deltas.append((scale_i * (B_i @ A_i)).to(a0.dtype))

            layer_h = [h for h in resolved_h if h is not None] if has_layer_h and resolved_h is not None else None
            merged_delta = _dispatch_merge_2d(
                deltas,
                method=method,
                weights=weights,
                block_hessians=layer_h,
                lam=lam,
                delta_norm_balance=delta_norm_balance,
                ties_density=ties_density,
                rel_cond_floor=rel_cond_floor,
            )
            new_A, new_B = refactorize_lora_2d(merged_delta, rank=out_rank, alpha=out_alpha)
            merged_state[a_key] = new_A.contiguous()
            merged_state[b_key] = new_B.contiguous()
        else:
            unpacked = []
            for a in adapters:
                r_i = int(a.config["r"])
                if is_vllm_3d_moe:
                    a_3d, b_3d = _unpack_vllm_3d_moe(a.state_dict[a_key], a.state_dict[b_key], r_i)
                else:
                    a_3d, b_3d = a.state_dict[a_key], a.state_dict[b_key]
                unpacked.append((a_3d, b_3d, float(a.config["lora_alpha"]) / float(r_i)))

            num_experts = unpacked[0][0].shape[0]
            in_dim = unpacked[0][0].shape[2]
            out_dim = unpacked[0][1].shape[1]
            out_a_3d = torch.empty((num_experts, out_rank, in_dim), dtype=a0.dtype)
            out_b_3d = torch.empty((num_experts, out_dim, out_rank), dtype=a0.dtype)

            for e in range(num_experts):
                deltas = [
                    (scale_i * (b_3d[e].to(torch.float64) @ a_3d[e].to(torch.float64))).to(a0.dtype)
                    for a_3d, b_3d, scale_i in unpacked
                ]
                layer_h = (
                    [h[e] for h in resolved_h if h is not None] if has_layer_h and resolved_h is not None else None
                )
                merged_delta = _dispatch_merge_2d(
                    deltas,
                    method=method,
                    weights=weights,
                    block_hessians=layer_h,
                    lam=lam,
                    delta_norm_balance=delta_norm_balance,
                    ties_density=ties_density,
                    rel_cond_floor=rel_cond_floor,
                )
                ae, be = refactorize_lora_2d(merged_delta, rank=out_rank, alpha=out_alpha)
                out_a_3d[e] = ae
                out_b_3d[e] = be

            if is_vllm_3d_moe:
                packed_a, packed_b = _pack_vllm_3d_moe(out_a_3d, out_b_3d)
                merged_state[a_key] = packed_a
                merged_state[b_key] = packed_b
            else:
                merged_state[a_key] = out_a_3d.contiguous()
                merged_state[b_key] = out_b_3d.contiguous()

    if hessians is not None and ref_pairs and matched_hessian_layers == 0:
        sample_prefix = ref_pairs[0][0]
        sample_keys = sorted(hessians[0].keys())[:3]
        raise ValueError(
            f"No adapter module prefixes matched keys in --hessians "
            f"(expected e.g. {sample_prefix!r}, found {sample_keys!r})"
        )

    return merged_state, out_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple PEFT / prime-rl LoRA adapters.")
    parser.add_argument("adapters", nargs="+", type=Path, help="Input adapter directories.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output merged adapter directory.")
    parser.add_argument(
        "--method",
        choices=("block_spd", "ties", "task_arithmetic", "linear"),
        default="block_spd",
        help="Merging algorithm (default: block_spd).",
    )
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Per-adapter scalar weights.")
    parser.add_argument(
        "--hessians",
        nargs="+",
        type=Path,
        default=None,
        help="Optional per-adapter safetensors block Hessians keyed by module prefix.",
    )
    parser.add_argument("--rank", type=int, default=None, help="Output LoRA rank (defaults to first adapter's rank).")
    parser.add_argument(
        "--alpha", type=float, default=None, help="Output LoRA alpha (defaults to first adapter's alpha)."
    )
    parser.add_argument("--lam", type=float, default=1.0, help="Post-merge step multiplier (default: 1.0).")
    parser.add_argument(
        "--delta-norm-balance",
        action="store_true",
        help="Rescale each adapter delta to the group geometric-mean Frobenius norm before block_spd solving.",
    )
    parser.add_argument("--ties-density", type=float, default=0.5, help="Top-k density for TIES merging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    weights = args.weights if args.weights is not None else [1.0] * len(args.adapters)
    if len(weights) != len(args.adapters):
        raise ValueError("--weights length must match number of adapters")
    loaded = [load_adapter_dir(p, weight=w) for p, w in zip(args.adapters, weights)]
    loaded_h = [load_file(str(p), device="cpu") for p in args.hessians] if args.hessians is not None else None
    merged_state, out_config = merge_adapters(
        loaded,
        method=args.method,
        rank=args.rank,
        alpha=args.alpha,
        lam=args.lam,
        delta_norm_balance=args.delta_norm_balance,
        ties_density=args.ties_density,
        hessians=loaded_h,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in merged_state.items()},
        str(args.output / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    (args.output / "adapter_config.json").write_text(json.dumps(out_config, indent=2) + "\n")


if __name__ == "__main__":
    main()
