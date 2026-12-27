"""Runtime introspection of vLLM v1 KV-cache groups, layer views, and physical layouts.

Designed around Inkling 2 Mini's 3-group Hybrid Memory Allocator (HMA) architecture:
  - full_attn:  full-attention KV layers (across loop passes)
  - swa_attn:   sliding-window attention KV layers (across loop passes)
  - sconv:      InklingConvState short-conv sliding-window caches (4 streams packed per head)

All indexing is derived directly from live vLLM objects (`kv_cache_config`,
`static_forward_context`, `layer.kv_cache`, and `layer._split_kv_cache` when present),
never hardcoded to a single checkpoint's layer count or layout permutation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

LayerKind = Literal["full_attn", "swa_attn", "sconv", "other"]


@dataclass
class LayerCacheInfo:
    """Metadata and live tensor reference for one logical KV-cache layer."""

    layer_name: str
    group_id: int
    kind: LayerKind
    layer_id: int | None
    pass_idx: int
    block_size: int
    num_kv_heads: int
    head_size: int
    sliding_window: int | None
    dtype: str
    tensor_shape: tuple[int, ...]
    tensor_strides: tuple[int, ...]
    # Axis indices within the raw bound tensor (or split K/V tensors):
    # For standard vLLM v1 FlashAttention/Inkling2:
    #   If raw tensor has shape [2, num_blocks, block_size, num_kv_heads, head_dim]
    #   or [num_blocks, block_size, num_kv_heads, 2*head_dim] or [num_blocks, num_kv_heads, block_size, 2*head_dim],
    #   we store the exact discovered view helpers on the layer.
    has_split_kv: bool
    k_shape: tuple[int, ...] | None = None
    v_shape: tuple[int, ...] | None = None
    block_axis: int = 0
    slot_axis: int = 1
    head_axis: int = 2
    dim_axis: int = 3


@dataclass
class CacheGroupInfo:
    """One KVCacheGroup managed by a SingleTypeKVCacheManager."""

    group_id: int
    manager_cls: str
    kind: LayerKind
    block_size: int
    num_layers: int
    layer_names: list[str]
    sliding_window: int | None


@dataclass
class ModelKVAnatomy:
    """Complete live KV cache map for the loaded model."""

    model_name: str
    num_blocks: int
    hash_block_size: int
    scheduler_block_size: int
    kv_cache_layout: str
    tp_size: int = 1
    groups: list[CacheGroupInfo] = field(default_factory=list)
    layers: dict[str, LayerCacheInfo] = field(default_factory=dict)

    def select_layers(
        self,
        *,
        scope: Literal["full_attn", "swa_attn", "all_attn", "sconv", "all"] = "all_attn",
        layer_ids: set[int] | list[int] | None = None,
        passes: set[int] | list[int] | None = None,
        layer_names: set[str] | list[str] | None = None,
    ) -> list[LayerCacheInfo]:
        allowed_kinds: set[LayerKind]
        if scope == "full_attn":
            allowed_kinds = {"full_attn"}
        elif scope == "swa_attn":
            allowed_kinds = {"swa_attn"}
        elif scope == "all_attn":
            allowed_kinds = {"full_attn", "swa_attn"}
        elif scope == "sconv":
            allowed_kinds = {"sconv"}
        elif scope == "all":
            allowed_kinds = {"full_attn", "swa_attn", "sconv", "other"}
        else:
            raise ValueError(f"Unknown KV scope: {scope!r}")

        lid_set = set(layer_ids) if layer_ids is not None else None
        pass_set = set(passes) if passes is not None else None
        name_set = set(layer_names) if layer_names is not None else None

        out: list[LayerCacheInfo] = []
        for info in self.layers.values():
            if name_set is not None and info.layer_name not in name_set:
                continue
            if info.kind not in allowed_kinds:
                continue
            if lid_set is not None and info.layer_id not in lid_set:
                continue
            if pass_set is not None and info.pass_idx not in pass_set:
                continue
            out.append(info)
        return out

    def summary_dict(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for l in self.layers.values():
            by_kind[l.kind] = by_kind.get(l.kind, 0) + 1
        return {
            "model_name": self.model_name,
            "tp_size": self.tp_size,
            "num_blocks": self.num_blocks,
            "hash_block_size": self.hash_block_size,
            "scheduler_block_size": self.scheduler_block_size,
            "kv_cache_layout": self.kv_cache_layout,
            "layer_counts_by_kind": by_kind,
            "sample_local_kv_heads": (
                next(
                    (l.num_kv_heads for l in self.layers.values() if l.kind in ("full_attn", "swa_attn")),
                    0,
                )
            ),
            "sample_global_kv_heads": (
                next(
                    (l.num_kv_heads * self.tp_size for l in self.layers.values() if l.kind in ("full_attn", "swa_attn")),
                    0,
                )
            ),
            "groups": [
                {
                    "group_id": g.group_id,
                    "manager_cls": g.manager_cls,
                    "kind": g.kind,
                    "block_size": g.block_size,
                    "num_layers": g.num_layers,
                    "sliding_window": g.sliding_window,
                    "sample_layers": g.layer_names[:4],
                }
                for g in self.groups
            ],
        }


def _parse_layer_and_pass(layer_name: str) -> tuple[int | None, int]:
    m_layer = re.search(r"\.layers\.(\d+)\.", layer_name)
    layer_id = int(m_layer.group(1)) if m_layer else None
    m_pc = re.search(r"\.pass_caches\.(\d+)\b", layer_name)
    if m_pc:
        pass_idx = int(m_pc.group(1)) + 1
    else:
        m_pass = re.search(r"\.pass(\d+)\b", layer_name)
        pass_idx = int(m_pass.group(1)) if m_pass else 0
    return layer_id, pass_idx


def _classify_layer(layer_name: str, layer_obj: Any, manager_cls_name: str, sliding_window: int | None) -> LayerKind:
    cls_name = type(layer_obj).__name__ if layer_obj is not None else ""
    if "ConvState" in cls_name or "conv_state" in layer_name or "sconv" in layer_name.lower():
        return "sconv"
    if "SlidingWindow" in manager_cls_name or sliding_window is not None:
        return "swa_attn"
    if "FullAttention" in manager_cls_name:
        return "full_attn"
    return "other"


def _infer_axes_4d(
    shape: tuple[int, ...],
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    prefer_hnd: bool = False,
) -> tuple[int, int, int, int]:
    """Infer (block_axis, slot_axis, head_axis, dim_axis) for a 4D K or V or sconv view.

    Standard vLLM v1 4D per-layer views are either:
      - [B, N, H, D]  (NHD / LBNHC / BLNHC)
      - [B, H, N, D]  (HND / LBHNC / BLHNC)
      - [H, B, N, D]  (LHBNC)

    When `block_size == num_kv_heads` (e.g., Inkling2 `InklingConvState` with
    `kernel_size == 4` and `num_kv_heads == 4`), `prefer_hnd=True` disambiguates
    head-major `[B, H, N, D]` from slot-major `[B, N, H, D]`.
    """
    if len(shape) != 4:
        raise ValueError(f"Expected 4D K/V/sconv tensor, got shape {shape}")

    # Dim axis is always last (-1 == 3)
    dim_axis = 3
    # Find block axis (num_blocks is typically >> block_size and >> num_kv_heads)
    if shape[0] == num_blocks:
        block_axis = 0
        rem = [1, 2]
    elif shape[1] == num_blocks:
        block_axis = 1
        rem = [0, 2]
    else:
        # Fallback: pick largest of dims 0..2
        block_axis = max((0, 1, 2), key=lambda ax: shape[ax])
        rem = [ax for ax in (0, 1, 2) if ax != block_axis]

    a, b = rem
    if shape[a] == block_size and shape[b] == num_kv_heads and shape[a] == shape[b]:
        if prefer_hnd:
            head_axis, slot_axis = a, b
        else:
            slot_axis, head_axis = a, b
    elif shape[a] == block_size and shape[b] == num_kv_heads:
        slot_axis, head_axis = a, b
    elif shape[b] == block_size and shape[a] == num_kv_heads:
        slot_axis, head_axis = b, a
    elif shape[a] == block_size:
        slot_axis, head_axis = a, b
    elif shape[b] == block_size:
        slot_axis, head_axis = b, a
    else:
        # Default vLLM FlashAttention convention: (B, N, H, D) unless prefer_hnd
        if prefer_hnd:
            head_axis, slot_axis = rem[0], rem[1]
        else:
            slot_axis, head_axis = rem[0], rem[1]
    return block_axis, slot_axis, head_axis, dim_axis


def get_layer_kv_views(layer_obj: Any, raw_tensor: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(K_4d, V_4d)` for attention layers or `(conv_4d, None)` for single-tensor layers (sconv/MLA).

    All returned tensors are direct *views* aliasing the live GPU KV cache memory, so
    in-place mutations on them immediately modify the GPU cache.
    """
    cls_name = type(layer_obj).__name__ if layer_obj is not None else ""

    # 1. Standard 5D [2, B, N, H, D] or [2, B, H, N, D]
    if raw_tensor.ndim == 5 and raw_tensor.shape[0] == 2:
        return raw_tensor[0], raw_tensor[1]

    # 2. Packed 5D [B, 2, N, H, D] or [B, 2, H, N, D]
    if raw_tensor.ndim == 5 and raw_tensor.shape[1] == 2:
        return raw_tensor[:, 0], raw_tensor[:, 1]

    # 3. Packed 4D [B, H, N, 2*D] or [B, N, H, 2*D] (vLLM v1 RFC #42082 / Inkling2 layout!)
    if raw_tensor.ndim == 4:
        if (
            head_dim > 0
            and raw_tensor.shape[-1] == 2 * head_dim
            and "ConvState" not in cls_name
            and "conv_state" not in getattr(layer_obj, "prefix", "")
        ):
            k, v = raw_tensor.split(head_dim, dim=-1)
            return k, v
        return raw_tensor, None

    raise ValueError(f"Unsupported KV tensor shape {tuple(raw_tensor.shape)} for {cls_name}")


def inspect_kv_anatomy(engine_core: Any, worker: Any) -> ModelKVAnatomy:
    """Inspect live EngineCore + GPUWorker to build a complete ModelKVAnatomy."""
    import math

    vllm_config = engine_core.vllm_config
    scheduler = engine_core.scheduler
    kv_mgr = scheduler.kv_cache_manager
    kv_cache_config = kv_mgr.kv_cache_config
    coordinator = kv_mgr.coordinator

    model_runner = worker.model_runner
    forward_ctx = model_runner.compilation_config.static_forward_context
    kv_caches_by_layer: dict[str, torch.Tensor] = getattr(model_runner, "kv_caches_by_layer", {})

    layout_str = str(vllm_config.cache_config.get_resolved_kv_cache_layout())
    single_mgrs = coordinator.single_type_managers
    lcm_bs = math.lcm(*(m.block_size for m in single_mgrs)) if single_mgrs else kv_mgr.block_pool.hash_block_size
    anatomy = ModelKVAnatomy(
        model_name=vllm_config.model_config.model,
        num_blocks=kv_cache_config.num_blocks,
        hash_block_size=kv_mgr.block_pool.hash_block_size,
        scheduler_block_size=getattr(kv_mgr, "scheduler_block_size", lcm_bs),
        kv_cache_layout=layout_str,
    )
    for gid, (group, mgr) in enumerate(zip(kv_cache_config.kv_cache_groups, single_mgrs)):
        specs_map = getattr(group, "kv_cache_specs", None)
        if specs_map is not None:
            first_spec = next(iter(specs_map.values()))
        else:
            first_spec = getattr(group, "kv_cache_spec", None)
        mgr_cls_name = type(mgr).__name__
        mgr_params = getattr(getattr(mgr, "manager_config", None), "params", None)
        sliding_window = getattr(mgr_params, "sliding_window", None) if mgr_params is not None else None
        if sliding_window is None:
            sliding_window = getattr(mgr, "sliding_window", None)
        if sliding_window is None and first_spec is not None:
            sliding_window = getattr(first_spec, "sliding_window", None)

        first_layer_name = group.layer_names[0]
        first_layer_obj = forward_ctx.get(first_layer_name)
        group_kind = _classify_layer(first_layer_name, first_layer_obj, mgr_cls_name, sliding_window)

        anatomy.groups.append(
            CacheGroupInfo(
                group_id=gid,
                manager_cls=mgr_cls_name,
                kind=group_kind,
                block_size=mgr.block_size,
                num_layers=len(group.layer_names),
                layer_names=list(group.layer_names),
                sliding_window=sliding_window,
            )
        )

        for lname in group.layer_names:
            spec = specs_map[lname] if specs_map is not None else first_spec
            layer_obj = forward_ctx.get(lname)
            raw = kv_caches_by_layer.get(lname)
            if raw is None and layer_obj is not None:
                raw = getattr(layer_obj, "kv_cache", None)
            if isinstance(raw, list):
                raw = raw[0]
            if raw is None or not isinstance(raw, torch.Tensor) or raw.numel() == 0:
                continue

            kind = _classify_layer(lname, layer_obj, mgr_cls_name, sliding_window)
            layer_id, pass_idx = _parse_layer_and_pass(lname)

            head_size = getattr(spec, "head_size", getattr(layer_obj, "head_dim", getattr(layer_obj, "head_size", 0)))
            num_kv_heads = getattr(spec, "num_kv_heads", getattr(layer_obj, "num_kv_heads", 0))
            eff_block_size = getattr(layer_obj, "cache_block_size", mgr.block_size)

            k_view, v_view = get_layer_kv_views(layer_obj, raw, head_size)
            prefer_hnd = (
                kind == "sconv"
                or "HND" in layout_str.upper()
                or hasattr(layer_obj, "_split_kv_cache")
            )
            block_axis, slot_axis, head_axis, dim_axis = _infer_axes_4d(
                tuple(k_view.shape),
                kv_cache_config.num_blocks,
                eff_block_size,
                num_kv_heads,
                head_size,
                prefer_hnd=prefer_hnd,
            )

            anatomy.layers[lname] = LayerCacheInfo(
                layer_name=lname,
                group_id=gid,
                kind=kind,
                layer_id=layer_id,
                pass_idx=pass_idx,
                block_size=eff_block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                sliding_window=sliding_window,
                dtype=str(raw.dtype),
                tensor_shape=tuple(raw.shape),
                tensor_strides=tuple(raw.stride()),
                has_split_kv=(v_view is not None),
                k_shape=tuple(k_view.shape),
                v_shape=tuple(v_view.shape) if v_view is not None else None,
                block_axis=block_axis,
                slot_axis=slot_axis,
                head_axis=head_axis,
                dim_axis=dim_axis,
            )

    return anatomy


def inspect_kv_anatomy_via_rpc(engine_core: Any) -> ModelKVAnatomy:
    """Inspect live KV anatomy via `model_executor.collective_rpc` (works for TP=1, 2, 4, 8+)."""
    import math

    from .tp_worker_ops import worker_inspect_layers

    vllm_config = engine_core.vllm_config
    scheduler = engine_core.scheduler
    kv_mgr = scheduler.kv_cache_manager
    kv_cache_config = kv_mgr.kv_cache_config
    coordinator = kv_mgr.coordinator

    layout_str = str(vllm_config.cache_config.get_resolved_kv_cache_layout())
    single_mgrs = coordinator.single_type_managers
    lcm_bs = (
        math.lcm(*(m.block_size for m in single_mgrs))
        if single_mgrs
        else kv_mgr.block_pool.hash_block_size
    )

    group_specs: list[dict[str, Any]] = []
    for gid, (group, mgr) in enumerate(zip(kv_cache_config.kv_cache_groups, single_mgrs)):
        specs_map = getattr(group, "kv_cache_specs", None)
        first_spec = (
            next(iter(specs_map.values()))
            if specs_map is not None
            else getattr(group, "kv_cache_spec", None)
        )
        mgr_cls_name = type(mgr).__name__
        mgr_params = getattr(getattr(mgr, "manager_config", None), "params", None)
        sliding_window = getattr(mgr_params, "sliding_window", None) if mgr_params is not None else None
        if sliding_window is None:
            sliding_window = getattr(mgr, "sliding_window", None)
        if sliding_window is None and first_spec is not None:
            sliding_window = getattr(first_spec, "sliding_window", None)

        per_layer_spec: dict[str, dict[str, Any]] = {}
        for lname in group.layer_names:
            sp = specs_map[lname] if specs_map is not None else first_spec
            per_layer_spec[lname] = {
                "head_size": int(getattr(sp, "head_size", 0) or 0),
                "num_kv_heads": int(getattr(sp, "num_kv_heads", 0) or 0),
            }

        group_specs.append(
            {
                "group_id": gid,
                "manager_cls": mgr_cls_name,
                "block_size": int(mgr.block_size),
                "sliding_window": sliding_window,
                "layer_names": list(group.layer_names),
                "per_layer_spec": per_layer_spec,
            }
        )

    worker_res = engine_core.model_executor.collective_rpc(
        worker_inspect_layers,
        args=(group_specs, int(kv_cache_config.num_blocks)),
        unique_reply_rank=0,
    )
    if isinstance(worker_res, list):
        worker_res = worker_res[0]

    tp_size = int(
        worker_res.get("tp_size")
        or getattr(vllm_config.parallel_config, "tensor_parallel_size", 1)
    )
    anatomy = ModelKVAnatomy(
        model_name=vllm_config.model_config.model,
        num_blocks=kv_cache_config.num_blocks,
        hash_block_size=kv_mgr.block_pool.hash_block_size,
        scheduler_block_size=getattr(kv_mgr, "scheduler_block_size", lcm_bs),
        kv_cache_layout=layout_str,
        tp_size=tp_size,
    )
    for g in worker_res["groups"]:
        anatomy.groups.append(
            CacheGroupInfo(
                group_id=g["group_id"],
                manager_cls=g["manager_cls"],
                kind=g["kind"],
                block_size=g["block_size"],
                num_layers=g["num_layers"],
                layer_names=g["layer_names"],
                sliding_window=g["sliding_window"],
            )
        )
    for lname, meta in worker_res["layers"].items():
        anatomy.layers[lname] = LayerCacheInfo(**meta)
    return anatomy

