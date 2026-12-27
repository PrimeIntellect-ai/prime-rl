"""Worker-side GPU KV-cache primitives executed via `model_executor.collective_rpc(...)`.

Every function in this module is a top-level picklable function taking `worker` as its
first argument so `MultiprocExecutor.collective_rpc` (TP >= 2) and
`UniprocExecutor.collective_rpc` (TP == 1) execute the exact same code path across all
tensor-parallel ranks simultaneously.

Per-rank KV-head sharding:
  - For attention layers (`full_attn`, `swa_attn`), rank `r` owns global KV heads
    `[r * H_local, (r + 1) * H_local)`. When a caller passes global `heads=[...]`, each
    rank filters to its owned subset `local_heads = [h - r * H_local for h in heads if ...]`.
    Ranks that own none of the requested heads perform a clean no-op!
  - For whole-block / token-compaction operations (`worker_cow_copy_blocks`,
    `worker_compact_groups`), every rank shifts the exact same `(block_id, slot_id)`
    coordinates across its local shard of every layer (including `sconv`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .anatomy import _classify_layer, _infer_axes_4d, _parse_layer_and_pass, get_layer_kv_views

KV_WORKER_RPC_ERROR_KEY = "__kv_worker_rpc_error__"
# Cap peak `[H, q_chunk, Tk]` fp32 affinity tensor in `worker_probe_attention` at ~64 MiB.
_PROBE_ATTENTION_MAX_CHUNK_ELEMS = 16 * 1024 * 1024


def worker_safe_call(worker: Any, fn_name: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke a `tp_worker_ops` function and catch exceptions into a structured payload.

    vLLM's `MultiprocExecutor.get_response()` raises immediately on the first failing rank
    without draining remaining TP response queues, which permanently desyncs `mq_tp1..N`
    by 1 message on subsequent `collective_rpc(..., output_rank=None)` calls. Routing KV
    collective RPCs through `worker_safe_call` guarantees every TP rank responds with
    `ResponseStatus.SUCCESS`, draining every response queue cleanly before the caller raises.
    """
    fn = globals().get(fn_name)
    if fn is None or not callable(fn):
        tp_rank, _ = _get_tp_rank_and_size(worker)
        return {
            KV_WORKER_RPC_ERROR_KEY: f"Unknown KV worker RPC: {fn_name!r}",
            "error_type": "KeyError",
            "tp_rank": tp_rank,
        }
    try:
        return fn(worker, *args, **kwargs)
    except Exception as exc:
        tp_rank, _ = _get_tp_rank_and_size(worker)
        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        return {
            KV_WORKER_RPC_ERROR_KEY: str(exc),
            "error_type": type(exc).__name__,
            "tp_rank": tp_rank,
        }


def _get_tp_rank_and_size(worker: Any) -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
    except Exception:
        return int(getattr(worker, "rank", 0)), 1


def _get_worker_raw_tensor(worker: Any, layer_name: str) -> tuple[Any, torch.Tensor | None]:
    model_runner = worker.model_runner
    forward_ctx = model_runner.compilation_config.static_forward_context
    kv_caches_by_layer: dict[str, torch.Tensor] = getattr(model_runner, "kv_caches_by_layer", {})
    layer_obj = forward_ctx.get(layer_name)
    raw = kv_caches_by_layer.get(layer_name)
    if raw is None and layer_obj is not None:
        raw = getattr(layer_obj, "kv_cache", None)
    if isinstance(raw, list):
        raw = raw[0]
    if raw is None or not isinstance(raw, torch.Tensor) or raw.numel() == 0:
        return layer_obj, None
    return layer_obj, raw


def _filter_local_heads(
    global_heads: list[int] | None,
    local_num_kv_heads: int,
    tp_rank: int,
    tp_size: int,
    kind: str,
) -> tuple[bool, list[int] | None]:
    """Map global head indices to this TP rank's local head indices.

    Returns `(should_run, local_heads)`.
    - If `global_heads is None`: `(True, None)` (all local heads).
    - If `kind == "sconv"`: sconv streams share the width of each rank-local head; pass through
      indices in `[0, local_num_kv_heads)`.
    - For attention layers: rank `tp_rank` owns `[tp_rank * H, (tp_rank + 1) * H)`.
    """
    if global_heads is None:
        return True, None
    if kind == "sconv" or tp_size <= 1:
        local = [int(h) for h in global_heads if 0 <= int(h) < local_num_kv_heads]
        return (len(local) > 0), local

    start_h = tp_rank * local_num_kv_heads
    end_h = start_h + local_num_kv_heads
    local = [int(h) - start_h for h in global_heads if start_h <= int(h) < end_h]
    return (len(local) > 0), local


def _permute_to_bnhd(t: torch.Tensor, axes: tuple[int, int, int, int]) -> torch.Tensor:
    return t.permute(axes)


class _HostRows:
    """Collect FP32 results with one device synchronization per bounded chunk."""

    def __init__(self, arrays: bool = False) -> None:
        self.arrays = arrays
        self.rows: list[dict[str, Any]] = []
        self.pending: list[tuple[dict[str, Any], str, torch.Tensor]] = []
        self.count = 0

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        for key, value in row.items():
            if isinstance(value, torch.Tensor):
                self.pending.append((row, key, value))
                self.count += value.numel()
        if self.count >= 1024 * 1024:  # 4 MiB or one layer, whichever is larger
            self.flush()

    def flush(self) -> list[dict[str, Any]]:
        if self.pending:
            values = torch.cat([t.reshape(-1) for _, _, t in self.pending]).detach().cpu().numpy()
            start = 0
            for row, key, t in self.pending:
                end = start + t.numel()
                view = values[start:end].reshape(t.shape)
                row[key] = view if self.arrays and t.ndim else view.tolist()
                start = end
            self.pending.clear()
            self.count = 0
        return self.rows


def _read_heads(
    indices: dict, heads: list[int] | None, device: torch.device
) -> torch.Tensor | None:
    if heads is None:
        return None
    key = (device, tuple(heads))
    if key not in indices:
        indices[key] = torch.tensor(heads, dtype=torch.long, device="cpu").to(device, non_blocking=True)
    return indices[key]


def _select_slots_bnhd(
    t: torch.Tensor,
    axes: tuple[int, int, int, int],
    block_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    local_heads: torch.Tensor | None,
) -> torch.Tensor:
    # Select only the requested heads, without a [T, all_heads, D] temporary.
    return _permute_to_bnhd(t, axes)[_slot_index(block_ids, slot_ids, local_heads)]


def _paired_cache_view(layer: Any, raw: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """Normalize slots as [block, slot, head, K/V, dim] without copying the cache."""
    axes = tuple(meta["axes"])
    if raw.ndim == 4:
        _, v = get_layer_kv_views(layer, raw, int(meta["head_size"]))
        cache = raw.permute(axes)
        return cache.unsqueeze(-2) if v is None else cache.unflatten(-1, (2, int(meta["head_size"])))
    if raw.ndim == 5 and (raw.shape[0] == 2 or raw.shape[1] == 2):
        kv_axis = 0 if raw.shape[0] == 2 else 1
        return raw.movedim(kv_axis, -1).permute(*axes[:3], 4, axes[3])
    raise ValueError(f"Unsupported KV tensor shape {tuple(raw.shape)}")


def _edit_layers(worker, layers, global_heads, tp_rank, tp_size, selectors=None):
    # Most layers in an HMA group have the same head layout. Send the head
    # selector to this rank's device once, not once per K/V read and write.
    if selectors is None:
        selectors = {}
    layout = None
    for meta in layers:
        kind, count = meta["kind"], int(meta["num_kv_heads"])
        layer, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
        if raw is None:
            continue
        key = (kind, count, raw.device)
        if key not in selectors:
            run, heads = _filter_local_heads(global_heads, count, tp_rank, tp_size, kind)
            index = None
            if heads:
                index = torch.tensor(list(dict.fromkeys(heads)), dtype=torch.long, device="cpu").to(
                    raw.device, non_blocking=True
                )
            selectors[key] = (run, index)
        run, index = selectors[key]
        if run:
            cache = _paired_cache_view(layer, raw, meta)
            if layout is None:
                layout = (cache.device, *cache.shape[:2])
            if (cache.device, *cache.shape[:2]) != layout or cache.shape[2] != count:
                raise ValueError(f"Invalid slot layout for {meta['layer_name']}")
            yield cache, index


def _slot_index(blocks: torch.Tensor, slots: torch.Tensor, heads: torch.Tensor | None):
    if heads is None:
        return blocks, slots
    return blocks[:, None], slots[:, None], heads[None, :]


def _edit_indices(cache: torch.Tensor, *indices: list[int]):
    # Validate the CPU program before launching a kernel that uses raw offsets.
    coords = np.asarray(indices, dtype=np.int64)
    if coords.min() < 0 or coords[::2].max() >= cache.shape[0] or coords[1::2].max() >= cache.shape[1]:
        raise IndexError("KV block or slot index outside the cache")
    # Repeated destinations require gather-before-scatter, even for an affine.
    dst = coords[-2] * cache.shape[1] + coords[-1]
    unique = bool(np.all(dst[1:] > dst[:-1])) or len(np.unique(dst)) == len(dst)
    if not unique and len(indices) == 4:
        # Match the trainer's last writer for overlapping destinations. A
        # CUDA scatter with duplicates has undefined ordering.
        _, last = np.unique(dst[::-1], return_index=True)
        coords = np.ascontiguousarray(coords[:, np.sort(len(dst) - 1 - last)])
        unique = True
    return torch.from_numpy(coords).to(cache.device, non_blocking=True).unbind(), unique


def _use_slot_kernel(cache: torch.Tensor) -> bool:
    return (
        cache.is_cuda and torch.version.hip is None and cache.dtype == torch.bfloat16
        and cache.shape[-1] in (32, 64, 128, 256) and cache.stride(-1) == 1
    )


def _edit_batches(layers, *, unique: bool, snapshot_slots: int = 0):
    """Batch only identical, independently allocated CUDA layouts.

    The live cache references are retained throughout the launch. Never
    reorder writes to views of shared storage or pass host-provided addresses.
    Bound copy scratch to 8 MiB or one layer, whichever is larger.
    """
    i = 0
    while i < len(layers):
        cache, heads = layers[i]
        end = i + 1
        addresses = None
        if unique and _use_slot_kernel(cache):
            h = cache.shape[2] if heads is None else heads.numel()
            size = snapshot_slots * h * cache.shape[-2] * cache.shape[-1] * cache.element_size()
            limit = min(len(layers), i + max(1, (8 << 20) // max(1, size)))
            storages = {cache.untyped_storage().data_ptr()}
            while end < limit:
                other, selector = layers[end]
                if (
                    selector is not heads
                    or other.dtype != cache.dtype
                    or other.shape != cache.shape
                    or other.stride() != cache.stride()
                ):
                    break
                storage = other.untyped_storage().data_ptr()
                if storage in storages:
                    break
                storages.add(storage)
                end += 1
            if end > i + 1:
                pointers = [t.data_ptr() for t, _ in layers[i:end]]
                addresses = torch.tensor(pointers, device="cpu", dtype=torch.int64).to(cache.device, non_blocking=True)
        yield cache, heads, addresses, end - i
        i = end


def worker_inspect_layers(
    worker: Any,
    group_specs: list[dict[str, Any]],
    num_blocks: int,
) -> dict[str, Any]:
    """Inspect all KV tensors bound on this worker and return serializable metadata."""
    tp_rank, tp_size = _get_tp_rank_and_size(worker)
    model_runner = worker.model_runner
    forward_ctx = model_runner.compilation_config.static_forward_context

    groups_out: list[dict[str, Any]] = []
    layers_out: dict[str, dict[str, Any]] = {}

    for g in group_specs:
        gid = g["group_id"]
        mgr_cls_name = g["manager_cls"]
        block_size = g["block_size"]
        sliding_window = g["sliding_window"]
        layer_names = g["layer_names"]
        per_layer_spec = g["per_layer_spec"]

        first_lname = layer_names[0]
        first_lobj = forward_ctx.get(first_lname)
        group_kind = _classify_layer(first_lname, first_lobj, mgr_cls_name, sliding_window)
        groups_out.append(
            {
                "group_id": gid,
                "manager_cls": mgr_cls_name,
                "kind": group_kind,
                "block_size": block_size,
                "num_layers": len(layer_names),
                "layer_names": list(layer_names),
                "sliding_window": sliding_window,
            }
        )

        for lname in layer_names:
            layer_obj, raw = _get_worker_raw_tensor(worker, lname)
            if raw is None:
                continue
            sp_meta = per_layer_spec.get(lname, {})
            kind = _classify_layer(lname, layer_obj, mgr_cls_name, sliding_window)
            layer_id, pass_idx = _parse_layer_and_pass(lname)

            head_size = int(
                sp_meta.get("head_size")
                or getattr(layer_obj, "head_dim", getattr(layer_obj, "head_size", 0))
            )
            num_kv_heads = int(
                sp_meta.get("num_kv_heads") or getattr(layer_obj, "num_kv_heads", 0)
            )
            eff_block_size = int(getattr(layer_obj, "cache_block_size", block_size))

            k_view, v_view = get_layer_kv_views(layer_obj, raw, head_size)
            prefer_hnd = kind == "sconv" or hasattr(layer_obj, "_split_kv_cache")
            block_axis, slot_axis, head_axis, dim_axis = _infer_axes_4d(
                tuple(k_view.shape),
                num_blocks,
                eff_block_size,
                num_kv_heads,
                head_size,
                prefer_hnd=prefer_hnd,
            )
            local_num_kv_heads = int(k_view.shape[head_axis])

            layers_out[lname] = {
                "layer_name": lname,
                "group_id": gid,
                "kind": kind,
                "layer_id": layer_id,
                "pass_idx": pass_idx,
                "block_size": eff_block_size,
                "num_kv_heads": local_num_kv_heads,
                "head_size": head_size,
                "sliding_window": sliding_window,
                "dtype": str(raw.dtype),
                "tensor_shape": tuple(raw.shape),
                "tensor_strides": tuple(raw.stride()),
                "has_split_kv": (v_view is not None),
                "k_shape": tuple(k_view.shape),
                "v_shape": tuple(v_view.shape) if v_view is not None else None,
                "block_axis": block_axis,
                "slot_axis": slot_axis,
                "head_axis": head_axis,
                "dim_axis": dim_axis,
            }

    return {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "groups": groups_out,
        "layers": layers_out,
    }


def _block_views(worker: Any, meta: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """Move packed K/V together. Split out the extra K/V axis for 5D caches."""
    layer_obj, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
    if raw is None:
        raise RuntimeError(f"Missing KV tensor for {meta['layer_name']}")
    if raw.ndim == 4:
        return (raw,)
    k, v = get_layer_kv_views(layer_obj, raw, meta["head_size"])
    return (k,) if v is None else (k, v)


def worker_cow_copy_blocks(
    worker: Any,
    layer_metas: list[dict[str, Any]],
    copy_pairs: list[tuple[int, int]],
) -> int:
    """Copy `(old_block_id -> new_block_id)` on this worker's GPU across `layer_metas`."""
    if not copy_pairs or not layer_metas:
        return 0
    if len(copy_pairs) == 1:
        # The common private tail costs less as a direct device copy.
        old, new = copy_pairs[0]
        for meta in layer_metas:
            for view in _block_views(worker, meta):
                blocks = view.movedim(int(meta["block_axis"]), 0)
                blocks[new].copy_(blocks[old])
    else:
        sources, fresh = np.asarray(copy_pairs, dtype=np.int64).T.copy()
        _fill_fresh_pages(worker, layer_metas, fresh, sources, whole_pages=True)
    torch.cuda.synchronize()
    return len(copy_pairs)


def worker_apply_affine(
    worker: Any,
    group_payloads: list[dict[str, Any]],
    k_scale: float,
    v_scale: float,
    k_bias: float,
    v_bias: float,
    global_heads: list[int] | None = None,
) -> dict[str, Any]:
    """Apply `K <- K * k_scale + k_bias`, `V <- V * v_scale + v_bias` on this rank's head shard."""
    edit = (group_payloads, k_scale, v_scale, k_bias, v_bias, global_heads)
    return worker_apply_affines(worker, [edit])[0]


def worker_apply_affines(worker: Any, edits: list[tuple]) -> list[dict[str, Any]]:
    """One collective for ordered scale/affine edits with the same physical targets.

    Only the index tensors are reused. Each instruction rounds to cache
    precision before the next one reads its result, even on overlapping heads.
    """
    tp_rank, tp_size = _get_tp_rank_and_size(worker)
    mappings, selectors = {}, {}
    rows = []
    for payloads, k_scale, v_scale, k_bias, v_bias, heads in edits:
        key = tuple(heads) if heads is not None else None
        selected = selectors.setdefault(key, {})
        result = _apply_affine(
            worker, tp_rank, tp_size, mappings, selected, payloads, k_scale, v_scale, k_bias, v_bias, heads
        )
        rows.append(result)
    torch.cuda.synchronize()
    return rows


def _apply_affine(
    worker, tp_rank, tp_size, mappings, selected, group_payloads, k_scale, v_scale, k_bias, v_bias, global_heads
):
    layers_mutated = 0
    heads_mutated = 0

    for gp in group_payloads:
        if not len(gp["block_ids"]):
            continue
        layers = list(_edit_layers(worker, gp["layers"], global_heads, tp_rank, tp_size, selected))
        if not layers:
            continue
        cache = layers[0][0]
        key = (id(gp["block_ids"]), id(gp["slot_ids"]), cache.device, *cache.shape[:2])
        if key not in mappings:
            mappings[key] = _edit_indices(cache, gp["block_ids"], gp["slot_ids"])
        coords, unique = mappings[key]
        for cache, heads, addresses, count in _edit_batches(layers, unique=unique):
            if unique and _use_slot_kernel(cache):
                from .slot_kernels import edit_slots

                edit_slots(cache, *coords, heads, "affine", addresses, scales=(k_scale, v_scale), biases=(k_bias, v_bias))
            else:
                idx = _slot_index(*coords, heads)
                # Advanced indexing snapshots just the touched heads. Round the
                # multiply and add separately at cache precision, matching MVCC.
                values = cache[idx]
                keys = values[..., 0, :]
                keys.mul_(k_scale)
                if k_bias != 0.0:
                    keys.add_(k_bias)
                if values.shape[-2] == 2:
                    vals = values[..., 1, :]
                    vals.mul_(v_scale)
                    if v_bias != 0.0:
                        vals.add_(v_bias)
                cache[idx] = values
            layers_mutated += count
            heads_mutated += count * (len(heads) if heads is not None else cache.shape[2])

    return {
        "tp_rank": tp_rank,
        "layers_mutated": layers_mutated,
        "heads_mutated": heads_mutated,
    }


def worker_copy_span(
    worker: Any,
    group_payloads: list[dict[str, Any]],
    alpha: float = 1.0,
    global_heads: list[int] | None = None,
) -> dict[str, Any]:
    """Copy/blend `(src_b, src_s) -> (dst_b, dst_s)` on this rank's head shard.

    Optional `zero_dst_block_ids` / `zero_dst_slot_ids` in a group payload zero out
    newly appended slots (e.g. recycled GPU blocks or slots whose source was evicted
    from an SWA/sconv sliding window) BEFORE copying any live source entries.
    """
    return worker_copy_spans(worker, [(group_payloads, alpha, global_heads)])[0]


def worker_copy_spans(worker: Any, edits: list[tuple]) -> list[dict[str, Any]]:
    """Execute ordered blends in one stream. Each gather observes prior writes."""
    rank, size = _get_tp_rank_and_size(worker)
    selectors = {}
    rows = [
        _copy_span(worker, rank, size, selectors, payloads, alpha, heads)
        for payloads, alpha, heads in edits
    ]
    torch.cuda.synchronize()
    return rows


def _copy_span(worker, tp_rank, tp_size, selectors, group_payloads, alpha, global_heads):
    layers_mutated = 0

    for gp in group_payloads:
        copy = len(gp.get("src_block_ids", ())) > 0 and len(gp.get("dst_block_ids", ())) > 0
        zero = len(gp.get("zero_dst_block_ids", ())) > 0
        if not copy and not zero:
            continue
        # An append must clear every head even on ranks that own no
        # selected source head. Never broaden the selection of a copy.
        selected = None if zero and not copy and gp.get("clear_all_heads") else global_heads
        key = tuple(selected) if selected is not None else None
        layers = list(_edit_layers(worker, gp["layers"], selected, tp_rank, tp_size, selectors.setdefault(key, {})))
        if not layers:
            continue
        coords = clear = None
        unique = True
        if zero:
            clear, _ = _edit_indices(layers[0][0], gp["zero_dst_block_ids"], gp["zero_dst_slot_ids"])
        if copy:
            coords, unique = _edit_indices(
                layers[0][0], gp["src_block_ids"], gp["src_slot_ids"], gp["dst_block_ids"], gp["dst_slot_ids"]
            )
        n = len(coords[0]) if coords is not None else 0
        for cache, heads, addresses, count in _edit_batches(layers, unique=unique, snapshot_slots=n):
            if _use_slot_kernel(cache) and (not copy or unique):
                from .slot_kernels import copy_slots, edit_slots

                if clear is not None:
                    edit_slots(cache, *clear, heads, "zero", addresses)
                if coords is not None:
                    copy_slots(cache, coords, heads, alpha, addresses)
            else:
                if clear is not None:
                    cache[_slot_index(*clear, heads)] = 0
                if coords is not None:
                    src = _slot_index(coords[0], coords[1], heads)
                    dst = _slot_index(coords[2], coords[3], heads)
                    # One gather snapshots both K and V before an overlapping write.
                    values = cache[src]
                    if alpha != 1.0:
                        values = (1.0 - alpha) * cache[dst] + alpha * values
                    cache[dst] = values
            layers_mutated += count

    return {"tp_rank": tp_rank, "layers_mutated": layers_mutated}


def _fill_fresh_pages(worker, metas, fresh, sources, *, whole_pages: bool = False) -> int:
    """Populate disjoint pages, directly from old pages or a dense slot map."""
    fresh = np.asarray(fresh, dtype=np.int64)
    sources = np.asarray(sources)
    if (
        fresh.ndim != 1 or sources.ndim != (1 if whole_pages else 2)
        or len(sources) != len(fresh) or sources.dtype.kind != "i"
    ):
        raise ValueError("Invalid KV page mapping")
    if not len(fresh):
        return 0
    bs = 1 if whole_pages else sources.shape[1]
    if not bs or sources.min() < (0 if whole_pages else -1) or fresh.min() < 0:
        raise IndexError("Invalid page or source slot")
    src_pages = sources if whole_pages else sources // bs
    if len(fresh) == 1:
        conflict = np.any(src_pages == fresh[0])
    else:
        conflict = len(np.unique(fresh)) != len(fresh) or np.isin(src_pages, fresh).any()
    if conflict:
        raise ValueError("Page copies require unique destinations disjoint from sources")
    highest = max(int(fresh.max()), int(src_pages.max()))
    layers = []
    for meta in metas:
        layer, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
        if raw is None:
            raise RuntimeError(f"Missing KV tensor for {meta['layer_name']}")
        # Copy both halves of a packed K/V vector in one contiguous access.
        # For whole pages only the page axis matters.
        if raw.ndim == 4:
            cache = raw.movedim(int(meta["block_axis"]), 0) if whole_pages else raw.permute(tuple(meta["axes"]))
            cache = cache.unsqueeze(-2)
        elif whole_pages and raw.ndim == 5 and (raw.shape[0] == 2 or raw.shape[1] == 2):
            cache = raw.movedim(0 if raw.shape[0] == 2 else 1, -2).movedim(int(meta["block_axis"]), 0)
        else:
            cache = _paired_cache_view(layer, raw, meta)
        if (not whole_pages and cache.shape[1] != bs) or highest >= cache.shape[0]:
            raise IndexError(f"Invalid page layout for {meta['layer_name']}")
        if layers and layers[0][0].device != cache.device:
            raise ValueError("Mixed devices in KV cache group")
        layers.append((cache, None))

    pages = slots = moves = None
    for cache, _, addresses, _ in _edit_batches(layers, unique=True):
        if pages is None:
            pages = torch.from_numpy(fresh).to(cache.device, non_blocking=True)
        if _use_slot_kernel(cache):
            from .slot_kernels import fill_pages

            if slots is None:
                slots = torch.from_numpy(np.ascontiguousarray(sources)).to(cache.device, non_blocking=True)
            fill_pages(cache, pages, slots, addresses, whole_pages=whole_pages)
        elif whole_pages:
            if slots is None:
                slots = torch.from_numpy(sources).to(cache.device, non_blocking=True)
            chunk = max(1, (16 << 20) // (cache[0].numel() * cache.element_size()))
            for dst, src in zip(pages.split(chunk), slots.split(chunk), strict=True):
                cache[dst] = cache[src]
        else:
            if moves is None:
                rows, dst = np.nonzero(sources >= 0)
                src = sources[rows, dst].astype(np.int64, copy=False)
                indices = np.stack([fresh[rows], dst, src // bs, src % bs])
                moves = torch.from_numpy(indices).to(cache.device, non_blocking=True).unbind()
            db, ds, sb, ss = moves
            cache.index_fill_(0, pages, 0)
            cache[db, ds] = cache[sb, ss]
    return len(fresh) if whole_pages else int(np.count_nonzero(sources >= 0))


def worker_compact_groups(
    worker: Any,
    compact_payloads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Zero newly allocated suffix blocks and vectorized-gather surviving KV slots on GPU."""
    tp_rank, _ = _get_tp_rank_and_size(worker)
    total_slots = 0

    for cp in compact_payloads:
        if "source_slots" in cp:
            total_slots += _fill_fresh_pages(worker, cp["layers"], cp["fresh_block_ids"], cp["source_slots"])
            continue
        src_b_list = cp["src_block_ids"]
        src_s_list = cp["src_slot_ids"]
        dst_b_list = cp["dst_block_ids"]
        dst_s_list = cp["dst_slot_ids"]
        fresh_block_ids = cp["fresh_block_ids"]
        if not len(src_b_list) and not fresh_block_ids:
            continue
        moves = fresh = None
        for meta in cp["layers"]:
            for view in _block_views(worker, meta):
                cache = _permute_to_bnhd(view, tuple(meta["axes"]))
                if fresh_block_ids:
                    if fresh is None:
                        fresh = torch.tensor(fresh_block_ids, dtype=torch.long, device=cache.device)
                    cache.index_fill_(0, fresh, 0)
                if len(src_b_list):
                    if moves is None:
                        coords = np.asarray([src_b_list, src_s_list, dst_b_list, dst_s_list], dtype=np.int64)
                        moves = torch.from_numpy(coords).to(cache.device, non_blocking=True).unbind()
                    src_b, src_s, dst_b, dst_s = moves
                    cache[dst_b, dst_s] = cache[src_b, src_s]
        total_slots += len(src_b_list)

    torch.cuda.synchronize()
    return {"tp_rank": tp_rank, "total_slots_copied": total_slots}


def worker_read_kv_checksum(
    worker: Any,
    group_payloads: list[dict[str, Any]],
    global_heads: list[int] | None = None,
) -> dict[str, Any]:
    """Compute exact FP32 K/V sum & sum-of-squares checksum on this TP rank."""
    tp_rank, tp_size = _get_tp_rank_and_size(worker)
    total_k_sum = 0.0
    total_k_sq = 0.0
    total_v_sum = 0.0
    total_v_sq = 0.0
    totals = []
    selectors = {}

    for gp in group_payloads:
        b_ids = gp["block_ids"]
        s_ids = gp["slot_ids"]
        if not len(b_ids):
            continue
        b_t = s_t = None
        for meta in gp["layers"]:
            should_run, local_heads = _filter_local_heads(
                global_heads,
                int(meta["num_kv_heads"]),
                tp_rank,
                tp_size,
                meta["kind"],
            )
            if not should_run:
                continue
            layer_obj, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
            if raw is None:
                continue
            k_view, v_view = get_layer_kv_views(layer_obj, raw, int(meta["head_size"]))
            if b_t is None:
                dev = k_view.device
                b_t = torch.tensor(b_ids, dtype=torch.long, device=dev)
                s_t = torch.tensor(s_ids, dtype=torch.long, device=dev)
            axes = tuple(meta["axes"])
            selected = _read_heads(selectors, local_heads, k_view.device)
            kf = _select_slots_bnhd(k_view, axes, b_t, s_t, selected).float()
            totals.extend((kf.sum(), (kf * kf).sum()))
            if v_view is not None:
                vf = _select_slots_bnhd(v_view, axes, b_t, s_t, selected).float()
                totals.extend((vf.sum(), (vf * vf).sum()))
            else:
                zero = kf.new_zeros(())
                totals.extend((zero, zero))

    if totals:
        # Keep the original per-layer reductions and Python FP64 summation order.
        for k_sum, k_sq, v_sum, v_sq in torch.stack(totals).view(-1, 4).tolist():
            total_k_sum += k_sum
            total_k_sq += k_sq
            total_v_sum += v_sum
            total_v_sq += v_sq

    return {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "num_layers": len(totals) // 4,
        "k_sum": total_k_sum,
        "k_sq": total_k_sq,
        "v_sum": total_v_sum,
        "v_sq": total_v_sq,
    }


def reanchor_aux_worker_request_locked(
    aux: Any,
    req_id: str,
    target_pos: int,
    *,
    new_block_hashes: list[bytes] | None = None,
    preserve_prefix: bool = False,
    clear_keys: bool = False,
) -> dict[str, Any]:
    """Re-anchor one request inside `AuxOutputWorkerConnector` (caller must hold `aux._lock`).

    Handles all mid-session cursor discontinuities cleanly:
      1. Async-scheduling stop-token rollback on `resumable=True` streaming sessions
         (e.g. speculative step advanced `capture_cursor` to `N+1`, scheduler rolled back to `N`).
      2. True KV eviction/compaction (`evict_and_compact_tokens` / `evict_blocks`) that shrinks
         `num_computed_tokens` and updates `req.block_hashes`.
      3. Cross-session KV append/import (`import_span_kv`) or mid-block fork hydration.

    Ensures `RoutedExpertsBuffer._requests[req_id]` has a valid partial tail when
    `target_pos % block_size != 0` so subsequent `buffer.capture(req_id, target_pos, rows)`
    never fails contiguity assertions, and keeps `state.aux_output_keys` refcounts balanced.
    """
    buf = getattr(aux, "_buffer", None)
    if buf is None:
        return {"active": False}

    state = aux._requests.get(req_id)
    if state is None:
        return {"active": True, "found": False}

    block_size = int(buf.block_size)
    target = max(0, int(target_pos))
    target_block_start = (target // block_size) * block_size
    local_start = target - target_block_start

    # Sync `state.aux_output_keys` with updated scheduler hashes (atomic retain-then-release
    # so shared prefix keys never drop to 0 refcount and teardown never hits KeyError).
    if new_block_hashes is not None:
        from vllm.distributed.aux_output_connector.routed_experts import routed_experts_keys

        new_keys = routed_experts_keys(new_block_hashes, str(aux._generation))
        release_keys = list(reversed(state.aux_output_keys))
        state.aux_output_keys = list(new_keys)
        if new_keys or release_keys:
            aux._publish_blocks([], retain_keys=new_keys, release_keys=release_keys)
    elif clear_keys and state.aux_output_keys:
        release_keys = list(reversed(state.aux_output_keys))
        state.aux_output_keys.clear()
        aux._publish_blocks([], release_keys=release_keys)

    # Fast exact rewind when rewinding within the current incomplete tail block.
    tail = buf._requests.get(req_id)
    if (
        preserve_prefix
        and tail is not None
        and tail.block_start == target_block_start
        and local_start <= tail.length
    ):
        if local_start == 0:
            buf.discard(req_id)
        else:
            tail.length = local_start
        state.capture_cursor = target
        state.scheduled_cursor = target
        state.emit_cursor = min(state.emit_cursor, target)
        if hasattr(state, "buffer_start"):
            state.buffer_start = min(int(state.buffer_start), target_block_start)
        heads = getattr(aux, "_prime_rl_head_rows", None)
        if isinstance(heads, dict) and req_id in heads:
            head_start, head_rows = heads[req_id]
            buf_start = int(getattr(state, "buffer_start", target_block_start))
            keep_len = max(min(target, buf_start) - head_start, 0)
            if keep_len <= 0:
                heads.pop(req_id, None)
            else:
                heads[req_id] = (head_start, head_rows[:keep_len])
        return {"active": True, "found": True, "new_cursor": target, "mode": "tail_rewind"}

    # General rewind / re-anchor: optionally preserve [target_block_start, target) if it is
    # still sitting in an unkeyed pending block (e.g. async rollback across a block boundary).
    saved_prefix = None
    kept_pending: list[tuple[int, Any]] = []
    for start, rows in state.pending_blocks:
        if preserve_prefix and start < target_block_start:
            kept_pending.append((start, rows))
        else:
            if preserve_prefix and start == target_block_start and local_start > 0:
                saved_prefix = rows[:local_start].copy()
            buf.release_block(rows)
    state.pending_blocks = kept_pending

    buf.discard(req_id)
    if local_start > 0:
        new_tail = buf._tail(req_id, target_block_start)
        if saved_prefix is not None:
            buf._rows[new_tail.slot, :local_start] = saved_prefix
        else:
            buf._rows[new_tail.slot, :local_start] = 0
        new_tail.length = local_start

    state.capture_cursor = target
    state.scheduled_cursor = target
    if preserve_prefix:
        state.emit_cursor = min(state.emit_cursor, target)
    else:
        state.emit_cursor = target
    if hasattr(state, "buffer_start"):
        state.buffer_start = min(int(state.buffer_start), target_block_start) if preserve_prefix else target_block_start
    heads = getattr(aux, "_prime_rl_head_rows", None)
    if isinstance(heads, dict) and req_id in heads:
        if preserve_prefix:
            head_start, head_rows = heads[req_id]
            buf_start = int(getattr(state, "buffer_start", target_block_start))
            keep_len = max(min(target, buf_start) - head_start, 0)
            if keep_len <= 0:
                heads.pop(req_id, None)
            else:
                heads[req_id] = (head_start, head_rows[:keep_len])
        else:
            heads.pop(req_id, None)
    return {"active": True, "found": True, "new_cursor": target, "mode": "reanchor"}


def worker_reanchor_aux_output(
    worker: Any,
    req_id: str,
    new_computed_tokens: int,
    clear_keys: bool = True,
    new_block_hashes: list[bytes] | None = None,
) -> dict[str, Any]:
    """Re-anchor worker-side `AuxOutputWorkerConnector` after mid-session KV eviction/compaction.

    Prevents `"auxiliary output capture moved backwards"`, `"capture is not contiguous"`, and
    stale `emit_cursor` mismatches when `enable_return_routed_experts=True` is combined with
    `resumable=True` KV eviction or import.
    """
    aux = getattr(worker.model_runner, "aux_output_connector", None)
    if aux is None or getattr(aux, "_buffer", None) is None:
        return {"active": False}

    with aux._lock:
        return reanchor_aux_worker_request_locked(
            aux,
            req_id,
            int(new_computed_tokens),
            new_block_hashes=new_block_hashes,
            preserve_prefix=False,
            clear_keys=(clear_keys and new_block_hashes is None),
        )


def worker_snapshot_routed_experts(
    worker: Any,
    req_id: str,
    start_pos: int = 0,
    end_pos: int | None = None,
) -> Any:
    """Snapshot captured routed_experts `[T, num_layers, top_k]` for a parked session.

    Invoked before inter-turn KV eviction re-anchors `AuxOutputWorkerConnector` so
    exact per-turn routed experts are preserved for R3 replay even on dropped spans.
    """
    import numpy as np

    aux = getattr(worker.model_runner, "aux_output_connector", None)
    if aux is None or aux._buffer is None or aux._store is None:
        return None
    from vllm.distributed.aux_output_connector.routed_experts import materialize_routed_experts

    with aux._lock:
        state = aux._requests.get(req_id)
        if state is None or state.capture_cursor is None:
            return None
        token_end = int(state.capture_cursor)
        if end_pos is not None:
            token_end = min(token_end, int(end_pos))
        if token_end <= start_pos:
            return None
        buf = aux._buffer
        store = aux._store
        block_size = buf.block_size
        stored_end = min(token_end // block_size, len(state.aux_output_keys)) * block_size
        parts = []
        if start_pos < stored_end:
            first_blk = start_pos // block_size
            stored = materialize_routed_experts(
                store,
                state.aux_output_keys[first_blk : stored_end // block_size],
                shape_per_token=buf.shape_per_token,
                dtype=buf.dtype,
            )
            local_start = start_pos % block_size
            parts.append(stored[local_start : local_start + stored_end - start_pos])
        buf_start = max(start_pos, stored_end)
        if buf_start < token_end:
            suffix = buf.read(req_id, buf_start, token_end, state.pending_blocks)
            parts.append(suffix)
        return np.concatenate(parts, axis=0).copy() if parts else None


def worker_kv_stats(
    worker: Any,
    group_payloads: list[dict[str, Any]],
    global_heads: list[int] | None = None,
    reduce: str = "none",
    arrays: bool = False,
) -> dict[str, Any]:
    """Compute per-(layer, position, head) K/V L2 norm, mean, and std on GPU.

    When `reduce` is `"summary"` or `"mean_heads"`, head-dimension reductions are
    computed directly on GPU before `` so large spans stay tiny
    and fast across TP ranks. When `reduce == "none"`, full `[T, H_local]`
    matrices are returned.
    """
    tp_rank, tp_size = _get_tp_rank_and_size(worker)
    reduce_heads = reduce in ("summary", "mean_heads")
    layer_stats = _HostRows(arrays)
    selectors = {}

    for gp in group_payloads:
        b_ids = gp["block_ids"]
        s_ids = gp["slot_ids"]
        if not len(b_ids):
            continue
        b_t = s_t = None
        valid_indices = gp.get("valid_indices", range(len(b_ids)))
        if not arrays:
            valid_indices = list(valid_indices)
        for meta in gp["layers"]:
            local_num_heads = int(meta["num_kv_heads"])
            should_run, local_heads = _filter_local_heads(
                global_heads,
                local_num_heads,
                tp_rank,
                tp_size,
                meta["kind"],
            )
            if not should_run:
                continue
            layer_obj, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
            if raw is None:
                continue
            k_view, v_view = get_layer_kv_views(layer_obj, raw, int(meta["head_size"]))
            if b_t is None:
                dev = k_view.device
                b_t = torch.tensor(b_ids, dtype=torch.long, device=dev)
                s_t = torch.tensor(s_ids, dtype=torch.long, device=dev)

            axes = tuple(meta["axes"])
            selected = _read_heads(selectors, local_heads, k_view.device)
            kf = _select_slots_bnhd(k_view, axes, b_t, s_t, selected).float()  # [T, H_sel, D]
            k_norm = kf.norm(dim=-1)  # [T, H_sel]
            if reduce != "norms":
                k_mean = kf.mean(dim=-1)
                k_std = kf.std(dim=-1, unbiased=False)

            if v_view is not None:
                vf = _select_slots_bnhd(v_view, axes, b_t, s_t, selected).float()
                v_norm = vf.norm(dim=-1)
                if reduce != "norms":
                    v_mean = vf.mean(dim=-1)
                    v_std = vf.std(dim=-1, unbiased=False)
            else:
                v_norm = v_mean = v_std = None

            head_offset = 0 if (meta["kind"] == "sconv" or tp_size <= 1) else tp_rank * local_num_heads
            if local_heads is None:
                owned_global_heads = [head_offset + h for h in range(local_num_heads)]
            else:
                owned_global_heads = [head_offset + int(h) for h in local_heads]

            item = {
                "layer_name": meta["layer_name"],
                "layer_id": int(meta["layer_id"]),
                "pass_idx": int(meta["pass_idx"]),
                "kind": meta["kind"],
                "valid_indices": valid_indices,
                "global_head_ids": owned_global_heads,
                "reduced": reduce_heads or reduce == "norms",
            }
            if reduce_heads or reduce == "norms":
                item["k_norm_sum"] = k_norm.sum(dim=-1)
                item["v_norm_sum"] = v_norm.sum(dim=-1) if v_norm is not None else None
                # The internal merge path consumes only the two norms.
                if reduce_heads:
                    item.update(
                        k_norm_min=k_norm.min(),
                        k_norm_max=k_norm.max(),
                        k_mean_sum=k_mean.sum(),
                        k_std_sum=k_std.sum(),
                        v_norm_min=v_norm.min() if v_norm is not None else None,
                        v_norm_max=v_norm.max() if v_norm is not None else None,
                        v_mean_sum=v_mean.sum() if v_mean is not None else None,
                        v_std_sum=v_std.sum() if v_std is not None else None,
                    )
            else:
                item.update(k_norm=k_norm, k_mean=k_mean, k_std=k_std, v_norm=v_norm, v_mean=v_mean, v_std=v_std)
            layer_stats.append(item)

    return {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "layers": layer_stats.flush(),
    }


def worker_probe_attention(
    worker: Any,
    query_group_payloads: list[dict[str, Any]],
    key_group_payloads: list[dict[str, Any]],
    global_heads: list[int] | None = None,
    metric: str = "softmax",
    temperature: float = 1.0,
    value_weighted: bool = False,
    reduce: str = "none",
    arrays: bool = False,
) -> dict[str, Any]:
    """Compute GPU attention affinity between `query_positions` and `key_positions` in KV space.

    Uses stored K vectors at `query_positions` as probe queries against stored K vectors at
    `key_positions` across attention layers:
      - `metric="softmax"`: softmax((K_q @ K_k^T) / (sqrt(D) * temperature)) over keys
      - `metric="dot"`: (K_q @ K_k^T) / sqrt(D)
      - `metric="cosine"`: cosine_similarity(K_q, K_k)
    Optionally weights key affinities by `||V_k||_2` (`value_weighted=True`, H2O-style).
    Reduces over query positions (mean and max) on GPU to return `[H_local, T_key]`,
    or further reduces over local heads when `reduce in ("summary", "mean_heads")`.
    """
    import math as _math

    tp_rank, tp_size = _get_tp_rank_and_size(worker)
    reduce_heads = reduce in ("summary", "mean_heads")
    key_by_group = {gp["group_id"]: gp for gp in key_group_payloads}
    layer_out = _HostRows(arrays)
    selectors = {}
    temp = max(float(temperature), 1e-6)

    for q_gp in query_group_payloads:
        gid = q_gp["group_id"]
        k_gp = key_by_group.get(gid)
        if k_gp is None or not len(q_gp["block_ids"]) or not len(k_gp["block_ids"]):
            continue

        qb_t = qs_t = kb_t = ks_t = None
        valid_indices = k_gp.get("valid_indices", range(len(k_gp["block_ids"])))
        if not arrays:
            valid_indices = list(valid_indices)
        for meta in q_gp["layers"]:
            if meta["kind"] == "sconv":
                continue
            local_num_heads = int(meta["num_kv_heads"])
            should_run, local_heads = _filter_local_heads(
                global_heads,
                local_num_heads,
                tp_rank,
                tp_size,
                meta["kind"],
            )
            if not should_run:
                continue
            layer_obj, raw = _get_worker_raw_tensor(worker, meta["layer_name"])
            if raw is None:
                continue
            k_view, v_view = get_layer_kv_views(layer_obj, raw, int(meta["head_size"]))
            if qb_t is None:
                dev = k_view.device
                qb_t = torch.tensor(q_gp["block_ids"], dtype=torch.long, device=dev)
                qs_t = torch.tensor(q_gp["slot_ids"], dtype=torch.long, device=dev)
                kb_t = torch.tensor(k_gp["block_ids"], dtype=torch.long, device=dev)
                ks_t = torch.tensor(k_gp["slot_ids"], dtype=torch.long, device=dev)

            axes = tuple(meta["axes"])
            selected = _read_heads(selectors, local_heads, k_view.device)
            with torch.no_grad():
                kk = _select_slots_bnhd(k_view, axes, kb_t, ks_t, selected).float()  # [Tk, H, D]
                n_q = int(qb_t.shape[0])
                n_k = int(kk.shape[0])
                n_h = int(kk.shape[1])
                head_dim = max(int(kk.shape[-1]), 1)

                if metric == "cosine":
                    kk_eff = torch.nn.functional.normalize(kk, dim=-1, eps=1e-6)
                    scale = 1.0
                else:
                    kk_eff = kk
                    scale = 1.0 / (_math.sqrt(head_dim) * (temp if metric == "softmax" else 1.0))

                # Chunk along queries so `[H, q_chunk, Tk]` fp32 stays bounded (~64 MiB)
                # even when an agent probes full-context spans (e.g. 24k x 24k).
                q_chunk = max(1, min(n_q, _PROBE_ATTENTION_MAX_CHUNK_ELEMS // max(n_h * n_k, 1)))
                sum_scores = torch.zeros((n_h, n_k), dtype=torch.float32, device=kk.device)
                max_scores: torch.Tensor | None = None

                for q0 in range(0, n_q, q_chunk):
                    q1 = min(q0 + q_chunk, n_q)
                    kq_c = _select_slots_bnhd(
                        k_view, axes, qb_t[q0:q1], qs_t[q0:q1], selected
                    ).float()  # [q_c, H, D]
                    if metric == "cosine":
                        kq_c = torch.nn.functional.normalize(kq_c, dim=-1, eps=1e-6)
                        aff_c = torch.einsum("qhd,khd->hqk", kq_c, kk_eff)
                    else:
                        aff_c = torch.einsum("qhd,khd->hqk", kq_c, kk_eff) * scale
                        if metric == "softmax":
                            aff_c = torch.softmax(aff_c, dim=-1)
                    sum_scores.add_(aff_c.sum(dim=1))
                    chunk_max = aff_c.max(dim=1).values
                    max_scores = (
                        chunk_max if max_scores is None else torch.maximum(max_scores, chunk_max)
                    )
                    del kq_c, aff_c, chunk_max

                mean_scores = sum_scores / float(n_q)
                assert max_scores is not None

                if value_weighted and v_view is not None:
                    vk = _select_slots_bnhd(v_view, axes, kb_t, ks_t, selected).float()  # [Tk, H, D]
                    v_norm = vk.norm(dim=-1).transpose(0, 1)  # [H, Tk], >= 0 so commutes with mean/max
                    mean_scores = mean_scores * v_norm
                    max_scores = max_scores * v_norm

            head_offset = 0 if tp_size <= 1 else tp_rank * local_num_heads
            if local_heads is None:
                owned_global_heads = [head_offset + h for h in range(local_num_heads)]
            else:
                owned_global_heads = [head_offset + int(h) for h in local_heads]

            if reduce_heads:
                layer_out.append(
                    {
                        "layer_name": meta["layer_name"],
                        "layer_id": int(meta["layer_id"]),
                        "pass_idx": int(meta["pass_idx"]),
                        "kind": meta["kind"],
                        "valid_key_indices": valid_indices,
                        "global_head_ids": owned_global_heads,
                        "reduced": True,
                        "sum_over_heads": mean_scores.sum(dim=0),
                        "max_over_heads": max_scores.max(dim=0).values,
                    }
                )
            else:
                layer_out.append(
                    {
                        "layer_name": meta["layer_name"],
                        "layer_id": int(meta["layer_id"]),
                        "pass_idx": int(meta["pass_idx"]),
                        "kind": meta["kind"],
                        "valid_key_indices": valid_indices,
                        "global_head_ids": owned_global_heads,
                        "reduced": False,
                        "mean_scores": mean_scores,
                        "max_scores": max_scores,
                    }
                )

    return {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "metric": metric,
        "value_weighted": bool(value_weighted),
        "layers": layer_out.flush(),
    }



