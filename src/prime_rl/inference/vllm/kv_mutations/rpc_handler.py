"""EngineCore-side RPC handler for AsyncLLM multiprocessing KV-cache mutations.

Invoked inside vLLM's `EngineCoreProc` via `EngineCore.kv_lab_rpc(op, payload)`
(dispatched by `AsyncLLM.engine_core.call_utility_async("kv_lab_rpc", op, payload)`).

Because UTILITY RPCs execute on the EngineCore loop between `scheduler.schedule()` steps,
every KV mutation, CoW clone, and variable-length compaction is 100% atomic with respect
to concurrent batched prefill/decode across 64+ active rollouts.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from .editor import KVSession, KVSessionEditor
from .mutation_program import MutationOp


class EngineCoreKVAdapter:
    """Thin adapter letting `KVSessionEditor` run directly inside `EngineCoreProc` (no LLMEngine wrapper)."""

    def __init__(self, engine_core: Any) -> None:
        # Create a minimal shim matching the attributes KVSessionEditor reads from LLMEngine
        class _ClientShim:
            def __init__(self, ec: Any) -> None:
                self.engine_core = ec

        class _EngineShim:
            def __init__(self, ec: Any) -> None:
                self.engine_core = _ClientShim(ec)

        self.editor = KVSessionEditor(_EngineShim(engine_core))
        self.engine_core = engine_core
        self.scheduler = engine_core.scheduler
        # Attach self onto scheduler so Scheduler.add_request can hydrate pending CoW forks.
        self.scheduler._kv_lab_adapter = self

    def _resolve_req_id(self, req_id: str) -> str:
        """Resolve snapshot ID, exact internal `req_id`, or `AsyncLLM` external `request_id`."""
        if req_id in self.editor._snapshot_reqs:
            return req_id
        reqs = self.scheduler.requests
        if req_id in reqs:
            return req_id
        # AsyncLLM appends `-{uuid}` to external request_id and sets `external_req_id`
        matches = [
            rid
            for rid, r in reqs.items()
            if getattr(r, "external_req_id", None) == req_id
            or (not getattr(r, "external_req_id", None) and rid.rpartition("-")[0] == req_id)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous external request_id {req_id!r}, matched {matches}")
        raise KeyError(
            f"Request {req_id!r} not found in scheduler.requests or snapshots "
            f"(active={len(reqs)}, snapshots={len(self.editor._snapshot_reqs)})"
        )

    def _ensure_session(self, internal_req_id: str) -> None:
        if internal_req_id not in self.editor.sessions:
            self.editor.sessions[internal_req_id] = KVSession(req_id=internal_req_id)

    def _prune_dead_sessions(self) -> None:
        active = self.scheduler.requests
        snaps = self.editor._snapshot_reqs
        for rid in list(self.editor.sessions.keys()):
            if rid not in active and rid not in snaps:
                self.editor.sessions.pop(rid, None)

    def _measured_merge(self, rid: str, ops: list[MutationOp], measure: dict):
        """Observe norms immediately around ordered blends in one EngineCore turn.

        The controller still decides which scales to apply and records each
        one in the journal. Never submit an unmeasured retry after a failure.
        """
        start = measure["offset"]
        if type(start) is not int or not 0 <= start < len(ops):
            raise ValueError("Invalid measured merge offset")
        merge = ops[start:]
        selector = {k: getattr(merge[0], k) for k in ("scope", "layer_ids", "passes", "heads")}
        if any(op.op != "copy_span_kv" or any(getattr(op, k) != v for k, v in selector.items()) for op in merge):
            raise ValueError("A measured merge requires copy operations on the same layers and heads")
        resolved = self.editor._preflight_batch(rid, ops, self._resolve_req_id)
        source, target = measure["ref_positions"], measure["dst_positions"]
        if not source or len(source) != len(target):
            raise ValueError("Merge measurement requires matching reference and target lengths")
        for positions, field in ((source, "src_positions"), (target, "positions")):
            covered = {p for op in merge for p in getattr(op, field)}
            if any(type(p) is not int or p not in covered for p in positions):
                raise ValueError("Measurement outside the merged positions")

        def norms(positions):
            return self.editor.kv_stats(rid, positions, **selector, norms_only=True)["layers"]

        records = self.editor._execute_batch(rid, ops[:start], resolved)
        before = norms(source)
        records.extend(self.editor._execute_batch(rid, merge, resolved))
        after = norms(target) if before else []
        return records, {"pre_norms": before, "post_norms": after}

    def dispatch(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        payload = payload or {}
        self._prune_dead_sessions()

        if op in ("anatomy", "pool_stats"):
            pool = {
                "num_blocks": self.editor.anatomy.num_blocks,
                "free_blocks": self.editor.get_free_block_count(),
                "active_requests": len(self.scheduler.requests),
                "active_snapshots": len(self.editor._snapshot_reqs),
                "unit_block_size": math.lcm(
                    *(m.block_size for m in self.editor.coordinator.single_type_managers)
                ),
            }

            if op == "anatomy":
                return {**self.editor.anatomy.summary_dict(), **pool, "measured_merges": True}
            return pool

        if op == "clone_session":
            src_rid = self._resolve_req_id(payload["src_req_id"])
            snapshot_id = str(payload["snapshot_id"])
            return self.editor.clone_session(src_rid, snapshot_id)

        if op == "release_snapshot":
            return self.editor.release_snapshot(str(payload["snapshot_id"]))

        if op == "register_pending_fork":
            return self.editor.register_pending_fork(
                str(payload["external_req_id"]),
                str(payload["snapshot_id"]),
            )

        if op == "cancel_pending_fork":
            return self.editor.cancel_pending_fork(str(payload["external_req_id"]), str(payload["snapshot_id"]))

        if op == "list_snapshots":
            return {
                "snapshots": sorted(self.editor._snapshot_reqs.keys()),
                "count": len(self.editor._snapshot_reqs),
                "free_blocks": self.editor.get_free_block_count(),
            }

        if op == "inspect_request":
            rid = self._resolve_req_id(payload["req_id"])
            req = self.editor.get_scheduler_request(rid)
            include_tokens = bool(payload.get("include_tokens", True))
            full_gid, blocks = None, None
            if payload.get("include_blocks", True):
                full = self.editor.anatomy.select_layers(scope="full_attn")
                if full:
                    full_gid = full[0].group_id
                    blocks = self.editor.get_block_table_snapshot(rid, group_id=full_gid)[full_gid]
            return {
                "internal_req_id": rid,
                "status": str(req.status),
                "num_computed_tokens": int(req.num_computed_tokens),
                "num_tokens": int(req.num_tokens),
                "computed_token_ids": (
                    [int(t) for t in req._all_token_ids[: req.num_computed_tokens]]
                    if include_tokens
                    else None
                ),
                "full_attn_group_id": full_gid,
                "full_attn_blocks": blocks,
                "free_blocks": self.editor.get_free_block_count(),
            }

        if op == "read_kv_checksum":
            rid = self._resolve_req_id(payload["req_id"])
            positions = payload["positions"]
            scope = payload.get("scope", "all_attn")
            heads = payload.get("heads", None)
            layer_ids = payload.get("layer_ids", None)
            passes = payload.get("passes", None)
            return self.editor.read_kv_checksum(
                rid,
                positions,
                scope=scope,
                layer_ids=layer_ids,
                passes=passes,
                heads=heads,
            )

        if op == "snapshot_routed_experts":
            rid = self._resolve_req_id(payload["req_id"])
            start_pos = int(payload.get("start_pos", 0))
            arr = self.editor.snapshot_routed_experts(rid, start_pos=start_pos)
            if arr is None:
                return {"routed_experts": None}
            import base64

            return {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "data_b64": base64.b64encode(arr if arr.flags.c_contiguous else arr.tobytes()).decode("ascii"),
            }

        if op == "kv_stats":
            rid = self._resolve_req_id(payload["req_id"])
            return self.editor.kv_stats(
                rid,
                payload["positions"],
                scope=payload.get("scope", "all_attn"),
                layer_ids=payload.get("layer_ids", None),
                passes=payload.get("passes", None),
                heads=payload.get("heads", None),
                reduce=str(payload.get("reduce", "summary")),
                norms_only=bool(payload.get("norms_only", False)),
            )

        if op == "probe_attention":
            rid = self._resolve_req_id(payload["req_id"])
            return self.editor.probe_attention(
                rid,
                payload["query_positions"],
                payload["key_positions"],
                scope=payload.get("scope", "full_attn"),
                layer_ids=payload.get("layer_ids", None),
                passes=payload.get("passes", None),
                heads=payload.get("heads", None),
                metric=payload.get("metric", "softmax"),
                temperature=float(payload.get("temperature", 1.0)),
                value_weighted=bool(payload.get("value_weighted", False)),
                reduce=str(payload.get("reduce", "auto")),
            )

        if op == "apply_op":
            rid = self._resolve_req_id(payload["req_id"])
            self._ensure_session(rid)
            mut_op = MutationOp.from_dict(payload["mutation_op"])
            rec = self.editor.apply_mutation_batch(rid, [mut_op], resolve_req_fn=self._resolve_req_id)[0]
            req = self.editor.get_scheduler_request(rid)
            return {
                "internal_req_id": rid,
                "op": rec.op,
                "elapsed_ms": rec.elapsed_ms,
                "details": rec.details,
                "new_num_computed_tokens": int(req.num_computed_tokens),
                "free_blocks": self.editor.get_free_block_count(),
            }

        if op in ("apply_batch", "apply_measured_batch"):
            rid = self._resolve_req_id(payload["req_id"])
            self._ensure_session(rid)
            t0 = time.perf_counter()
            ops = [MutationOp.from_dict(raw) for raw in (payload.get("mutation_ops") or [])]
            measurements = {}
            if op == "apply_measured_batch":
                executed, measurements = self._measured_merge(rid, ops, payload["measure"])
            else:
                executed = self.editor.apply_mutation_batch(rid, ops, resolve_req_fn=self._resolve_req_id)
            req = self.editor.get_scheduler_request(rid)
            return {
                "internal_req_id": rid,
                "records": [
                    {"op": rec.op, "elapsed_ms": rec.elapsed_ms, "details": rec.details}
                    for rec in executed
                ],
                "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "new_num_computed_tokens": int(req.num_computed_tokens),
                "free_blocks": self.editor.get_free_block_count(),
                **measurements,
            }

        if op == "reload_weights_from_safetensors":
            t0 = time.perf_counter()
            ckpt_path = payload["path"]

            def _load_worker_weights(worker: Any, path: str) -> int:
                from safetensors.torch import load_file

                sd = load_file(path, device="cpu")
                loaded = worker.model_runner.model.load_weights(sd.items())
                torch.cuda.synchronize()
                return len(loaded) if loaded is not None else len(sd)

            res = self.engine_core.model_executor.collective_rpc(
                _load_worker_weights, args=(ckpt_path,)
            )
            # Reset prefix cache so future rollouts never reuse stale-weight KV blocks!
            self.engine_core.reset_prefix_cache()
            return {
                "loaded_counts": res,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        raise ValueError(f"Unknown kv_lab_rpc op: {op!r}")


def handle_engine_core_rpc(engine_core: Any, op: str, payload: dict[str, Any] | None = None) -> Any:
    """Entry point invoked by `EngineCore.kv_lab_rpc`."""
    adapter = getattr(engine_core, "_kv_lab_adapter", None)
    if adapter is None:
        adapter = EngineCoreKVAdapter(engine_core)
        engine_core._kv_lab_adapter = adapter
    return adapter.dispatch(op, payload)
