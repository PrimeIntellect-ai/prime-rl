"""KVSessionEditor: Resumable multi-turn sessions + batch-safe CoW KV mutation & variable-length compaction.

Operates directly on an in-process vLLM v1 `LLMEngine` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`),
where `Scheduler`, `KVCacheManager`, `BlockPool`, and `GPUModelRunner` share one Python process.

Core guarantees:
  1. Prefix-cache & multi-rollout CoW isolation:
     No physical KV block with `ref_cnt > 1` or `block_hash is not None` is ever written in place.
     Before any write, shared/cached blocks are cloned to private unhashed blocks on GPU, and
     mutated block hashes are salted so Turn 2's `cache_blocks()` can never poison the global
     prefix cache.
  2. Expressive KV operations:
     - `read_kv`: extract K/V slices across any subset of (scope, layers, passes, heads, positions)
     - `scale_kv`: scale K and/or V by scalars or per-head/per-position tensors
     - `transform_kv`: apply arbitrary PyTorch callables `(K, V) -> (K_new, V_new)`
     - `inject_kv`: write arbitrary K/V tensors (or blend/copy from another span/session)
     - `evict_blocks`: zero-copy block-aligned true eviction (shrinks `req_to_blocks` & frees GPU blocks)
     - `evict_and_compact_tokens`: arbitrary token-level true eviction & compaction across all HMA
       groups (`full_attn`, `swa_attn`, `sconv`), reclaiming trailing blocks back to `BlockPool`.
  3. Seamless Turn 2+ resumption:
     Because vLLM v1 schedules resumed streaming sessions via `scheduled_new_reqs`, `GPUModelRunner`
     automatically reloads `req_states` (`all_token_ids`, `num_computed_tokens`) and overwrites
     `block_tables` from the updated `Scheduler` / `KVCacheManager` state on the next step.
"""

from __future__ import annotations

import math
import os
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Sequence

import numpy as np
import torch

from .anatomy import (
    LayerCacheInfo,
    ModelKVAnatomy,
    get_layer_kv_views,
    inspect_kv_anatomy,
    inspect_kv_anatomy_via_rpc,
)
from .mutation_program import MutationOp, MutationProgram
from .session_manager import _extract_delta_logprobs
from .tp_worker_ops import (
    KV_WORKER_RPC_ERROR_KEY,
    worker_apply_affine,
    worker_apply_affines,
    worker_compact_groups,
    worker_copy_span,
    worker_copy_spans,
    worker_cow_copy_blocks,
    worker_kv_stats,
    worker_probe_attention,
    worker_read_kv_checksum,
    worker_reanchor_aux_output,
    worker_safe_call,
    worker_snapshot_routed_experts,
)

Scope = Literal["full_attn", "swa_attn", "all_attn", "sconv", "all"]


@dataclass
class MutationRecord:
    op: str
    req_id: str
    elapsed_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnResult:
    req_id: str
    turn_idx: int
    generated_token_ids: list[int]
    generated_text: str
    finish_reason: str | None
    stop_reason: Any
    status: str
    num_computed_tokens: int
    num_tokens: int
    num_cached_tokens: int
    elapsed_ms: float
    steps: int
    generated_logprobs: list[float | None] = field(default_factory=list)
    prompt_logprobs: list[float | None] = field(default_factory=list)
    routed_experts: Any = None


@dataclass
class KVSession:
    req_id: str
    turn_idx: int = 0
    mutation_seq: int = 0
    history_turns: list[TurnResult] = field(default_factory=list)
    mutations: list[MutationRecord] = field(default_factory=list)


def _select_4d_slots(
    tensor: torch.Tensor,
    info: LayerCacheInfo,
    block_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    heads: Sequence[int] | None = None,
) -> torch.Tensor:
    """Gather `[T, H_sel, D]` from a 4D KV tensor regardless of (B, N, H, D) vs (B, H, N, D)."""
    # Normalize view to [B, N, H, D] via zero-copy permute!
    perm = (info.block_axis, info.slot_axis, info.head_axis, info.dim_axis)
    view_bnhd = tensor.permute(perm)
    gathered = view_bnhd[block_ids, slot_ids]  # [T, H, D]
    if heads is not None:
        head_idx = torch.as_tensor(list(heads), dtype=torch.long, device=tensor.device)
        gathered = gathered.index_select(1, head_idx)
    return gathered


def _write_4d_slots(
    tensor: torch.Tensor,
    info: LayerCacheInfo,
    block_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    values: torch.Tensor,
    heads: Sequence[int] | None = None,
) -> None:
    """Scatter `[T, H_sel, D]` back into a 4D KV tensor in place."""
    perm = (info.block_axis, info.slot_axis, info.head_axis, info.dim_axis)
    view_bnhd = tensor.permute(perm)
    vals = values.to(dtype=view_bnhd.dtype, device=view_bnhd.device)
    if heads is None:
        view_bnhd[block_ids, slot_ids] = vals
    else:
        head_idx = torch.as_tensor(list(heads), dtype=torch.long, device=tensor.device)
        # [T, 1] x [1, H_sel] broadcast indexing
        view_bnhd[block_ids[:, None], slot_ids[:, None], head_idx[None, :]] = vals


def _private_block_hashes(count: int) -> list[bytes]:
    """Keys for private KV pages with no corresponding token content hash."""
    # Opaque V32 preserves every byte, including trailing zeroes.
    return np.frombuffer(os.urandom(32 * count), dtype="V32").tolist()


def _wire_ids(ids: np.ndarray) -> np.ndarray | list[int]:
    """Send nonnegative physical coordinates at the narrowest lossless width."""
    if ids.size and ids.min() < 0:
        raise ValueError("A null KV page cannot be included in a worker payload")
    if ids.size < 96:
        return ids.tolist()
    return ids.astype(np.min_scalar_type(int(ids.max(initial=0))), copy=False)


def _rounded_values(values: np.ndarray, digits: int) -> list[float]:
    """Match Python round on FP64 vectors of per-token tool results."""
    if values.size < 64:
        return [round(v, digits) for v in values.tolist()]
    # Below 2**52 all half integers are representable. Multiplication
    # cannot cross a rounding boundary without landing on it. Resolve
    # those ties from the original FP64 value (e.g. 2.675 at 2 digits).
    scale = 10**digits
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = values * scale
        nearest = np.rint(scaled)
        ambiguous = (np.abs(scaled - nearest) == 0.5) | (np.abs(scaled) >= 2**52)
    out = (nearest / scale).tolist()
    for i in np.flatnonzero(ambiguous):
        out[i] = round(float(values[i]), digits)
    return out


def _rank_values(
    slices: list[dict[str, Any]], key: str, valid: Sequence[int], size: int, *, maximum: bool = False
) -> np.ndarray:
    """Merge rank-local head reductions in the same FP64 order as the list implementation."""
    values = np.array(slices[0][key], dtype=np.float64)
    merge = np.maximum if maximum else np.add
    for item in slices[1:]:
        merge(values, item[key], out=values)
    if len(valid) == size:
        # The editor emits increasing offsets, not absolute token IDs.
        return values
    full = np.zeros(size, dtype=np.float64)
    full[valid] = values
    return full


class KVSessionEditor:
    """High-level controller for resumable sessions and batch-safe KV mutations on vLLM v1."""

    def __init__(self, llm_engine: Any) -> None:
        from prime_rl.inference.vllm.routes_in_kv import routes_in_kv_enabled

        if routes_in_kv_enabled():
            raise ValueError("KV mutations do not support routed_experts_in_kv_cache")
        self.engine = llm_engine
        # Locate in-process EngineCore
        engine_core_client = llm_engine.engine_core
        if not hasattr(engine_core_client, "engine_core"):
            raise RuntimeError(
                "KVSessionEditor requires an in-process vLLM v1 EngineCore "
                "(set VLLM_ENABLE_V1_MULTIPROCESSING=0 and use LLMEngine)."
            )
        self.engine_core = engine_core_client.engine_core
        self.scheduler = self.engine_core.scheduler
        self.kv_mgr = self.scheduler.kv_cache_manager
        self.coordinator = self.kv_mgr.coordinator
        self.block_pool = self.kv_mgr.block_pool

        # Locate executor & worker(s): supports both TP=1 (UniprocExecutor) and TP>=2 (MultiprocExecutor)
        executor = self.engine_core.model_executor
        self.executor = executor
        self.tp_size = int(
            getattr(self.engine_core.vllm_config.parallel_config, "tensor_parallel_size", 1)
        )
        if hasattr(executor, "driver_worker") and self.tp_size == 1:
            self.is_distributed = False
            self.worker = executor.driver_worker.worker
            self.model_runner = self.worker.model_runner
            self.forward_ctx = self.model_runner.compilation_config.static_forward_context
            self.kv_caches_by_layer: dict[str, torch.Tensor] = getattr(
                self.model_runner, "kv_caches_by_layer", {}
            )
            self.anatomy: ModelKVAnatomy = inspect_kv_anatomy(self.engine_core, self.worker)
        else:
            self.is_distributed = True
            self.worker = None
            self.model_runner = None
            self.forward_ctx = {}
            self.kv_caches_by_layer = {}
            self.anatomy = inspect_kv_anatomy_via_rpc(self.engine_core)
        self.sessions: dict[str, KVSession] = {}
        # Lightweight parked snapshot Requests (kept outside scheduler.requests so
        # scheduler.has_unfinished_requests() stays accurate while holding CoW block refs).
        self._snapshot_reqs: dict[str, Any] = {}
        # Pending fork map: external_req_id -> snapshot_id (consumed on Scheduler.add_request).
        self._pending_forks: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_raw_tensor(self, layer_name: str) -> torch.Tensor:
        raw = self.kv_caches_by_layer.get(layer_name)
        if raw is None:
            layer_obj = self.forward_ctx[layer_name]
            raw = getattr(layer_obj, "kv_cache", None)
        if isinstance(raw, list):
            raw = raw[0]
        assert isinstance(raw, torch.Tensor), f"Missing KV tensor for {layer_name}"
        return raw

    def _get_kv_views(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        info = self.anatomy.layers[layer_name]
        layer_obj = self.forward_ctx[layer_name]
        raw = self._get_raw_tensor(layer_name)
        return get_layer_kv_views(layer_obj, raw, info.head_size)

    def get_scheduler_request(self, req_id: str) -> Any:
        if req_id in self._snapshot_reqs:
            return self._snapshot_reqs[req_id]
        if req_id not in self.scheduler.requests:
            raise KeyError(f"Request {req_id!r} not found in scheduler.requests or snapshots")
        return self.scheduler.requests[req_id]

    def _assert_parked(self, req_id: str) -> Any:
        from vllm.v1.request import RequestStatus

        req = self.get_scheduler_request(req_id)
        if req.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
            raise RuntimeError(
                f"Request {req_id!r} must be parked in WAITING_FOR_STREAMING_REQ before KV mutation, "
                f"got status={req.status}"
            )
        return req

    def get_block_table_snapshot(self, req_id: str, *, group_id: int | None = None) -> dict[int, list[dict[str, Any]]]:
        """Return current logical->physical block mapping & ref_cnt/hash state for all HMA groups."""
        snap: dict[int, list[dict[str, Any]]] = {}
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            if group_id is not None and group_id != gid:
                continue
            blocks = mgr.req_to_blocks.get(req_id, [])
            snap[gid] = [
                {
                    "logical_idx": idx,
                    "block_id": b.block_id,
                    "is_null": b.is_null,
                    "ref_cnt": b.ref_cnt,
                    "is_hashed": b.block_hash is not None,
                    "writable": self.block_pool.is_block_writable(b),
                }
                for idx, b in enumerate(blocks)
            ]
        return snap

    def get_free_block_count(self) -> int:
        return self.block_pool.get_num_free_blocks()

    # ------------------------------------------------------------------
    # Resumable Session Lifecycle
    # ------------------------------------------------------------------
    def start_session(
        self,
        req_id: str,
        prompt_token_ids: Sequence[int],
        sampling_params: Any,
        *,
        run: bool = True,
    ) -> TurnResult | None:
        """Start a resumable streaming session (Turn 0) and optionally step until parked/finished."""
        if req_id in self.sessions:
            raise ValueError(f"Session {req_id!r} already exists")
        self.sessions[req_id] = KVSession(req_id=req_id)
        self._submit_chunk(req_id, list(prompt_token_ids), sampling_params, resumable=True)
        if run:
            return self.step_until_parked(req_id)
        return None

    def continue_session(
        self,
        req_id: str,
        delta_token_ids: Sequence[int],
        sampling_params: Any,
        *,
        run: bool = True,
        resumable: bool = True,
    ) -> TurnResult | None:
        """Append new tokens (e.g., tool stdout) to a parked session and step until parked/finished."""
        if req_id not in self.sessions:
            raise KeyError(f"Unknown session {req_id!r}")
        self._assert_parked(req_id)
        self._submit_chunk(req_id, list(delta_token_ids), sampling_params, resumable=resumable)
        if run:
            return self.step_until_parked(req_id)
        return None

    def close_session(self, req_id: str) -> None:
        """Abort and free all blocks for a session cleanly."""
        if req_id in self.scheduler.requests or self.engine.output_processor.has_request(req_id):
            self.engine.abort_request([req_id])
        self.sessions.pop(req_id, None)

    def _collective_rpc_checked(
        self,
        func: Callable[..., Any],
        *,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Run a `tp_worker_ops` function via `worker_safe_call` across all TP ranks.

        Using `worker_safe_call` guarantees every TP rank responds with `SUCCESS` so
        vLLM's `MultiprocExecutor.get_response()` always drains all TP response queues
        before any worker error is raised back to the caller.
        """
        fn_name = getattr(func, "__name__", None)
        if not isinstance(fn_name, str):
            raise TypeError(f"Expected a named worker function, got {func!r}")
        res_list = self.executor.collective_rpc(
            worker_safe_call,
            args=(fn_name, *args),
            kwargs=kwargs,
        )
        if not isinstance(res_list, list):
            res_list = [res_list]
        errors: list[str] = []
        for idx, r in enumerate(res_list):
            if isinstance(r, dict) and KV_WORKER_RPC_ERROR_KEY in r:
                errors.append(
                    f"tp_rank={r.get('tp_rank', idx)} "
                    f"{r.get('error_type', 'Error')}: {r[KV_WORKER_RPC_ERROR_KEY]}"
                )
        if errors:
            raise RuntimeError(f"KV worker RPC '{fn_name}' failed: " + "; ".join(errors))
        return res_list

    def _run_edit(self, fn: Callable[..., Any], *args: Any) -> list[Any]:
        if self.is_distributed:
            return self._collective_rpc_checked(fn, args=args)
        return [fn(self.worker, *args)]

    def snapshot_routed_experts(self, req_id: str, start_pos: int = 0) -> Any:
        """Read captured routed_experts `[T, num_layers, top_k]` for a parked session before eviction."""
        end_pos: int | None = None
        try:
            req = self.get_scheduler_request(req_id)
            end_pos = int(req.num_computed_tokens)
        except Exception:
            end_pos = None
        if self.is_distributed:
            results = self._collective_rpc_checked(
                worker_snapshot_routed_experts,
                args=(req_id, int(start_pos), end_pos),
            )
            for res in results:
                if res is not None:
                    return res
            return None
        return worker_snapshot_routed_experts(self.worker, req_id, int(start_pos), end_pos)

    def _submit_chunk(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: Any,
        *,
        resumable: bool,
    ) -> None:
        from vllm.sampling_params import RequestOutputKind

        sp = sampling_params.clone() if hasattr(sampling_params, "clone") else sampling_params
        # Resumable sessions require non-FINAL_ONLY output kind in vLLM v1
        if resumable and getattr(sp, "output_kind", None) == RequestOutputKind.FINAL_ONLY:
            sp.output_kind = RequestOutputKind.DELTA

        supported_tasks = self.engine.get_supported_tasks()
        ec_req = self.engine.input_processor.process_inputs(
            request_id=req_id,
            prompt={"prompt_token_ids": prompt_token_ids},
            params=sp,
            supported_tasks=supported_tasks,
            resumable=resumable,
        )
        ec_req.external_req_id = req_id
        self.engine.output_processor.add_request(ec_req, None, None, 0)
        self.engine.engine_core.add_request(ec_req)

    def step_until_parked(self, req_id: str, max_steps: int = 20000) -> TurnResult:
        """Step the engine until `req_id` reaches WAITING_FOR_STREAMING_REQ or finishes."""
        from vllm.v1.request import RequestStatus

        sess = self.sessions[req_id]
        t0 = time.perf_counter()
        gen_tokens: list[int] = []
        gen_logprobs: list[float | None] = []
        prompt_logprobs: list[float | None] = []
        gen_text_parts: list[str] = []
        finish_reason: str | None = None
        stop_reason: Any = None
        routed_experts: Any = None
        num_cached_tokens = 0
        steps = 0

        for _ in range(max_steps):
            outputs = self.engine.step()
            steps += 1
            for out in outputs:
                if out.request_id != req_id:
                    continue
                if getattr(out, "num_cached_tokens", None):
                    num_cached_tokens = max(num_cached_tokens, int(out.num_cached_tokens))
                if getattr(out, "prompt_logprobs", None):
                    for lp_dict in out.prompt_logprobs:
                        if lp_dict is None:
                            prompt_logprobs.append(None)
                        else:
                            # Keep full dict temporarily? Store {tok_id: logprob} via helper or extract below
                            prompt_logprobs.append({int(k): float(v.logprob) for k, v in lp_dict.items()})
                if out.outputs:
                    comp = out.outputs[0]
                    if getattr(comp, "routed_experts", None) is not None:
                        routed_experts = comp.routed_experts
                    if len(comp.token_ids):
                        gen_tokens.extend(int(t) for t in comp.token_ids)
                        gen_logprobs.extend(_extract_delta_logprobs(comp))
                    if comp.text:
                        gen_text_parts.append(comp.text)
                    if comp.finish_reason is not None:
                        finish_reason = str(comp.finish_reason)
                        stop_reason = comp.stop_reason

            req = self.scheduler.requests.get(req_id)
            if req is None:
                status_str = "FINISHED"
                num_computed = 0
                num_tokens = 0
                break
            if req.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                status_str = "WAITING_FOR_STREAMING_REQ"
                num_computed = req.num_computed_tokens
                num_tokens = req.num_tokens
                break
            if req.is_finished():
                status_str = str(req.status)
                num_computed = req.num_computed_tokens
                num_tokens = req.num_tokens
                break
        else:
            raise TimeoutError(f"Session {req_id!r} did not park/finish within {max_steps} steps")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = TurnResult(
            req_id=req_id,
            turn_idx=sess.turn_idx,
            generated_token_ids=gen_tokens,
            generated_text="".join(gen_text_parts),
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            status=status_str,
            num_computed_tokens=num_computed,
            num_tokens=num_tokens,
            num_cached_tokens=num_cached_tokens,
            elapsed_ms=elapsed_ms,
            steps=steps,
            generated_logprobs=gen_logprobs,
            prompt_logprobs=prompt_logprobs,
            routed_experts=routed_experts,
        )
        sess.turn_idx += 1
        sess.history_turns.append(result)
        return result

    def step_many_until_parked(self, req_ids: Sequence[str], max_steps: int = 20000) -> dict[str, TurnResult]:
        """Step the engine until ALL `req_ids` reach WAITING_FOR_STREAMING_REQ or finish."""
        from vllm.v1.request import RequestStatus

        t0 = time.perf_counter()
        pending = set(req_ids)
        gen_tokens: dict[str, list[int]] = {r: [] for r in req_ids}
        gen_text: dict[str, list[str]] = {r: [] for r in req_ids}
        finish_reason: dict[str, str | None] = {r: None for r in req_ids}
        stop_reason: dict[str, Any] = {r: None for r in req_ids}
        num_cached: dict[str, int] = {r: 0 for r in req_ids}
        done_results: dict[str, TurnResult] = {}

        steps = 0
        for _ in range(max_steps):
            outputs = self.engine.step()
            steps += 1
            for out in outputs:
                rid = out.request_id
                if rid not in pending:
                    continue
                if getattr(out, "num_cached_tokens", None):
                    num_cached[rid] = max(num_cached[rid], int(out.num_cached_tokens))
                if out.outputs:
                    comp = out.outputs[0]
                    if comp.token_ids:
                        gen_tokens[rid].extend(int(t) for t in comp.token_ids)
                    if comp.text:
                        gen_text[rid].append(comp.text)
                    if comp.finish_reason is not None:
                        finish_reason[rid] = str(comp.finish_reason)
                        stop_reason[rid] = comp.stop_reason

            for rid in list(pending):
                req = self.scheduler.requests.get(rid)
                done = False
                if req is None:
                    status_str, num_computed, num_tokens = "FINISHED", 0, 0
                    done = True
                elif req.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    status_str = "WAITING_FOR_STREAMING_REQ"
                    num_computed, num_tokens = req.num_computed_tokens, req.num_tokens
                    done = True
                elif req.is_finished():
                    status_str = str(req.status)
                    num_computed, num_tokens = req.num_computed_tokens, req.num_tokens
                    done = True
                if done:
                    sess = self.sessions[rid]
                    res = TurnResult(
                        req_id=rid,
                        turn_idx=sess.turn_idx,
                        generated_token_ids=gen_tokens[rid],
                        generated_text="".join(gen_text[rid]),
                        finish_reason=finish_reason[rid],
                        stop_reason=stop_reason[rid],
                        status=status_str,
                        num_computed_tokens=num_computed,
                        num_tokens=num_tokens,
                        num_cached_tokens=num_cached[rid],
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        steps=steps,
                    )
                    sess.turn_idx += 1
                    sess.history_turns.append(res)
                    done_results[rid] = res
                    pending.remove(rid)
            if not pending:
                break
        else:
            raise TimeoutError(f"Sessions {sorted(pending)} did not park/finish within {max_steps} steps")

        return done_results

    # ------------------------------------------------------------------
    # Copy-on-Write (CoW) & Prefix-Cache Hash Isolation
    # ------------------------------------------------------------------
    def _cow_layer_metas(self, group_id: int) -> list[dict[str, Any]]:
        return [
            {
                "layer_name": lname,
                "head_size": int(self.anatomy.layers[lname].head_size),
                "block_axis": int(self.anatomy.layers[lname].block_axis),
            }
            for lname in self.anatomy.groups[group_id].layer_names
            if lname in self.anatomy.layers
        ]

    def _cow_isolate_blocks(
        self,
        req_id: str,
        group_id: int,
        logical_block_indices: Iterable[int],
    ) -> list[tuple[int, int, int]]:
        """Ensure every block in `logical_block_indices` for `(req_id, group_id)` is private & unhashed.

        Returns list of `(logical_idx, old_block_id, new_block_id)` for blocks that were cloned.
        """
        mgr = self.coordinator.single_type_managers[group_id]
        req_blocks = mgr.req_to_blocks[req_id]
        targets = [
            idx for idx in sorted(set(logical_block_indices))
            if 0 <= idx < len(req_blocks)
            and not req_blocks[idx].is_null
            and not self.block_pool.is_block_writable(req_blocks[idx])
        ]
        if not targets:
            return []

        layer_metas = self._cow_layer_metas(group_id)
        old_blocks = [req_blocks[idx] for idx in targets]
        # Reserve the whole group before publishing any replacement. A failed copy
        # must leave all live references on their original, initialized pages.
        fresh = self.block_pool.get_new_blocks(len(targets))
        try:
            pairs = [(int(old.block_id), int(new.block_id)) for old, new in zip(old_blocks, fresh, strict=True)]
            if self.is_distributed:
                self._collective_rpc_checked(worker_cow_copy_blocks, args=(layer_metas, pairs))
            else:
                worker_cow_copy_blocks(self.worker, layer_metas, pairs)
        except BaseException:
            self.block_pool.free_blocks(fresh)
            raise
        for idx, block in zip(targets, fresh, strict=True):
            req_blocks[idx] = block
        self.block_pool.free_blocks(old_blocks)
        return [(idx, old, new) for idx, (old, new) in zip(targets, pairs, strict=True)]

    def _invalidate_prefix_hashes_from_token(
        self, req: Any, first_mutated_token: int, *, shrank: bool = False, grew: bool = False
    ) -> None:
        """Prevent Turn 2's `cache_blocks()` from caching mutated blocks under unmodified prefix hashes.

        Published blocks are immutable. A request-private anchor in the last
        complete hash block also protects edits to the still-partial tail.
        """
        sess = self.sessions[req.request_id]
        sess.mutation_seq += 1
        mut_seq = sess.mutation_seq

        hash_bs = self.anatomy.hash_block_size
        # vLLM drops the unprocessed sample and truncates block_hashes to
        # the computed prefix on resume. It uses cache_salt only for block 0.
        # Without a surviving private parent, a partial edited tail would
        # become a *clean* global cache entry as soon as new tokens fill it.
        retained = int(req.num_computed_tokens) // hash_bs
        first_hash_blk = max(0, min(first_mutated_token // hash_bs, retained - 1, len(req.block_hashes)))
        num_full_hash_blks = req.num_tokens // hash_bs
        # External IDs can be reused after close. Cache entries outlive sessions.
        lineage = os.urandom(16).hex()

        # Set `num_cached_block` per manager to the number of already-full blocks in the
        # current post-mutation sequence, so Turn 2's `cache_blocks()` only inserts brand-new
        # full blocks appended on Turn 2+ (chaining off our salted hashes!) and never re-inserts
        # already-hashed blocks or pollutes the global prefix cache with private mutated blocks.
        for mgr in self.coordinator.single_type_managers:
            mgr.num_cached_block[req.request_id] = req.num_computed_tokens // mgr.block_size

        # No token hash describes an edited page. Give each affected block
        # an opaque private 32-byte key, in one allocation. Only the parent
        # surviving the resume must be distinct for vLLM to hash its new suffix.
        count = num_full_hash_blks - first_hash_blk
        req.block_hashes[first_hash_blk:] = _private_block_hashes(count)
        # The salt protects a wholly partial prefix (no complete parent).
        base_salt = (req.cache_salt or "").split("::kv_lab_mut::")[0]
        req.cache_salt = f"{base_salt}::kv_lab_mut::{lineage}::{mut_seq}"

        # Keep AuxOutputConnector (enable_return_routed_experts) coherent across mutations & evictions!
        aux_sched = getattr(self.scheduler, "aux_output_connector", None)
        if aux_sched is not None:
            rid = req.request_id
            new_sent_count = int(req.num_computed_tokens) // hash_bs
            if shrank and req.sampling_params is not None and hasattr(
                req.sampling_params, "routed_experts_prompt_start"
            ):
                cur_prompt_start = int(getattr(req.sampling_params, "routed_experts_prompt_start", 0) or 0)
                if cur_prompt_start > req.num_computed_tokens:
                    req.sampling_params.routed_experts_prompt_start = int(req.num_computed_tokens)
            if rid in aux_sched._sent_hash_counts:
                aux_sched._sent_hash_counts[rid] = new_sent_count
                if hasattr(aux_sched, "_computed_from"):
                    aux_sched._computed_from[rid] = int(req.num_computed_tokens)
            if shrank or grew:
                new_block_hashes = [bytes(h) for h in req.block_hashes[:new_sent_count]]
                self._collective_rpc_checked(
                    worker_reanchor_aux_output,
                    args=(rid, int(req.num_computed_tokens), False, new_block_hashes),
                )

    # ------------------------------------------------------------------
    # Expressive KV Read / Write / Transform APIs
    # ------------------------------------------------------------------
    def _resolve_positions(self, req: Any, positions: Sequence[int] | slice) -> list[int]:
        limit = req.num_computed_tokens
        if isinstance(positions, slice):
            return list(range(*positions.indices(limit)))
        pos_list = [int(p) for p in positions]
        for p in pos_list:
            if p < 0 or p >= limit:
                raise IndexError(f"Token position {p} out of range [0, {limit})")
        return pos_list

    def read_kv(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        clone: bool = True,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
        """Read K/V slices `[T, H_sel, D]` for the specified token positions and layers."""
        req = self.get_scheduler_request(req_id)
        pos_list = self._resolve_positions(req, positions)
        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)

        out: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        # Cache block/slot index tensors per group
        group_indices: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}

        for info in layers:
            gid = info.group_id
            mgr = self.coordinator.single_type_managers[gid]
            req_blocks = mgr.req_to_blocks[req_id]
            k_view, v_view = self._get_kv_views(info.layer_name)
            dev = k_view.device

            if gid not in group_indices:
                b_ids, s_ids, valid_pos = [], [], []
                bs = info.block_size
                for p in pos_list:
                    bidx = p // bs
                    if bidx >= len(req_blocks) or req_blocks[bidx].is_null:
                        continue
                    b_ids.append(req_blocks[bidx].block_id)
                    s_ids.append(p % bs)
                    valid_pos.append(p)
                group_indices[gid] = (
                    torch.tensor(b_ids, dtype=torch.long, device=dev),
                    torch.tensor(s_ids, dtype=torch.long, device=dev),
                    valid_pos,
                )

            b_t, s_t, valid_pos = group_indices[gid]
            if b_t.numel() == 0:
                continue
            k_sel = _select_4d_slots(k_view, info, b_t, s_t, heads=heads)
            v_sel = _select_4d_slots(v_view, info, b_t, s_t, heads=heads) if v_view is not None else None
            if clone:
                k_sel = k_sel.clone()
                v_sel = v_sel.clone() if v_sel is not None else None
            out[info.layer_name] = (k_sel, v_sel)
        return out

    def transform_kv(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        fn: Callable[[LayerCacheInfo, torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None]],
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        op_name: str = "transform_kv",
    ) -> MutationRecord:
        """Apply an arbitrary PyTorch transform `(info, K, V) -> (K_new, V_new)` with CoW isolation.

        `K` and `V` passed to `fn` have shape `[T_valid, H_sel, head_dim]` on GPU.
        """
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        pos_list = self._resolve_positions(req, positions)
        if not pos_list:
            return MutationRecord(op=op_name, req_id=req_id, elapsed_ms=0.0, details={"num_positions": 0})

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        touched_groups = sorted({l.group_id for l in layers})

        # Step 1: CoW isolate all touched blocks across touched groups BEFORE any in-place write!
        cow_clones_by_group: dict[int, int] = {}
        for gid in touched_groups:
            bs = self.anatomy.groups[gid].block_size
            touched_blks = {p // bs for p in pos_list}
            cloned = self._cow_isolate_blocks(req_id, gid, touched_blks)
            cow_clones_by_group[gid] = len(cloned)

        # Step 2: Apply GPU tensor transform per layer
        layers_mutated = 0
        group_indices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for info in layers:
            gid = info.group_id
            mgr = self.coordinator.single_type_managers[gid]
            req_blocks = mgr.req_to_blocks[req_id]
            k_view, v_view = self._get_kv_views(info.layer_name)
            dev = k_view.device

            if gid not in group_indices:
                b_ids, s_ids = [], []
                bs = info.block_size
                for p in pos_list:
                    bidx = p // bs
                    if bidx >= len(req_blocks) or req_blocks[bidx].is_null:
                        continue
                    b_ids.append(req_blocks[bidx].block_id)
                    s_ids.append(p % bs)
                group_indices[gid] = (
                    torch.tensor(b_ids, dtype=torch.long, device=dev),
                    torch.tensor(s_ids, dtype=torch.long, device=dev),
                )

            b_t, s_t = group_indices[gid]
            if b_t.numel() == 0:
                continue

            k_cur = _select_4d_slots(k_view, info, b_t, s_t, heads=heads)
            v_cur = _select_4d_slots(v_view, info, b_t, s_t, heads=heads) if v_view is not None else None
            k_new, v_new = fn(info, k_cur, v_cur)
            _write_4d_slots(k_view, info, b_t, s_t, k_new, heads=heads)
            if v_view is not None and v_new is not None:
                _write_4d_slots(v_view, info, b_t, s_t, v_new, heads=heads)
            layers_mutated += 1

        torch.cuda.synchronize()
        # Step 3: Salt prefix hashes from earliest mutated token onward
        self._invalidate_prefix_hashes_from_token(req, min(pos_list))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=op_name,
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "num_positions": len(pos_list),
                "min_pos": min(pos_list),
                "max_pos": max(pos_list),
                "layers_mutated": layers_mutated,
                "cow_clones_by_group": cow_clones_by_group,
                "scope": scope,
            },
        )
        self.sessions[req_id].mutations.append(rec)
        return rec

    @staticmethod
    def _edit_positions(req: Any, positions: Sequence[int] | slice) -> np.ndarray:
        limit = req.num_computed_tokens
        if isinstance(positions, slice):
            return np.arange(*positions.indices(limit), dtype=np.int64)
        if isinstance(positions, range):
            pos = np.arange(positions.start, positions.stop, positions.step, dtype=np.int64)
        else:
            pos = np.asarray(positions, dtype=np.int64)
        if pos.ndim != 1:
            raise ValueError("Expected a flat sequence of KV positions")
        if pos.size and (pos.min() < 0 or pos.max() >= limit):
            first = int(pos[(pos < 0) | (pos >= limit)][0])
            raise IndexError(f"Token position {first} out of range [0, {limit})")
        return pos

    @staticmethod
    def _group_layers(layers: Iterable[LayerCacheInfo]) -> dict[int, list[dict[str, Any]]]:
        by_gid: dict[int, list[dict[str, Any]]] = {}
        for info in layers:
            by_gid.setdefault(info.group_id, []).append(
                {
                    "layer_name": info.layer_name,
                    "layer_id": int(info.layer_id) if info.layer_id is not None else -1,
                    "pass_idx": int(info.pass_idx),
                    "head_size": int(info.head_size),
                    "num_kv_heads": int(info.num_kv_heads),
                    "kind": info.kind,
                    "axes": (int(info.block_axis), int(info.slot_axis), int(info.head_axis), int(info.dim_axis)),
                }
            )
        return by_gid

    def _build_group_layer_payloads(
        self,
        req_id: str,
        pos_list: list[int] | np.ndarray,
        layers: list[LayerCacheInfo],
        *,
        include_indices: bool = True,
    ) -> list[dict[str, Any]]:
        positions = np.asarray(pos_list, dtype=np.int64)
        payloads = []
        for gid, metas in sorted(self._group_layers(layers).items()):
            mgr = self.coordinator.single_type_managers[gid]
            pages = mgr.req_to_blocks[req_id]
            bs = self.anatomy.groups[gid].block_size
            gp: dict[str, Any] = {"group_id": gid, "layers": metas}
            if positions.size < 96:
                # For sparse edits, avoid materializing all page IDs or pickling
                # short NumPy views for every group.
                page_ids, slot_ids, indices = [], [], []
                for i, pos in enumerate(positions.tolist()):
                    idx, slot = divmod(pos, bs)
                    if idx < len(pages) and not pages[idx].is_null:
                        page_ids.append(int(pages[idx].block_id))
                        slot_ids.append(slot)
                        if include_indices:
                            indices.append(i)
                if not page_ids:
                    continue
                gp.update(block_ids=page_ids, slot_ids=slot_ids)
                if include_indices:
                    gp["valid_indices"] = indices
            else:
                blocks, slots = self._physical_slots(pages, bs, positions)
                valid = blocks >= 0
                if not valid.any():
                    continue
                gp.update(block_ids=_wire_ids(blocks[valid]), slot_ids=_wire_ids(slots[valid]))
                if include_indices:
                    gp["valid_indices"] = range(len(positions)) if valid.all() else np.flatnonzero(valid).tolist()
            payloads.append(gp)
        return payloads

    def _copy_payloads(
        self,
        src_id: str,
        dst_id: str,
        source: np.ndarray,
        target: np.ndarray,
        layers: list[LayerCacheInfo],
        *,
        dest_tables: dict[int, list[Any]] | None = None,
    ) -> list[dict[str, Any]]:
        payloads = []
        for gid, metas in sorted(self._group_layers(layers).items()):
            mgr = self.coordinator.single_type_managers[gid]
            bs = self.anatomy.groups[gid].block_size
            target_pages = dest_tables[gid] if dest_tables is not None else mgr.req_to_blocks[dst_id]
            sb, ss = self._physical_slots(mgr.req_to_blocks[src_id], bs, source)
            db, ds = self._physical_slots(target_pages, bs, target)
            valid = (sb >= 0) & (db >= 0)
            if not valid.any():
                continue
            payloads.append(
                {
                    "group_id": gid,
                    "src_block_ids": _wire_ids(sb[valid]),
                    "src_slot_ids": _wire_ids(ss[valid]),
                    "dst_block_ids": _wire_ids(db[valid]),
                    "dst_slot_ids": _wire_ids(ds[valid]),
                    "layers": metas,
                }
            )
        return payloads

    def _isolate_positions(self, req_id: str, positions: np.ndarray, layers: list[LayerCacheInfo]) -> dict[int, int]:
        clones = {}
        touched = {}
        for gid in sorted({layer.group_id for layer in layers}):
            bs = self.anatomy.groups[gid].block_size
            if bs not in touched:
                if positions.size < 96:
                    touched[bs] = {p // bs for p in positions.tolist()}
                else:
                    touched[bs] = np.unique(positions // bs).tolist()
            clones[gid] = len(self._cow_isolate_blocks(req_id, gid, touched[bs]))
        return clones

    def read_kv_checksum(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Compute exact FP32 KV sum/sq checksum across all TP ranks (global + per-rank)."""
        req = self.get_scheduler_request(req_id)
        pos_list = self._resolve_positions(req, positions)
        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        payloads = self._build_group_layer_payloads(req_id, pos_list, layers)
        heads_list = [int(h) for h in heads] if heads is not None else None

        res_list = self._collective_rpc_checked(
            worker_read_kv_checksum, args=(payloads, heads_list)
        )
        if not isinstance(res_list, list):
            res_list = [res_list]

        return {
            "tp_size": self.tp_size,
            "num_layers": max((r["num_layers"] for r in res_list), default=0),
            "k_sum": sum(float(r["k_sum"]) for r in res_list),
            "k_sq": sum(float(r["k_sq"]) for r in res_list),
            "v_sum": sum(float(r["v_sum"]) for r in res_list),
            "v_sq": sum(float(r["v_sq"]) for r in res_list),
            "per_rank": res_list,
        }

    def kv_stats(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        reduce: str = "summary",
        norms_only: bool = False,
    ) -> dict[str, Any]:
        """Compute GPU-side K/V L2 norm, mean, and std statistics.

        `reduce`:
          - `"summary"` (default): GPU-reduced per-head -> returns compact per-layer
            scalar summaries plus `per_position_k_norm` / `per_position_v_norm` (`[T]`).
          - `"mean_heads"`: also includes per-layer `[T]` `k_norm_mean_heads` / `v_norm_mean_heads`.
          - `"none"`: full per-(layer, position, head) `[T, H]` matrices.
        """
        if reduce not in ("summary", "mean_heads", "none"):
            raise ValueError(f"Invalid reduce={reduce!r}; expected 'summary', 'mean_heads', or 'none'")
        t0 = time.perf_counter()
        req = self.get_scheduler_request(req_id)
        pos_list = self._resolve_positions(req, positions)
        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        payloads = self._build_group_layer_payloads(req_id, pos_list, layers)
        heads_list = [int(h) for h in heads] if heads is not None else None

        if not pos_list or not payloads:
            return {
                "positions": pos_list,
                "reduce": reduce,
                "layers": [],
                "per_position_k_norm": [],
                "per_position_v_norm": [],
                "elapsed_ms": 0.0,
            }

        res_list = self._collective_rpc_checked(
            worker_kv_stats, args=(payloads, heads_list, "norms" if norms_only else reduce, norms_only or reduce != "none")
        )
        if not isinstance(res_list, list):
            res_list = [res_list]

        # Merge TP rank head slices per (layer_id, pass_idx, layer_name)
        merged: dict[tuple[int, int, str], dict[str, Any]] = {}
        for r in res_list:
            for item in r["layers"]:
                key = (int(item["layer_id"]), int(item["pass_idx"]), item["layer_name"])
                entry = merged.setdefault(
                    key,
                    {
                        "layer_id": int(item["layer_id"]),
                        "pass_idx": int(item["pass_idx"]),
                        "layer_name": item["layer_name"],
                        "kind": item["kind"],
                        "_head_slices": [],
                    },
                )
                entry["_head_slices"].append(item)

        layers_out: list[dict[str, Any]] = []
        n_pos = len(pos_list)
        pos_k_accum = np.zeros(n_pos, dtype=np.float64)
        pos_v_accum = np.zeros(n_pos, dtype=np.float64)
        v_layer_count = 0

        for key in sorted(merged.keys()):
            entry = merged[key]
            slices = sorted(entry.pop("_head_slices"), key=lambda s: s["global_head_ids"][0])
            head_ids: list[int] = []
            for s in slices:
                head_ids.extend(int(h) for h in s["global_head_ids"])

            n_h = max(len(head_ids), 1)
            if slices[0].get("reduced", False):
                valid_idx = slices[0].get("valid_indices", range(len(slices[0]["k_norm_sum"])))
                k_vals = _rank_values(slices, "k_norm_sum", valid_idx, n_pos) / n_h
                has_v = all(s.get("v_norm_sum") is not None for s in slices)
                v_vals = _rank_values(slices, "v_norm_sum", valid_idx, n_pos) / n_h if has_v else None
                k_norm_mean_h = k_vals.tolist()
                v_norm_mean_h = v_vals.tolist() if v_vals is not None else None
                if norms_only:
                    layers_out.append({
                        **entry,
                        "k_norm_mean": round(sum(k_norm_mean_h) / n_pos, 4),
                        "v_norm_mean": round(sum(v_norm_mean_h) / n_pos, 4) if v_norm_mean_h is not None else None,
                    })
                    continue

                pos_k_accum += k_vals
                n_valid = max(len(valid_idx), 1)
                denom = float(n_valid * n_h)
                k_norm_min = min(float(s["k_norm_min"]) for s in slices)
                k_norm_max = max(float(s["k_norm_max"]) for s in slices)
                k_mean_scalar = sum(float(s["k_mean_sum"]) for s in slices) / denom
                k_std_scalar = sum(float(s["k_std_sum"]) for s in slices) / denom

                if v_vals is not None:
                    pos_v_accum += v_vals
                    v_layer_count += 1
                    v_norm_min = min(float(s["v_norm_min"]) for s in slices)
                    v_norm_max = max(float(s["v_norm_max"]) for s in slices)
                    v_mean_scalar = sum(float(s["v_mean_sum"]) for s in slices) / denom
                    v_std_scalar = sum(float(s["v_std_sum"]) for s in slices) / denom
                else:
                    v_norm_min = v_norm_max = v_mean_scalar = v_std_scalar = None

                layer_entry: dict[str, Any] = {
                    **entry,
                    "heads": head_ids,
                    "k_norm_mean": round(sum(k_norm_mean_h) / max(n_pos, 1), 4),
                    "k_norm_min": round(k_norm_min, 4),
                    "k_norm_max": round(k_norm_max, 4),
                    "k_mean": round(k_mean_scalar, 4),
                    "k_std": round(k_std_scalar, 4),
                    "v_norm_mean": round(sum(v_norm_mean_h) / max(n_pos, 1), 4) if v_norm_mean_h is not None else None,
                    "v_norm_min": round(v_norm_min, 4) if v_norm_min is not None else None,
                    "v_norm_max": round(v_norm_max, 4) if v_norm_max is not None else None,
                    "v_mean": round(v_mean_scalar, 4) if v_mean_scalar is not None else None,
                    "v_std": round(v_std_scalar, 4) if v_std_scalar is not None else None,
                }
                if reduce == "mean_heads":
                    layer_entry["k_norm_mean_heads"] = _rounded_values(k_vals, 4)
                    layer_entry["v_norm_mean_heads"] = (
                        _rounded_values(v_vals, 4) if v_vals is not None else None
                    )
                layers_out.append(layer_entry)
                continue

            valid_idx = slices[0].get("valid_indices", list(range(len(slices[0]["k_norm"]))))
            n_heads_total = len(head_ids)

            def _concat_heads(field_name: str) -> list[list[float]] | None:
                if any(s[field_name] is None for s in slices):
                    return None
                if len(slices) == 1 and len(valid_idx) == n_pos:
                    return slices[0][field_name]
                out_t: list[list[float]] = [[0.0] * n_heads_total for _ in range(n_pos)]
                for local_i, target_i in enumerate(valid_idx):
                    row: list[float] = []
                    for s in slices:
                        row.extend(s[field_name][local_i])
                    if 0 <= target_i < n_pos:
                        out_t[target_i] = row
                return out_t

            k_norm = _concat_heads("k_norm") or []
            k_mean = _concat_heads("k_mean") or []
            k_std = _concat_heads("k_std") or []
            v_norm = _concat_heads("v_norm")
            v_mean = _concat_heads("v_mean")
            v_std = _concat_heads("v_std")

            k_norm_mean_h = [sum(row) / n_h for row in k_norm]
            pos_k_accum += k_norm_mean_h
            v_norm_mean_h = None
            if v_norm is not None:
                v_norm_mean_h = [sum(row) / n_h for row in v_norm]
                pos_v_accum += v_norm_mean_h
                v_layer_count += 1

            layers_out.append(
                {
                    **entry,
                    "heads": head_ids,
                    "k_norm": k_norm,
                    "k_mean": k_mean,
                    "k_std": k_std,
                    "v_norm": v_norm,
                    "v_mean": v_mean,
                    "v_std": v_std,
                    "k_norm_mean_heads": k_norm_mean_h,
                    "v_norm_mean_heads": v_norm_mean_h,
                }
            )

        if norms_only:
            return {"layers": layers_out}
        n_layers = max(len(layers_out), 1)
        round_pos = reduce != "none"
        return {
            "positions": pos_list,
            "reduce": reduce,
            "layers": layers_out,
            "per_position_k_norm": (
                _rounded_values(pos_k_accum / n_layers, 4) if round_pos else (pos_k_accum / n_layers).tolist()
            ),
            "per_position_v_norm": (
                (_rounded_values(pos_v_accum / v_layer_count, 4) if round_pos else (pos_v_accum / v_layer_count).tolist())
                if v_layer_count > 0
                else []
            ),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def probe_attention(
        self,
        req_id: str,
        query_positions: Sequence[int] | slice,
        key_positions: Sequence[int] | slice,
        *,
        scope: Scope = "full_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        metric: str = "softmax",
        temperature: float = 1.0,
        value_weighted: bool = False,
        reduce: str = "auto",
    ) -> dict[str, Any]:
        """Compute GPU attention affinity between `query_positions` and `key_positions`.

        `reduce`:
          - `"auto"` (default): full per-head `[H, T_k]` for small/medium probes (`len(layers)*T_k <= 32768`),
            automatically switching to `"summary"` on large probes so wire payloads stay compact.
          - `"summary"`: GPU-reduced per-head -> returns `mean_over_layers` (`[T_k]`) and per-layer scalars.
          - `"mean_heads"`: also includes per-layer `[T_k]` `mean_over_heads` and `max_over_heads`.
          - `"none"`: full per-head `[H, T_k]` `scores` and `max_scores`.
        """
        if reduce not in ("auto", "summary", "mean_heads", "none"):
            raise ValueError(
                f"Invalid reduce={reduce!r}; expected 'auto', 'summary', 'mean_heads', or 'none'"
            )
        t0 = time.perf_counter()
        req = self.get_scheduler_request(req_id)
        q_pos = self._resolve_positions(req, query_positions)
        k_pos = self._resolve_positions(req, key_positions)
        layers = [
            info
            for info in self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
            if info.kind != "sconv"
        ]
        q_payloads = self._build_group_layer_payloads(req_id, q_pos, layers)
        k_payloads = self._build_group_layer_payloads(req_id, k_pos, layers)
        heads_list = [int(h) for h in heads] if heads is not None else None

        eff_reduce = reduce
        if reduce == "auto":
            eff_reduce = (
                "summary"
                if (heads_list is None and layer_ids is None and len(layers) * len(k_pos) > 32_768)
                else "none"
            )

        if not q_pos or not k_pos or not q_payloads or not k_payloads:
            return {
                "query_positions": q_pos,
                "key_positions": k_pos,
                "metric": metric,
                "value_weighted": bool(value_weighted),
                "reduce": eff_reduce,
                "layers": [],
                "mean_over_layers": [0.0] * len(k_pos),
                "elapsed_ms": 0.0,
            }

        res_list = self._collective_rpc_checked(
            worker_probe_attention,
            args=(q_payloads, k_payloads, heads_list, metric, float(temperature), bool(value_weighted), eff_reduce, eff_reduce != "none"),
        )
        if not isinstance(res_list, list):
            res_list = [res_list]

        merged: dict[tuple[int, int, str], dict[str, Any]] = {}
        for r in res_list:
            for item in r["layers"]:
                key = (int(item["layer_id"]), int(item["pass_idx"]), item["layer_name"])
                entry = merged.setdefault(
                    key,
                    {
                        "layer_id": int(item["layer_id"]),
                        "pass_idx": int(item["pass_idx"]),
                        "layer_name": item["layer_name"],
                        "kind": item["kind"],
                        "_head_slices": [],
                    },
                )
                entry["_head_slices"].append(item)

        layers_out: list[dict[str, Any]] = []
        n_k = len(k_pos)
        layer_accum = np.zeros(n_k, dtype=np.float64)

        for key in sorted(merged.keys()):
            entry = merged[key]
            slices = sorted(entry.pop("_head_slices"), key=lambda s: s["global_head_ids"][0])
            head_ids: list[int] = []
            for s in slices:
                head_ids.extend(int(h) for h in s["global_head_ids"])

            if slices[0].get("reduced", False):
                valid_k_idx = slices[0].get("valid_key_indices", range(len(slices[0]["sum_over_heads"])))
                n_h = max(len(head_ids), 1)
                means = _rank_values(slices, "sum_over_heads", valid_k_idx, n_k) / n_h
                maxima = _rank_values(slices, "max_over_heads", valid_k_idx, n_k, maximum=True)
                mean_over_heads = means.tolist()
                max_over_heads = maxima.tolist()
                layer_accum += means
                layer_entry = {
                    **entry,
                    "heads": head_ids,
                    "mean_score": round(sum(mean_over_heads) / max(n_k, 1), 6),
                    "min_score": round(min(mean_over_heads) if mean_over_heads else 0.0, 6),
                    "max_score": round(max(max_over_heads) if max_over_heads else 0.0, 6),
                }
                if eff_reduce == "mean_heads":
                    layer_entry["mean_over_heads"] = _rounded_values(means, 5)
                    layer_entry["max_over_heads"] = _rounded_values(maxima, 5)
                layers_out.append(layer_entry)
                continue

            valid_k_idx = slices[0].get(
                "valid_key_indices",
                list(range(len(slices[0]["mean_scores"][0]) if slices[0]["mean_scores"] else 0)),
            )
            mean_scores: list[list[float]] = []
            max_scores: list[list[float]] = []
            for s in slices:
                if len(valid_k_idx) == n_k:
                    mean_scores.extend(s["mean_scores"])
                    max_scores.extend(s["max_scores"])
                    continue
                for h_row in s["mean_scores"]:
                    full_row = [0.0] * n_k
                    for local_i, target_i in enumerate(valid_k_idx):
                        if 0 <= target_i < n_k:
                            full_row[target_i] = h_row[local_i]
                    mean_scores.append(full_row)
                for h_row in s["max_scores"]:
                    full_row = [0.0] * n_k
                    for local_i, target_i in enumerate(valid_k_idx):
                        if 0 <= target_i < n_k:
                            full_row[target_i] = h_row[local_i]
                    max_scores.append(full_row)

            n_h = max(len(mean_scores), 1)
            mean_over_heads = [sum(row) / n_h for row in zip(*mean_scores, strict=True)] if mean_scores else [0.0] * n_k
            layer_accum += mean_over_heads

            layers_out.append(
                {
                    **entry,
                    "heads": head_ids,
                    "scores": mean_scores,
                    "max_scores": max_scores,
                    "mean_over_heads": mean_over_heads,
                }
            )

        n_l = max(len(layers_out), 1)
        round_pos = eff_reduce != "none"
        return {
            "query_positions": q_pos,
            "key_positions": k_pos,
            "metric": metric,
            "value_weighted": bool(value_weighted),
            "reduce": eff_reduce,
            "layers": layers_out,
            "mean_over_layers": _rounded_values(layer_accum / n_l, 5) if round_pos else (layer_accum / n_l).tolist(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def affine_kv(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        k_bias: float = 0.0,
        v_bias: float = 0.0,
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        op_name: str | None = None,
    ) -> MutationRecord:
        """TP-safe affine KV transform `K <- K*k_scale + k_bias`, `V <- V*v_scale + v_bias`."""
        name = op_name or f"affine_kv(ks={k_scale},kb={k_bias},vs={v_scale},vb={v_bias})"
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        pos_list = self._edit_positions(req, positions)
        if not pos_list.size:
            return MutationRecord(op=name, req_id=req_id, elapsed_ms=0.0, details={"num_positions": 0})

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        cow_clones_by_group = self._isolate_positions(req_id, pos_list, layers)
        payloads = self._build_group_layer_payloads(req_id, pos_list, layers, include_indices=False)
        heads_list = [int(h) for h in heads] if heads is not None else None
        rank_results = self._run_edit(
            worker_apply_affine, payloads, float(k_scale), float(v_scale), float(k_bias), float(v_bias), heads_list
        )
        self._invalidate_prefix_hashes_from_token(req, int(pos_list.min()))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=name,
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "num_positions": len(pos_list),
                "min_pos": int(pos_list.min()),
                "max_pos": int(pos_list.max()),
                "layers_mutated": max((r["layers_mutated"] for r in rank_results), default=0),
                "rank_results": rank_results,
                "cow_clones_by_group": cow_clones_by_group,
                "scope": scope,
                "tp_size": self.tp_size,
            },
        )
        self.sessions[req_id].mutations.append(rec)
        return rec

    def copy_span_kv(
        self,
        req_id: str,
        src_positions: Sequence[int] | slice,
        dst_positions: Sequence[int] | slice,
        *,
        alpha: float = 1.0,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
    ) -> MutationRecord:
        """TP-safe span copy/blend `(1-alpha)*dst + alpha*src` within a session."""
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        src_list = self._edit_positions(req, src_positions)
        dst_list = self._edit_positions(req, dst_positions)
        if len(src_list) != len(dst_list):
            raise ValueError(f"copy_span_kv length mismatch: {len(src_list)} vs {len(dst_list)}")
        if not dst_list.size:
            return MutationRecord(
                op=f"copy_span_kv(alpha={alpha})",
                req_id=req_id,
                elapsed_ms=0.0,
                details={"num_positions": 0},
            )

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        cow_clones_by_group = self._isolate_positions(req_id, dst_list, layers)
        group_payloads = self._copy_payloads(req_id, req_id, src_list, dst_list, layers)
        heads_list = [int(h) for h in heads] if heads is not None else None
        rank_results = self._run_edit(worker_copy_span, group_payloads, float(alpha), heads_list)
        self._invalidate_prefix_hashes_from_token(req, int(dst_list.min()))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=f"copy_span_kv(alpha={alpha})",
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "num_positions": len(dst_list),
                "min_pos": int(dst_list.min()),
                "max_pos": int(dst_list.max()),
                "layers_mutated": max((r["layers_mutated"] for r in rank_results), default=0),
                "rank_results": rank_results,
                "cow_clones_by_group": cow_clones_by_group,
                "scope": scope,
                "tp_size": self.tp_size,
            },
        )
        self.sessions[req_id].mutations.append(rec)
        return rec

    def scale_kv(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        k_scale: float | torch.Tensor = 1.0,
        v_scale: float | torch.Tensor = 1.0,
        *,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
    ) -> MutationRecord:
        """Scale K and/or V tensors at specified positions (e.g., 0.0 to erase, >1.0 to amplify)."""
        if not isinstance(k_scale, torch.Tensor) and not isinstance(v_scale, torch.Tensor):
            return self.affine_kv(
                req_id,
                positions,
                k_scale=float(k_scale),
                v_scale=float(v_scale),
                k_bias=0.0,
                v_bias=0.0,
                scope=scope,
                layer_ids=layer_ids,
                passes=passes,
                heads=heads,
                op_name=f"scale_kv(k={k_scale},v={v_scale})",
            )

        def _fn(_info: LayerCacheInfo, k: torch.Tensor, v: torch.Tensor | None):
            k_out = k * k_scale
            v_out = (v * v_scale) if v is not None else None
            return k_out, v_out

        return self.transform_kv(
            req_id,
            positions,
            _fn,
            scope=scope,
            layer_ids=layer_ids,
            passes=passes,
            heads=heads,
            op_name=f"scale_kv(k={k_scale},v={v_scale})",
        )

    def inject_kv(
        self,
        req_id: str,
        positions: Sequence[int] | slice,
        kv_by_layer: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
        *,
        alpha: float = 1.0,
        scope: Scope = "all_attn",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
    ) -> MutationRecord:
        """Inject or blend external K/V tensors `(1-alpha)*old + alpha*src` into `positions`."""

        def _fn(info: LayerCacheInfo, k: torch.Tensor, v: torch.Tensor | None):
            if info.layer_name not in kv_by_layer:
                return k, v
            k_src, v_src = kv_by_layer[info.layer_name]
            k_src = k_src.to(device=k.device, dtype=k.dtype)
            k_out = k_src if alpha == 1.0 else (1.0 - alpha) * k + alpha * k_src
            if v is not None and v_src is not None:
                v_src = v_src.to(device=v.device, dtype=v.dtype)
                v_out = v_src if alpha == 1.0 else (1.0 - alpha) * v + alpha * v_src
            else:
                v_out = v
            return k_out, v_out

        return self.transform_kv(
            req_id,
            positions,
            _fn,
            scope=scope,
            layer_ids=layer_ids,
            passes=passes,
            heads=heads,
            op_name=f"inject_kv(alpha={alpha})",
        )

    # ------------------------------------------------------------------
    # True Variable-Length Eviction & Compaction
    # ------------------------------------------------------------------
    @staticmethod
    def _replace_computed_tokens(req: Any, computed: np.ndarray) -> None:
        """Preserve trailing uncomputed samples and the output list referenced by vLLM."""
        from vllm.v1.token_buffer import TokenBuffer
        from vllm.v1.utils import ConstantList

        trailing = req._all_token_ids[req.num_computed_tokens : req.num_tokens]
        # vLLM's int32 TokenBuffer copies a contiguous array in one operation.
        # Do not mutate any existing buffer that a snapshot may still reference.
        if req.prompt_token_ids is not None:
            req.prompt_token_ids = TokenBuffer(computed)
        req.num_prompt_tokens = len(computed)
        req._output_token_ids[:] = trailing
        req._all_token_ids = TokenBuffer(computed)
        req._all_token_ids.extend(trailing)
        req.all_token_ids = ConstantList(req._all_token_ids)
        req.num_computed_tokens = len(computed)

    def _sync_request_tokens_after_eviction(
        self, req: Any, keep_positions: np.ndarray, first_dropped_pos: int
    ) -> tuple[int, int]:
        old_computed = req.num_computed_tokens
        kept = np.asarray(req._all_token_ids, dtype=np.int32)[keep_positions]
        self._replace_computed_tokens(req, kept)
        self._invalidate_prefix_hashes_from_token(req, first_dropped_pos, shrank=True)
        return old_computed, len(kept)

    @staticmethod
    def _physical_slots(blocks: list[Any], bs: int, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return physical page IDs (-1 for absent pages) and slots, in caller order."""
        if positions.size and positions.min() < 0:
            raise IndexError("Negative KV position")
        logical, slots = np.divmod(positions, bs)
        if len(logical) * 4 < len(blocks):
            ids = np.fromiter(
                (blocks[i].block_id if i < len(blocks) and not blocks[i].is_null else -1 for i in logical),
                dtype=np.int64,
                count=len(logical),
            )
        else:
            table = np.asarray([b.block_id if not b.is_null else -1 for b in blocks] + [-1], dtype=np.int64)
            ids = np.take(table, logical, mode="clip")
        return ids, slots

    def _visible_null_pages(self, gid: int, pages: list[Any], computed: int) -> list[int]:
        """Sliding-window pages brought back into view by shortening a request.

        vLLM's null page is a sentinel. Never point a readable position at
        it or at uninitialized pool storage. Only the window needs new pages.
        """
        group = self.anatomy.groups[gid]
        window = getattr(group, "sliding_window", None)
        if not window:
            return []
        bs = group.block_size
        first = max(0, computed + 1 - window) // bs
        return [idx for idx in range(first, math.ceil(computed / bs)) if pages[idx].is_null]

    def _compact_layer_metas(self, gid: int) -> list[dict[str, Any]]:
        return [
            {
                "layer_name": name,
                "head_size": int(info.head_size),
                "axes": (int(info.block_axis), int(info.slot_axis), int(info.head_axis), int(info.dim_axis)),
            }
            for name in self.anatomy.groups[gid].layer_names
            if (info := self.anatomy.layers.get(name)) is not None
        ]

    def evict_blocks(
        self,
        req_id: str,
        logical_block_indices: Sequence[int],
    ) -> MutationRecord:
        """Zero-copy block-aligned true eviction!

        Drops whole logical blocks across all HMA groups (requires uniform or LCM-aligned block
        size across groups, and cannot drop the final partial/tail block containing the `sconv`
        window). Frees dropped physical blocks immediately back to `BlockPool`.
        """
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)

        block_sizes = [mgr.block_size for mgr in self.coordinator.single_type_managers]
        unit_bs = math.lcm(*block_sizes)
        drop_unit_blks = sorted(set(int(b) for b in logical_block_indices))
        if not drop_unit_blks:
            return MutationRecord(op="evict_blocks", req_id=req_id, elapsed_ms=0.0, details={"dropped_blocks": 0})

        old_computed = req.num_computed_tokens
        # Keep the final unit block containing the sconv window-4 tail tokens intact
        max_evictable_unit_blk = max(0, (old_computed - 4) // unit_bs)
        for ub in drop_unit_blks:
            if ub < 0 or ub >= max_evictable_unit_blk:
                raise ValueError(
                    f"Block index {ub} out of safe zero-copy range [0, {max_evictable_unit_blk}) "
                    f"(unit_bs={unit_bs}, num_computed={old_computed}; tail sconv window preserved)"
                )

        free_before = self.get_free_block_count()
        blocks_freed_by_group: dict[int, int] = {}

        keep = np.ones(old_computed, dtype=np.bool_)
        for ub in drop_unit_blks:
            keep[ub * unit_bs : (ub + 1) * unit_bs] = False
        keep_positions = np.flatnonzero(keep)

        # Isolate the page the next decode will actually write before dropping
        # any references. A failed reservation must not leave a half-cut table.
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            self._cow_isolate_blocks(req_id, gid, [old_computed // mgr.block_size])

        pending = []
        reserved = []
        clears = []
        try:
            for gid, mgr in enumerate(self.coordinator.single_type_managers):
                ratio = unit_bs // mgr.block_size
                pages = mgr.req_to_blocks[req_id]
                retain = np.ones(len(pages), dtype=np.bool_)
                for ub in drop_unit_blks:
                    retain[ub * ratio : (ub + 1) * ratio] = False
                dropped = [pages[i] for i in np.flatnonzero(~retain) if not pages[i].is_null]
                kept = [pages[i] for i in np.flatnonzero(retain)]
                revived = self._visible_null_pages(gid, kept, len(keep_positions))
                if revived:
                    fresh = self.block_pool.get_new_blocks(len(revived))
                    reserved.extend(fresh)
                    for idx, page in zip(revived, fresh, strict=True):
                        kept[idx] = page
                    clears.append({
                        "group_id": gid,
                        "src_block_ids": [],
                        "src_slot_ids": [],
                        "dst_block_ids": [],
                        "dst_slot_ids": [],
                        "fresh_block_ids": [int(b.block_id) for b in fresh],
                        "layers": self._compact_layer_metas(gid),
                    })
                pending.append((mgr, kept, dropped))
                blocks_freed_by_group[gid] = len(dropped)
            if clears:
                self._run_edit(worker_compact_groups, clears)
        except BaseException:
            if reserved:
                self.block_pool.free_blocks(reserved)
            raise
        for mgr, kept, dropped in pending:
            mgr.req_to_blocks[req_id] = kept
            if dropped:
                self.block_pool.free_blocks(reversed(dropped))

        first_dropped_pos = drop_unit_blks[0] * unit_bs
        old_len, new_len = self._sync_request_tokens_after_eviction(req, keep_positions, first_dropped_pos)
        free_after = self.get_free_block_count()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op="evict_blocks",
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "unit_block_size": unit_bs,
                "dropped_unit_blocks": drop_unit_blks,
                "old_num_computed_tokens": old_len,
                "new_num_computed_tokens": new_len,
                "tokens_evicted": old_len - new_len,
                "blocks_freed_by_group": blocks_freed_by_group,
                "pool_free_blocks_before": free_before,
                "pool_free_blocks_after": free_after,
            },
        )
        self.sessions[req_id].mutations.append(rec)
        return rec

    def evict_and_compact_tokens(
        self,
        req_id: str,
        drop_positions: Sequence[int] | slice,
    ) -> MutationRecord:
        """Arbitrary token-level true eviction & GPU KV compaction across all HMA groups.

        - Preserves untouched prefix blocks strictly before `first_dropped_pos` with ZERO copies
          (keeping prefix-cache sharing intact!).
        - Reuses aligned full pages anywhere in the suffix. For mixed pages and
          the writable tail, allocates private destination blocks and gathers surviving KV slots
          on GPU across all layers (`full_attn`, `swa_attn`, `sconv`), swaps `req_to_blocks`, and
          frees all old suffix blocks back to `BlockPool` (strictly reclaiming trailing blocks!).
        """
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        old_computed = req.num_computed_tokens
        drop_list = self._edit_positions(req, drop_positions)
        if not drop_list.size:
            return MutationRecord(
                op="evict_and_compact_tokens", req_id=req_id, elapsed_ms=0.0, details={"tokens_evicted": 0}
            )

        keep = np.ones(old_computed, dtype=np.bool_)
        keep[drop_list] = False
        keep_positions = np.flatnonzero(keep)
        new_computed = len(keep_positions)
        if new_computed == 0:
            raise ValueError("Cannot evict all computed tokens; leave at least 1 token in the session.")

        first_dropped_pos = int(drop_list.min())
        free_before = self.get_free_block_count()
        group_stats: dict[int, dict[str, int]] = {}
        compact_payloads: list[dict[str, Any]] = []
        pending_swaps: list[tuple[Any, list[Any], list[Any]]] = []

        reserved: list[Any] = []
        try:
            # Compact each HMA group independently (handles per-group block_size & SWA/sconv _null_blocks!)
            for gid, mgr in enumerate(self.coordinator.single_type_managers):
                bs = mgr.block_size
                old_blocks = mgr.req_to_blocks[req_id]

                prefix_blks_kept = first_dropped_pos // bs
                # New total logical blocks needed by vLLM for `new_computed` tokens (+ 1 uncomputed token slot)
                new_total_tokens = new_computed + (req.num_tokens - old_computed)
                new_num_blks = max(1, math.ceil(new_total_tokens / bs))

                # A position list is strictly increasing. If its first and last
                # surviving slots span exactly one aligned page, the entire
                # page is unchanged, even after an arbitrary earlier splice.
                # Transfer the reference, including a null sentinel. Never
                # reuse a partial page that the next decode will write into.
                start_new_pos = prefix_blks_kept * bs
                full = new_computed // bs
                new_blocks = list(old_blocks[:prefix_blks_kept]) + [mgr._null_block] * (new_num_blks - prefix_blks_kept)
                reused = np.empty(0, dtype=np.int64)
                if old_computed - new_computed >= bs and full > prefix_blks_kept:
                    starts = keep_positions[start_new_pos:full * bs:bs]
                    ends = keep_positions[start_new_pos + bs - 1:full * bs:bs]
                    aligned = (starts % bs == 0) & (ends - starts == bs - 1) & (starts < len(old_blocks) * bs)
                    reused = np.flatnonzero(aligned)
                if reused.size:
                    old_idx = starts[reused] // bs
                    for dst, src in zip(reused + prefix_blks_kept, old_idx, strict=True):
                        new_blocks[dst] = old_blocks[src]
                    release = np.ones(len(old_blocks), dtype=np.bool_)
                    release[:prefix_blks_kept] = False
                    release[old_idx] = False
                    old_suffix_non_null = [old_blocks[j] for j in np.flatnonzero(release) if not old_blocks[j].is_null]
                    move = np.ones(new_num_blks - prefix_blks_kept, dtype=np.bool_)
                    move[reused] = False
                    slots = np.flatnonzero(np.repeat(move, bs)[:new_computed - start_new_pos]) + start_new_pos
                    src_b, src_s = self._physical_slots(old_blocks, bs, keep_positions[slots])
                    valid = src_b >= 0
                    new_pos = slots[valid]
                else:
                    old_suffix_non_null = [b for b in old_blocks[prefix_blks_kept:] if not b.is_null]
                    src_b, src_s = self._physical_slots(old_blocks, bs, keep_positions[start_new_pos:])
                    valid = src_b >= 0
                    new_pos = np.flatnonzero(valid) + start_new_pos

                dst_logical, dst_s = np.divmod(new_pos, bs)
                allocate = np.zeros(new_num_blks, dtype=np.bool_)
                allocate[dst_logical] = True
                allocate[full:] = True
                revived = self._visible_null_pages(gid, new_blocks, new_computed)
                allocate[revived] = True
                alloc_indices = np.flatnonzero(allocate)
                fresh_blocks = self.block_pool.get_new_blocks(len(alloc_indices)) if alloc_indices.size else []
                reserved.extend(fresh_blocks)
                for idx, page in zip(alloc_indices, fresh_blocks, strict=True):
                    new_blocks[idx] = page
                fresh_block_ids = [int(nb.block_id) for nb in fresh_blocks]
                if fresh_block_ids:
                    # One physical source slot per destination, -1 for holes
                    # or unused tail slots. Destination IDs are sent only once
                    # per page. Reused pages are never included in this map.
                    ordinal = np.empty(new_num_blks, dtype=np.int64)
                    ordinal[alloc_indices] = np.arange(len(fresh_blocks))
                    sources = src_b[valid] * bs + src_s[valid]
                    dtype = np.int32 if sources.max(initial=-1) <= np.iinfo(np.int32).max else np.int64
                    source_slots = np.full((len(fresh_blocks), bs), -1, dtype=dtype)
                    source_slots[ordinal[dst_logical], dst_s] = sources
                    compact_payloads.append(
                        {
                            "group_id": gid,
                            "source_slots": source_slots,
                            "fresh_block_ids": fresh_block_ids,
                            "layers": self._compact_layer_metas(gid),
                        }
                    )

                pending_swaps.append((mgr, new_blocks, old_suffix_non_null))

                group_stats[gid] = {
                    "old_logical_blocks": len(old_blocks),
                    "new_logical_blocks": len(new_blocks),
                    "prefix_blocks_reused": prefix_blks_kept - sum(i < prefix_blks_kept for i in revived),
                    "aligned_suffix_pages": int(reused.size),
                    "allocated_blocks": len(fresh_blocks),
                    "freed_blocks": len(old_suffix_non_null),
                    "slots_copied": len(new_pos),
                }

            if compact_payloads:
                if self.is_distributed:
                    self._collective_rpc_checked(worker_compact_groups, args=(compact_payloads,))
                else:
                    worker_compact_groups(self.worker, compact_payloads)

        except BaseException:
            # No new pages are visible in req_to_blocks until every group has copied.
            if reserved:
                self.block_pool.free_blocks(reserved)
            raise

        # Publish only after all ranks finish. Release exactly the references not transferred.
        for mgr, new_blocks, old_suffix_non_null in pending_swaps:
            mgr.req_to_blocks[req_id] = new_blocks
            if old_suffix_non_null:
                self.block_pool.free_blocks(reversed(old_suffix_non_null))

        old_len, new_len = self._sync_request_tokens_after_eviction(req, keep_positions, first_dropped_pos)
        free_after = self.get_free_block_count()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op="evict_and_compact_tokens",
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "old_num_computed_tokens": old_len,
                "new_num_computed_tokens": new_len,
                "tokens_evicted": old_len - new_len,
                "first_dropped_pos": first_dropped_pos,
                "group_stats": group_stats,
                "pool_free_blocks_before": free_before,
                "pool_free_blocks_after": free_after,
            },
        )
        self.sessions[req_id].mutations.append(rec)
        return rec

    # ------------------------------------------------------------------
    # CoW Snapshots, Fork Hydration, and Cross-Session KV Splicing
    # ------------------------------------------------------------------
    def _share_prefix(self, src_id: str, dst_id: str, length: int, *, private_tail: bool) -> dict[int, int]:
        """Attach live pages and unwind every group if a later tail copy fails."""
        attached = []
        counts = {}
        try:
            for gid, mgr in enumerate(self.coordinator.single_type_managers):
                bs = self.anatomy.groups[gid].block_size
                n = math.ceil(length / bs)
                if dst_id in mgr.req_to_blocks:
                    raise ValueError(f"KV pages already registered for {dst_id!r}")
                pages = mgr.req_to_blocks[src_id][:n]
                if len(pages) != n:
                    raise ValueError(f"Missing prefix pages for {src_id!r} in cache group {gid}")
                live = [b for b in pages if not b.is_null]
                self.block_pool.touch(live)
                mgr.req_to_blocks[dst_id] = pages
                attached.append(mgr)
                mgr.num_cached_block[dst_id] = (
                    length // bs if private_tail else min(int(mgr.num_cached_block.get(src_id, 0)), length // bs)
                )
                counts[gid] = len(live)
                if private_tail and length % bs:
                    self._cow_isolate_blocks(dst_id, gid, [n - 1])
        except BaseException:
            for mgr in reversed(attached):
                pages = mgr.req_to_blocks.pop(dst_id)
                mgr.num_cached_block.pop(dst_id, None)
                self.block_pool.free_blocks([b for b in pages if not b.is_null])
            raise
        return counts

    def clone_session(self, src_req_id: str, snapshot_id: str) -> dict[str, Any]:
        """Create an editable zero-copy CoW snapshot of a parked session or snapshot."""
        import copy as _copy

        from vllm.v1.request import RequestStatus
        from vllm.v1.token_buffer import TokenBuffer
        from vllm.v1.utils import ConstantList

        if snapshot_id in self._snapshot_reqs or snapshot_id in self.scheduler.requests:
            raise ValueError(f"Snapshot ID {snapshot_id!r} already exists")

        src_req = self._assert_parked(src_req_id)
        num_computed = int(src_req.num_computed_tokens)

        snap_req = _copy.copy(src_req)
        snap_req.request_id = snapshot_id
        snap_req.external_req_id = snapshot_id
        snap_req.status = RequestStatus.WAITING_FOR_STREAMING_REQ

        token_ids = np.asarray(src_req._all_token_ids, dtype=np.int32)
        snap_req.prompt_token_ids = TokenBuffer(token_ids[:num_computed])
        snap_req.num_prompt_tokens = num_computed
        snap_req._output_token_ids = token_ids[num_computed:].tolist()
        snap_req.output_token_ids = ConstantList(snap_req._output_token_ids)
        snap_req._all_token_ids = TokenBuffer(token_ids)
        # Shrinking a snapshot can advance its R3 cursor independently.
        snap_req.sampling_params = _copy.copy(src_req.sampling_params)
        snap_req.all_token_ids = ConstantList(snap_req._all_token_ids)
        snap_req.num_computed_tokens = num_computed
        snap_req.block_hashes = list(src_req.block_hashes)
        snap_req.cache_salt = f"{(src_req.cache_salt or '').split('::kv_lab_snap::')[0]}::kv_lab_snap::{snapshot_id}"

        shared_blocks_by_group = self._share_prefix(src_req_id, snapshot_id, num_computed, private_tail=False)
        self._snapshot_reqs[snapshot_id] = snap_req
        self.sessions[snapshot_id] = KVSession(req_id=snapshot_id)
        return {
            "snapshot_id": snapshot_id,
            "src_req_id": src_req_id,
            "num_computed_tokens": num_computed,
            "shared_blocks_by_group": shared_blocks_by_group,
            "free_blocks": self.get_free_block_count(),
        }

    def release_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        """Release a CoW snapshot and decrement all of its block refcounts."""
        snap_req = self._snapshot_reqs.pop(snapshot_id, None)
        if snap_req is not None:
            self.sessions.pop(snapshot_id, None)
            for ext_id in [k for k, v in self._pending_forks.items() if v == snapshot_id]:
                self._pending_forks.pop(ext_id, None)
            self.kv_mgr.free(snap_req)
        return {
            "snapshot_id": snapshot_id,
            "released": snap_req is not None,
            "free_blocks": self.get_free_block_count(),
        }

    def register_pending_fork(self, external_req_id: str, snapshot_id: str) -> dict[str, Any]:
        """Bind an upcoming child `external_req_id` to boot zero-prefill from `snapshot_id`."""
        if snapshot_id not in self._snapshot_reqs:
            raise KeyError(f"Snapshot {snapshot_id!r} not found")
        if external_req_id in self._pending_forks:
            raise ValueError(f"Pending fork {external_req_id!r} is already registered")
        self._pending_forks[external_req_id] = snapshot_id
        return {
            "external_req_id": external_req_id,
            "snapshot_id": snapshot_id,
            "num_computed_tokens": int(self._snapshot_reqs[snapshot_id].num_computed_tokens),
        }

    def cancel_pending_fork(self, external_req_id: str, snapshot_id: str) -> dict[str, bool]:
        if self._pending_forks.get(external_req_id) != snapshot_id:
            return {"cancelled": False}
        self._pending_forks.pop(external_req_id)
        return {"cancelled": True}

    def hydrate_forked_request(self, request: Any) -> bool:
        """Hydrate a newly arriving child Request with CoW blocks from its registered snapshot."""
        ext_id = getattr(request, "external_req_id", None)
        snapshot_id = self._pending_forks.pop(ext_id, None) if ext_id else None
        if not ext_id:
            # vLLM appends one randomized suffix. A parent named "a" must
            # never seed "a-b" just because the latter shares its prefix.
            snapshot_id = self._pending_forks.pop(request.request_id, None)
            if snapshot_id is None:
                legacy_id, sep, _ = request.request_id.rpartition("-")
                if sep:
                    snapshot_id = self._pending_forks.pop(legacy_id, None)
        if snapshot_id is None:
            return False
        snap_req = self._snapshot_reqs.get(snapshot_id)
        if snap_req is None:
            raise KeyError(f"Pending fork snapshot {snapshot_id!r} was released before child booted")

        from vllm.v1.token_buffer import TokenBuffer
        from vllm.v1.utils import ConstantList

        snap_computed = int(snap_req.num_computed_tokens)
        req_id = request.request_id

        # Prepare the child metadata before acquiring any references.
        combined = np.concatenate(
            (
                np.asarray(snap_req._all_token_ids, dtype=np.int32)[:snap_computed],
                np.asarray(request._all_token_ids, dtype=np.int32),
            )
        )

        request._all_token_ids = TokenBuffer(combined)
        request.all_token_ids = ConstantList(request._all_token_ids)
        request.prompt_token_ids = TokenBuffer(combined)
        request.num_prompt_tokens = len(combined)
        request.num_computed_tokens = snap_computed
        if request.sampling_params is not None and hasattr(request.sampling_params, "routed_experts_prompt_start"):
            request.sampling_params.routed_experts_prompt_start = max(
                int(getattr(request.sampling_params, "routed_experts_prompt_start", 0) or 0),
                snap_computed,
            )

        # Copy salted prefix block hashes for the inherited prefix, then hash the new child suffix
        hash_bs = self.anatomy.hash_block_size
        n_snap_hashes = snap_computed // hash_bs
        keep_hashes = list(snap_req.block_hashes[:n_snap_hashes])
        if len(keep_hashes) < n_snap_hashes:
            keep_hashes.extend(_private_block_hashes(n_snap_hashes - len(keep_hashes)))
        request.block_hashes[:] = keep_hashes
        base_salt = (request.cache_salt or "").split("::kv_lab_fork::")[0]
        request.cache_salt = f"{base_salt}::kv_lab_fork::{os.urandom(16).hex()}"
        request.update_block_hashes()
        request.prefix_cache_hit_limit = request.get_prefix_cache_hit_limit()

        self._share_prefix(snapshot_id, req_id, snap_computed, private_tail=True)
        self.sessions[req_id] = KVSession(req_id=req_id)
        return True

    def _append_import(
        self,
        dst_id: str,
        src_id: str,
        source: np.ndarray,
        target: np.ndarray,
        layers: list[LayerCacheInfo],
        heads: list[int] | None,
    ) -> tuple[dict[int, int], list[Any]]:
        """Prepare all HMA groups privately, then publish after the last rank succeeds.

        A writable tail can be reused beyond the computed prefix. No failed import
        may free a live page, expose uninitialized slots or strand a new allocation.
        """
        first, end = int(target[0]), int(target[-1]) + 1
        tables: dict[int, list[Any]] = {}
        reserved, replaced = [], []
        clones = {}
        zero_payloads = []
        metas = self._group_layers(self.anatomy.layers.values())
        try:
            for gid, mgr in enumerate(self.coordinator.single_type_managers):
                bs = self.anatomy.groups[gid].block_size
                start_page, stop_page = first // bs, math.ceil(end / bs)
                old = mgr.req_to_blocks[dst_id]
                table = list(old)
                tables[gid] = table
                needs = [
                    i
                    for i in range(start_page, stop_page)
                    if i >= len(old) or old[i].is_null or not self.block_pool.is_block_writable(old[i])
                ]
                fresh = self.block_pool.get_new_blocks(len(needs)) if needs else []
                reserved.extend(fresh)
                zero_start = first
                clones[gid] = 0
                for idx, page in zip(needs, fresh, strict=True):
                    if idx < len(old) and not old[idx].is_null:
                        replaced.append(old[idx])
                        clones[gid] += 1
                        if idx * bs < first:
                            # Only the partial tail contains computed slots.
                            pairs = [(int(old[idx].block_id), int(page.block_id))]
                            self._run_edit(worker_cow_copy_blocks, self._cow_layer_metas(gid), pairs)
                    elif idx * bs < first:
                        # A null page has no readable history. Do not expose stale
                        # prefix slots when reviving part of a recycled page.
                        zero_start = idx * bs
                    if idx < len(table):
                        table[idx] = page
                    else:
                        if idx != len(table):
                            raise ValueError("Missing computed KV pages before the append range")
                        table.append(page)
                positions = target if zero_start == first else np.arange(zero_start, end, dtype=np.int64)
                db, ds = self._physical_slots(table, bs, positions)
                zero_payloads.append(
                    {
                        "group_id": gid,
                        "zero_dst_block_ids": _wire_ids(db),
                        "zero_dst_slot_ids": _wire_ids(ds),
                        "clear_all_heads": True,
                        "layers": metas.get(gid, []),
                    }
                )

            # One collective clears all streams (including unselected heads)
            # then copies only live source/target pairs on the requested heads.
            copies = self._copy_payloads(src_id, dst_id, source, target, layers, dest_tables=tables)
            results = self._run_edit(worker_copy_span, zero_payloads + copies, 1.0, heads)
        except BaseException:
            if reserved:
                self.block_pool.free_blocks(reserved)
            raise

        for gid, table in tables.items():
            self.coordinator.single_type_managers[gid].req_to_blocks[dst_id] = table
        if replaced:
            self.block_pool.free_blocks(replaced)
        return clones, results

    def import_span_kv(
        self,
        dst_req_id: str,
        src_req_id: str,
        src_positions: Sequence[int] | slice,
        dst_positions: Sequence[int] | slice | None = None,
        *,
        append: bool = False,
        alpha: float = 1.0,
        scope: Scope = "all",
        layer_ids: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
    ) -> MutationRecord:
        """Copy, blend, or append KV tensors from parked `src_req_id` into parked `dst_req_id`.

        Supports both TP=1 and TP>=2, works across any parked session or editable CoW snapshot,
        and preserves exact `full_attn` / `swa_attn` / `sconv` parity when appending new slots.
        """
        t0 = time.perf_counter()
        dst_req = self._assert_parked(dst_req_id)
        src_req = self._assert_parked(src_req_id)
        source = self._edit_positions(src_req, src_positions)
        append = append or dst_positions is None
        old_computed = int(dst_req.num_computed_tokens)
        if append:
            target = np.arange(old_computed, old_computed + len(source), dtype=np.int64)
        else:
            assert dst_positions is not None
            target = self._edit_positions(dst_req, dst_positions)
            if len(source) != len(target):
                raise ValueError(f"import_span_kv length mismatch: src={len(source)} vs dst={len(target)}")
        if not source.size:
            return MutationRecord(
                op=f"import_span_kv(append={append},alpha={alpha})",
                req_id=dst_req_id,
                elapsed_ms=0.0,
                details={"num_positions": 0, "src_req_id": src_req_id},
            )

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        heads_list = [int(h) for h in heads] if heads is not None else None
        if append:
            original = np.asarray(dst_req._all_token_ids, dtype=np.int32)[:old_computed]
            appended = np.asarray(src_req._all_token_ids, dtype=np.int32)[source]
            computed = np.concatenate((original, appended))
            cow_clones_by_group, rank_results = self._append_import(
                dst_req_id, src_req_id, source, target, layers, heads_list
            )
            self._replace_computed_tokens(dst_req, computed)
            self._invalidate_prefix_hashes_from_token(dst_req, old_computed, grew=True)
        else:
            cow_clones_by_group = self._isolate_positions(dst_req_id, target, layers)
            payloads = self._copy_payloads(src_req_id, dst_req_id, source, target, layers)
            rank_results = self._run_edit(worker_copy_span, payloads, float(alpha), heads_list)
            self._invalidate_prefix_hashes_from_token(dst_req, int(target.min()))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=f"import_span_kv(append={append},alpha={alpha})",
            req_id=dst_req_id,
            elapsed_ms=elapsed_ms,
            details={
                "src_req_id": src_req_id,
                "num_positions": len(target),
                "append": append,
                "dst_start": int(target.min()),
                "dst_end": int(target.max()) + 1,
                "old_computed": old_computed,
                "new_computed": int(dst_req.num_computed_tokens),
                "cow_clones_by_group": cow_clones_by_group,
                "rank_results": rank_results,
                "scope": scope,
                "tp_size": self.tp_size,
            },
        )
        self.sessions[dst_req_id].mutations.append(rec)
        return rec

    # ------------------------------------------------------------------
    # Deterministic MutationProgram Execution & Teacher-Forced RL Replay
    # ------------------------------------------------------------------
    def _resident_starts(self, req_id: str) -> dict[str, int]:
        """First live token per sliding cache, including retained partial pages.

        Inkling's SlidingWindowManager retires a prefix of complete pages.
        Query the live table rather than guessing the cut from the model
        window; prefill chunking and prior edits affect actual residency.
        """
        starts: dict[str, int] = {}
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            group = self.anatomy.groups[gid]
            kind = group.kind
            if kind not in ("swa_attn", "sconv"):
                continue
            key = "swa_starts" if kind == "swa_attn" else "sconv_starts"
            pages = mgr.req_to_blocks[req_id]
            first = bisect_left(pages, True, key=lambda b: not b.is_null) * group.block_size
            if key in starts and starts[key] != first:
                raise ValueError(f"Inconsistent {kind} residency across cache groups")
            starts[key] = first
        return starts

    def apply_mutation_op(
        self,
        req_id: str,
        op: MutationOp,
        *,
        resolve_req_fn: Callable[[str], str] | None = None,
    ) -> MutationRecord:
        """Execute one serialized op and return physical window cuts for the journal."""
        self._assert_parked(req_id)
        src_id = req_id
        if op.op == "import_span_kv":
            raw_src = op.src_snapshot_id or op.src_agent_id or req_id
            src_id = resolve_req_fn(raw_src) if resolve_req_fn is not None else raw_src
            self._assert_parked(src_id)
        before = self._resident_starts(req_id)
        source = self._resident_starts(src_id) if src_id != req_id else before
        rec = self._execute_mutation(req_id, op, src_id)
        changes_length = op.op in ("evict_blocks", "evict_and_compact_tokens") or (
            op.op == "import_span_kv" and (op.append or op.positions is None)
        )
        after = self._resident_starts(req_id) if changes_length else before
        self._record_residency(op, rec, before, source, after, changes_length)
        return rec

    def _record_residency(self, op, rec, before, source, after, changes_length) -> None:
        for key, first in before.items():
            if key == "sconv_starts" and not changes_length and op.scope not in ("sconv", "all"):
                continue
            if key == "swa_starts" and not changes_length and op.scope not in ("swa_attn", "all_attn", "all"):
                continue
            if first or source[key] or changes_length:
                rec.details[key] = [source[key], first, after[key]]
        if op.scope in ("sconv", "all") and op.heads is not None and self.tp_size > 1:
            sharded_hidden = os.environ.get("INKLING2_SHARDED_CONV", "0") == "1"
            rec.details["sconv_tp_layout"] = [self.tp_size, self.tp_size if sharded_hidden else 1]
        op.record_layout(rec.details)

    def _apply_value_run(self, req_id: str, ops: Sequence[MutationOp]) -> list[MutationRecord]:
        """Share CoW, position mapping, one ordered worker request and one hash refresh."""
        start = time.perf_counter()
        req = self._assert_parked(req_id)
        positions = self._edit_positions(req, ops[0].positions)
        starts = self._resident_starts(req_id)
        groups = []
        union = {}
        for op in ops:
            layers = self.anatomy.select_layers(scope=op.scope, layer_ids=op.layer_ids, passes=op.passes)
            names = {layer.layer_name for layer in layers}
            groups.append((names, {layer.group_id for layer in layers}))
            union.update((layer.layer_name, layer) for layer in layers)
        targets = list(union.values())
        clones = self._isolate_positions(req_id, positions, targets)
        if ops[0].op == "copy_span_kv":
            # Map after isolating the destination, including when an
            # overlapping source now lives on the private page.
            copies = []
            for op, (names, _) in zip(ops, groups, strict=True):
                source = self._edit_positions(req, op.src_positions)
                layers = [layer for layer in targets if layer.layer_name in names]
                groups_to_copy = self._copy_payloads(req_id, req_id, source, positions, layers)
                copies.append((groups_to_copy, float(op.alpha), op.heads))
            results = self._run_edit(worker_copy_spans, copies)
        else:
            payloads = self._build_group_layer_payloads(req_id, positions, targets, include_indices=False)
            edits = []
            for op, (names, _) in zip(ops, groups, strict=True):
                selected = []
                for group in payloads:
                    metas = [meta for meta in group["layers"] if meta["layer_name"] in names]
                    if metas:
                        selected.append({**group, "layers": metas})
                kb, vb = (float(op.k_bias), float(op.v_bias)) if op.op == "affine_kv" else (0.0, 0.0)
                edits.append((selected, float(op.k_scale), float(op.v_scale), kb, vb, op.heads))
            results = self._run_edit(worker_apply_affines, edits)
        min_pos, max_pos = int(positions.min()), int(positions.max())
        # Sequential edits here all invalidate the same suffix. Preserve the
        # final lineage counter without hashing intermediate versions.
        self.sessions[req_id].mutation_seq += len(ops) - 1
        self._invalidate_prefix_hashes_from_token(req, min_pos)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        records = []
        for idx, (op, (_, gids)) in enumerate(zip(ops, groups, strict=True)):
            ranks = [rank[idx] for rank in results]
            name = (
                f"copy_span_kv(alpha={op.alpha})" if op.op == "copy_span_kv" else
                f"scale_kv(k={op.k_scale},v={op.v_scale})" if op.op == "scale_kv" else
                f"affine_kv(ks={op.k_scale},kb={op.k_bias},vs={op.v_scale},vb={op.v_bias})"
            )
            rec = MutationRecord(
                op=name,
                req_id=req_id,
                # Attribute the shared cost once, not once per layer.
                elapsed_ms=elapsed_ms if idx == 0 else 0.0,
                details={
                    "num_positions": len(positions),
                    "min_pos": min_pos,
                    "max_pos": max_pos,
                    "layers_mutated": max((r["layers_mutated"] for r in ranks), default=0),
                    "rank_results": ranks,
                    "cow_clones_by_group": {gid: clones.pop(gid, 0) for gid in gids},
                    "scope": op.scope,
                    "tp_size": self.tp_size,
                    "batch_size": len(ops),
                },
            )
            self._record_residency(op, rec, starts, starts, starts, False)
            records.append(rec)
        self.sessions[req_id].mutations.extend(records)
        return records

    def apply_mutation_batch(
        self,
        req_id: str,
        ops: Sequence[MutationOp],
        *,
        resolve_req_fn: Callable[[str], str] | None = None,
    ) -> list[MutationRecord]:
        """Preflight the entire batch before any write. Keep copy and eviction barriers."""
        resolved = self._preflight_batch(req_id, ops, resolve_req_fn)
        return self._execute_batch(req_id, ops, resolved)

    def _preflight_batch(self, req_id, ops, resolve_req_fn) -> dict[str, str]:
        count = int(self._assert_parked(req_id).num_computed_tokens)
        unit = math.lcm(*(m.block_size for m in self.coordinator.single_type_managers))
        resolved = {req_id: req_id}
        affine = ("scale_kv", "affine_kv")

        def check(values: list[int] | None, limit: int, field: str) -> None:
            if values is None or any(type(p) is not int or p < 0 or p >= limit for p in values):
                raise ValueError(f"Invalid {field} for KV range [0, {limit})")

        previous = None
        for op in ops:
            for selector in ("layer_ids", "heads", "passes"):
                ids = getattr(op, selector)
                if ids is not None and any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError(f"Invalid KV selector {selector}")
            if not all(math.isfinite(float(x)) for x in (op.alpha, op.k_scale, op.v_scale, op.k_bias, op.v_bias)):
                raise ValueError("Nonfinite KV edit coefficient")
            if op.op == "evict_blocks":
                check(op.blocks, max(0, (count - 4) // unit), "blocks")
                count -= len(set(op.blocks)) * unit
            elif op.op == "evict_and_compact_tokens":
                check(op.positions, count, "positions")
                count -= len(set(op.positions))
                if count <= 0:
                    raise ValueError("Cannot evict all computed tokens")
            elif op.op in affine:
                if op.positions != previous or previous is None:
                    check(op.positions, count, "positions")
            elif op.op in ("copy_span_kv", "import_span_kv"):
                src = req_id
                if op.op == "import_span_kv":
                    raw_id = op.src_snapshot_id or op.src_agent_id or req_id
                    if raw_id not in resolved:
                        resolved[raw_id] = resolve_req_fn(raw_id) if resolve_req_fn else raw_id
                    src = resolved[raw_id]
                limit = count if src == req_id else int(self._assert_parked(src).num_computed_tokens)
                check(op.src_positions, limit, "src_positions")
                if op.op == "import_span_kv" and (op.append or op.positions is None):
                    count += len(op.src_positions)
                else:
                    check(op.positions, count, "positions")
                    if len(op.positions) != len(op.src_positions):
                        raise ValueError("Mismatched KV source and destination lengths")
            else:
                raise ValueError(f"Unknown KV edit: {op.op}")
            previous = op.positions if op.op in affine else None

        return resolved

    def _execute_batch(self, req_id, ops, resolved) -> list[MutationRecord]:
        affine = ("scale_kv", "affine_kv")
        records = []
        idx = 0
        while idx < len(ops):
            op = ops[idx]
            end = idx + 1
            compatible = affine if op.op in affine else ("copy_span_kv",) if op.op == "copy_span_kv" else ()
            if compatible and op.positions:
                while end < len(ops) and ops[end].op in compatible and ops[end].positions == op.positions:
                    end += 1
            if end > idx + 1:
                records.extend(self._apply_value_run(req_id, ops[idx:end]))
            else:
                records.append(self.apply_mutation_op(req_id, op, resolve_req_fn=resolved.__getitem__))
            idx = end
        return records

    def _execute_mutation(self, req_id: str, op: MutationOp, src_id: str) -> MutationRecord:
        if op.op == "scale_kv":
            assert op.positions is not None
            return self.scale_kv(
                req_id,
                op.positions,
                k_scale=op.k_scale,
                v_scale=op.v_scale,
                scope=op.scope,  # type: ignore[arg-type]
                layer_ids=op.layer_ids,
                passes=op.passes,
                heads=op.heads,
            )
        elif op.op == "affine_kv":
            assert op.positions is not None
            return self.affine_kv(
                req_id,
                op.positions,
                k_scale=op.k_scale,
                v_scale=op.v_scale,
                k_bias=op.k_bias,
                v_bias=op.v_bias,
                scope=op.scope,  # type: ignore[arg-type]
                layer_ids=op.layer_ids,
                passes=op.passes,
                heads=op.heads,
            )
        elif op.op == "copy_span_kv":
            assert op.src_positions is not None and op.positions is not None
            return self.copy_span_kv(
                req_id,
                op.src_positions,
                op.positions,
                alpha=op.alpha,
                scope=op.scope,  # type: ignore[arg-type]
                layer_ids=op.layer_ids,
                passes=op.passes,
                heads=op.heads,
            )
        elif op.op == "import_span_kv":
            assert op.src_positions is not None
            return self.import_span_kv(
                req_id,
                src_id,
                op.src_positions,
                op.positions,
                append=bool(op.append or op.positions is None),
                alpha=op.alpha,
                scope=op.scope,  # type: ignore[arg-type]
                layer_ids=op.layer_ids,
                passes=op.passes,
                heads=op.heads,
            )
        elif op.op == "evict_blocks":
            assert op.blocks is not None
            return self.evict_blocks(req_id, op.blocks)
        elif op.op == "evict_and_compact_tokens":
            assert op.positions is not None
            return self.evict_and_compact_tokens(req_id, op.positions)
        else:
            raise ValueError(f"Unknown MutationOp.op: {op.op!r}")

    def replay_program_logprobs(
        self,
        program: MutationProgram,
        *,
        apply_edits: bool = True,
        replay_req_id: str | None = None,
    ) -> dict[str, Any]:
        """Deterministically replay a serialized `MutationProgram` via teacher-forced segmented prefill.

        Uses ONLY the serialized token IDs and `MutationOp` specs (zero transferred KV tensors!),
        and returns exact teacher-forced logprobs for every generated token of every turn alongside
        delta / KL metrics versus `rollout_logprobs`.
        """
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        rid = replay_req_id or f"replay_{program.rollout_id}_{int(time.time() * 1000)}"
        t0 = time.perf_counter()

        sp_replay = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=1,
            logprobs=1,
            output_kind=RequestOutputKind.DELTA,
        )

        turn_reports: list[dict[str, Any]] = []
        all_diffs: list[float] = []
        all_ratios: list[float] = []
        edit_ms_total = 0.0

        try:
            n_segs = len(program.segments)
            for s_idx, seg in enumerate(program.segments):
                is_last = s_idx == n_segs - 1
                gen_toks = seg.generated_token_ids
                # Intermediate turns: feed `input + gen[:-1]` so parked `num_computed_tokens`
                # matches the live rollout 1-for-1! Final turn: feed `input + gen` so all
                # generated tokens (including the final stop token) get prompt_logprobs in one pass.
                if (not is_last) and seg.dropped_trailing_token and len(gen_toks) >= 1:
                    feed_gen = gen_toks[:-1]
                    eval_toks = gen_toks[:-1]
                    eval_rollout_lps = seg.rollout_logprobs[: len(eval_toks)]
                else:
                    feed_gen = gen_toks
                    eval_toks = gen_toks
                    eval_rollout_lps = seg.rollout_logprobs[: len(eval_toks)]

                chunk = list(seg.input_token_ids) + list(feed_gen)
                if s_idx == 0:
                    tr = self.start_session(rid, chunk, sp_replay)
                else:
                    tr = self.continue_session(rid, chunk, sp_replay, resumable=True)
                assert tr is not None

                # Extract teacher-forced logprobs for the `len(eval_toks)` tail tokens of `chunk`
                n_eval = len(eval_toks)
                tail_lp_dicts = tr.prompt_logprobs[-n_eval:] if n_eval > 0 else []
                replay_lps: list[float | None] = []
                for tok_id, lp_dict in zip(eval_toks, tail_lp_dicts):
                    if isinstance(lp_dict, dict) and tok_id in lp_dict:
                        replay_lps.append(float(lp_dict[tok_id]))
                    else:
                        replay_lps.append(None)

                turn_diffs: list[float] = []
                turn_ratios: list[float] = []
                for r_lp, p_lp in zip(eval_rollout_lps, replay_lps):
                    if r_lp is not None and p_lp is not None:
                        d = abs(p_lp - r_lp)
                        turn_diffs.append(d)
                        all_diffs.append(d)
                        ratio = math.exp(max(-20.0, min(20.0, p_lp - r_lp)))
                        turn_ratios.append(ratio)
                        all_ratios.append(ratio)

                turn_reports.append(
                    {
                        "turn_idx": seg.turn_idx,
                        "num_eval_tokens": len(turn_diffs),
                        "max_abs_dlogp": max(turn_diffs) if turn_diffs else 0.0,
                        "mean_abs_dlogp": (sum(turn_diffs) / len(turn_diffs)) if turn_diffs else 0.0,
                        "max_abs_ratio_err": max(abs(r - 1.0) for r in turn_ratios) if turn_ratios else 0.0,
                        "rollout_lps_sample": [round(x, 5) for x in eval_rollout_lps[:6]],
                        "replay_lps_sample": [round(x, 5) if x is not None else None for x in replay_lps[:6]],
                        "turn_elapsed_ms": round(tr.elapsed_ms, 2),
                    }
                )

                # Apply serialized KV edits after this turn (when `apply_edits=True`)
                if apply_edits and seg.edits_after_turn and not is_last:
                    for op in seg.edits_after_turn:
                        mrec = self.apply_mutation_op(rid, op)
                        edit_ms_total += mrec.elapsed_ms
        finally:
            self.close_session(rid)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "rollout_id": program.rollout_id,
            "apply_edits": apply_edits,
            "serialized_program_bytes": program.serialized_bytes(),
            "total_eval_tokens": len(all_diffs),
            "max_abs_dlogp": max(all_diffs) if all_diffs else 0.0,
            "mean_abs_dlogp": (sum(all_diffs) / len(all_diffs)) if all_diffs else 0.0,
            "max_abs_ratio_err": max(abs(r - 1.0) for r in all_ratios) if all_ratios else 0.0,
            "edit_ms_total": round(edit_ms_total, 2),
            "total_replay_ms": round(total_ms, 2),
            "turns": turn_reports,
        }
