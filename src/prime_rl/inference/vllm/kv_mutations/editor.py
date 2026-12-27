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

import hashlib
import os
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Sequence

import torch

from .anatomy import (
    LayerCacheInfo,
    ModelKVAnatomy,
    get_layer_kv_views,
    inspect_kv_anatomy,
    inspect_kv_anatomy_via_rpc,
)
from .mutation_program import MutationOp, MutationProgram, TurnSegment
from .tp_worker_ops import (
    KV_WORKER_RPC_ERROR_KEY,
    worker_apply_affine,
    worker_compact_groups,
    worker_copy_span,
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


def _copy_block_in_tensor(raw: torch.Tensor, info: LayerCacheInfo, src_blk_id: int, dst_blk_id: int) -> None:
    """Copy one physical block `src_blk_id -> dst_blk_id` in raw layer KV tensor on GPU."""
    # Find the block axis in the raw tensor (which may have a leading/second dim of 2 for K/V).
    if raw.ndim == 4:
        b_ax = info.block_axis
    elif raw.ndim == 5:
        if raw.shape[0] == 2:
            b_ax = info.block_axis + 1
        elif raw.shape[1] == 2:
            b_ax = 0 if info.block_axis == 0 else info.block_axis + 1
        else:
            raise ValueError(f"Unexpected 5D raw KV shape {tuple(raw.shape)}")
    else:
        raise ValueError(f"Unsupported raw KV ndim={raw.ndim}, shape={tuple(raw.shape)}")

    src_slice = [slice(None)] * raw.ndim
    dst_slice = [slice(None)] * raw.ndim
    src_slice[b_ax] = src_blk_id
    dst_slice[b_ax] = dst_blk_id
    raw[tuple(dst_slice)].copy_(raw[tuple(src_slice)])


def _make_mutated_block_hash(prev_hash: bytes | None, req_id: str, mutation_seq: int, block_idx: int) -> bytes:
    """Generate a collision-free BlockHash for mutated blocks so they never alias clean prefix blocks."""
    h = hashlib.sha256()
    if prev_hash is not None:
        h.update(prev_hash)
    h.update(f"::kv_lab_mut::{req_id}::{mutation_seq}::{block_idx}".encode("utf-8"))
    return h.digest()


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

    def get_block_table_snapshot(self, req_id: str) -> dict[int, list[dict[str, Any]]]:
        """Return current logical->physical block mapping & ref_cnt/hash state for all HMA groups."""
        snap: dict[int, list[dict[str, Any]]] = {}
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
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
                    if comp.token_ids:
                        new_tids = [int(t) for t in comp.token_ids]
                        gen_tokens.extend(new_tids)
                        if comp.logprobs:
                            for tid, lp_dict in zip(new_tids, comp.logprobs):
                                if lp_dict is not None and tid in lp_dict:
                                    gen_logprobs.append(float(lp_dict[tid].logprob))
                                else:
                                    gen_logprobs.append(None)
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
        group_info = self.anatomy.groups[group_id]
        cloned: list[tuple[int, int, int]] = []

        copy_pairs: list[tuple[int, int]] = []
        old_blocks_to_free: list[Any] = []
        for lidx in sorted(set(logical_block_indices)):
            if lidx < 0 or lidx >= len(req_blocks):
                continue
            blk = req_blocks[lidx]
            if blk.is_null:
                continue
            if self.block_pool.is_block_writable(blk):
                continue

            # Allocate a private unhashed block and copy GPU KV tensors across all layers in group
            new_blk = self.block_pool.get_new_blocks(1)[0]
            if self.is_distributed:
                copy_pairs.append((int(blk.block_id), int(new_blk.block_id)))
            else:
                for lname in group_info.layer_names:
                    if lname not in self.anatomy.layers:
                        continue
                    raw = self._get_raw_tensor(lname)
                    info = self.anatomy.layers[lname]
                    _copy_block_in_tensor(raw, info, blk.block_id, new_blk.block_id)

            req_blocks[lidx] = new_blk
            old_blocks_to_free.append(blk)
            cloned.append((lidx, blk.block_id, new_blk.block_id))

        if cloned:
            if self.is_distributed:
                layer_metas = [
                    {
                        "layer_name": lname,
                        "head_size": int(self.anatomy.layers[lname].head_size),
                        "block_axis": int(self.anatomy.layers[lname].block_axis),
                    }
                    for lname in group_info.layer_names
                    if lname in self.anatomy.layers
                ]
                self._collective_rpc_checked(
                    worker_cow_copy_blocks, args=(layer_metas, copy_pairs)
                )
            else:
                torch.cuda.synchronize()
            # Release refs on old shared/cached blocks AFTER GPU copies complete so unhashed
            # blocks (LIFO-reused by BlockPool.free_blocks) can never be re-allocated before copy.
            if old_blocks_to_free:
                self.block_pool.free_blocks(old_blocks_to_free)
        return cloned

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
        first_hash_blk = max(0, min(first_mutated_token // hash_bs, retained - 1))
        num_full_hash_blks = req.num_tokens // hash_bs
        # External IDs can be reused after close. Cache entries outlive sessions.
        lineage = os.urandom(16).hex()

        # Set `num_cached_block` per manager to the number of already-full blocks in the
        # current post-mutation sequence, so Turn 2's `cache_blocks()` only inserts brand-new
        # full blocks appended on Turn 2+ (chaining off our salted hashes!) and never re-inserts
        # already-hashed blocks or pollutes the global prefix cache with private mutated blocks.
        for mgr in self.coordinator.single_type_managers:
            mgr.num_cached_block[req.request_id] = req.num_computed_tokens // mgr.block_size

        # Replace block_hashes from `first_hash_blk` onward with unique lineage-salted hashes
        keep_hashes = list(req.block_hashes[:first_hash_blk])
        prev = keep_hashes[-1] if keep_hashes else None
        for bidx in range(first_hash_blk, num_full_hash_blks):
            nxt = _make_mutated_block_hash(prev, lineage, mut_seq, bidx)
            keep_hashes.append(nxt)
            prev = nxt

        req.block_hashes[:] = keep_hashes
        # Also salt cache_salt so any *future* blocks added on Turn 2+ chain off our mutated lineage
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

    def _build_group_layer_payloads(
        self,
        req_id: str,
        pos_list: list[int],
        layers: list[LayerCacheInfo],
    ) -> list[dict[str, Any]]:
        by_gid: dict[int, list[LayerCacheInfo]] = {}
        for info in layers:
            by_gid.setdefault(info.group_id, []).append(info)

        payloads: list[dict[str, Any]] = []
        for gid, grp_layers in sorted(by_gid.items()):
            mgr = self.coordinator.single_type_managers[gid]
            req_blocks = mgr.req_to_blocks[req_id]
            bs = self.anatomy.groups[gid].block_size
            b_ids: list[int] = []
            s_ids: list[int] = []
            valid_indices: list[int] = []
            for idx, p in enumerate(pos_list):
                bidx = p // bs
                if bidx >= len(req_blocks) or req_blocks[bidx].is_null:
                    continue
                b_ids.append(int(req_blocks[bidx].block_id))
                s_ids.append(int(p % bs))
                valid_indices.append(idx)
            if not b_ids:
                continue
            payloads.append(
                {
                    "group_id": gid,
                    "block_ids": b_ids,
                    "slot_ids": s_ids,
                    "valid_indices": valid_indices,
                    "layers": [
                        {
                            "layer_name": info.layer_name,
                            "layer_id": int(info.layer_id),
                            "pass_idx": int(info.pass_idx),
                            "head_size": int(info.head_size),
                            "num_kv_heads": int(info.num_kv_heads),
                            "kind": info.kind,
                            "axes": (
                                int(info.block_axis),
                                int(info.slot_axis),
                                int(info.head_axis),
                                int(info.dim_axis),
                            ),
                        }
                        for info in grp_layers
                    ],
                }
            )
        return payloads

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
            worker_kv_stats, args=(payloads, heads_list, reduce)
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
        pos_k_accum = [0.0] * n_pos
        pos_v_accum = [0.0] * n_pos
        v_layer_count = 0

        for key in sorted(merged.keys()):
            entry = merged[key]
            slices = sorted(entry.pop("_head_slices"), key=lambda s: s["global_head_ids"][0])
            head_ids: list[int] = []
            for s in slices:
                head_ids.extend(int(h) for h in s["global_head_ids"])

            n_h = max(len(head_ids), 1)
            if slices[0].get("reduced", False):
                valid_idx = slices[0].get("valid_indices", list(range(len(slices[0]["k_norm_sum"]))))
                k_sum_t = [0.0] * n_pos
                for s in slices:
                    vals = s["k_norm_sum"]
                    for local_i, target_i in enumerate(valid_idx):
                        if 0 <= target_i < n_pos:
                            k_sum_t[target_i] += float(vals[local_i])
                k_norm_mean_h = [v / n_h for v in k_sum_t]
                for i, val in enumerate(k_norm_mean_h):
                    pos_k_accum[i] += val

                n_valid = max(len(valid_idx), 1)
                denom = float(n_valid * n_h)
                k_norm_min = min(float(s["k_norm_min"]) for s in slices)
                k_norm_max = max(float(s["k_norm_max"]) for s in slices)
                k_mean_scalar = sum(float(s["k_mean_sum"]) for s in slices) / denom
                k_std_scalar = sum(float(s["k_std_sum"]) for s in slices) / denom

                has_v = all(s.get("v_norm_sum") is not None for s in slices)
                v_norm_mean_h: list[float] | None = None
                if has_v:
                    v_sum_t = [0.0] * n_pos
                    for s in slices:
                        vals = s["v_norm_sum"]
                        for local_i, target_i in enumerate(valid_idx):
                            if 0 <= target_i < n_pos:
                                v_sum_t[target_i] += float(vals[local_i])
                    v_norm_mean_h = [v / n_h for v in v_sum_t]
                    for i, val in enumerate(v_norm_mean_h):
                        pos_v_accum[i] += val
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
                    layer_entry["k_norm_mean_heads"] = [round(v, 4) for v in k_norm_mean_h]
                    layer_entry["v_norm_mean_heads"] = (
                        [round(v, 4) for v in v_norm_mean_h] if v_norm_mean_h is not None else None
                    )
                layers_out.append(layer_entry)
                continue

            valid_idx = slices[0].get("valid_indices", list(range(len(slices[0]["k_norm"]))))
            n_heads_total = len(head_ids)

            def _concat_heads(field_name: str) -> list[list[float]] | None:
                if any(s[field_name] is None for s in slices):
                    return None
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
            for i, val in enumerate(k_norm_mean_h):
                pos_k_accum[i] += val
            v_norm_mean_h = None
            if v_norm is not None:
                v_norm_mean_h = [sum(row) / n_h for row in v_norm]
                for i, val in enumerate(v_norm_mean_h):
                    pos_v_accum[i] += val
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

        n_layers = max(len(layers_out), 1)
        round_pos = reduce != "none"
        return {
            "positions": pos_list,
            "reduce": reduce,
            "layers": layers_out,
            "per_position_k_norm": [
                round(v / n_layers, 4) if round_pos else (v / n_layers) for v in pos_k_accum
            ],
            "per_position_v_norm": (
                [round(v / v_layer_count, 4) if round_pos else (v / v_layer_count) for v in pos_v_accum]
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
            args=(q_payloads, k_payloads, heads_list, metric, float(temperature), bool(value_weighted), eff_reduce),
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
        layer_accum = [0.0] * n_k

        for key in sorted(merged.keys()):
            entry = merged[key]
            slices = sorted(entry.pop("_head_slices"), key=lambda s: s["global_head_ids"][0])
            head_ids: list[int] = []
            for s in slices:
                head_ids.extend(int(h) for h in s["global_head_ids"])

            if slices[0].get("reduced", False):
                valid_k_idx = slices[0].get(
                    "valid_key_indices",
                    list(range(len(slices[0]["sum_over_heads"]))),
                )
                n_h = max(len(head_ids), 1)
                sum_h = [0.0] * n_k
                max_h: list[float | None] = [None] * n_k
                for s in slices:
                    s_sum = s["sum_over_heads"]
                    s_max = s["max_over_heads"]
                    for local_i, target_i in enumerate(valid_k_idx):
                        if 0 <= target_i < n_k:
                            sum_h[target_i] += float(s_sum[local_i])
                            mv = float(s_max[local_i])
                            cur = max_h[target_i]
                            max_h[target_i] = mv if (cur is None or mv > cur) else cur
                mean_over_heads = [v / n_h for v in sum_h]
                max_over_heads = [0.0 if v is None else v for v in max_h]
                for k in range(n_k):
                    layer_accum[k] += mean_over_heads[k]
                layer_entry = {
                    **entry,
                    "heads": head_ids,
                    "mean_score": round(sum(mean_over_heads) / max(n_k, 1), 6),
                    "min_score": round(min(mean_over_heads) if mean_over_heads else 0.0, 6),
                    "max_score": round(max(max_over_heads) if max_over_heads else 0.0, 6),
                }
                if eff_reduce == "mean_heads":
                    layer_entry["mean_over_heads"] = [round(v, 5) for v in mean_over_heads]
                    layer_entry["max_over_heads"] = [round(v, 5) for v in max_over_heads]
                layers_out.append(layer_entry)
                continue

            valid_k_idx = slices[0].get(
                "valid_key_indices",
                list(range(len(slices[0]["mean_scores"][0]) if slices[0]["mean_scores"] else 0)),
            )
            mean_scores: list[list[float]] = []
            max_scores: list[list[float]] = []
            for s in slices:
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
            mean_over_heads = [
                sum(mean_scores[h][k] for h in range(len(mean_scores))) / n_h
                for k in range(n_k)
            ]
            for k in range(n_k):
                layer_accum[k] += mean_over_heads[k]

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
            "mean_over_layers": [
                round(v / n_l, 5) if round_pos else (v / n_l) for v in layer_accum
            ],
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
        if not self.is_distributed:
            def _affine(_info: LayerCacheInfo, k: torch.Tensor, v: torch.Tensor | None):
                k_out = k * k_scale + k_bias if k_bias != 0.0 else k * k_scale
                v_out = (
                    (v * v_scale + v_bias if v_bias != 0.0 else v * v_scale)
                    if v is not None
                    else None
                )
                return k_out, v_out

            return self.transform_kv(
                req_id,
                positions,
                _affine,
                scope=scope,
                layer_ids=layer_ids,
                passes=passes,
                heads=heads,
                op_name=name,
            )

        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        pos_list = self._resolve_positions(req, positions)
        if not pos_list:
            return MutationRecord(op=name, req_id=req_id, elapsed_ms=0.0, details={"num_positions": 0})

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        touched_groups = sorted({l.group_id for l in layers})
        cow_clones_by_group: dict[int, int] = {}
        for gid in touched_groups:
            bs = self.anatomy.groups[gid].block_size
            touched_blks = {p // bs for p in pos_list}
            cloned = self._cow_isolate_blocks(req_id, gid, touched_blks)
            cow_clones_by_group[gid] = len(cloned)

        payloads = self._build_group_layer_payloads(req_id, pos_list, layers)
        heads_list = [int(h) for h in heads] if heads is not None else None
        rank_results = self._collective_rpc_checked(
            worker_apply_affine,
            args=(payloads, float(k_scale), float(v_scale), float(k_bias), float(v_bias), heads_list),
        )
        self._invalidate_prefix_hashes_from_token(req, min(pos_list))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=name,
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "num_positions": len(pos_list),
                "min_pos": min(pos_list),
                "max_pos": max(pos_list),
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
        if not self.is_distributed:
            src_kv = self.read_kv(
                req_id,
                src_positions,
                scope=scope,
                layer_ids=layer_ids,
                passes=passes,
                heads=heads,
                clone=True,
            )
            return self.inject_kv(
                req_id,
                dst_positions,
                src_kv,
                alpha=alpha,
                scope=scope,
                layer_ids=layer_ids,
                passes=passes,
                heads=heads,
            )

        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        src_list = self._resolve_positions(req, src_positions)
        dst_list = self._resolve_positions(req, dst_positions)
        if len(src_list) != len(dst_list):
            raise ValueError(f"copy_span_kv length mismatch: {len(src_list)} vs {len(dst_list)}")
        if not dst_list:
            return MutationRecord(
                op=f"copy_span_kv(alpha={alpha})",
                req_id=req_id,
                elapsed_ms=0.0,
                details={"num_positions": 0},
            )

        layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        touched_groups = sorted({l.group_id for l in layers})
        cow_clones_by_group: dict[int, int] = {}
        for gid in touched_groups:
            bs = self.anatomy.groups[gid].block_size
            touched_blks = {p // bs for p in dst_list}
            cloned = self._cow_isolate_blocks(req_id, gid, touched_blks)
            cow_clones_by_group[gid] = len(cloned)

        by_gid: dict[int, list[LayerCacheInfo]] = {}
        for info in layers:
            by_gid.setdefault(info.group_id, []).append(info)

        group_payloads: list[dict[str, Any]] = []
        for gid, grp_layers in sorted(by_gid.items()):
            mgr = self.coordinator.single_type_managers[gid]
            req_blocks = mgr.req_to_blocks[req_id]
            bs = self.anatomy.groups[gid].block_size
            sb, ss, db, ds = [], [], [], []
            for sp, dp in zip(src_list, dst_list):
                s_bidx, d_bidx = sp // bs, dp // bs
                if (
                    s_bidx >= len(req_blocks)
                    or d_bidx >= len(req_blocks)
                    or req_blocks[s_bidx].is_null
                    or req_blocks[d_bidx].is_null
                ):
                    continue
                sb.append(int(req_blocks[s_bidx].block_id))
                ss.append(int(sp % bs))
                db.append(int(req_blocks[d_bidx].block_id))
                ds.append(int(dp % bs))
            if not sb:
                continue
            group_payloads.append(
                {
                    "group_id": gid,
                    "src_block_ids": sb,
                    "src_slot_ids": ss,
                    "dst_block_ids": db,
                    "dst_slot_ids": ds,
                    "layers": [
                        {
                            "layer_name": info.layer_name,
                            "head_size": int(info.head_size),
                            "num_kv_heads": int(info.num_kv_heads),
                            "kind": info.kind,
                            "axes": (
                                int(info.block_axis),
                                int(info.slot_axis),
                                int(info.head_axis),
                                int(info.dim_axis),
                            ),
                        }
                        for info in grp_layers
                    ],
                }
            )

        heads_list = [int(h) for h in heads] if heads is not None else None
        rank_results = self._collective_rpc_checked(
            worker_copy_span, args=(group_payloads, float(alpha), heads_list)
        )
        self._invalidate_prefix_hashes_from_token(req, min(dst_list))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=f"copy_span_kv(alpha={alpha})",
            req_id=req_id,
            elapsed_ms=elapsed_ms,
            details={
                "num_positions": len(dst_list),
                "min_pos": min(dst_list),
                "max_pos": max(dst_list),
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
        if self.is_distributed and not isinstance(k_scale, torch.Tensor) and not isinstance(v_scale, torch.Tensor):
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
    def _sync_request_tokens_after_eviction(
        self,
        req: Any,
        drop_set: set[int],
        first_dropped_pos: int,
    ) -> tuple[int, int]:
        """Shrink `req._all_token_ids`, `req.prompt_token_ids`, `req._output_token_ids`,
        `req.num_computed_tokens`, `req.num_prompt_tokens`, and recompute salted block hashes.

        Note: In WAITING_FOR_STREAMING_REQ, `req.num_tokens == req.num_computed_tokens + 1`
        (the last sampled stop token is kept in `_output_token_ids[-1]` and discarded by
        `_update_request_as_session` when the next turn arrives). We ALWAYS preserve that final
        uncomputed output token at index `req.num_tokens - 1`!
        """
        old_computed = req.num_computed_tokens
        old_total = req.num_tokens
        assert all(0 <= p < old_computed for p in drop_set), (
            f"Can only evict computed token positions in [0, {old_computed})"
        )

        # Split existing tokens into computed [0..old_computed) and trailing uncomputed [old_computed..old_total)
        all_toks = list(req._all_token_ids)
        kept_computed = [all_toks[i] for i in range(old_computed) if i not in drop_set]
        trailing_uncomputed = all_toks[old_computed:old_total]

        new_computed = len(kept_computed)
        new_all = kept_computed + trailing_uncomputed

        # Update prompt_token_ids / _output_token_ids consistently using vLLM's TokenBuffer:
        # Keep all kept_computed tokens in prompt_token_ids (so num_prompt_tokens = new_computed)
        # and keep trailing_uncomputed in _output_token_ids (so _update_request_as_session's
        # `keep_end = session.num_tokens - 1 >= session.num_computed_tokens` holds identically!).
        from vllm.v1.token_buffer import TokenBuffer
        from vllm.v1.utils import ConstantList

        if req.prompt_token_ids is not None:
            req.prompt_token_ids = TokenBuffer(kept_computed)
        req.num_prompt_tokens = new_computed
        req._output_token_ids[:] = trailing_uncomputed
        req._all_token_ids = TokenBuffer(new_all)
        req.all_token_ids = ConstantList(req._all_token_ids)
        req.num_computed_tokens = new_computed

        # Update prefix hashes so blocks before `first_dropped_pos` stay shared and blocks after are salted
        self._invalidate_prefix_hashes_from_token(req, first_dropped_pos, shrank=True)
        return old_computed, new_computed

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

        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            ratio = unit_bs // mgr.block_size
            drop_sub = set()
            for ub in drop_unit_blks:
                for r in range(ratio):
                    drop_sub.add(ub * ratio + r)

            old_blocks = mgr.req_to_blocks[req_id]
            new_blocks = []
            to_free = []
            for idx, blk in enumerate(old_blocks):
                if idx in drop_sub:
                    if not blk.is_null:
                        to_free.append(blk)
                else:
                    new_blocks.append(blk)
            mgr.req_to_blocks[req_id] = new_blocks
            if to_free:
                self.block_pool.free_blocks(reversed(to_free))
            blocks_freed_by_group[gid] = len(to_free)
            # If the surviving final block is partial and shared/cached, CoW-isolate it
            # so Turn 2 decode writes into a private block.
            if new_blocks and not new_blocks[-1].is_null:
                self._cow_isolate_blocks(req_id, gid, [len(new_blocks) - 1])

        # Build exact dropped token positions
        drop_set: set[int] = set()
        for ub in drop_unit_blks:
            for t in range(ub * unit_bs, (ub + 1) * unit_bs):
                drop_set.add(t)

        first_dropped_pos = drop_unit_blks[0] * unit_bs
        old_len, new_len = self._sync_request_tokens_after_eviction(req, drop_set, first_dropped_pos)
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
        - Allocates private destination blocks for the compacted suffix, gathers surviving KV slots
          on GPU across all layers (`full_attn`, `swa_attn`, `sconv`), swaps `req_to_blocks`, and
          frees all old suffix blocks back to `BlockPool` (strictly reclaiming trailing blocks!).
        """
        t0 = time.perf_counter()
        req = self._assert_parked(req_id)
        old_computed = req.num_computed_tokens
        drop_list = self._resolve_positions(req, drop_positions)
        drop_set = set(drop_list)
        if not drop_set:
            return MutationRecord(op="evict_and_compact_tokens", req_id=req_id, elapsed_ms=0.0, details={"tokens_evicted": 0})

        keep_positions = [p for p in range(old_computed) if p not in drop_set]
        new_computed = len(keep_positions)
        if new_computed == 0:
            raise ValueError("Cannot evict all computed tokens; leave at least 1 token in the session.")

        first_dropped_pos = min(drop_set)
        free_before = self.get_free_block_count()
        group_stats: dict[int, dict[str, int]] = {}
        compact_payloads: list[dict[str, Any]] = []
        pending_swaps: list[tuple[Any, list[Any], list[Any]]] = []

        # Compact each HMA group independently (handles per-group block_size & SWA/sconv _null_blocks!)
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            bs = mgr.block_size
            group_info = self.anatomy.groups[gid]
            old_blocks = mgr.req_to_blocks[req_id]

            prefix_blks_kept = first_dropped_pos // bs
            # New total logical blocks needed by vLLM for `new_computed` tokens (+ 1 uncomputed token slot)
            new_total_tokens = new_computed + (req.num_tokens - old_computed)
            new_num_blks = max(1, math.ceil(new_total_tokens / bs))

            # Build mapping of surviving token moves from suffix `[prefix_blks_kept * bs .. new_computed)`
            start_new_pos = prefix_blks_kept * bs
            # Determine which new suffix blocks actually receive at least one non-null source token
            dst_blk_needs_alloc: set[int] = set()
            src_blk_ids_list: list[int] = []
            src_slot_ids_list: list[int] = []
            dst_local_blk_idx_list: list[int] = []
            dst_slot_ids_list: list[int] = []

            for new_pos in range(start_new_pos, new_computed):
                old_pos = keep_positions[new_pos]
                s_lidx = old_pos // bs
                if s_lidx >= len(old_blocks) or old_blocks[s_lidx].is_null:
                    continue
                d_lidx = new_pos // bs
                dst_blk_needs_alloc.add(d_lidx)
                src_blk_ids_list.append(int(old_blocks[s_lidx].block_id))
                src_slot_ids_list.append(int(old_pos % bs))
                dst_local_blk_idx_list.append(d_lidx)
                dst_slot_ids_list.append(int(new_pos % bs))

            # Ensure the final block covering `new_total_tokens - 1` is allocated so Turn 2 has a live block
            last_blk_idx = new_num_blks - 1
            if last_blk_idx >= prefix_blks_kept:
                dst_blk_needs_alloc.add(last_blk_idx)

            # Allocate fresh private blocks for needed suffix blocks
            alloc_indices = sorted(dst_blk_needs_alloc)
            fresh_blocks = self.block_pool.get_new_blocks(len(alloc_indices)) if alloc_indices else []
            alloc_map = {lidx: blk for lidx, blk in zip(alloc_indices, fresh_blocks)}

            # Assemble new logical block list for this group
            new_blocks = list(old_blocks[:prefix_blks_kept])
            for lidx in range(prefix_blks_kept, new_num_blks):
                new_blocks.append(alloc_map.get(lidx, mgr._null_block))

            dst_blk_ids_list = [int(alloc_map[lidx].block_id) for lidx in dst_local_blk_idx_list]
            fresh_block_ids = [int(nb.block_id) for nb in fresh_blocks]

            if self.is_distributed:
                if src_blk_ids_list or fresh_block_ids:
                    compact_payloads.append(
                        {
                            "group_id": gid,
                            "src_block_ids": src_blk_ids_list,
                            "src_slot_ids": src_slot_ids_list,
                            "dst_block_ids": dst_blk_ids_list,
                            "dst_slot_ids": dst_slot_ids_list,
                            "fresh_block_ids": fresh_block_ids,
                            "layers": [
                                {
                                    "layer_name": lname,
                                    "head_size": int(self.anatomy.layers[lname].head_size),
                                    "axes": (
                                        int(self.anatomy.layers[lname].block_axis),
                                        int(self.anatomy.layers[lname].slot_axis),
                                        int(self.anatomy.layers[lname].head_axis),
                                        int(self.anatomy.layers[lname].dim_axis),
                                    ),
                                }
                                for lname in group_info.layer_names
                                if lname in self.anatomy.layers
                            ],
                        }
                    )
            else:
                # Vectorized GPU gather/scatter across all layers in this group
                if src_blk_ids_list:
                    first_layer_name = next(ln for ln in group_info.layer_names if ln in self.anatomy.layers)
                    dev = self._get_raw_tensor(first_layer_name).device

                    src_b = torch.tensor(src_blk_ids_list, dtype=torch.long, device=dev)
                    src_s = torch.tensor(src_slot_ids_list, dtype=torch.long, device=dev)
                    dst_b = torch.tensor(dst_blk_ids_list, dtype=torch.long, device=dev)
                    dst_s = torch.tensor(dst_slot_ids_list, dtype=torch.long, device=dev)

                    for lname in group_info.layer_names:
                        if lname not in self.anatomy.layers:
                            continue
                        info = self.anatomy.layers[lname]
                        k_view, v_view = self._get_kv_views(lname)
                        # Zero newly allocated destination blocks first to avoid stale garbage in partial tail slots
                        perm = (info.block_axis, info.slot_axis, info.head_axis, info.dim_axis)
                        k_bnhd = k_view.permute(perm)
                        for nb in fresh_blocks:
                            k_bnhd[nb.block_id].zero_()
                        k_vals = k_bnhd[src_b, src_s]
                        k_bnhd[dst_b, dst_s] = k_vals

                        if v_view is not None:
                            v_bnhd = v_view.permute(perm)
                            for nb in fresh_blocks:
                                v_bnhd[nb.block_id].zero_()
                            v_vals = v_bnhd[src_b, src_s]
                            v_bnhd[dst_b, dst_s] = v_vals

            old_suffix_non_null = [b for b in old_blocks[prefix_blks_kept:] if not b.is_null]
            pending_swaps.append((mgr, new_blocks, old_suffix_non_null))

            group_stats[gid] = {
                "old_logical_blocks": len(old_blocks),
                "new_logical_blocks": len(new_blocks),
                "prefix_blocks_reused": prefix_blks_kept,
                "allocated_blocks": len(fresh_blocks),
                "freed_blocks": len(old_suffix_non_null),
                "slots_copied": len(src_blk_ids_list),
            }

        if self.is_distributed:
            if compact_payloads:
                self._collective_rpc_checked(worker_compact_groups, args=(compact_payloads,))
        else:
            torch.cuda.synchronize()

        # Swap block lists and free ALL old suffix blocks AFTER GPU copies complete on all ranks!
        for mgr, new_blocks, old_suffix_non_null in pending_swaps:
            mgr.req_to_blocks[req_id] = new_blocks
            if old_suffix_non_null:
                self.block_pool.free_blocks(reversed(old_suffix_non_null))

        old_len, new_len = self._sync_request_tokens_after_eviction(req, drop_set, first_dropped_pos)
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

        computed_toks = list(src_req._all_token_ids[:num_computed])
        trailing_toks = list(src_req._all_token_ids[num_computed : src_req.num_tokens])
        snap_req.prompt_token_ids = TokenBuffer(computed_toks)
        snap_req.num_prompt_tokens = num_computed
        snap_req._output_token_ids = list(trailing_toks)
        snap_req._all_token_ids = TokenBuffer(computed_toks + trailing_toks)
        snap_req.all_token_ids = ConstantList(snap_req._all_token_ids)
        snap_req.num_computed_tokens = num_computed
        snap_req.block_hashes = list(src_req.block_hashes)
        snap_req.cache_salt = f"{(src_req.cache_salt or '').split('::kv_lab_snap::')[0]}::kv_lab_snap::{snapshot_id}"

        # Share physical KVCacheBlocks via CoW refcount increment (zero GPU memory copy!)
        shared_blocks_by_group: dict[int, int] = {}
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            bs = self.anatomy.groups[gid].block_size
            need_blks = math.ceil(num_computed / bs) if num_computed > 0 else 0
            src_blocks = list(mgr.req_to_blocks.get(src_req_id, [])[:need_blks])
            non_null = [b for b in src_blocks if not b.is_null]
            self.block_pool.touch(non_null)
            mgr.req_to_blocks[snapshot_id] = src_blocks
            mgr.num_cached_block[snapshot_id] = min(
                int(mgr.num_cached_block.get(src_req_id, 0)),
                num_computed // bs,
            )
            shared_blocks_by_group[gid] = len(non_null)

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
        self.sessions.pop(snapshot_id, None)
        for ext_id in [k for k, v in self._pending_forks.items() if v == snapshot_id]:
            self._pending_forks.pop(ext_id, None)
        if snap_req is not None:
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
        self._pending_forks[external_req_id] = snapshot_id
        return {
            "external_req_id": external_req_id,
            "snapshot_id": snapshot_id,
            "num_computed_tokens": int(self._snapshot_reqs[snapshot_id].num_computed_tokens),
        }

    def hydrate_forked_request(self, request: Any) -> bool:
        """Hydrate a newly arriving child Request with CoW blocks from its registered snapshot."""
        ext_id = getattr(request, "external_req_id", None)
        snapshot_id = self._pending_forks.pop(ext_id, None) if ext_id else None
        if snapshot_id is None:
            snapshot_id = self._pending_forks.pop(request.request_id, None)
        if snapshot_id is None:
            for cand_key in list(self._pending_forks.keys()):
                if request.request_id.startswith(f"{cand_key}-"):
                    snapshot_id = self._pending_forks.pop(cand_key)
                    break
        if snapshot_id is None:
            return False
        snap_req = self._snapshot_reqs.get(snapshot_id)
        if snap_req is None:
            raise KeyError(f"Pending fork snapshot {snapshot_id!r} was released before child booted")

        from vllm.v1.token_buffer import TokenBuffer
        from vllm.v1.utils import ConstantList

        snap_computed = int(snap_req.num_computed_tokens)
        req_id = request.request_id

        # Attach CoW blocks across every HMA group
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            bs = self.anatomy.groups[gid].block_size
            need_blks = math.ceil(snap_computed / bs) if snap_computed > 0 else 0
            src_blocks = list(mgr.req_to_blocks.get(snapshot_id, [])[:need_blks])
            non_null = [b for b in src_blocks if not b.is_null]
            self.block_pool.touch(non_null)
            mgr.req_to_blocks[req_id] = src_blocks
            mgr.num_cached_block[req_id] = snap_computed // bs
            # If the snapshot ends mid-block, CoW-clone that partial tail block immediately
            # so appending the child's own prompt tokens never overwrites sibling/snapshot slots!
            if snap_computed % bs != 0 and need_blks > 0:
                self._cow_isolate_blocks(req_id, gid, [need_blks - 1])

        # Prepend snapshot computed tokens in front of the child's own prompt tokens
        snap_toks = list(snap_req._all_token_ids[:snap_computed])
        child_prompt = list(request._all_token_ids)
        combined = snap_toks + child_prompt

        request._all_token_ids = TokenBuffer(combined)
        request.all_token_ids = ConstantList(request._all_token_ids)
        request.prompt_token_ids = TokenBuffer(combined)
        request.num_prompt_tokens = len(combined)
        request.num_computed_tokens = snap_computed
        if request.sampling_params is not None and hasattr(
            request.sampling_params, "routed_experts_prompt_start"
        ):
            request.sampling_params.routed_experts_prompt_start = max(
                int(getattr(request.sampling_params, "routed_experts_prompt_start", 0) or 0),
                snap_computed,
            )

        # Copy salted prefix block hashes for the inherited prefix, then hash the new child suffix
        hash_bs = self.anatomy.hash_block_size
        n_snap_hashes = snap_computed // hash_bs
        keep_hashes = list(snap_req.block_hashes[:n_snap_hashes])
        prev = keep_hashes[-1] if keep_hashes else None
        for bidx in range(len(keep_hashes), n_snap_hashes):
            nxt = _make_mutated_block_hash(prev, req_id, 0, bidx)
            keep_hashes.append(nxt)
            prev = nxt
        request.block_hashes[:] = keep_hashes
        base_salt = (request.cache_salt or "").split("::kv_lab_fork::")[0]
        request.cache_salt = f"{base_salt}::kv_lab_fork::{snapshot_id}::{req_id}"
        request.update_block_hashes()
        request.prefix_cache_hit_limit = request.get_prefix_cache_hit_limit()

        self.sessions[req_id] = KVSession(req_id=req_id)
        return True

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
        src_list = self._resolve_positions(src_req, src_positions)
        if dst_positions is None:
            append = True

        if not src_list:
            return MutationRecord(
                op=f"import_span_kv(append={append},alpha={alpha})",
                req_id=dst_req_id,
                elapsed_ms=0.0,
                details={"num_positions": 0, "src_req_id": src_req_id},
            )

        old_computed = int(dst_req.num_computed_tokens)
        if append:
            dst_list = list(range(old_computed, old_computed + len(src_list)))
            new_computed = old_computed + len(src_list)
            # Allocate blocks across ALL HMA groups for the appended slots & CoW-isolate tail blocks
            cow_clones_by_group: dict[int, int] = {}
            for gid, mgr in enumerate(self.coordinator.single_type_managers):
                bs = self.anatomy.groups[gid].block_size
                req_blocks = mgr.req_to_blocks[dst_req_id]
                need_blks = math.ceil(new_computed / bs)
                if len(req_blocks) < need_blks:
                    req_blocks.extend(self.block_pool.get_new_blocks(need_blks - len(req_blocks)))
                # Replace any null block that falls in the newly appended range
                touched_blks = sorted({p // bs for p in dst_list})
                for bidx in touched_blks:
                    if req_blocks[bidx].is_null:
                        req_blocks[bidx] = self.block_pool.get_new_blocks(1)[0]
                cloned = self._cow_isolate_blocks(dst_req_id, gid, touched_blks)
                cow_clones_by_group[gid] = len(cloned)
        else:
            assert dst_positions is not None
            dst_list = self._resolve_positions(dst_req, dst_positions)
            if len(src_list) != len(dst_list):
                raise ValueError(
                    f"import_span_kv length mismatch: src={len(src_list)} vs dst={len(dst_list)}"
                )
            new_computed = old_computed
            cow_clones_by_group = {}

        # Determine layers to copy (and for append, zero all newly appended slots across ALL groups first
        # so recycled GPU blocks never leak garbage on unselected/null-window layers!)
        selected_layers = self.anatomy.select_layers(scope=scope, layer_ids=layer_ids, passes=passes)
        if not append:
            for gid in sorted({l.group_id for l in selected_layers}):
                bs = self.anatomy.groups[gid].block_size
                touched_blks = {p // bs for p in dst_list}
                cloned = self._cow_isolate_blocks(dst_req_id, gid, touched_blks)
                cow_clones_by_group[gid] = len(cloned)

        if not self.is_distributed:
            # Local TP=1 fast path
            if append:
                # Zero all newly appended slots across every layer first
                for info in self.anatomy.layers.values():
                    gid = info.group_id
                    bs = self.anatomy.groups[gid].block_size
                    dst_blocks = self.coordinator.single_type_managers[gid].req_to_blocks[dst_req_id]
                    k_view, v_view = self._get_kv_views(info.layer_name)
                    dev = k_view.device
                    db = torch.tensor([dst_blocks[dp // bs].block_id for dp in dst_list], dtype=torch.long, device=dev)
                    ds = torch.tensor([dp % bs for dp in dst_list], dtype=torch.long, device=dev)
                    k_zero = torch.zeros_like(_select_4d_slots(k_view, info, db, ds, None))
                    _write_4d_slots(k_view, info, db, ds, k_zero, None)
                    if v_view is not None:
                        v_zero = torch.zeros_like(_select_4d_slots(v_view, info, db, ds, None))
                        _write_4d_slots(v_view, info, db, ds, v_zero, None)

            for info in selected_layers:
                gid = info.group_id
                bs = self.anatomy.groups[gid].block_size
                mgr = self.coordinator.single_type_managers[gid]
                src_blocks = mgr.req_to_blocks[src_req_id]
                dst_blocks = mgr.req_to_blocks[dst_req_id]
                sb_l, ss_l, db_l, ds_l = [], [], [], []
                for sp, dp in zip(src_list, dst_list):
                    s_bidx, d_bidx = sp // bs, dp // bs
                    if (
                        s_bidx >= len(src_blocks)
                        or d_bidx >= len(dst_blocks)
                        or src_blocks[s_bidx].is_null
                        or dst_blocks[d_bidx].is_null
                    ):
                        continue
                    sb_l.append(int(src_blocks[s_bidx].block_id))
                    ss_l.append(int(sp % bs))
                    db_l.append(int(dst_blocks[d_bidx].block_id))
                    ds_l.append(int(dp % bs))
                if not sb_l:
                    continue
                k_view, v_view = self._get_kv_views(info.layer_name)
                dev = k_view.device
                sb = torch.tensor(sb_l, dtype=torch.long, device=dev)
                ss = torch.tensor(ss_l, dtype=torch.long, device=dev)
                db = torch.tensor(db_l, dtype=torch.long, device=dev)
                ds = torch.tensor(ds_l, dtype=torch.long, device=dev)
                k_src = _select_4d_slots(k_view, info, sb, ss, heads).clone()
                if alpha == 1.0 or append:
                    k_out = k_src
                else:
                    k_dst = _select_4d_slots(k_view, info, db, ds, heads)
                    k_out = (1.0 - alpha) * k_dst + alpha * k_src
                _write_4d_slots(k_view, info, db, ds, k_out, heads)
                if v_view is not None:
                    v_src = _select_4d_slots(v_view, info, sb, ss, heads).clone()
                    if alpha == 1.0 or append:
                        v_out = v_src
                    else:
                        v_dst = _select_4d_slots(v_view, info, db, ds, heads)
                        v_out = (1.0 - alpha) * v_dst + alpha * v_src
                    _write_4d_slots(v_view, info, db, ds, v_out, heads)
            torch.cuda.synchronize()
            rank_results = None
        else:
            # Distributed TP>=2 path via worker_copy_span
            if append:
                zero_payloads: list[dict[str, Any]] = []
                by_gid_all: dict[int, list[LayerCacheInfo]] = {}
                for info in self.anatomy.layers.values():
                    by_gid_all.setdefault(info.group_id, []).append(info)
                for gid, grp_layers in sorted(by_gid_all.items()):
                    bs = self.anatomy.groups[gid].block_size
                    dst_blocks = self.coordinator.single_type_managers[gid].req_to_blocks[dst_req_id]
                    zero_payloads.append(
                        {
                            "group_id": gid,
                            "zero_dst_block_ids": [int(dst_blocks[dp // bs].block_id) for dp in dst_list],
                            "zero_dst_slot_ids": [int(dp % bs) for dp in dst_list],
                            "layers": [
                                {
                                    "layer_name": info.layer_name,
                                    "head_size": int(info.head_size),
                                    "num_kv_heads": int(info.num_kv_heads),
                                    "kind": info.kind,
                                    "axes": (
                                        int(info.block_axis),
                                        int(info.slot_axis),
                                        int(info.head_axis),
                                        int(info.dim_axis),
                                    ),
                                }
                                for info in grp_layers
                            ],
                        }
                    )
                self._collective_rpc_checked(worker_copy_span, args=(zero_payloads, 1.0, None))

            by_gid: dict[int, list[LayerCacheInfo]] = {}
            for info in selected_layers:
                by_gid.setdefault(info.group_id, []).append(info)
            group_payloads: list[dict[str, Any]] = []
            for gid, grp_layers in sorted(by_gid.items()):
                mgr = self.coordinator.single_type_managers[gid]
                src_blocks = mgr.req_to_blocks[src_req_id]
                dst_blocks = mgr.req_to_blocks[dst_req_id]
                bs = self.anatomy.groups[gid].block_size
                sb, ss, db, ds = [], [], [], []
                for sp, dp in zip(src_list, dst_list):
                    s_bidx, d_bidx = sp // bs, dp // bs
                    if (
                        s_bidx >= len(src_blocks)
                        or d_bidx >= len(dst_blocks)
                        or src_blocks[s_bidx].is_null
                        or dst_blocks[d_bidx].is_null
                    ):
                        continue
                    sb.append(int(src_blocks[s_bidx].block_id))
                    ss.append(int(sp % bs))
                    db.append(int(dst_blocks[d_bidx].block_id))
                    ds.append(int(dp % bs))
                if not sb:
                    continue
                group_payloads.append(
                    {
                        "group_id": gid,
                        "src_block_ids": sb,
                        "src_slot_ids": ss,
                        "dst_block_ids": db,
                        "dst_slot_ids": ds,
                        "layers": [
                            {
                                "layer_name": info.layer_name,
                                "head_size": int(info.head_size),
                                "num_kv_heads": int(info.num_kv_heads),
                                "kind": info.kind,
                                "axes": (
                                    int(info.block_axis),
                                    int(info.slot_axis),
                                    int(info.head_axis),
                                    int(info.dim_axis),
                                ),
                            }
                            for info in grp_layers
                        ],
                    }
                )
            heads_list = [int(h) for h in heads] if heads is not None else None
            rank_results = self._collective_rpc_checked(
                worker_copy_span, args=(group_payloads, 1.0 if append else float(alpha), heads_list)
            )

        if append:
            from vllm.v1.token_buffer import TokenBuffer
            from vllm.v1.utils import ConstantList

            old_total = int(dst_req.num_tokens)
            dst_all = list(dst_req._all_token_ids)
            src_all = list(src_req._all_token_ids)
            appended_toks = [int(src_all[p]) for p in src_list]
            kept_computed = dst_all[:old_computed] + appended_toks
            trailing_uncomputed = dst_all[old_computed:old_total]

            dst_req.prompt_token_ids = TokenBuffer(kept_computed)
            dst_req.num_prompt_tokens = new_computed
            dst_req._output_token_ids[:] = trailing_uncomputed
            dst_req._all_token_ids = TokenBuffer(kept_computed + trailing_uncomputed)
            dst_req.all_token_ids = ConstantList(dst_req._all_token_ids)
            dst_req.num_computed_tokens = new_computed
            self._invalidate_prefix_hashes_from_token(dst_req, old_computed, grew=True)
        else:
            self._invalidate_prefix_hashes_from_token(dst_req, min(dst_list))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = MutationRecord(
            op=f"import_span_kv(append={append},alpha={alpha})",
            req_id=dst_req_id,
            elapsed_ms=elapsed_ms,
            details={
                "src_req_id": src_req_id,
                "num_positions": len(dst_list),
                "append": append,
                "dst_start": min(dst_list),
                "dst_end": max(dst_list) + 1,
                "old_computed": old_computed,
                "new_computed": new_computed,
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
    def apply_mutation_op(
        self,
        req_id: str,
        op: MutationOp,
        *,
        resolve_req_fn: Callable[[str], str] | None = None,
    ) -> MutationRecord:
        """Execute one serialized `MutationOp` deterministically on a parked session."""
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
            raw_src = op.src_snapshot_id or op.src_agent_id or req_id
            src_rid = resolve_req_fn(raw_src) if resolve_req_fn is not None else raw_src
            return self.import_span_kv(
                req_id,
                src_rid,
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
