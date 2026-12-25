"""Routed experts (R3) stored with the KV cache: an opt-in replacement for vLLM's per-step routed-experts path.

Enabled by ``routed_experts_in_kv_cache`` on the inference engine config (on top of ``enable_return_routed_experts``),
which sets ``PRIME_ROUTED_EXPERTS_IN_KV_CACHE=1`` for every vLLM process; `monkey_patch_routed_experts_in_kv_cache`
then replaces vLLM's AuxOutput connectors (scheduler and worker) with the ones below.

* ``routes[num_kv_blocks * block_size + 1, num_moe_layers, top_k]`` (uint8) on the GPU, addressed by the slot
  mapping of the first full-attention KV-cache group. The last row is a sink for padded and dummy tokens.
* Every MoE layer writes its top-k ids through that slot mapping, ``routes[slot[t], layer] = topk[t]``: one Triton
  launch per layer, recorded in the CUDA graphs. The step's routes slots come from vLLM's own slot-mapping kernel
  (padding mapped to the sink) right after ``prepare_attn``. Rejected draft positions are rewritten when the real
  token at that position is computed, as their KV is.
* No per-step snapshot, D2H copy, commit loop or block store. Prefix-cache hits carry their routes, because they live
  in the shared blocks. Hits must end on a block boundary of the routes group: models whose hits can end inside a
  block (shared copy-on-write, which vLLM enables for Mamba "align" state groups) are refused at startup.
* Emission once per request, at finish: the scheduler holds the final EngineCoreOutput and sends the request's block
  ids and row range ``[emit_start, num_tokens - 1)`` with the next step; the worker gathers those rows on the GPU
  before that step's forward (a freed block may be reused by it), copies them to the host on the output copy stream,
  and the scheduler releases the held output with ``routed_experts`` attached.
* Preemption frees the blocks, and the resume recomputes the request's tokens, rewriting their rows with routes its
  sampled tokens were not computed under. So a preemption gathers the rows computed so far the same way, and emission
  returns these snapshots, then fresh rows only for the positions after them. At the resume a snapshot is cut to the
  rows the kept tokens were sampled from; the rest (rejected drafts, dropped in-flight output, an unfinished prefill)
  is recomputed and returned fresh.
* Requests with stop strings stream their rows instead: the API server detects stop strings and finishes the
  request from the rows it has received, so each of their outputs is held until the rows up to its last token
  arrive (one step later).
* P/D: rows exist only for tokens computed on this instance. A prefill instance returns rows ``[start, P)`` and the
  P/D router starts the decode request at ``P``, so routes never cross the KV transfer. With a KV connector, local
  and external prefix hits are capped at the request's emit start (loaded blocks carry no routes).

Memory: ``num_kv_blocks * block_size * num_moe_layers * top_k`` bytes (258 B per token for DeepSeek-V4-Flash). With
vLLM's extensible KV cache the table is allocated before the KV cache is committed, so the KV cache shrinks by its
size unless ``gpu_memory_utilization`` is raised by as much; otherwise it is allocated after the KV cache, on top of
``gpu_memory_utilization``. The worker logs its size and which case applies.

Not supported: pipeline parallelism, decode/prefill context parallelism, dual-batch overlap, more than 256 experts,
prefix-cache hits that end inside a block.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np
import torch

ENV_VAR = "PRIME_ROUTED_EXPERTS_IN_KV_CACHE"


def routes_in_kv_enabled() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.prime_rl.routes_in_kv")


def routes_group(kv_cache_config) -> int:
    """The KV-cache group whose slot mapping addresses the routes: the first full-attention group on the device."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    for i, group in enumerate(kv_cache_config.kv_cache_groups):
        if getattr(group, "host_resident", False):
            continue
        if issubclass(group.manager_cls, FullAttentionManager):
            return i
    raise ValueError("routed_experts_in_kv_cache needs a full-attention KV cache group")


def emit_start(request) -> int:
    """First token whose routes a request returns: ``routed_experts_prompt_start``, capped at the prompt."""
    start = getattr(request.sampling_params, "routed_experts_prompt_start", 0) or 0
    return max(0, min(start, request.num_prompt_tokens))


def gather_slot_index(gathers, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Routes-table rows of each ``(key, block_ids, start, end)`` gather, concatenated, and the per-gather offsets."""
    index, offsets = [], [0]
    for _, block_ids, start, end in gathers:
        positions = np.arange(start, end, dtype=np.int64)
        index.append(block_ids[positions // block_size] * block_size + positions % block_size)
        offsets.append(offsets[-1] + end - start)
    return np.concatenate(index), np.asarray(offsets, dtype=np.int64)


def partial_block_hits(kv_cache_manager, group: int) -> bool:
    """Whether a prefix-cache hit can end inside a block of ``group``.

    vLLM shares such a block copy-on-write; it allows these hits for models with Mamba "align" state groups.
    """
    if not kv_cache_manager.enable_caching:
        return False
    coordinator = kv_cache_manager.coordinator
    manager = coordinator.single_type_managers[group]
    return bool(coordinator.enable_partial_hash_hits) or manager.cache_hit_alignment_tokens % manager.block_size != 0


# Finished requests that should have returned routes and did not (logged as errors).
MISSING_ROUTES = {"count": 0}


def _report_missing_routes(request_id: str, reason: str) -> None:
    MISSING_ROUTES["count"] += 1
    _logger().error(
        "routed_experts_in_kv_cache: request %s returns no routed experts (%s); %d such requests so far",
        request_id,
        reason,
        MISSING_ROUTES["count"],
    )


# ------------------------------------------------------------------------------------------------- scheduler side
@dataclass
class RoutesKVMeta:
    # (gather key, block ids of the routes group, start row, end row)
    gathers: list = field(default_factory=list)


@dataclass
class _Snapshot:
    """Rows ``[start, end)`` of a request, gathered at its preemption before its blocks were freed."""

    key: int
    start: int
    end: int
    rows: np.ndarray | None = None


def _join(parts, fresh: np.ndarray | None) -> np.ndarray | None:
    """An output's rows: its ``(snapshot, lo, hi)`` slices, then its fresh rows."""
    chunks = [snapshot.rows[lo:hi] for snapshot, lo, hi in parts]
    if fresh is not None:
        chunks.append(fresh)
    if len(chunks) <= 1:
        return chunks[0] if chunks else None
    return np.concatenate(chunks)


def pack_logprobs(rows: list):
    """The ``packed_logprobs`` of an ``EngineCoreOutputs`` from each output's own rows (None for an output without).

    Held outputs come from other steps, whose rows can be narrower (a step's rows are as wide as its largest
    ``logprobs``). The columns added to those are past what their request asked for, so nothing reads them."""
    from vllm.v1.outputs import LogprobsLists

    present = [r for r in rows if r is not None and len(r.logprobs)]
    if not present:
        return None
    width = max(r.logprobs.shape[1] for r in present)

    def pad(array: np.ndarray, value) -> np.ndarray:
        return np.pad(array, ((0, 0), (0, width - array.shape[1])), constant_values=value)

    starts, total = [], 0
    for r in rows:
        starts.append(total)
        total += 0 if r is None else len(r.logprobs)
    return LogprobsLists(
        np.concatenate([pad(r.logprob_token_ids, 0) for r in present]),
        np.concatenate([pad(r.logprobs, -np.inf) for r in present]),
        np.concatenate([r.sampled_token_ranks for r in present]),
        starts,
    )


class RoutesKVSchedulerConnector:
    """Replaces vLLM's AuxOutputSchedulerConnector: no block hashes, no store, no per-step outputs."""

    def __init__(self, kv_cache_manager, requests: dict, kv_connector=None, block_size: int | None = None):
        config = kv_cache_manager.kv_cache_config
        self.group = routes_group(config)
        self.block_size = config.kv_cache_groups[self.group].block_size
        if partial_block_hits(kv_cache_manager, self.group):
            raise ValueError(
                "routed_experts_in_kv_cache: this model's prefix-cache hits can end inside a KV-cache block (vLLM "
                "enables them for models with Mamba 'align' state groups). Copying the routes of such hits is "
                "untested; disable routed_experts_in_kv_cache for this model."
            )
        # Block size external hits are aligned to (the scheduler's).
        self.hit_block_size = block_size or self.block_size
        self.kv_cache_manager = kv_cache_manager
        self.requests = requests
        # P/D: rows exist only for tokens computed on this instance. Decode emits from the router-set start (the
        # prefill's row end), which it always computes itself; prefill must compute every token from the emit start
        # on, so with a KV connector hits are capped at the emit start (prompt rows come back with the prefill
        # response and the router stitches them).
        self.kv_connector = kv_connector
        self._to_gather: list = []
        self._next_key = 0
        # Finished request id -> (snapshot slices, key of its final gather or None) of its final output.
        self._finishing: dict[str, tuple[list, int | None]] = {}
        # Gather key -> outputs waiting for its rows, in emission order, with their logprobs, snapshot slices and
        # fresh gather.
        self.held: dict[int, list[tuple[int, object, object, list, int | None]]] = {}
        # Requests with stop strings: request id -> next row to stream (-1 before the first).
        self._streamed: dict[str, int] = {}
        # Request id -> key of its newest held output, which its later outputs follow.
        self._last_held: dict[str, int] = {}
        # Request id -> snapshots of its preemptions, in order; emitted in front of its fresh rows.
        self._snapshots: dict[str, list[_Snapshot]] = {}
        # Preempted request id -> its last snapshot, cut when the request resumes.
        self._preempted: dict[str, _Snapshot] = {}
        # Snapshot gather key -> snapshot waiting for its rows.
        self._arriving: dict[int, _Snapshot] = {}
        _logger().info(
            "routes in KV cache: scheduler uses KV cache group %d, block size %d", self.group, self.block_size
        )

    # stock interface ----------------------------------------------------------------------------------------------
    def build_connector_meta(self, scheduler_output, requests):
        from vllm.v1.request import RequestStatus

        for request_id in [r for r in self._preempted if self.requests[r].status != RequestStatus.PREEMPTED]:
            self._cut_snapshot(self.requests[request_id])  # resumed in this step
        if not self._to_gather:
            return None
        meta = RoutesKVMeta(self._to_gather)
        self._to_gather = []
        return meta

    def max_cache_hit(self, request):
        if self.kv_connector is None:
            return None  # every cached block was computed here, so its routes are here
        return min(emit_start(request), request.num_tokens - 1)

    def cap_external_hit(self, request, num_local, num_external):
        if self.kv_connector is None:
            return num_external
        start = emit_start(request)
        if num_local + num_external <= start:
            return num_external
        # Loaded blocks carry no routes: stop the load at the emit start, on a block boundary.
        return max(0, (start - num_local) // self.hit_block_size * self.hit_block_size)

    def request_loading(self, request, num_tokens):
        pass

    def take_output(self, request, output):
        return None

    def request_finished(self, request):
        """Called before the request's blocks are freed (finish and preemption): record what to gather."""
        from vllm.v1.request import RequestStatus

        request_id = request.request_id
        if request_id in self._preempted:
            # Finished while preempted: aborted, or stopped by output in flight at its preemption.
            self._cut_snapshot(request)
        if not RequestStatus.is_finished(request.status):
            self._snapshot(request)  # preemption: the status is still RUNNING
            return
        snapshots = self._snapshots.pop(request_id, [])
        cursor = self._streamed.pop(request_id, -1)
        if request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
            return
        start = emit_start(request) if cursor < 0 else cursor
        self._finishing[request_id] = self._rows(request, start, snapshots)

    def reset(self, *, clear_dropped=True):
        pass

    # Object delivery and its store, which this connector does not use.
    def objects_dropped(self, keys):
        pass

    def loads_failed(self, request_ids):
        pass

    def flush_metadata(self):
        return None

    # preemption snapshots -----------------------------------------------------------------------------------------
    def _snapshot(self, request) -> None:
        """Gather the rows computed so far: the resume recomputes them, under routes the tokens were not sampled with.

        ``num_computed_tokens`` counts steps still in flight (async scheduling) and their drafts; their rows are
        written before the gather runs, and the excess is cut at the resume.
        """
        request_id = request.request_id
        end = request.num_computed_tokens
        if not request.num_output_tokens and end < request.num_tokens:
            return  # preempted in its prefill: no sampled token depends on these rows
        earlier = self._snapshots.get(request_id)
        start = max(self._emit_cursor(request), earlier[-1].end if earlier else 0)
        key = self._queue_gather(request, start, end)
        if key is None:
            return
        snapshot = self._preempted[request_id] = self._arriving[key] = _Snapshot(key, start, end)
        self._snapshots.setdefault(request_id, []).append(snapshot)

    def _cut_snapshot(self, request) -> None:
        """The request resumes (or finishes) with the tokens it holds now: keep the rows they were sampled from.

        Called once its in-flight output is delivered or dropped. Later rows (rejected drafts, dropped output) and
        rows of a request that kept no sampled token yet are recomputed.
        """
        snapshot = self._preempted.pop(request.request_id)
        kept = request.num_tokens - 1 if request.num_output_tokens else snapshot.start
        snapshot.end = max(snapshot.start, min(snapshot.end, kept))

    def _emit_cursor(self, request) -> int:
        cursor = self._streamed.get(request.request_id, -1)
        return emit_start(request) if cursor < 0 else cursor

    def _rows(self, request, start: int, snapshots) -> tuple[list, int | None]:
        """Rows ``[start, num_tokens - 1)``: slices of the request's snapshots, then a gather of the rest."""
        end = request.num_tokens - 1
        parts = []
        fresh_start = start
        for snapshot in snapshots:
            lo, hi = max(start, snapshot.start), min(end, snapshot.end)
            if lo < hi:
                parts.append((snapshot, lo - snapshot.start, hi - snapshot.start))
            fresh_start = max(fresh_start, snapshot.end)
        return parts, self._queue_gather(request, fresh_start, end)

    # gathers and held outputs -------------------------------------------------------------------------------------
    def _queue_gather(self, request, start: int, end: int) -> int | None:
        if end <= start:
            return None
        request_id = request.request_id
        block_ids = self.kv_cache_manager.get_block_ids(request_id)[self.group]
        num_blocks = (end - 1) // self.block_size + 1
        if len(block_ids) < num_blocks:
            _report_missing_routes(request_id, f"{len(block_ids)} KV blocks hold no rows [{start}, {end})")
            return None
        key = self._next_key
        self._next_key += 1
        self._to_gather.append((key, np.asarray(block_ids[:num_blocks], dtype=np.int64), start, end))
        return key

    def add_request(self, request) -> None:
        if request.sampling_params is not None and request.sampling_params.stop:
            self._streamed[request.request_id] = -1

    def _hold(self, request_id: str, parts: list, key: int | None, client: int, output, logprobs, keep: list) -> None:
        """Hold ``output`` and its logprobs until its rows arrive (``parts`` of snapshots, then gather ``key``'s),
        behind earlier held outputs of the same request."""
        waits = [snapshot.key for snapshot, _, _ in parts if snapshot.rows is None]
        wait = max(waits + ([] if key is None else [key]), default=None)
        last = self._last_held.get(request_id)
        if last is not None and (wait is None or wait <= last):
            self.held[last].append((client, output, logprobs, parts, key))
        elif wait is None:
            output.routed_experts = _join(parts, None)
            keep.append((output, logprobs))
        else:
            self.held.setdefault(wait, []).append((client, output, logprobs, parts, key))
            self._last_held[request_id] = wait

    def _stream(self, output, logprobs, client: int, keep: list) -> None:
        """Queue the rows up to a streamed request's last token, and hold its output until they arrive."""
        request_id = output.request_id
        request = self.requests[request_id]
        cursor = self._emit_cursor(request)
        parts, key = self._rows(request, cursor, self._snapshots.get(request_id, ()))
        self._streamed[request_id] = request.num_tokens - 1 if parts or key is not None else cursor
        self._hold(request_id, parts, key, client, output, logprobs, keep)

    def postprocess(self, engine_core_outputs, model_runner_output):
        """After update_from_output: hold outputs until their rows arrive, release those whose rows did.

        vLLM sends a step's logprobs next to its outputs, addressed by output index, so they are split up and packed
        again for the outputs each client gets."""
        from vllm.v1.engine import EngineCoreOutputs

        # Client -> its (output, logprobs) pairs, for the clients whose outputs change.
        changed: dict[int, list] = {}

        def split(eco) -> list:
            packed = eco.packed_logprobs
            return [(out, None if packed is None else packed.slice_request(i)) for i, out in enumerate(eco.outputs)]

        if self._finishing or self._streamed:
            for client, eco in engine_core_outputs.items():
                keep = []
                for out, logprobs in split(eco):
                    request_id = out.request_id
                    if out.finish_reason is not None and request_id in self._finishing:
                        out.routed_experts = None
                        parts, key = self._finishing.pop(request_id)
                        self._hold(request_id, parts, key, client, out, logprobs, keep)
                    elif out.finish_reason is None and request_id in self._streamed:
                        out.routed_experts = None
                        self._stream(out, logprobs, client, keep)
                    else:
                        keep.append((out, logprobs))
                if len(keep) != len(eco.outputs):
                    changed[client] = keep
        rows = getattr(model_runner_output, "aux_output_connector_output", None) if model_runner_output else None
        if rows:
            for key in [k for k in self._arriving if k in rows]:
                self._arriving.pop(key).rows = rows[key].rows.copy()  # kept past this step
            for key in sorted(k for k in self.held if k in rows):
                for client, out, logprobs, parts, fresh in self.held.pop(key):
                    if parts or fresh is not None:
                        out.routed_experts = _join(parts, None if fresh is None else rows[fresh].rows)
                    if self._last_held.get(out.request_id) == key:
                        del self._last_held[out.request_id]
                    if client not in engine_core_outputs:
                        engine_core_outputs[client] = EngineCoreOutputs(outputs=[])
                    if client not in changed:
                        changed[client] = split(engine_core_outputs[client])
                    changed[client].append((out, logprobs))
        for client, outputs in changed.items():
            eco = engine_core_outputs[client]
            eco.outputs = [out for out, _ in outputs]
            eco.packed_logprobs = pack_logprobs([logprobs for _, logprobs in outputs])
        return engine_core_outputs

    def pending(self) -> bool:
        return bool(self.held) or bool(self._to_gather)


# ---------------------------------------------------------------------------------------------------- worker side
_write_kernel = None


def _get_write_kernel():
    """routes[slot[t], layer, :] = uint8(topk[t, :]) for t < n: one graph-safe launch per MoE layer."""
    global _write_kernel
    if _write_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["topk_stride", "layer", "n"])
        def _routes_write(
            topk_ptr,
            topk_stride,
            slots_ptr,
            routes_ptr,
            layer,
            n,
            LK: tl.constexpr,
            K: tl.constexpr,
            KP: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            tm = t < n
            slot = tl.load(slots_ptr + t, mask=tm, other=0).to(tl.int64)
            k = tl.arange(0, KP)
            m = tm[:, None] & (k < K)[None, :]
            ids = tl.load(topk_ptr + t[:, None].to(tl.int64) * topk_stride + k[None, :], mask=m, other=0)
            tl.store(routes_ptr + slot[:, None] * LK + layer * K + k[None, :], ids.to(tl.uint8), mask=m)

        _write_kernel = _routes_write
    return _write_kernel


def _launch_write(topk: torch.Tensor, slots: torch.Tensor, routes: torch.Tensor, layer: int) -> None:
    import triton

    n, K = topk.shape
    L = routes.shape[1]
    BLOCK = 64
    _get_write_kernel()[((n + BLOCK - 1) // BLOCK,)](
        topk, topk.stride(0), slots, routes, layer, n, LK=L * K, K=K, KP=triton.next_power_of_2(K), BLOCK=BLOCK
    )


class _PinnedH2D:
    """Small ring of pinned staging buffers: host arrays reach the GPU without a host-blocking copy."""

    def __init__(self, n=8):
        self.bufs = [None] * n
        self.events = [None] * n
        self.i = 0

    def put(self, arr: np.ndarray, device) -> torch.Tensor:
        i = self.i
        self.i = (i + 1) % len(self.bufs)
        if self.events[i] is not None:
            self.events[i].synchronize()  # the copy that used this buffer (normally long done)
        nbytes = arr.nbytes
        b = self.bufs[i]
        if b is None or b.numel() < nbytes:
            b = self.bufs[i] = torch.empty(max(2 * nbytes, 1 << 20), dtype=torch.uint8, pin_memory=True)
        src = torch.from_numpy(np.ascontiguousarray(arr))
        pb = b[:nbytes].view(src.dtype).view(src.shape)
        pb.copy_(src)
        out = pb.to(device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.events[i] = ev
        return out


class RoutesKVCapturer:
    def __init__(self, vllm_config):
        from vllm.model_executor.layers.fused_moe import routed_experts_capturer as rec

        num_layers, num_experts, k = rec._get_routed_experts_shape(vllm_config)
        if num_experts > 256:
            raise ValueError(f"routed_experts_in_kv_cache stores uint8 expert ids; the model has {num_experts} experts")
        self.shape_per_token = (num_layers, k)
        self.output_dtype_name = "uint8"
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        # vLLM's row restorer (DP / SP layouts); its Python only runs eagerly or at graph capture.
        self.restore_rows = rec.RoutedExpertsCapturer._restore_local_topk_ids.__get__(self)
        self.routes: torch.Tensor | None = None
        self.safe_slots: torch.Tensor | None = None

    def capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if self.routes is None:  # profiling, before the KV cache exists
            return
        from vllm.forward_context import get_forward_context

        local = self.restore_rows(topk_ids, get_forward_context())
        if local.shape[0] == 0:
            return
        assert local.stride(1) == 1
        _launch_write(local, self.safe_slots, self.routes, layer_id)


class RoutesKVPending:
    """One step's gathered rows, copied to the host on the output copy stream."""

    def __init__(self, keys, offsets, rows_gpu):
        self.keys, self.offsets, self.rows_gpu = keys, offsets, rows_gpu
        self.rows_cpu = None

    def enqueue_cpu_copy(self, num_sampled, num_rejected):
        self.rows_cpu = self.rows_gpu.to("cpu", non_blocking=True)

    def take_dropped_objects(self):
        return None

    def _pack(self, rows: np.ndarray):
        from prime_rl.inference.vllm.routed_experts import PackedAuxOutputs

        index = {key: i for i, key in enumerate(self.keys)}
        return PackedAuxOutputs(index, self.offsets[:-1].copy(), self.offsets, rows)

    def process_output(self):
        return self._pack(self.rows_cpu.numpy())

    def sync_output(self):
        return self._pack(self.rows_gpu.cpu().numpy())


class RoutesKVWorkerConnector:
    def __init__(self, *, vllm_config, model):
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import bind_routed_experts_capturer

        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size > 1 or parallel.use_ubatching:
            raise ValueError("routed_experts_in_kv_cache does not support pipeline parallelism or micro-batching")
        if parallel.decode_context_parallel_size > 1 or parallel.prefill_context_parallel_size > 1:
            raise ValueError("routed_experts_in_kv_cache does not support context parallelism")
        self.vllm_config = vllm_config
        self.capturer = RoutesKVCapturer(vllm_config)
        bind_routed_experts_capturer(model, self.capturer)
        self.group = None
        self.block_size = None
        self.sink = None
        self.slots = None  # [1, max_tokens] int64 view of safe_slots, PAD -> sink
        self.enabled1 = None
        self.stash: RoutesKVPending | None = None
        self.h2d = _PinnedH2D()

    def initialize_output_storage(self, kv_cache_config):
        g = routes_group(kv_cache_config)
        block_size = kv_cache_config.kv_cache_groups[g].block_size
        self.group, self.block_size = g, block_size
        n_slots = kv_cache_config.num_blocks * block_size
        L, K = self.capturer.shape_per_token
        dev = torch.device("cuda", torch.cuda.current_device())
        if self.capturer.routes is None or self.capturer.routes.shape[0] != n_slots + 1:
            self.capturer.routes = torch.zeros((n_slots + 1, L, K), dtype=torch.uint8, device=dev)
        self.sink = n_slots
        max_tokens = max(1 << 17, self.vllm_config.scheduler_config.max_num_batched_tokens)
        if self.capturer.safe_slots is None:
            # long enough for any step (slot kernel output length <= runner max tokens)
            self.capturer.safe_slots = torch.full((max_tokens,), n_slots, dtype=torch.int64, device=dev)
        else:
            self.capturer.safe_slots.fill_(n_slots)
        # compile the capture kernel now (int16, int32 and int64 top-k ids), not inside a graph capture
        for dt in (torch.int16, torch.int32, torch.int64):
            _launch_write(torch.zeros((1, K), dtype=dt, device=dev), self.capturer.safe_slots, self.capturer.routes, 0)
        torch.cuda.synchronize()
        nbytes = self.capturer.routes.numel()
        if self.vllm_config.cache_config.enable_extensible_kv_cache:
            placement = (
                "allocated before the extensible KV cache is committed: the KV cache shrinks by this much unless "
                "gpu_memory_utilization is raised by as much"
            )
        else:
            placement = "allocated after the KV cache, on top of gpu_memory_utilization: this much must be free"
        _logger().info(
            "routes in KV cache: KV cache group %d (block size %d), routes table %s = %.2f GiB (%d B per token), %s",
            g,
            block_size,
            tuple(self.capturer.routes.shape),
            nbytes / 2**30,
            L * K,
            placement,
        )

    def _ensure_slot_buffers(self, runner):
        if self.slots is None:
            n = runner.block_tables.slot_mappings.shape[1]
            dev = runner.block_tables.slot_mappings.device
            if n > self.capturer.safe_slots.shape[0]:
                raise ValueError(f"routes slot buffer holds {self.capturer.safe_slots.shape[0]} tokens, a step {n}")
            self.slots = self.capturer.safe_slots[:n].view(1, n)  # the slot kernel writes here directly
            self.enabled1 = torch.ones(1, dtype=torch.bool, device=dev)

    def compute_slots(self, runner, input_batch):
        """After prepare_attn: this step's routes slots (vLLM's slot kernel on the routes group only)."""
        from vllm.v1.worker.gpu.block_table import _compute_slot_mappings_kernel

        self._ensure_slot_buffers(runner)
        bt = runner.block_tables
        g = self.group
        num_reqs = input_batch.idx_mapping.shape[0]
        _compute_slot_mappings_kernel[(1, num_reqs + 1)](
            self.slots.shape[1],
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            bt.block_table_ptrs[g : g + 1],
            bt.block_table_strides[g : g + 1],
            bt.block_sizes_tensor[g : g + 1],
            self.enabled1,
            bt.dcp_sharded[g : g + 1],
            self.slots,
            self.slots.stride(0),
            bt.cp_rank,
            CP_SIZE=bt.cp_size,
            CP_INTERLEAVE=bt.cp_interleave,
            PAD_ID=self.sink,
            TRITON_BLOCK_SIZE=1024,
        )

    def dummy_slots(self, runner):
        self._ensure_slot_buffers(runner)
        self.capturer.safe_slots.fill_(self.sink)

    def begin_step(self, metadata):
        if isinstance(metadata, RoutesKVMeta) and metadata.gathers and self.capturer.routes is not None:
            self._gather(metadata)

    def _gather(self, metadata):
        index, offsets = gather_slot_index(metadata.gathers, self.block_size)
        index_gpu = self.h2d.put(index.astype(np.int32), self.capturer.routes.device)
        rows = self.capturer.routes.index_select(0, index_gpu)
        if self.stash is not None:
            _logger().warning("routes in KV cache: unconsumed gather")
        self.stash = RoutesKVPending([key for key, *_ in metadata.gathers], offsets, rows)

    def prepare_output(self, input_batch):
        p, self.stash = self.stash, None
        return p

    def take_stash_sync(self):
        p, self.stash = self.stash, None
        return None if p is None else p.sync_output()

    def close(self):
        self.stash = None


# ------------------------------------------------------------------------------------------------------- patching
def _require(owner, *names: str) -> None:
    """Fail loudly when a hook target is missing: a silent no-op would serve vLLM's per-step routed experts."""
    missing = [name for name in names if not hasattr(owner, name)]
    if missing:
        raise RuntimeError(f"routed_experts_in_kv_cache: {getattr(owner, '__name__', owner)} has no {missing}")


def patch_model_runner():
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu import block_table
    from vllm.v1.worker.gpu import model_runner as mod

    _require(routed_experts_capturer, "_get_routed_experts_shape", "bind_routed_experts_capturer")
    _require(routed_experts_capturer.RoutedExpertsCapturer, "_restore_local_topk_ids")
    _require(block_table, "_compute_slot_mappings_kernel")
    _require(mod, "get_aux_output_connector", "GPUModelRunner")
    R = mod.GPUModelRunner
    _require(R, "prepare_attn", "prepare_dummy_attn", "execute_model")
    if getattr(R.execute_model, "_prime_rl_routes_in_kv", False):
        return

    mod.get_aux_output_connector = lambda model, vllm_config: RoutesKVWorkerConnector(
        model=model, vllm_config=vllm_config
    )
    o_prepare_attn, o_dummy, o_exec = R.prepare_attn, R.prepare_dummy_attn, R.execute_model

    def prepare_attn(self, input_batch):
        out = o_prepare_attn(self, input_batch)
        c = self.aux_output_connector
        if isinstance(c, RoutesKVWorkerConnector) and c.group is not None:
            c.compute_slots(self, input_batch)
        return out

    def prepare_dummy_attn(self, input_batch, *a, **k):
        out = o_dummy(self, input_batch, *a, **k)
        c = self.aux_output_connector
        if isinstance(c, RoutesKVWorkerConnector) and c.group is not None:
            c.dummy_slots(self)
        return out

    def execute_model(self, scheduler_output, *a, **k):
        c = self.aux_output_connector
        out = o_exec(self, scheduler_output, *a, **k)
        if isinstance(c, RoutesKVWorkerConnector) and c.stash is not None and isinstance(out, ModelRunnerOutput):
            # No forward this step (early return): deliver the gathered rows synchronously.
            out = copy.copy(out)
            out.aux_output_connector_output = c.take_stash_sync()
        return out

    execute_model._prime_rl_routes_in_kv = True
    R.prepare_attn, R.prepare_dummy_attn, R.execute_model = prepare_attn, prepare_dummy_attn, execute_model


def patch_scheduler():
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.core.sched import scheduler as mod

    _require(kv_cache_coordinator.KVCacheCoordinator, "enable_partial_hash_hits")
    S = mod.Scheduler
    _require(S, "__init__", "update_from_output", "has_finished_requests", "add_request")
    if getattr(S.update_from_output, "_prime_rl_routes_in_kv", False):
        return
    o_init, o_ufo, o_hfr, o_add = S.__init__, S.update_from_output, S.has_finished_requests, S.add_request

    def __init__(self, *a, **k):
        o_init(self, *a, **k)
        if self.aux_output_connector is not None:
            self.aux_output_connector = RoutesKVSchedulerConnector(
                self.kv_cache_manager, self.requests, self.connector, self.block_size
            )

    def add_request(self, request):
        o_add(self, request)
        c = self.aux_output_connector
        if isinstance(c, RoutesKVSchedulerConnector):
            c.add_request(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        eco = o_ufo(self, scheduler_output, model_runner_output)
        c = self.aux_output_connector
        if isinstance(c, RoutesKVSchedulerConnector):
            eco = c.postprocess(eco, model_runner_output)
        return eco

    def has_finished_requests(self):
        c = self.aux_output_connector
        # Held final outputs wait for their gather in a later step.
        return o_hfr(self) or (isinstance(c, RoutesKVSchedulerConnector) and c.pending())

    update_from_output._prime_rl_routes_in_kv = True
    S.__init__, S.update_from_output, S.has_finished_requests = __init__, update_from_output, has_finished_requests
    S.add_request = add_request


def monkey_patch_routed_experts_in_kv_cache():
    """Store routed experts per KV-cache slot and return them once per request (see the module docstring)."""
    patch_model_runner()
    patch_scheduler()
    _logger().info("Routed experts are stored with the KV cache (routed_experts_in_kv_cache).")
