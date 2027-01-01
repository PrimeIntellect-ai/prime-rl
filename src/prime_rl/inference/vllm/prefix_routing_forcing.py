"""Token-level prefix routing-replay forcing for multi-turn MoE RL in vLLM."""

from __future__ import annotations

import base64
import os
from collections import OrderedDict
from functools import wraps
from typing import Any

import numpy as np
import torch

ENV_VAR = "PRIME_ENFORCE_PREFIX_ROUTING"
DEFAULT_STORE_BYTES = 1_500_000_000  # 1.5 GiB / rank

KEY_DATA = "prl_forced_routes"
KEY_N = "prl_forced_routes_n"
KEY_START = "prl_forced_routes_start"
KEY_SID = "prl_forced_routes_sid"
KEY_BASE_HASH = "prl_forced_routes_base_hash"
KEY_HASH = "prl_forced_routes_hash"
KEY_DTYPE = "prl_forced_routes_dtype"


def prefix_routing_forcing_enabled() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.prime_rl.prefix_routing_forcing")


class _SessionBuf:
    """Amortized O(1) append-only contiguous route buffer with prefix-lineage hashes."""

    __slots__ = ("buf", "length", "hashes")

    def __init__(self, initial: np.ndarray, prefix_hash: str | None = None) -> None:
        self.length = initial.shape[0]
        self.buf = np.empty((max(2048, self.length), *initial.shape[1:]), dtype=initial.dtype)
        self.buf[: self.length] = initial
        self.hashes: dict[int, str] = {}
        if prefix_hash is not None:
            self.hashes[self.length] = prefix_hash

    def matches_base(self, start: int, base_hash: str | None) -> bool:
        if start == 0:
            return True
        if start > self.length:
            return False
        if base_hash is None:
            return True
        return self.hashes.get(start) == base_hash

    def write(self, start: int, delta: np.ndarray, prefix_hash: str | None = None) -> int:
        end, old_bytes = start + delta.shape[0], self.buf.nbytes
        if end > self.buf.shape[0]:
            grown = np.empty((max(end, self.buf.shape[0] * 2), *self.buf.shape[1:]), dtype=self.buf.dtype)
            grown[: min(start, self.length)] = self.buf[: min(start, self.length)]
            self.buf = grown
        self.buf[start:end] = delta
        self.length = end
        self.hashes = {off: h for off, h in self.hashes.items() if off <= start}
        if prefix_hash is not None:
            self.hashes[end] = prefix_hash
        return self.buf.nbytes - old_bytes


class PrefixRoutingForcingController:
    """Per-session LRU E1 store + double-buffered int16 async CUDA-graph-safe GPU buffer."""

    def __init__(self, num_layers: int, top_k: int, max_tokens: int, device: torch.device) -> None:
        self.num_layers, self.top_k, self.max_tokens = num_layers, top_k, max_tokens
        self.max_store_bytes = int(os.environ.get("PRIME_PREFIX_ROUTING_STORE_BYTES", str(DEFAULT_STORE_BYTES)))
        is_cuda = device.type == "cuda"
        shape = (num_layers, max_tokens, top_k)
        self.gpu_buf = torch.full(shape, -1, dtype=torch.int16, device=device)
        self.host_bufs = [torch.full(shape, -1, dtype=torch.int16, pin_memory=is_cuda) for _ in range(2)]
        self.host_nps = [b.numpy() for b in self.host_bufs]
        self.slot_events = [torch.cuda.Event() if is_cuda else None for _ in range(2)]
        self.slot_used = [False, False]
        self._slot = 0
        self._gpu_dirty_len = 0
        self._sessions: OrderedDict[str, _SessionBuf] = OrderedDict()
        self._store_bytes = 0
        self.req_routes: dict[str, tuple[int, np.ndarray]] = {}

    def _evict(self, keep_sid: str) -> None:
        while self._store_bytes > self.max_store_bytes and len(self._sessions) > 1:
            old_sid, old_rec = self._sessions.popitem(last=False)
            if old_sid == keep_sid:
                self._sessions[old_sid] = old_rec
                break
            self._store_bytes -= old_rec.buf.nbytes

    def add_request(self, req_id: str, sampling_params: Any) -> None:
        extra = getattr(sampling_params, "extra_args", None)
        b64 = extra.pop(KEY_DATA, None) if extra else None
        n_delta = int(extra.get(KEY_N, 0) or 0) if extra else 0
        if not b64 or n_delta <= 0:
            self.req_routes.pop(req_id, None)
            return
        dtype = np.dtype(extra.get(KEY_DTYPE, "uint8"))
        raw = base64.b64decode(b64)
        if len(raw) != n_delta * self.num_layers * self.top_k * dtype.itemsize:
            self.req_routes.pop(req_id, None)
            return
        delta = np.frombuffer(raw, dtype=dtype).reshape(n_delta, self.num_layers, self.top_k)
        start, sid = int(extra.get(KEY_START, 0) or 0), extra.get(KEY_SID)
        base_hash, cur_hash = extra.get(KEY_BASE_HASH), extra.get(KEY_HASH)

        if sid:
            rec = self._sessions.get(sid)
            if start == 0:
                if rec is not None:
                    self._store_bytes -= rec.buf.nbytes
                rec = _SessionBuf(delta, prefix_hash=cur_hash)
                self._sessions[sid] = rec
                self._sessions.move_to_end(sid)
                self._store_bytes += rec.buf.nbytes
                self._evict(sid)
                self.req_routes[req_id] = (0, rec.buf[: rec.length])
                return
            if rec is not None and rec.buf.dtype == delta.dtype and rec.matches_base(start, base_hash):
                # Copy-on-write if another in-flight request still views rec.buf (concurrent branching).
                if any(a.base is rec.buf for _, a in self.req_routes.values()):
                    self._store_bytes -= rec.buf.nbytes
                    copied = _SessionBuf(rec.buf[: rec.length].copy())
                    copied.hashes = dict(rec.hashes)
                    rec = copied
                    self._sessions[sid] = rec
                    self._store_bytes += rec.buf.nbytes
                self._store_bytes += rec.write(start, delta, prefix_hash=cur_hash)
                self._sessions.move_to_end(sid)
                self._evict(sid)
                self.req_routes[req_id] = (0, rec.buf[: rec.length])
                return
        self.req_routes[req_id] = (start, delta)

    def remove_request(self, req_id: str) -> None:
        self.req_routes.pop(req_id, None)

    def prepare_step(self, input_batch: Any) -> None:
        fill_n = min(
            max(int(input_batch.num_tokens), int(getattr(input_batch, "num_tokens_after_padding", 0))), self.max_tokens
        )
        if fill_n <= 0:
            return
        if not getattr(input_batch, "has_prefill", True):
            if self._gpu_dirty_len > 0:
                self.gpu_buf[:, : self._gpu_dirty_len, :].fill_(-1)
                self._gpu_dirty_len = 0
            return

        slices: list[tuple[int, int, np.ndarray]] = []
        max_end = 0
        for i in range(int(input_batch.num_reqs)):
            if not input_batch.is_prefilling_np[i]:
                continue
            entry = self.req_routes.get(input_batch.req_ids[i])
            if entry is None:
                continue
            q_start, q_len = int(input_batch.query_start_loc_np[i]), int(input_batch.num_scheduled_tokens[i])
            pos_start, (base_off, arr) = int(input_batch.num_computed_tokens_np[i]), entry
            ov_start, ov_end = max(pos_start, base_off), min(pos_start + q_len, base_off + arr.shape[0])
            dst = q_start + (ov_start - pos_start)
            ov = min(ov_end - ov_start, self.max_tokens - dst)
            if ov > 0:
                slices.append((dst, ov, arr[ov_start - base_off : ov_start - base_off + ov]))
                max_end = max(max_end, dst + ov)

        if slices:
            slot = self._slot
            self._slot ^= 1
            if self.slot_used[slot] and self.slot_events[slot] is not None:
                self.slot_events[slot].synchronize()
            copy_n = min(max(max_end, self._gpu_dirty_len, fill_n), self.max_tokens)
            h_np = self.host_nps[slot]
            h_np[:, :copy_n, :] = -1
            for dst, ov, src in slices:
                h_np[:, dst : dst + ov, :] = src.transpose(1, 0, 2)
            self.gpu_buf[:, :copy_n, :].copy_(self.host_bufs[slot][:, :copy_n, :], non_blocking=True)
            if self.slot_events[slot] is not None:
                self.slot_events[slot].record()
            self.slot_used[slot], self._gpu_dirty_len = True, max_end
        elif self._gpu_dirty_len > 0:
            self.gpu_buf[:, : self._gpu_dirty_len, :].fill_(-1)
            self._gpu_dirty_len = 0


_CONTROLLER: PrefixRoutingForcingController | None = None


def _slice_forcing_rows(
    f_buf: torch.Tensor,
    off: int,
    n: int,
    *,
    num_local_tokens: int,
    tp_rank: int,
    tp_size: int,
    has_dp_metadata: bool,
) -> torch.Tensor | None:
    """Return the [n, K] slice of f_buf aligned with this rank's router tokens (handling TP/SP shards)."""
    if n == num_local_tokens:
        if off + n <= f_buf.shape[0]:
            return f_buf[off : off + n]
        return None
    shard_n = (num_local_tokens + tp_size - 1) // tp_size
    if tp_size > 1 and n == shard_n:
        tp_start = tp_rank * shard_n
        valid = max(0, min(n, num_local_tokens - tp_start))
        if valid == 0:
            return None
        start = off + tp_start
        if start + valid > f_buf.shape[0]:
            return None
        if valid == n:
            return f_buf[start : start + n]
        out = torch.full((n, f_buf.shape[1]), -1, dtype=f_buf.dtype, device=f_buf.device)
        out[:valid] = f_buf[start : start + valid]
        return out
    if not has_dp_metadata and n == shard_n * tp_size and off + num_local_tokens <= f_buf.shape[0]:
        out = torch.full((n, f_buf.shape[1]), -1, dtype=f_buf.dtype, device=f_buf.device)
        out[:num_local_tokens] = f_buf[off : off + num_local_tokens]
        return out
    return None


def _recompute_weights(
    router: Any, router_logits: torch.Tensor, forced_ids: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    logits = router_logits.float()
    scores = (
        torch.sigmoid(logits)
        if getattr(router, "scoring_func", "softmax") == "sigmoid"
        else torch.softmax(logits, dim=-1)
    )
    fw = scores.gather(dim=-1, index=forced_ids.long())
    if getattr(router, "renormalize", False):
        fw = fw / fw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = getattr(router, "routed_scaling_factor", None)
    return (fw * float(scale) if scale is not None and scale != 1.0 else fw).to(dtype)


def patch_prefix_routing_forcing() -> None:
    """Install token-level prefix routing forcing patches on vLLM worker processes."""
    from vllm.distributed.aux_output_connector import worker as worker_mod
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer as rec_mod
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

    if getattr(BaseRouter._select_experts, "_prime_rl_prefix_routing_patched", False):
        return

    orig_bind = rec_mod.bind_routed_experts_capturer

    def _tag_capture_fn(fn: Any, layer_id: int) -> Any:
        # Tag each visit's capture_fn with its exact layer_id so looped models (e.g. Inkling2Loop)
        # that reuse one BaseRouter across multiple visits index the right forcing row per visit.
        def wrapped_capture(topk_ids):
            return fn(topk_ids)

        wrapped_capture._prime_rl_forcing_layer_id = layer_id
        return wrapped_capture

    @wraps(orig_bind)
    def patched_bind(model: torch.nn.Module, capturer: rec_mod.RoutedExpertsCapturer) -> None:
        global _CONTROLLER
        orig_bind(model, capturer)
        dev_buf = getattr(capturer, "device_buffer", None)
        if dev_buf is None:
            raise RuntimeError(
                "enforce_prefix_routing requires vLLM's RoutedExpertsCapturer (incompatible with routed_experts_in_kv_cache)."
            )
        max_tokens, num_layers, top_k = dev_buf.shape
        _CONTROLLER = PrefixRoutingForcingController(num_layers, top_k, max_tokens, dev_buf.device)
        _CONTROLLER.dp_rank = int(getattr(capturer, "dp_rank", 0))
        _CONTROLLER.tp_size = int(getattr(capturer, "tp_size", 1))
        _CONTROLLER.tp_rank = get_tp_group().rank_in_group if _CONTROLLER.tp_size > 1 else 0
        capture_source_cls = getattr(rec_mod, "RoutedExpertsCaptureSource", ())
        for m in model.modules():
            if isinstance(m, MoERunner) and isinstance(getattr(m, "router", None), BaseRouter):
                m.router._prime_rl_forcing_enabled = True
                if m.router.capture_fn is not None:
                    m.router.capture_fn = _tag_capture_fn(m.router.capture_fn, m.layer_id)
            elif (
                capture_source_cls and isinstance(m, capture_source_cls) and getattr(m, "capture_fn", None) is not None
            ):
                m.capture_fn = _tag_capture_fn(m.capture_fn, m.layer_id)

    rec_mod.bind_routed_experts_capturer = worker_mod.bind_routed_experts_capturer = patched_bind

    orig_add = mr_mod.GPUModelRunner.add_requests

    @wraps(orig_add)
    def patched_add(self, scheduler_output):
        res = orig_add(self, scheduler_output)
        if _CONTROLLER is not None:
            for req in scheduler_output.scheduled_new_reqs:
                _CONTROLLER.add_request(req.req_id, req.sampling_params)
        return res

    mr_mod.GPUModelRunner.add_requests = patched_add

    orig_rem = mr_mod.GPUModelRunner._remove_request

    @wraps(orig_rem)
    def patched_rem(self, req_id: str) -> bool:
        if _CONTROLLER is not None:
            _CONTROLLER.remove_request(req_id)
        return orig_rem(self, req_id)

    mr_mod.GPUModelRunner._remove_request = patched_rem

    orig_init = mr_mod.GPUModelRunner.__init__

    @wraps(orig_init)
    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        orig_rec = self.step_timing.record_batch

        @wraps(orig_rec)
        def wrapped_rec(input_batch, is_full_cg):
            if _CONTROLLER is not None:
                _CONTROLLER.prepare_step(input_batch)
            return orig_rec(input_batch, is_full_cg)

        self.step_timing.record_batch = wrapped_rec

    mr_mod.GPUModelRunner.__init__ = patched_init

    orig_select = BaseRouter._select_experts

    @wraps(orig_select)
    def patched_select(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        layer_id = getattr(self.capture_fn, "_prime_rl_forcing_layer_id", None)
        if not getattr(self, "_prime_rl_forcing_enabled", False) or _CONTROLLER is None or layer_id is None:
            return orig_select(
                self, hidden_states, router_logits, topk_indices_dtype=topk_indices_dtype, input_ids=input_ids
            )
        self._validate_eplb_state()
        topk_weights, topk_ids = self._compute_routing(
            hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
        )
        if torch.cuda.is_current_stream_capturing() or _CONTROLLER._gpu_dirty_len > 0:
            ctx = get_forward_context()
            dp_meta = ctx.dp_metadata
            if dp_meta is not None:
                num_local = int(dp_meta.num_tokens_across_dp_cpu[_CONTROLLER.dp_rank].item())
            elif ctx.batch_descriptor is not None:
                num_local = int(ctx.batch_descriptor.num_tokens)
            else:
                num_local = topk_ids.shape[0]
            f_ids = _slice_forcing_rows(
                _CONTROLLER.gpu_buf[layer_id],
                dbo_current_ubatch_token_offset(),
                topk_ids.shape[0],
                num_local_tokens=num_local,
                tp_rank=getattr(_CONTROLLER, "tp_rank", 0),
                tp_size=getattr(_CONTROLLER, "tp_size", 1),
                has_dp_metadata=dp_meta is not None,
            )
            if f_ids is not None:
                mask, safe_ids = f_ids[:, :1] >= 0, f_ids.clamp_min(0)
                k_f = f_ids.shape[1]
                fw = _recompute_weights(self, router_logits, safe_ids, topk_weights.dtype)
                if k_f == topk_ids.shape[1]:
                    topk_ids = torch.where(mask, safe_ids.to(topk_ids.dtype), topk_ids)
                    topk_weights = torch.where(mask, fw, topk_weights)
                else:
                    # Preserve trailing fused shared-expert columns when num_fused_shared_experts > 0.
                    topk_ids = torch.cat(
                        [torch.where(mask, safe_ids.to(topk_ids.dtype), topk_ids[:, :k_f]), topk_ids[:, k_f:]], dim=-1
                    )
                    topk_weights = torch.cat(
                        [torch.where(mask, fw, topk_weights[:, :k_f]), topk_weights[:, k_f:]], dim=-1
                    )
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)
        return topk_weights, self._convert_indices_dtype(self._apply_eplb_mapping(topk_ids), topk_indices_dtype)

    patched_select._prime_rl_prefix_routing_patched = True
    BaseRouter._select_experts = patched_select
    _logger().info("Prefix routing forcing enabled (enforce_prefix_routing).")
