import copy
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import TensorMeta
from torch.optim import AdamW, Optimizer

from prime_rl.trainer.optim.base import OffloadOptimizer
from prime_rl.trainer.optim.subset_step import (
    DEFAULT_CHUNK_BYTES,
    align_up,
    expected_state_specs,
    pack_units,
    shard_numel,
    subset_step_for,
)
from prime_rl.trainer.utils import empty_pinned


def _local_tensor(tensor: Tensor) -> Tensor:
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _wrap_like_param(param: Tensor, local: Tensor) -> Tensor:
    """Wrap ``local`` as a DTensor sharing ``param``'s placement spec (with ``local.dtype``) if ``param`` is a
    DTensor, otherwise return ``local`` directly."""
    if not isinstance(param, DTensor):
        return local
    spec = copy.copy(param._spec)
    if spec.tensor_meta is not None and spec.tensor_meta.dtype != local.dtype:
        spec.tensor_meta = TensorMeta(spec.tensor_meta.shape, spec.tensor_meta.stride, local.dtype)
    return DTensor(local, spec, requires_grad=False)


def _set_state_local(state: dict, param: Tensor, key: str, local: Tensor) -> None:
    existing = state.get(key)
    if isinstance(existing, DTensor) and existing.dtype == local.dtype:
        existing._local_tensor = local
    else:
        state[key] = _wrap_like_param(param, local)


@dataclass
class _StateEntry:
    param: Tensor
    key: str
    dtype: torch.dtype
    offset: int
    numel: int
    shape: torch.Size


@dataclass
class _ChunkSlab:
    entries: list[_StateEntry]
    cpu_slabs: dict[torch.dtype, Tensor]
    cpu_views: list[Tensor]


class CPUOffloadOptimizer(OffloadOptimizer):
    """Wraps an optimizer to keep states on CPU, streaming bounded chunks through a double-buffered 3-stream GPU
    pipeline during ``step()``.

    - Peak extra GPU HBM during ``step()`` is bounded by 2 chunk ring slots (default ~256 MiB total) instead of an
      entire param group, and drops to 0 bytes during forward/backward.
    - Each chunk's state tensors are packed into contiguous pinned CPU slabs per dtype, turning per-parameter copies
      into 1 coalesced ``cudaMemcpyAsync`` H2D and 1 D2H per (chunk, dtype).
    - H2D of chunk ``k+1``, GPU compute of chunk ``k``, and D2H of chunk ``k-1`` overlap in full duplex, and the
      final chunk's D2H overlaps asynchronously with the next forward pass.
    - Bitwise identical to un-offloaded training for Muon, Dimuon, Sinkhorn, AdamW (fused and unfused), and SignSGD.
    """

    def __init__(self, optimizer: Optimizer, pin_memory: bool = True, chunk_bytes: int = DEFAULT_CHUNK_BYTES):
        self.optimizer = optimizer
        self.pin_memory = pin_memory
        self.chunk_bytes = chunk_bytes
        self._initialized = False
        self._chunk_slabs: dict[tuple[tuple[int, str, torch.dtype], ...], _ChunkSlab] = {}
        self._slab_views: dict[tuple[int, str], Tensor] = {}
        self._cpu_buffers: dict[tuple[Tensor, str], Tensor] = {}
        self._h2d_stream: torch.cuda.Stream | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._pending_d2h: list[torch.cuda.Event] = []
        self._is_adamw = isinstance(optimizer, AdamW)

    def _group_by_param_id(self) -> dict[int, dict]:
        return {id(param): group for group in self.optimizer.param_groups for param in group["params"]}

    def _alloc_cpu_slab(self, numel: int, dtype: torch.dtype, use_cuda: bool) -> Tensor:
        if self.pin_memory and use_cuda and numel > 0:
            return empty_pinned((numel,), dtype)
        return torch.empty((numel,), dtype=dtype, device="cpu")

    def _wait_pending_d2h(self) -> None:
        if not self._pending_d2h:
            return
        for event in self._pending_d2h:
            event.synchronize()
        self._pending_d2h.clear()

    def _ensure_streams(self) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream()
            self._d2h_stream = torch.cuda.Stream()
        assert self._d2h_stream is not None
        return self._h2d_stream, self._d2h_stream

    def _prepare_chunk_slab(
        self,
        chunk: list[Tensor],
        group_by_pid: dict[int, dict],
        use_cuda: bool,
    ) -> tuple[_ChunkSlab, bool]:
        """Return the chunk's contiguous pinned CPU slabs and whether existing state needs H2D copy (False on step 1,
        where GPU slots can simply be zero-initialized with zero PCIe H2D traffic)."""
        specs: list[tuple[Tensor, str, torch.dtype]] = []
        for param in chunk:
            group = group_by_pid[id(param)]
            for key, dtype in expected_state_specs(self.optimizer, param, group):
                specs.append((param, key, dtype))

        cache_key = tuple((id(param), key, dtype) for param, key, dtype in specs)
        slab = self._chunk_slabs.get(cache_key)
        if slab is None:
            offsets: dict[torch.dtype, int] = defaultdict(int)
            entries: list[_StateEntry] = []
            for param, key, dtype in specs:
                local = _local_tensor(param)
                alignment = 256 // dtype.itemsize
                offset = align_up(offsets[dtype], alignment)
                entries.append(_StateEntry(param, key, dtype, offset, local.numel(), local.shape))
                offsets[dtype] = offset + local.numel()
            cpu_slabs = {dtype: self._alloc_cpu_slab(numel, dtype, use_cuda) for dtype, numel in offsets.items()}
            cpu_views = [cpu_slabs[e.dtype].narrow(0, e.offset, e.numel).view(e.shape) for e in entries]
            slab = _ChunkSlab(entries, cpu_slabs, cpu_views)
            self._chunk_slabs[cache_key] = slab
            for entry, view in zip(entries, cpu_views):
                self._slab_views[(id(entry.param), entry.key)] = view

        # Determine if every entry already has populated state (and ensure it resides in our pinned CPU slab).
        # If any entry's tensor was replaced externally (e.g. after load_state_dict or a changed chunk layout),
        # wait for any pending D2H and repack it into the slab once.
        has_any_state = False
        has_all_state = bool(slab.entries)
        for entry, cpu_view in zip(slab.entries, slab.cpu_views):
            state = self.optimizer.state.get(entry.param)
            existing = state.get(entry.key) if state is not None else None
            if existing is None:
                has_all_state = False
                continue
            has_any_state = True
            local = _local_tensor(existing)
            if local.data_ptr() != cpu_view.data_ptr() or local.dtype != entry.dtype:
                self._wait_pending_d2h()
                cpu_view.copy_(local)
                _set_state_local(state, entry.param, entry.key, cpu_view)

        if has_any_state and not has_all_state:
            # Mixed initialized/uninitialized entries inside one chunk: zero the missing entries in the CPU slab
            # and H2D the whole slab cleanly.
            self._wait_pending_d2h()
            for entry, cpu_view in zip(slab.entries, slab.cpu_views):
                state = self.optimizer.state[entry.param]
                if entry.key not in state:
                    cpu_view.zero_()
                    _set_state_local(state, entry.param, entry.key, cpu_view)
            return slab, True

        return slab, has_all_state

    def _ensure_adamw_step_counters(self, chunk: list[Tensor], group_by_pid: dict[int, dict]) -> None:
        """Ensure AdamW's scalar ``step`` tensor exists on the device its kernel expects (CUDA for fused, CPU for
        unfused) before pre-populating ``exp_avg``/``exp_avg_sq``."""
        if not self._is_adamw:
            return
        for param in chunk:
            group = group_by_pid[id(param)]
            target_device = _local_tensor(param).device if group.get("fused", False) else torch.device("cpu")
            state = self.optimizer.state[param]
            step_val = state.get("step")
            if step_val is None:
                state["step"] = torch.zeros((), dtype=torch.float32, device=target_device)
            elif isinstance(step_val, Tensor) and step_val.device != target_device:
                state["step"] = step_val.to(device=target_device)

    def _reconcile_adamw_step_devices(self) -> None:
        if not self._is_adamw:
            return
        for group in self.optimizer.param_groups:
            fused = bool(group.get("fused", False))
            for param in group["params"]:
                state = self.optimizer.state.get(param)
                if not state or "step" not in state or not isinstance(state["step"], Tensor):
                    continue
                target_device = _local_tensor(param).device if fused else torch.device("cpu")
                if state["step"].device != target_device:
                    state["step"] = state["step"].to(device=target_device)

    def _bind_chunk_to_slot(self, slab: _ChunkSlab, slot: dict[torch.dtype, Tensor]) -> None:
        for entry in slab.entries:
            view = slot[entry.dtype].narrow(0, entry.offset, entry.numel).view(entry.shape)
            _set_state_local(self.optimizer.state[entry.param], entry.param, entry.key, view)

    def _restore_chunk_to_cpu(self, slab: _ChunkSlab) -> None:
        for entry, cpu_view in zip(slab.entries, slab.cpu_views):
            _set_state_local(self.optimizer.state[entry.param], entry.param, entry.key, cpu_view)

    @staticmethod
    def _free_chunk_grads(chunk: list[Tensor], step) -> None:
        step_grads = getattr(step, "grads", None)
        for param in chunk:
            param.grad = None
            if step_grads is not None:
                step_grads.pop(param, None)

    @torch.no_grad()
    def step(self, closure=None):
        """Step chunks of parameters through a double-buffered 3-stream H2D / compute / D2H pipeline, freeing each
        chunk's gradients as soon as it finishes."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group_by_pid = self._group_by_param_id()
        step = subset_step_for(self.optimizer, chunk_bytes=self.chunk_bytes)

        def _unit_state_bytes(unit: list[Tensor]) -> int:
            total = 0
            for param in unit:
                group = group_by_pid[id(param)]
                sn = shard_numel(param)
                for _, dtype in expected_state_specs(self.optimizer, param, group):
                    total += sn * dtype.itemsize
            return total

        chunks = pack_units(step.units, unit_bytes=_unit_state_bytes, max_bytes=self.chunk_bytes)
        if not chunks:
            self._initialized = True
            return loss

        sample_device = _local_tensor(chunks[0][0]).device
        use_cuda = sample_device.type == "cuda"

        chunk_slabs: list[_ChunkSlab] = []
        chunk_needs_h2d: list[bool] = []
        for chunk in chunks:
            slab, needs_h2d = self._prepare_chunk_slab(chunk, group_by_pid, use_cuda)
            chunk_slabs.append(slab)
            chunk_needs_h2d.append(needs_h2d)

        has_any_state_tensors = any(slab.entries for slab in chunk_slabs)
        if not has_any_state_tensors:
            # Stateless optimizer (e.g. SignSGD): run directly on-device with zero transfers.
            for chunk in chunks:
                step.step_params(chunk)
                self._free_chunk_grads(chunk, step)
            self._initialized = True
            return loss

        if use_cuda:
            self._step_cuda(step, chunks, chunk_slabs, chunk_needs_h2d, group_by_pid, sample_device)
        else:
            self._step_cpu(step, chunks, chunk_slabs, chunk_needs_h2d, group_by_pid)

        self._initialized = True
        return loss

    def _step_cpu(
        self,
        step,
        chunks: list[list[Tensor]],
        chunk_slabs: list[_ChunkSlab],
        chunk_needs_h2d: list[bool],
        group_by_pid: dict[int, dict],
    ) -> None:
        """Synchronous chunked path for CPU tensors (exercises identical chunking, slab views, and state binding)."""
        for chunk, slab, needs_h2d in zip(chunks, chunk_slabs, chunk_needs_h2d):
            self._ensure_adamw_step_counters(chunk, group_by_pid)
            if not needs_h2d:
                for cpu_slab in slab.cpu_slabs.values():
                    cpu_slab.zero_()
            self._restore_chunk_to_cpu(slab)
            step.step_params(chunk)
            self._free_chunk_grads(chunk, step)

    def _step_cuda(
        self,
        step,
        chunks: list[list[Tensor]],
        chunk_slabs: list[_ChunkSlab],
        chunk_needs_h2d: list[bool],
        group_by_pid: dict[int, dict],
        device: torch.device,
    ) -> None:
        h2d_stream, d2h_stream = self._ensure_streams()
        compute_stream = torch.cuda.current_stream(device)

        # Ensure H2D does not read any CPU slab whose previous step's epilogue D2H is still in flight (GPU-side wait,
        # zero host synchronization!).
        for event in self._pending_d2h:
            h2d_stream.wait_event(event)
        self._pending_d2h.clear()

        max_numel: dict[torch.dtype, int] = defaultdict(int)
        for slab in chunk_slabs:
            for dtype, cpu_slab in slab.cpu_slabs.items():
                max_numel[dtype] = max(max_numel[dtype], cpu_slab.numel())

        # Double-buffered GPU ring slots: allocated once for the step and released with record_stream at the end so
        # forward/backward pays 0 bytes of extra HBM.
        gpu_slots = [
            {dtype: torch.empty((numel,), dtype=dtype, device=device) for dtype, numel in max_numel.items()}
            for _ in range(2)
        ]
        h2d_done_by_slot: list[torch.cuda.Event | None] = [None, None]
        compute_done = [torch.cuda.Event(), torch.cuda.Event()]
        d2h_done_by_slot: list[torch.cuda.Event | None] = [None, None]

        h2d_stream.wait_stream(compute_stream)

        def enqueue_h2d(k: int) -> None:
            s = k % 2
            slab = chunk_slabs[k]
            if d2h_done_by_slot[s] is not None:
                h2d_stream.wait_event(d2h_done_by_slot[s])
            h2d_done = torch.cuda.Event()
            with torch.cuda.stream(h2d_stream):
                for dtype, cpu_slab in slab.cpu_slabs.items():
                    if cpu_slab.numel() == 0:
                        continue
                    dst = gpu_slots[s][dtype].narrow(0, 0, cpu_slab.numel())
                    if chunk_needs_h2d[k]:
                        dst.copy_(cpu_slab, non_blocking=True)
                    else:
                        dst.zero_()
                h2d_done.record(h2d_stream)
            h2d_done_by_slot[s] = h2d_done

        num_chunks = len(chunks)
        enqueue_h2d(0)
        for k in range(num_chunks):
            s = k % 2
            cur_h2d_done = h2d_done_by_slot[s]
            assert cur_h2d_done is not None
            if k + 1 < num_chunks:
                enqueue_h2d(k + 1)

            compute_stream.wait_event(cur_h2d_done)
            self._ensure_adamw_step_counters(chunks[k], group_by_pid)
            self._bind_chunk_to_slot(chunk_slabs[k], gpu_slots[s])
            step.step_params(chunks[k])
            # Restore CPU slab views immediately; d2h_stream reads gpu_slots[s] directly.
            self._restore_chunk_to_cpu(chunk_slabs[k])
            self._free_chunk_grads(chunks[k], step)
            compute_done[s].record(compute_stream)

            d2h_done = torch.cuda.Event()
            d2h_stream.wait_event(compute_done[s])
            with torch.cuda.stream(d2h_stream):
                for dtype, cpu_slab in chunk_slabs[k].cpu_slabs.items():
                    if cpu_slab.numel() == 0:
                        continue
                    src = gpu_slots[s][dtype].narrow(0, 0, cpu_slab.numel())
                    cpu_slab.copy_(src, non_blocking=True)
                d2h_done.record(d2h_stream)
            d2h_done_by_slot[s] = d2h_done

        # Let the last chunk(s) finish D2H asynchronously during the next forward pass while allowing PyTorch's
        # caching allocator to reclaim the GPU ring slots as soon as d2h_stream finishes reading them.
        final_event = torch.cuda.Event()
        final_event.record(d2h_stream)
        self._pending_d2h.append(final_event)
        for slot in gpu_slots:
            for buf in slot.values():
                buf.record_stream(d2h_stream)

    def _offload_to_cpu(self, param: Tensor, key: str, src: Tensor) -> Tensor:
        slab_view = self._slab_views.get((id(param), key))
        if slab_view is not None and slab_view.shape == src.shape and slab_view.dtype == src.dtype:
            if slab_view is not src:
                slab_view.copy_(src, non_blocking=True)
            return slab_view
        if not self.pin_memory or not torch.cuda.is_available():
            return src.to("cpu", non_blocking=True)
        buffer = self._cpu_buffers.get((param, key))
        if buffer is None or buffer.shape != src.shape or buffer.dtype != src.dtype:
            buffer = empty_pinned(src.shape, src.dtype)
            self._cpu_buffers[(param, key)] = buffer
        if buffer is not src:
            buffer.copy_(src, non_blocking=True)
        return buffer

    def _move_states(self, device: str, params=None) -> None:
        """Move optimizer states (of ``params``, default all) to CPU or back to GPU."""
        self._wait_pending_d2h()
        for param in self.optimizer.state if params is None else params:
            if param not in self.optimizer.state:
                continue
            state = self.optimizer.state[param]
            for key, value in state.items():
                if key == "step":
                    continue
                if isinstance(value, DTensor):
                    local_tensor = value._local_tensor
                    if device == "cpu":
                        new_local = self._offload_to_cpu(param, key, local_tensor)
                    else:
                        new_local = local_tensor.to(device, non_blocking=True)
                    new_dtensor = copy.copy(value)
                    new_dtensor._local_tensor = new_local
                    state[key] = new_dtensor
                elif isinstance(value, Tensor):
                    if device == "cpu":
                        state[key] = self._offload_to_cpu(param, key, value)
                    else:
                        state[key] = value.to(device, non_blocking=True)
        if device == "cpu" and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        self._wait_pending_d2h()
        use_cuda = torch.cuda.is_initialized() and any(
            _local_tensor(p).is_cuda for g in self.optimizer.param_groups for p in g["params"]
        )
        if self._initialized and use_cuda:
            self._move_states("cuda")
            torch.cuda.synchronize()
        state_dict = self.optimizer.state_dict()
        if self._initialized and use_cuda:
            self._move_states("cpu")
        return state_dict

    def load_state_dict(self, state_dict):
        self._wait_pending_d2h()
        self.optimizer.load_state_dict(state_dict)
        self._move_states("cpu")
        self._reconcile_adamw_step_devices()
        self._initialized = True

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self.optimizer.param_groups = value

    @property
    def state(self):
        return self.optimizer.state

    @property
    def base_optimizer(self) -> Optimizer:
        return self.optimizer

    def checkpoint_optimizer(self) -> Optimizer:
        self._wait_pending_d2h()
        return self.optimizer

    def prepare_checkpoint_save(self) -> None:
        self._wait_pending_d2h()
        if self._initialized and torch.cuda.is_initialized():
            self._move_states("cuda")
            torch.cuda.synchronize()

    def finish_checkpoint_save(self) -> None:
        if torch.cuda.is_initialized():
            self._move_states("cpu")

    def finish_checkpoint_load(self) -> None:
        self._wait_pending_d2h()
        has_gpu_state = any(
            isinstance(value, Tensor) and _local_tensor(value).is_cuda
            for state in self.optimizer.state.values()
            for key, value in state.items()
            if key != "step"
        )
        if has_gpu_state:
            self._move_states("cpu")
        self._reconcile_adamw_step_devices()
        self._initialized = True
