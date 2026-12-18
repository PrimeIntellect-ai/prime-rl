import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from prime_rl.trainer.optim.cpu_adam import gather_to_buffer, scatter_from_buffer
from prime_rl.trainer.optim.cpu_adam import set_num_threads as set_cpu_kernel_threads
from prime_rl.trainer.optim.muon import Muon
from prime_rl.trainer.optim.subset_step import align_up, expected_state_specs, pack_units, shard_numel
from prime_rl.trainer.utils import empty_pinned

# 64 MiB of BF16 matrix shards per chunk (~32M elements -> ~256-320 MiB per GPU ring slot, 0 bytes during fwd/bwd).
FULL_OFFLOAD_MUON_CHUNK_BYTES = 64 * 2**20


def _local(tensor: Tensor) -> Tensor:
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


@dataclass
class _TensorSlot:
    byte_offset: int
    nbytes: int
    dtype: torch.dtype
    shape: torch.Size


@dataclass
class _MasterBinding:
    master_param: Tensor
    model_param: Tensor
    cpu_master: Tensor
    slot: _TensorSlot


@dataclass
class _StateBinding:
    param: Tensor
    key: str
    cpu_tensor: Tensor
    slot: _TensorSlot


@dataclass
class _GradBinding:
    param: Tensor
    cpu_grad: Tensor
    slot: _TensorSlot


@dataclass
class _FullChunkPlan:
    params: list[Tensor]
    masters: list[_MasterBinding]
    states: list[_StateBinding]
    grads: list[_GradBinding]
    d2h_bytes: int
    h2d_bytes: int
    gather_tensors: list[Tensor]
    gather_offsets: list[int]
    scatter_tensors: list[Tensor]
    scatter_offsets: list[int]


def _view_from_byte_buf(buf: Tensor, slot: _TensorSlot) -> Tensor:
    if slot.nbytes == 0:
        return buf.narrow(0, 0, 0).view(slot.dtype).view(slot.shape)
    return buf.narrow(0, slot.byte_offset, slot.nbytes).view(slot.dtype).view(slot.shape)


class FullOffloadMuonRunner:
    """Streams CPU-resident FP32 masters, optimizer states, and accumulated gradients through the native GPU ``Muon``
    optimizer chunk-by-chunk via a double-buffered 5-stage pipeline:

      1. Background OpenMP gather thread: pageable CPU masters + states + grads -> pinned H2D staging slot
      2. ``h2d_stream``: 1 coalesced ``cudaMemcpyAsync`` pinned H2D slot -> GPU ring slot
      3. ``compute_stream``: native GPU ``Muon._Step.step_params`` (supports Muon, Dimuon, Sinkhorn, bf16_momentum,
         FP16/BF16 Newton-Schulz, AdamW subgroups) + on-GPU FP32 master -> BF16/FP32 compute weight cast
      4. ``d2h_stream``: 1 coalesced ``cudaMemcpyAsync`` updated masters + states -> pinned D2H staging slot
      5. Background OpenMP scatter thread: pinned D2H slot -> pageable CPU masters + states (epilogue overlaps with
         the next step's forward pass)

    Peak extra GPU HBM during ``step()`` is 2 ring slots (~512-640 MiB) and 0 bytes during forward/backward.
    """

    def __init__(
        self,
        optimizer: Muon,
        master_weights: Mapping[int, object],
        *,
        num_threads: int,
        timeout_seconds: float = 120.0,
        chunk_bytes: int = FULL_OFFLOAD_MUON_CHUNK_BYTES,
    ):
        self.optimizer = optimizer
        self._master_weights = master_weights
        self._num_threads = num_threads
        self._timeout_seconds = timeout_seconds
        self._chunk_bytes = chunk_bytes

        sample_model_param = next(iter(master_weights.values())).model_param
        self._use_cuda = _local(sample_model_param).is_cuda
        self._cuda_device = _local(sample_model_param).device if self._use_cuda else torch.device("cpu")

        self._h2d_stream: torch.cuda.Stream | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._pin_h2d: list[Tensor | None] = [None, None]
        self._pin_d2h: list[Tensor | None] = [None, None]

        self._condition = threading.Condition()
        self._worker_error: BaseException | None = None
        self._pending_scatters = 0
        self._pin_d2h_free = [threading.Event(), threading.Event()]
        for ev in self._pin_d2h_free:
            ev.set()

        self._gather_req: queue.SimpleQueue[tuple[int, _FullChunkPlan, int, torch.cuda.Event | None] | None] = (
            queue.SimpleQueue()
        )
        self._gathered: queue.SimpleQueue[tuple[int, int]] = queue.SimpleQueue()
        self._scatter_req: queue.SimpleQueue[tuple[_FullChunkPlan, int, torch.cuda.Event | None] | None] = (
            queue.SimpleQueue()
        )
        self._closed = False
        self._timings: dict[str, float] = {}

        if self._use_cuda:
            self._h2d_stream = torch.cuda.Stream(device=self._cuda_device)
            self._d2h_stream = torch.cuda.Stream(device=self._cuda_device)
            self._gather_thread = threading.Thread(
                target=self._worker_entry,
                args=(self._gather_loop, "muon-offload-gather"),
                name="muon-offload-gather",
                daemon=True,
            )
            self._scatter_thread = threading.Thread(
                target=self._worker_entry,
                args=(self._scatter_loop, "muon-offload-scatter"),
                name="muon-offload-scatter",
                daemon=True,
            )
            self._gather_thread.start()
            self._scatter_thread.start()
        else:
            self._gather_thread = None
            self._scatter_thread = None

    def _worker_entry(self, target, name: str) -> None:
        try:
            set_cpu_kernel_threads(self._num_threads)
            if self._use_cuda:
                with torch.cuda.device(self._cuda_device):
                    target()
            else:
                target()
        except BaseException as error:
            with self._condition:
                if self._worker_error is None:
                    self._worker_error = RuntimeError(f"{name} failed: {error}")
                    self._worker_error.__cause__ = error
                self._condition.notify_all()
            for ev in self._pin_d2h_free:
                ev.set()

    def _raise_worker_error(self) -> None:
        if self._worker_error is not None:
            raise RuntimeError("Full-offload Muon pipeline failed") from self._worker_error

    def _gather_loop(self) -> None:
        while True:
            item = self._gather_req.get()
            if item is None:
                return
            chunk_idx, plan, slot_idx, prev_h2d_done = item
            if prev_h2d_done is not None:
                prev_h2d_done.synchronize()
            if plan.h2d_bytes > 0:
                pin_buf = self._pin_h2d[slot_idx]
                assert pin_buf is not None
                t0 = time.perf_counter()
                gather_to_buffer(pin_buf, plan.gather_tensors, plan.gather_offsets)
                self._timings["muon_gather"] = self._timings.get("muon_gather", 0.0) + time.perf_counter() - t0
            self._gathered.put((chunk_idx, slot_idx))

    def _scatter_loop(self) -> None:
        while True:
            item = self._scatter_req.get()
            if item is None:
                return
            plan, slot_idx, d2h_done = item
            if d2h_done is not None:
                d2h_done.synchronize()
            if plan.d2h_bytes > 0:
                pin_buf = self._pin_d2h[slot_idx]
                assert pin_buf is not None
                t0 = time.perf_counter()
                scatter_from_buffer(pin_buf, plan.scatter_tensors, plan.scatter_offsets)
                self._timings["muon_scatter"] = self._timings.get("muon_scatter", 0.0) + time.perf_counter() - t0
            self._pin_d2h_free[slot_idx].set()
            with self._condition:
                self._pending_scatters -= 1
                self._condition.notify_all()

    def wait_pending(self) -> None:
        """Wait for any in-flight epilogue D2H + CPU scatter from the previous step to finish."""
        if not self._use_cuda:
            return
        deadline = time.monotonic() + self._timeout_seconds
        with self._condition:
            while self._pending_scatters > 0:
                self._raise_worker_error()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for full-offload Muon scatter ({self._pending_scatters} pending)"
                    )
                self._condition.wait(timeout=min(1.0, remaining))
            self._raise_worker_error()

    def _wait_gathered(self) -> tuple[int, int]:
        deadline = time.monotonic() + self._timeout_seconds
        while True:
            self._raise_worker_error()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for full-offload Muon gather")
            try:
                return self._gathered.get(timeout=min(1.0, remaining))
            except queue.Empty:
                continue

    def _wait_d2h_slot_free(self, slot_idx: int) -> None:
        deadline = time.monotonic() + self._timeout_seconds
        ev = self._pin_d2h_free[slot_idx]
        while not ev.wait(timeout=min(1.0, max(0.0, deadline - time.monotonic()))):
            self._raise_worker_error()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for full-offload Muon D2H slot {slot_idx}")
        self._raise_worker_error()

    def _ensure_pinned_slots(self, max_h2d_bytes: int, max_d2h_bytes: int) -> None:
        for s in range(2):
            if max_h2d_bytes > 0 and (self._pin_h2d[s] is None or self._pin_h2d[s].numel() < max_h2d_bytes):
                self._pin_h2d[s] = empty_pinned((max_h2d_bytes,), torch.uint8)
            if max_d2h_bytes > 0 and (self._pin_d2h[s] is None or self._pin_d2h[s].numel() < max_d2h_bytes):
                self._pin_d2h[s] = empty_pinned((max_d2h_bytes,), torch.uint8)

    def _build_chunk_plan(
        self,
        chunk: list[Tensor],
        group_by_pid: dict[int, dict],
        gradients: Mapping[int, Tensor],
    ) -> _FullChunkPlan:
        masters: list[_MasterBinding] = []
        states: list[_StateBinding] = []
        grads: list[_GradBinding] = []
        gather_tensors: list[Tensor] = []
        gather_offsets: list[int] = []
        scatter_tensors: list[Tensor] = []
        scatter_offsets: list[int] = []

        offset = 0
        # 1. Masters (FP32) — in D2H prefix
        for param in chunk:
            master = self._master_weights[id(param)]
            cpu_master = master.cpu_tensor
            nbytes = cpu_master.nbytes
            offset = align_up(offset, 256)
            slot = _TensorSlot(offset, nbytes, cpu_master.dtype, cpu_master.shape)
            masters.append(_MasterBinding(param, master.model_param, cpu_master, slot))
            if nbytes > 0:
                gather_tensors.append(cpu_master)
                gather_offsets.append(offset)
                scatter_tensors.append(cpu_master)
                scatter_offsets.append(offset)
            offset += nbytes

        # 2. Optimizer states (FP32 or BF16) — in D2H prefix
        for param in chunk:
            group = group_by_pid[id(param)]
            param_state = self.optimizer.state[param]
            for key, expected_dtype in expected_state_specs(self.optimizer, param, group):
                state_val = param_state[key]
                cpu_state = _local(state_val)
                if cpu_state.dtype != expected_dtype:
                    cpu_state = cpu_state.to(expected_dtype).contiguous()
                    if isinstance(state_val, DTensor):
                        state_val._local_tensor = cpu_state
                    else:
                        param_state[key] = cpu_state
                elif not cpu_state.is_contiguous():
                    cpu_state = cpu_state.contiguous()
                    if isinstance(state_val, DTensor):
                        state_val._local_tensor = cpu_state
                    else:
                        param_state[key] = cpu_state
                nbytes = cpu_state.nbytes
                offset = align_up(offset, 256)
                slot = _TensorSlot(offset, nbytes, cpu_state.dtype, cpu_state.shape)
                states.append(_StateBinding(param, key, cpu_state, slot))
                if nbytes > 0:
                    gather_tensors.append(cpu_state)
                    gather_offsets.append(offset)
                    scatter_tensors.append(cpu_state)
                    scatter_offsets.append(offset)
                offset += nbytes

        d2h_bytes = align_up(offset, 256)
        offset = d2h_bytes

        # 3. Accumulated gradients (BF16 or FP32) — H2D-only tail (never copied D2H!)
        for param in chunk:
            cpu_grad = gradients[id(param)]
            if not cpu_grad.is_contiguous():
                cpu_grad = cpu_grad.contiguous()
            nbytes = cpu_grad.nbytes
            offset = align_up(offset, 256)
            slot = _TensorSlot(offset, nbytes, cpu_grad.dtype, cpu_grad.shape)
            grads.append(_GradBinding(param, cpu_grad, slot))
            if nbytes > 0:
                gather_tensors.append(cpu_grad)
                gather_offsets.append(offset)
            offset += nbytes

        h2d_bytes = align_up(offset, 256)
        return _FullChunkPlan(
            params=chunk,
            masters=masters,
            states=states,
            grads=grads,
            d2h_bytes=d2h_bytes,
            h2d_bytes=h2d_bytes,
            gather_tensors=gather_tensors,
            gather_offsets=gather_offsets,
            scatter_tensors=scatter_tensors,
            scatter_offsets=scatter_offsets,
        )

    def _run_chunk_compute(
        self,
        step,
        plan: _FullChunkPlan,
        buf: Tensor,
        gradient_scale: float,
    ) -> None:
        gpu_masters: list[tuple[_MasterBinding, Tensor]] = []
        gpu_grads: dict[Tensor, Tensor] = {}
        non_empty_grads_by_dtype: dict[torch.dtype, list[Tensor]] = {}

        try:
            for mb in plan.masters:
                gpu_master = _view_from_byte_buf(buf, mb.slot)
                mb.master_param._local_tensor = gpu_master
                gpu_masters.append((mb, gpu_master))
            for sb in plan.states:
                gpu_state = _view_from_byte_buf(buf, sb.slot)
                state_val = self.optimizer.state[sb.param][sb.key]
                if isinstance(state_val, DTensor):
                    state_val._local_tensor = gpu_state
                else:
                    self.optimizer.state[sb.param][sb.key] = gpu_state
            for gb in plan.grads:
                gpu_grad = _view_from_byte_buf(buf, gb.slot)
                gpu_grads[gb.param] = gpu_grad
                if gpu_grad.numel() > 0:
                    non_empty_grads_by_dtype.setdefault(gpu_grad.dtype, []).append(gpu_grad)

            if gradient_scale != 1.0:
                for grads_of_dtype in non_empty_grads_by_dtype.values():
                    torch._foreach_mul_(grads_of_dtype, gradient_scale)

            step.step_params(plan.params, grads=gpu_grads)

            # Refresh persistent GPU BF16/FP32 compute weights directly on GPU (0 bytes PCIe!).
            for mb, gpu_master in gpu_masters:
                local_model = _local(mb.model_param)
                if local_model.numel() > 0:
                    local_model.copy_(gpu_master)
        finally:
            # Always restore CPU tensor references immediately; d2h_stream reads ``buf`` directly.
            for mb in plan.masters:
                mb.master_param._local_tensor = mb.cpu_master
            for sb in plan.states:
                state_val = self.optimizer.state[sb.param][sb.key]
                if isinstance(state_val, DTensor):
                    state_val._local_tensor = sb.cpu_tensor
                else:
                    self.optimizer.state[sb.param][sb.key] = sb.cpu_tensor

    @torch.no_grad()
    def step(self, gradients: Mapping[int, Tensor], *, gradient_scale: float = 1.0) -> dict[str, float]:
        """Execute one full-offload Muon/Dimuon/Sinkhorn step over CPU-accumulated ``gradients``."""
        wait_start = time.perf_counter()
        self.wait_pending()
        self._timings.clear()
        self._timings["muon_prev_scatter_wait"] = time.perf_counter() - wait_start

        group_by_pid = {id(param): group for group in self.optimizer.param_groups for param in group["params"]}
        active_params = [
            param for group in self.optimizer.param_groups for param in group["params"] if id(param) in gradients
        ]
        step = self.optimizer.begin_subset_step(params=active_params)
        if not step.units:
            return dict(self._timings)

        def _unit_matrix_bytes(unit: list[Tensor]) -> int:
            return sum(2 * shard_numel(param) for param in unit)

        chunks = pack_units(step.units, unit_bytes=_unit_matrix_bytes, max_bytes=self._chunk_bytes)
        plans = [self._build_chunk_plan(chunk, group_by_pid, gradients) for chunk in chunks]

        if not self._use_cuda:
            self._step_cpu(step, plans, gradient_scale)
            return dict(self._timings)

        self._step_cuda(step, plans, gradient_scale)
        return dict(self._timings)

    def _step_cpu(self, step, plans: list[_FullChunkPlan], gradient_scale: float) -> None:
        max_h2d = max(p.h2d_bytes for p in plans)
        buf = torch.empty((max(max_h2d, 1),), dtype=torch.uint8, device="cpu")
        for plan in plans:
            if plan.h2d_bytes > 0:
                gather_to_buffer(buf, plan.gather_tensors, plan.gather_offsets)
            self._run_chunk_compute(step, plan, buf, gradient_scale)
            if plan.d2h_bytes > 0:
                scatter_from_buffer(buf, plan.scatter_tensors, plan.scatter_offsets)

    def _step_cuda(self, step, plans: list[_FullChunkPlan], gradient_scale: float) -> None:
        assert self._h2d_stream is not None and self._d2h_stream is not None
        h2d_stream = self._h2d_stream
        d2h_stream = self._d2h_stream
        compute_stream = torch.cuda.current_stream(self._cuda_device)

        max_h2d = max(p.h2d_bytes for p in plans)
        max_d2h = max(p.d2h_bytes for p in plans)
        self._ensure_pinned_slots(max_h2d, max_d2h)

        # Double-buffered GPU ring slots: allocated for the step and reclaimed automatically via record_stream once
        # the final chunk's D2H finishes.
        slot_bytes = max(max_h2d, 1)
        gpu_slots = [
            torch.empty((slot_bytes,), dtype=torch.uint8, device=self._cuda_device),
            torch.empty((slot_bytes,), dtype=torch.uint8, device=self._cuda_device),
        ]
        h2d_done_by_slot: list[torch.cuda.Event | None] = [None, None]
        d2h_done_by_slot: list[torch.cuda.Event | None] = [None, None]
        compute_done = [torch.cuda.Event(), torch.cuda.Event()]

        h2d_stream.wait_stream(compute_stream)
        num_chunks = len(plans)

        # Prime both gather slots (chunks 0 and 1).
        for init_k in range(min(2, num_chunks)):
            self._gather_req.put((init_k, plans[init_k], init_k % 2, None))

        def launch_h2d(idx: int) -> None:
            got_idx, slot = self._wait_gathered()
            assert got_idx == idx and slot == idx % 2
            plan = plans[idx]
            h2d_done = torch.cuda.Event()
            if d2h_done_by_slot[slot] is not None:
                h2d_stream.wait_event(d2h_done_by_slot[slot])
            with torch.cuda.stream(h2d_stream):
                if plan.h2d_bytes > 0:
                    pin_src = self._pin_h2d[slot]
                    assert pin_src is not None
                    gpu_slots[slot].narrow(0, 0, plan.h2d_bytes).copy_(
                        pin_src.narrow(0, 0, plan.h2d_bytes), non_blocking=True
                    )
                h2d_done.record(h2d_stream)
            h2d_done_by_slot[slot] = h2d_done
            # Kick gather for chunk idx + 2 into pinned[slot] once this H2D finishes reading it.
            if idx + 2 < num_chunks:
                self._gather_req.put((idx + 2, plans[idx + 2], slot, h2d_done))

        # Prime chunk 0 H2D before entering the loop so chunk 1 H2D overlaps chunk 0's compute launches.
        launch_h2d(0)
        for k in range(num_chunks):
            s = k % 2
            plan = plans[k]
            cur_h2d_done = h2d_done_by_slot[s]
            assert cur_h2d_done is not None

            # Prefetch chunk k + 1 H2D into the other slot while chunk k runs on compute_stream.
            if k + 1 < num_chunks:
                launch_h2d(k + 1)

            # Stage 3: Native GPU Muon / Dimuon / Sinkhorn / AdamW compute + on-GPU compute weight cast
            compute_stream.wait_event(cur_h2d_done)
            self._run_chunk_compute(step, plan, gpu_slots[s], gradient_scale)
            compute_done[s].record(compute_stream)

            # Stage 4: D2H gpu_slots[s] -> pin_d2h[s]
            self._wait_d2h_slot_free(s)
            self._pin_d2h_free[s].clear()
            d2h_done = torch.cuda.Event()
            d2h_stream.wait_event(compute_done[s])
            with torch.cuda.stream(d2h_stream):
                if plan.d2h_bytes > 0:
                    pin_dst = self._pin_d2h[s]
                    assert pin_dst is not None
                    pin_dst.narrow(0, 0, plan.d2h_bytes).copy_(
                        gpu_slots[s].narrow(0, 0, plan.d2h_bytes), non_blocking=True
                    )
                d2h_done.record(d2h_stream)
            d2h_done_by_slot[s] = d2h_done

            # Stage 5: Enqueue background OpenMP scatter from pin_d2h[s] -> pageable CPU masters & states
            with self._condition:
                self._pending_scatters += 1
            self._scatter_req.put((plan, s, d2h_done))

        # Allow GPU ring slots to be reclaimed as soon as d2h_stream finishes; epilogue scatter overlaps next forward.
        for buf in gpu_slots:
            buf.record_stream(d2h_stream)

    def close(self) -> None:
        if self._closed:
            return
        self.wait_pending()
        if self._use_cuda:
            self._gather_req.put(None)
            self._scatter_req.put(None)
            if self._gather_thread is not None:
                self._gather_thread.join(timeout=self._timeout_seconds)
            if self._scatter_thread is not None:
                self._scatter_thread.join(timeout=self._timeout_seconds)
            if (self._gather_thread is not None and self._gather_thread.is_alive()) or (
                self._scatter_thread is not None and self._scatter_thread.is_alive()
            ):
                raise TimeoutError("Timed out closing full-offload Muon worker threads")
        self._closed = True
