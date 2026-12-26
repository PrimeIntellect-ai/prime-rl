import fcntl
import os
from dataclasses import dataclass, field
from functools import partial

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
    ExampleHiddenStatesConnector,
    PendingSave,
    extract_from_kv_cache,
)


@dataclass
class SegmentPendingSave(PendingSave):
    ranges: list[tuple[int, int]] = field(default_factory=list)


class SegmentHiddenStatesConnector(ExampleHiddenStatesConnector):
    """vLLM's hidden-states connector, writing only the prompt ranges a request lists.

    A draft example deep inside a long conversation needs the target to prefill the whole prefix, but only a few
    short segments of its hidden states. A request sets `kv_transfer_params = {"hidden_states_path": ...,
    "ranges": [[start, end], ...]}`; the slots of those positions are gathered on the GPU, so only they are copied
    to the host and written (`hidden_states` [n, layers, hidden], `positions`, `token_ids`).
    """

    def request_finished(self, request, block_ids):
        delay, params = super().request_finished(request, block_ids)
        pending = self._pending_saves.get(request.request_id)
        ranges = (request.kv_transfer_params or {}).get("ranges")
        if pending is not None and ranges:
            self._pending_saves[request.request_id] = SegmentPendingSave(
                **vars(pending), ranges=[tuple(r) for r in ranges]
            )
        return delay, params

    def _submit_async_write(self, pending: PendingSave) -> None:
        if not isinstance(pending, SegmentPendingSave):
            return super()._submit_async_write(pending)
        if not self._is_tp_rank_zero:
            return
        positions = torch.cat([torch.arange(start, end) for start, end in pending.ranges])
        assert int(positions.max()) < len(pending.token_ids), "a range reaches past the prompt"
        block_ids = torch.tensor(pending.block_ids, dtype=torch.long)
        slots = block_ids[positions // self._block_size] * self._block_size + positions % self._block_size

        copy_stream = self._get_copy_stream()
        ready = torch.cuda.Event()
        ready.record()
        copy_stream.wait_event(ready)
        with torch.cuda.stream(copy_stream):
            slots_gpu = slots.to(device=self._kv_cache.device, non_blocking=True)
            hidden = extract_from_kv_cache(self._kv_cache, slots_gpu, len(positions))
            host = torch.empty_like(hidden, device="cpu", pin_memory=True)
            host.copy_(hidden, non_blocking=True)
        done = torch.cuda.Event()
        done.record(copy_stream)
        tensors = {"hidden_states": host, "positions": positions, "token_ids": pending.token_ids[positions].clone()}
        self._submit_write(pending, tensors, done)

    def _submit_write(self, pending: PendingSave, tensors: dict[str, torch.Tensor], done: torch.cuda.Event) -> None:
        os.makedirs(os.path.dirname(pending.filename), exist_ok=True)
        lock_fd = self._lock_fds.pop(pending.req_id, None)
        if lock_fd is None and self.use_lock:
            lock_fd = os.open(pending.filename + ".lock", os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        future = self._executor.submit(self._write_tensors, tensors, done, pending.filename, lock_fd)
        self._req_copy_events[pending.req_id] = done
        self._req_futures[pending.req_id] = future
        future.add_done_callback(partial(self._on_write_done, pending.req_id))
