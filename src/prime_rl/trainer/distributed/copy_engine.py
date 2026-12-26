"""An all-to-all among the GPUs of one node that takes no SMs, so it runs at full speed next to a kernel that holds every
SM (a persistent grouped GEMM), and asynchronous transfers whose wait the caller places (`CopyEngineAllToAll`).

Every rank writes the rows it sends (destination-major) into a slot of its symmetric-memory send buffer on its compute
stream, then pulls the rows its peers send it out of their slots with peer-to-peer copies (copy engines, batched
``cuMemcpyBatchAsync`` calls) on a transfer stream. The ranks synchronize with stream memory operations on words of the
symmetric signal pad (``cuStreamBatchMemOp`` waits and writes, executed by the GPU's front end, not by SMs): a sender
writes "ready" into every peer's pad once its slot holds an epoch's rows, a receiver waits for every peer's "ready"
before pulling and writes "done" into every peer's pad after, and a sender waits for every peer's "done" before it
writes a slot again. Two slots alternate, so a slot is rewritten two transfers later.

Nothing that needs an SM may run on the transfer stream: a kernel there (a same-device copy is one) waits behind a
persistent kernel on the compute stream until it ends, and holds every copy queued after it. The rows a rank sends to
itself stay on the compute stream (the producer writes them to their destination).

Every rank of the group must start the same transfers in the same order (as with NCCL collectives): the epochs count
transfers. The driver is called through ctypes with cached parameter arrays: the host time of a transfer is on the
critical path right after the dispatch's split sizes reach the host.
"""

import ctypes
import itertools
import threading
from collections import namedtuple
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

# Signal words per slot: "ready" and "done", one per source rank.
_READY, _DONE = 0, 1

# CUstreamBatchMemOpType and CUstreamWaitValue_flags (cuda.h).
_WAIT_VALUE_32, _WRITE_VALUE_32, _WAIT_GEQ = 1, 2, 0


class _MemOp(ctypes.Structure):
    """``CUstreamBatchMemOpParams`` (48 bytes) as a wait or a write of a 32-bit value."""

    _fields_ = [
        ("operation", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("address", ctypes.c_uint64),
        ("value", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
        ("alias", ctypes.c_uint64),
        ("_pad2", ctypes.c_uint64),
    ]


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("id", ctypes.c_int32)]


class _CopyAttributes(ctypes.Structure):
    """``CUmemcpyAttributes``: source access in stream order, both ends on this device, prefer copy engines."""

    _fields_ = [
        ("src_access_order", ctypes.c_uint32),
        ("src_location", _Location),
        ("dst_location", _Location),
        ("flags", ctypes.c_uint32),
    ]


_Driver = namedtuple("_Driver", ["batch_memop", "memcpy_batch", "ctx_get_current", "ctx_set_current"])


_DRIVER = None


def _driver() -> _Driver:
    global _DRIVER
    if _DRIVER is None:
        lib = ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        _check(lib.cuDriverGetVersion(ctypes.byref(version)), "cuDriverGetVersion")
        # The 8-argument cuMemcpyBatchAsync_v2 first ships with CUDA 13.0.
        if version.value < 13000:
            raise RuntimeError(f"model.moe.dispatch.copy_engine needs a CUDA 13.0 driver, found {version.value}.")
        batch_memop = lib.cuStreamBatchMemOp_v2
        batch_memop.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        batch_memop.restype = ctypes.c_int
        memcpy_batch = lib.cuMemcpyBatchAsync_v2
        memcpy_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        memcpy_batch.restype = ctypes.c_int
        ctx_get_current = lib.cuCtxGetCurrent
        ctx_get_current.argtypes = [ctypes.c_void_p]
        ctx_get_current.restype = ctypes.c_int
        ctx_set_current = lib.cuCtxSetCurrent
        ctx_set_current.argtypes = [ctypes.c_void_p]
        ctx_set_current.restype = ctypes.c_int
        _DRIVER = _Driver(batch_memop, memcpy_batch, ctx_get_current, ctx_set_current)
    return _DRIVER


def _check(result: int, call: str) -> None:
    if result != 0:
        raise RuntimeError(f"copy-engine all-to-all: {call} failed with CUresult {result}")


def _current_context() -> int | None:
    context = ctypes.c_void_p()
    _check(_driver().ctx_get_current(ctypes.byref(context)), "cuCtxGetCurrent")
    return context.value


@dataclass
class _Pending:
    events: list[torch.cuda.Event]
    tensors: list[tuple[Tensor, ...]]


@dataclass(frozen=True)
class Copy:
    """``nbytes`` from byte ``src_offset`` of peer ``src``'s slot to byte ``dst_offset`` of ``dst`` (contiguous)."""

    dst: Tensor
    dst_offset: int
    src: int
    src_offset: int
    nbytes: int


class CopyEngineAllToAll:
    """The transfers of one process group of GPUs in one node (see the module docstring), ``slot_bytes`` per slot."""

    def __init__(self, group: dist.ProcessGroup, slot_bytes: int):
        self.group = group
        self.rank, self.world = group.rank(), group.size()
        self.stream = torch.cuda.Stream()
        self.tickets = itertools.count(1)
        self.pending: dict[int, _Pending] = {}
        device = torch.cuda.current_device()
        self.attrs = _CopyAttributes(1, _Location(1, device), _Location(1, device), 1)
        self.attrs_index = (ctypes.c_size_t * 1)(0)
        self.context = _current_context()
        if self.context is None:
            raise RuntimeError("copy-engine all-to-all: no CUDA context is current on the constructing thread")
        self.per_thread = threading.local()
        self._allocate(slot_bytes)

    def _allocate(self, slot_bytes: int) -> None:
        """Allocate the slots, as large as the largest ``slot_bytes`` of the group's ranks, and their signal pads."""
        import torch.distributed._symmetric_memory as symm_mem

        largest = torch.tensor(slot_bytes, dtype=torch.int64, device=torch.cuda.current_device())
        dist.all_reduce(largest, op=dist.ReduceOp.MAX, group=self.group)
        self.slot_bytes = int(largest.item())
        buffer_bytes = 2 * self.slot_bytes
        self.buffer = symm_mem.empty(buffer_bytes, dtype=torch.uint8, device=torch.cuda.current_device())
        handle = symm_mem.rendezvous(self.buffer, self.group.group_name)
        self.peer_ptrs = [handle.get_buffer(p, (buffer_bytes,), torch.uint8).data_ptr() for p in range(self.world)]
        # [slot, kind, source rank] int32 in every rank's signal pad.
        self.pads = [handle.get_signal_pad(p, (2, 2, self.world), torch.int32) for p in range(self.world)]
        self.pads[self.rank].zero_()
        torch.cuda.current_stream().synchronize()
        dist.barrier(self.group)
        self.epoch = 0
        self.slot_epochs = [0, 0]
        peers = [p for p in range(self.world) if p != self.rank]
        # Per slot: wait for every peer's "done" here, write "ready" into every peer, wait for every peer's "ready"
        # here, write "done" into every peer.
        self.wait_done = [self._memops([(self._word(self.rank, s, _DONE, p), True) for p in peers]) for s in (0, 1)]
        self.write_ready = [self._memops([(self._word(p, s, _READY, self.rank), False) for p in peers]) for s in (0, 1)]
        self.wait_ready = [self._memops([(self._word(self.rank, s, _READY, p), True) for p in peers]) for s in (0, 1)]
        self.write_done = [self._memops([(self._word(p, s, _DONE, self.rank), False) for p in peers]) for s in (0, 1)]

    def fit(self, needed: int, slot_bytes: int = 0) -> None:
        """Make the slots hold ``needed`` bytes, or ``slot_bytes`` if larger: if they are smaller, once every
        transfer has completed, allocate them anew. Every rank of the group must call it with the same ``needed``."""
        if needed <= self.slot_bytes:
            return
        torch.cuda.synchronize()
        dist.barrier(self.group)
        del self.buffer, self.pads
        torch.cuda.empty_cache()
        self._allocate(max(needed, slot_bytes))

    def _word(self, owner: int, slot: int, kind: int, source: int) -> int:
        return self.pads[owner].data_ptr() + 4 * ((slot * 2 + kind) * self.world + source)

    @staticmethod
    def _memops(ops: list[tuple[int, bool]]):
        array = (_MemOp * len(ops))()
        for op, (address, wait) in zip(array, ops):
            op.operation = _WAIT_VALUE_32 if wait else _WRITE_VALUE_32
            op.address = address
            op.flags = _WAIT_GEQ
        return array

    def _bind_context(self) -> None:
        if getattr(self.per_thread, "context_bound", False):
            return
        if _current_context() != self.context:
            _check(_driver().ctx_set_current(self.context), "cuCtxSetCurrent")
        self.per_thread.context_bound = True

    def _run(self, stream: torch.cuda.Stream, array, value: int) -> None:
        self._bind_context()
        for op in array:
            op.value = value
        _check(_driver().batch_memop(stream.cuda_stream, len(array), ctypes.addressof(array), 0), "cuStreamBatchMemOp")

    def acquire(self) -> tuple[int, Tensor]:
        """The next transfer's epoch and its slot, ``[slot_bytes]`` bytes, once every peer has read the slot's
        previous rows (the current stream waits). Write the rows to send into it on the current stream."""
        self.epoch += 1
        slot = self.epoch % 2
        previous = self.slot_epochs[slot]
        self.slot_epochs[slot] = self.epoch
        if previous and self.world > 1:
            self._run(torch.cuda.current_stream(), self.wait_done[slot], previous)
        return self.epoch, self.buffer[slot * self.slot_bytes : (slot + 1) * self.slot_bytes]

    def start(self, epoch: int, groups: list[tuple[list[Copy], tuple[Tensor, ...]]]) -> int:
        """Start epoch ``epoch``'s transfer, after the current stream has written its slot and the rows to itself:
        signal the peers and pull each group's copies (the rows each peer sends here), one group after the other, on
        the transfer stream, once every peer has signaled. Returns a ticket for `peek` (one group's tensors) and
        `wait` (all of them)."""
        slot = epoch % 2
        compute, stream = torch.cuda.current_stream(), self.stream
        if self.world > 1:
            self._run(compute, self.write_ready[slot], epoch)
        # The destinations come from the compute stream's allocator: write them only past their allocation. They need
        # no record_stream (which fragments the allocator): the compute stream waits for the transfer before it uses
        # them, and a transfer never waited for keeps them in `pending`.
        stream.wait_stream(compute)
        if self.world > 1:
            self._run(stream, self.wait_ready[slot], epoch)
        base = slot * self.slot_bytes
        events = []
        self._bind_context()
        for copies, _ in groups:
            copies = [c for c in copies if c.nbytes]
            if copies:
                n = len(copies)
                dsts = (ctypes.c_uint64 * n)(*[c.dst.data_ptr() + c.dst_offset for c in copies])
                srcs = (ctypes.c_uint64 * n)(*[self.peer_ptrs[c.src] + base + c.src_offset for c in copies])
                sizes = (ctypes.c_size_t * n)(*[c.nbytes for c in copies])
                result = _driver().memcpy_batch(
                    ctypes.addressof(dsts),
                    ctypes.addressof(srcs),
                    ctypes.addressof(sizes),
                    n,
                    ctypes.addressof(self.attrs),
                    ctypes.addressof(self.attrs_index),
                    1,
                    stream.cuda_stream,
                )
                _check(result, "cuMemcpyBatchAsync")
            event = torch.cuda.Event()
            event.record(stream)
            events.append(event)
        tensors = [tensors for _, tensors in groups]
        if self.world > 1:
            self._run(stream, self.write_done[slot], epoch)
        ticket = next(self.tickets)
        self.pending[ticket] = _Pending(events, tensors)
        return ticket

    def peek(self, ticket: int, group: int) -> tuple[Tensor, ...]:
        """Group ``group``'s tensors of transfer ``ticket``, complete on the current stream; the ticket stays."""
        pending = self.pending[ticket]
        torch.cuda.current_stream().wait_event(pending.events[group])
        return pending.tensors[group]

    def wait(self, ticket: int) -> tuple[Tensor, ...]:
        """All tensors of transfer ``ticket``, complete on the current stream (it waits for the transfer)."""
        pending = self.pending.pop(ticket, None)
        if pending is None:
            raise RuntimeError(
                f"copy-engine all-to-all: ticket {ticket} is unknown or was already waited for; a transfer is waited "
                "for once (an activation checkpointing policy must keep or recompute a transfer's start and its wait "
                "together)"
            )
        torch.cuda.current_stream().wait_event(pending.events[-1])
        return tuple(t for tensors in pending.tensors for t in tensors)


_ENGINES: dict[str, CopyEngineAllToAll] = {}


def engine(group_name: str, slot_bytes: int | None = None) -> CopyEngineAllToAll:
    """The engine of process group ``group_name``, made at its first use (by every rank of the group at once, with
    ``slot_bytes``, the largest transfer's on that rank; the slots hold the largest of the group's)."""
    if group_name not in _ENGINES:
        if slot_bytes is None:
            raise RuntimeError(f"copy-engine all-to-all: the first transfer of group {group_name} must size its engine")
        group = dist.distributed_c10d._resolve_process_group(group_name)
        _ENGINES[group_name] = CopyEngineAllToAll(group, slot_bytes)
    return _ENGINES[group_name]


__all__ = ["Copy", "CopyEngineAllToAll", "engine"]
