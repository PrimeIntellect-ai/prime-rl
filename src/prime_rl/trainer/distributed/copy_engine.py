"""An all-to-all among the GPUs of one node that takes no SMs, so it runs at full speed next to a kernel that holds
every SM (a persistent grouped GEMM), and asynchronous transfers whose wait the caller places (`CopyEngineAllToAll`).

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
from dataclasses import dataclass
from functools import cache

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


_DRIVER = None
_PRIMARY_CONTEXTS: dict[int, ctypes.c_void_p] = {}


@cache
def _libcuda() -> ctypes.CDLL:
    return ctypes.CDLL("libcuda.so.1")


def driver():
    """The driver functions the transfers call (``cuStreamBatchMemOp_v2``, ``cuMemcpyBatchAsync_v2``, CUDA 13),
    resolved once: a driver without them raises here."""
    global _DRIVER
    if _DRIVER is None:
        lib = _libcuda()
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
        _DRIVER = (batch_memop, memcpy_batch)
    return _DRIVER


def _check(result: int, call: str) -> None:
    if result != 0:
        raise RuntimeError(f"copy-engine all-to-all: {call} failed with CUresult {result}")


def _bind_context(device: int) -> None:
    """Make ``device``'s primary context current on this thread if no context is: a thread that has made no CUDA
    runtime call yet (autograd's device thread before its first kernel) has none, and driver calls on it fail."""
    lib = _libcuda()
    current = ctypes.c_void_p()
    _check(lib.cuCtxGetCurrent(ctypes.byref(current)), "cuCtxGetCurrent")
    if current.value:
        return
    if device not in _PRIMARY_CONTEXTS:
        handle, context = ctypes.c_int(), ctypes.c_void_p()
        _check(lib.cuDeviceGet(ctypes.byref(handle), device), "cuDeviceGet")
        _check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), handle), "cuDevicePrimaryCtxRetain")
        _PRIMARY_CONTEXTS[device] = context
    _check(lib.cuCtxSetCurrent(_PRIMARY_CONTEXTS[device]), "cuCtxSetCurrent")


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
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.rank, self.world = group.rank(), group.size()
        self.slot_bytes = slot_bytes
        self.device = torch.cuda.current_device()
        self.buffer = symm_mem.empty(2 * slot_bytes, dtype=torch.uint8, device=self.device)
        handle = symm_mem.rendezvous(self.buffer, group.group_name)
        self.peer_ptrs = [handle.get_buffer(p, (2 * slot_bytes,), torch.uint8).data_ptr() for p in range(self.world)]
        # [slot, kind, source rank] int32 in every rank's signal pad.
        self.pads = [handle.get_signal_pad(p, (2, 2, self.world), torch.int32) for p in range(self.world)]
        self.pads[self.rank].zero_()
        torch.cuda.current_stream().synchronize()
        dist.barrier(group)
        self.epoch = 0
        self.slot_epochs = [0, 0]
        self.stream = torch.cuda.Stream()
        self.tickets = itertools.count(1)
        self.pending: dict[int, _Pending] = {}
        peers = [p for p in range(self.world) if p != self.rank]
        # Per slot: wait for every peer's "done" here, write "ready" into every peer, wait for every peer's "ready"
        # here, write "done" into every peer.
        self.wait_done = [self._memops([(self._word(self.rank, s, _DONE, p), True) for p in peers]) for s in (0, 1)]
        self.write_ready = [self._memops([(self._word(p, s, _READY, self.rank), False) for p in peers]) for s in (0, 1)]
        self.wait_ready = [self._memops([(self._word(self.rank, s, _READY, p), True) for p in peers]) for s in (0, 1)]
        self.write_done = [self._memops([(self._word(p, s, _DONE, self.rank), False) for p in peers]) for s in (0, 1)]
        device = self.device
        self.attrs = _CopyAttributes(1, _Location(1, device), _Location(1, device), 1)
        self.attrs_index = (ctypes.c_size_t * 1)(0)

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

    def _run(self, stream: torch.cuda.Stream, array, value: int) -> None:
        for op in array:
            op.value = value
        _check(driver()[0](stream.cuda_stream, len(array), ctypes.addressof(array), 0), "cuStreamBatchMemOp")

    def acquire(self) -> tuple[int, Tensor]:
        """The next transfer's epoch and its slot, ``[slot_bytes]`` bytes, once every peer has read the slot's
        previous rows (the current stream waits). Write the rows to send into it on the current stream."""
        _bind_context(self.device)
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
        _bind_context(self.device)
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
        for copies, _ in groups:
            copies = [c for c in copies if c.nbytes]
            if copies:
                n = len(copies)
                dsts = (ctypes.c_uint64 * n)(*[c.dst.data_ptr() + c.dst_offset for c in copies])
                srcs = (ctypes.c_uint64 * n)(*[self.peer_ptrs[c.src] + base + c.src_offset for c in copies])
                sizes = (ctypes.c_size_t * n)(*[c.nbytes for c in copies])
                result = driver()[1](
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
        if self.world > 1:
            self._run(stream, self.write_done[slot], epoch)
        ticket = next(self.tickets)
        self.pending[ticket] = _Pending(events, [tensors for _, tensors in groups])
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
    """The engine of process group ``group_name``, made at its first use and remade with larger slots when a transfer
    needs more than ``slot_bytes``. Every rank of the group calls it with the same ``slot_bytes`` at once, and no
    transfer may be pending when the slots grow."""
    current = _ENGINES.get(group_name)
    if current is not None and (slot_bytes is None or slot_bytes <= current.slot_bytes):
        return current
    if slot_bytes is None:
        raise RuntimeError(f"copy-engine all-to-all: the first transfer of group {group_name} must size its engine")
    group = dist.distributed_c10d._resolve_process_group(group_name)
    if current is not None:
        pending = torch.tensor(len(current.pending), device=torch.cuda.current_device())
        dist.all_reduce(pending, op=dist.ReduceOp.MAX, group=group)
        if pending.item():
            raise RuntimeError("copy-engine all-to-all: the slots cannot grow while a transfer is pending")
        torch.cuda.synchronize()
        dist.barrier(group)
        del _ENGINES[group_name], current
    _ENGINES[group_name] = CopyEngineAllToAll(group, slot_bytes)
    return _ENGINES[group_name]


__all__ = ["Copy", "CopyEngineAllToAll", "engine"]
