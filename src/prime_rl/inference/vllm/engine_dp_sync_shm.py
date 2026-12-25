"""Node-local shared-memory DP state sync for vLLM's EngineCore busy loop, which does not block busy ranks.

Every ``dp_sync_interval`` engine steps (16 by default), each data-parallel EngineCore all-reduces whether it has
unfinished requests and whether it wants to pause (``ParallelConfig.sync_dp_state``, a gloo SUM of a 2-element int32
tensor over the stateless DP group), so that all ranks stop stepping together. The call blocks the busy loop until
the slowest rank arrives: the faster ranks cannot schedule their next batch meanwhile, and the gloo collective itself
takes ~2 ms among 8 ranks of a node (p99 ~10 ms).

Opt-in with ``PRIME_ENGINE_DP_SYNC_SHM=1``. When every rank of the DP group runs on the same host, the sync goes
through a shared-memory segment instead: each rank writes its two flags into its own slot of the round and publishes
the round number. A rank that has unfinished requests and no pending pause already knows the result (some rank has
unfinished requests, so the engines keep running; it has not asked to pause, so there is no pause consensus), so it
returns that at once without waiting; every other rank waits for all ranks' slots of the round and sums them in rank
order. Every rank gets exactly the result of the gloo all-reduce, so the busy loop takes the same decisions.

Rounds rotate over ``RING`` slot sets, so a rank that went ahead never overwrites a slot a waiting rank has yet to
read unless it is ``RING`` rounds (``RING * dp_sync_interval`` steps) ahead, which the per-step DP sync of the model
runners rules out; a rank that finds a slot overwritten raises instead of reading it.

Falls back to gloo (decided identically on every rank) for multi-host DP groups, non-x86 hosts (the lock-free
publication relies on x86 store ordering), fault-tolerant DP (``enable_fault_tolerance``) and a scheduler that gathers
its state with the sync (``enable_prefill_hold``: every rank needs the state of all others, every step). The segment is
set up at the group's first sync with three gloo collectives and unlinked once mapped.

``PRIME_ENGINE_DP_SYNC_SHM_VERIFY=1`` (debug only) also runs the gloo all-reduce at every sync and compares.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import platform
import socket
import time
import zlib
from collections import Counter
from datetime import timedelta

import numpy as np
import torch

ENV = "PRIME_ENGINE_DP_SYNC_SHM"
VERIFY_ENV = "PRIME_ENGINE_DP_SYNC_SHM_VERIFY"
RING = 64  # rounds kept in flight
_SLOT = 64  # bytes per rank and round: int64 round number, then the int32 flags, padded to a cache line
_SPIN_S = 50e-6  # busy-poll this long, then poll with GIL-releasing sleeps

# Set to False to send the sync through gloo again (must change on every rank at the same sync).
ACTIVE = True
# Also run the gloo all-reduce at every sync and compare (PRIME_ENGINE_DP_SYNC_SHM_VERIFY=1; like ACTIVE, must change
# on every rank at the same sync).
VERIFY = os.environ.get(VERIFY_ENV) == "1"


def engine_dp_sync_shm_enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.prime_rl.engine_dp_sync_shm")


class ShmDpStateSync:
    """The DP state sync (SUM of [has_unfinished, pending_pause] over the ranks of one host) in shared memory."""

    def __init__(self, path: str, world_size: int, rank: int, create: bool):
        self.world_size, self.rank = world_size, rank
        size = RING * world_size * _SLOT
        if create:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        else:
            fd = os.open(path, os.O_RDWR)
        try:
            self.mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        self.seqs = [
            [ctypes.c_int64.from_buffer(self.mm, (p * world_size + r) * _SLOT) for r in range(world_size)]
            for p in range(RING)
        ]
        self.flags = [
            [
                np.frombuffer(self.mm, dtype=np.int32, count=2, offset=(p * world_size + r) * _SLOT + 8)
                for r in range(world_size)
            ]
            for p in range(RING)
        ]
        self.seq = 0
        self.counts: Counter = Counter()

    def sync(self, has_unfinished: bool, pending_pause: bool, timeout: timedelta | None) -> tuple[bool, bool]:
        """(has_unfinished_global, pause_consensus), the first two results of ``ParallelConfig.sync_dp_state``."""
        self.seq += 1
        seq, p = self.seq, self.seq % RING
        mine = self.flags[p][self.rank]
        mine[0] = int(has_unfinished)
        mine[1] = int(pending_pause)
        # Publish after the flags: x86 does not reorder stores with stores (nor loads with loads).
        self.seqs[p][self.rank].value = seq
        if has_unfinished and not pending_pause:
            # SUM[0] >= 1 (ours), so the engines keep running; SUM[1] <= world - 1 (ours is 0), so no consensus.
            self.counts["local"] += 1
            return True, False
        self.counts["waited"] += 1
        deadline = None if not timeout else time.monotonic() + timeout.total_seconds()
        spin_until = time.perf_counter() + _SPIN_S
        for r in range(self.world_size):
            cell = self.seqs[p][r]
            while (v := cell.value) != seq:
                if v > seq:
                    raise RuntimeError(f"Engine DP sync: rank {r} overwrote round {seq} (now at round {v})")
                if time.perf_counter() > spin_until:
                    time.sleep(0)  # releases the GIL
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError(f"Engine DP sync shared memory: rank {r} did not arrive in {timeout}")
        unfinished = pause = 0
        for r in range(self.world_size):  # fixed rank order, like the gloo sum
            f = self.flags[p][r]
            unfinished += int(f[0])
            pause += int(f[1])
        return unfinished > 0 or pause % self.world_size != 0, pause == self.world_size


def _setup(parallel_config, group, reduce) -> ShmDpStateSync | None:
    """Collective over ``group`` (gloo, via ``reduce``): the same answer on every rank."""
    world, rank = group.size(), group.rank()
    timeout = parallel_config.cpu_distributed_timeout
    ft = bool(getattr(parallel_config, "enable_fault_tolerance", False))
    host = zlib.crc32(f"{socket.gethostname()}:{_boot_id()}".encode()) & 0x7FFFFFFF
    t = torch.zeros(3, world, dtype=torch.int64)
    t[0, rank] = host
    t[1, rank] = int(platform.machine() == "x86_64" and not ft)
    if rank == 0:
        t[2, 0] = int.from_bytes(os.urandom(6), "little")
    reduce(t, group, timeout=timeout)
    if not (bool((t[0] == t[0, 0]).all()) and bool((t[1] == 1).all())):
        _logger().info("Engine DP sync shared memory off: DP group spans hosts, is not x86, or is fault tolerant")
        return None
    path = f"/dev/shm/prime-engdpsync-{int(t[2, 0]):012x}"
    ok = torch.zeros(1, world, dtype=torch.int64)
    impl = None
    if rank == 0:
        try:
            impl = ShmDpStateSync(path, world, rank, create=True)
            ok[0, rank] = 1
        except OSError as e:
            _logger().warning(f"Engine DP sync shared memory off: cannot create {path}: {e}")
    reduce(ok, group, timeout=timeout)  # created
    if not bool(ok[0, 0]):
        return None
    ok.zero_()
    if rank != 0:
        try:
            impl = ShmDpStateSync(path, world, rank, create=False)
            ok[0, rank] = 1
        except OSError as e:
            _logger().warning(f"Engine DP sync shared memory: cannot open {path}: {e}")
    else:
        ok[0, rank] = 1
    reduce(ok, group, timeout=timeout)  # opened
    if rank == 0:
        try:
            os.unlink(path)
        except OSError:
            pass
    if not bool((ok == 1).all()):
        _logger().warning("Engine DP sync shared memory off: a rank could not map the segment")
        return None
    _logger().info(f"Engine DP state sync through shared memory ({world} ranks on this host)")
    return impl


# DP group id -> (group, its shared-memory sync or None for gloo), set up at the group's first sync.
_IMPLS: dict[int, tuple[object, ShmDpStateSync | None]] = {}


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


def monkey_patch_engine_dp_sync_shared_memory() -> None:
    """Route ``ParallelConfig.sync_dp_state`` (the EngineCore busy loop's DP sync) through node-local shared memory."""
    from vllm.config import parallel
    from vllm.distributed.utils import cpu_all_reduce_

    PC = parallel.ParallelConfig
    if getattr(PC, "_prime_engine_dp_sync_shm", False):
        return
    PC._prime_engine_dp_sync_shm = True
    sync_dp_state = PC.sync_dp_state
    impls = _IMPLS
    vcounts: Counter = Counter()
    last = [time.monotonic()]

    def patched(self, dp_group, has_unfinished: bool, pending_pause: bool, scheduler_state=None):
        if scheduler_state is not None:  # on every rank and step, or never
            return sync_dp_state(self, dp_group, has_unfinished, pending_pause, scheduler_state)
        entry = impls.get(id(dp_group))
        if entry is None or entry[0] is not dp_group:
            entry = impls[id(dp_group)] = (dp_group, _setup(self, dp_group, cpu_all_reduce_))
        impl = entry[1]
        if impl is None or not ACTIVE:
            return sync_dp_state(self, dp_group, has_unfinished, pending_pause)
        out = (*impl.sync(has_unfinished, pending_pause, self.cpu_distributed_timeout), None)
        if VERIFY:
            ref = sync_dp_state(self, dp_group, has_unfinished, pending_pause)
            vcounts["equal" if ref == out else "mismatch"] += 1
            if ref != out:
                _logger().error(f"Engine DP sync shared memory gave {out}, gloo {ref} (round {impl.seq})")
            now = time.monotonic()
            if now - last[0] > 60:
                last[0] = now
                _logger().info(f"Engine DP sync shared memory verify: {dict(vcounts)}, {dict(impl.counts)}")
        return out

    PC.sync_dp_state = patched
