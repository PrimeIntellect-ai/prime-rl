import os
import random
import socket
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
ROUNDS = 400  # several wraps of the slot ring


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, port: int):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    return dist.new_group(backend="gloo")


def _reference(pg, has_unfinished: bool, pending_pause: bool) -> tuple[bool, bool, None]:
    t = torch.tensor([int(has_unfinished), int(pending_pause)], dtype=torch.int32)
    dist.all_reduce(t, group=pg)
    return bool(t[0] > 0 or t[1] % WORLD != 0), bool(t[1] == WORLD), None


def _patched(rank: int, port: int, out):
    from vllm.config.parallel import ParallelConfig

    from prime_rl.inference.vllm import engine_dp_sync_shm

    pg = _init(rank, port)
    engine_dp_sync_shm.monkey_patch_engine_dp_sync_shared_memory()
    cfg = SimpleNamespace(cpu_distributed_timeout=None, enable_fault_tolerance=False)
    rng = random.Random(rank)
    flags = random.Random(1234)  # same draws on every rank: each rank picks its own column
    mismatches = waited = local = 0
    for _ in range(ROUNDS):
        row = [(flags.random() < 0.7, flags.random() < 0.2) for _ in range(WORLD)]
        if flags.random() < 0.1:  # some rounds where every rank wants to pause
            row = [(flags.random() < 0.5, True) for _ in range(WORLD)]
        hu, pp = row[rank]
        if rng.random() < 0.3:
            time.sleep(rng.random() * 2e-3)  # arrive out of order
        got = ParallelConfig.sync_dp_state(cfg, pg, hu, pp)
        mismatches += int(got != _reference(pg, hu, pp))
    # A scheduler that gathers its state needs every rank's row, which only gloo carries.
    states = ParallelConfig.sync_dp_state(cfg, pg, True, False, scheduler_state=[float(rank)])[2]
    mismatches += int(states != [[float(r)] for r in range(WORLD)])
    impl = next(iter(engine_dp_sync_shm._IMPLS.values()))[1]
    if impl is not None:
        waited, local = impl.counts.get("waited", 0), impl.counts.get("local", 0)
    out.put((rank, mismatches, impl is not None, waited, local))
    dist.destroy_process_group()


def _two_hosts(rank: int, port: int, out):
    from vllm.distributed.utils import cpu_all_reduce_

    from prime_rl.inference.vllm import engine_dp_sync_shm

    pg = _init(rank, port)
    host = socket.gethostname()
    engine_dp_sync_shm.socket.gethostname = lambda: host if rank < 2 else host + "-other"
    cfg = SimpleNamespace(cpu_distributed_timeout=None, enable_fault_tolerance=False)
    impl = engine_dp_sync_shm._setup(cfg, pg, cpu_all_reduce_)
    out.put((rank, impl is None))
    dist.destroy_process_group()


def _run(fn):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=fn, args=(r, port, out)) for r in range(WORLD)]
    for p in procs:
        p.start()
    res = sorted(out.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    return res


@pytest.mark.skipif(os.uname().machine != "x86_64", reason="shared-memory path is x86-only")
def test_engine_dp_sync_matches_gloo():
    res = _run(_patched)
    for rank, mismatches, uses_shm, waited, local in res:
        assert uses_shm, rank
        assert mismatches == 0, (rank, mismatches)
        assert waited + local == ROUNDS and waited > 0 and local > 0, (rank, waited, local)


def test_engine_dp_sync_falls_back_across_hosts():
    assert all(off for _, off in _run(_two_hosts))


def test_ring_overwrite_raises(tmp_path):
    from prime_rl.inference.vllm import engine_dp_sync_shm as m

    path = str(tmp_path / "seg")
    a = m.ShmDpStateSync(path, 2, 0, create=True)
    b = m.ShmDpStateSync(path, 2, 1, create=False)
    # rank 0 runs RING rounds ahead without waiting (busy), then rank 1 (idle) waits for round 1
    for _ in range(m.RING + 1):
        assert a.sync(True, False, None) == (True, False)
    with pytest.raises(RuntimeError, match="overwrote"):
        b.sync(False, False, None)
