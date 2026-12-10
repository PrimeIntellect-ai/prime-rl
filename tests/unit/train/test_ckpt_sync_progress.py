import asyncio
import json
import time
from pathlib import Path

import obstore
import pytest
from obstore.store import LocalStore

from prime_rl.trainer import ckpt_sync
from prime_rl.trainer.ckpt_sync import (
    PROGRESS_FILE,
    CheckpointSync,
    _upload_total_bytes,
    read_sync_progress,
)
from prime_rl.utils.pathing import get_step_path


@pytest.fixture
def remote(tmp_path: Path) -> LocalStore:
    (tmp_path / "remote").mkdir()
    return LocalStore(tmp_path / "remote")


def _write_file(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_upload_total_bytes_shared_vs_node_local(tmp_path: Path) -> None:
    step_dir = get_step_path(tmp_path, 3)
    trainer_dir = step_dir / "trainer"
    config = _write_file(step_dir / "config.json", 200)
    mapping = _write_file(trainer_dir / "mapping.json", 100)
    metadata = _write_file(trainer_dir / ".metadata", 50)
    extra_files = [config, mapping]

    # Single node: exact sum.
    r0 = _write_file(trainer_dir / "__0_0.distcp", 1000)
    assert _upload_total_bytes([r0], [r0], extra_files, metadata, num_nodes=1) == 1350

    # Multi-node shared FS: all 4 nodes' shards exist on disk (even with uneven sizes).
    r1 = _write_file(trainer_dir / "__1_0.distcp", 1200)
    r2 = _write_file(trainer_dir / "__2_0.distcp", 800)
    r3 = _write_file(trainer_dir / "__3_0.distcp", 1100)
    assert _upload_total_bytes([r0], [r0, r1, r2, r3], extra_files, metadata, num_nodes=4) == 4450

    # Multi-node node-local /data: only node 0's shard + dataloader file exist on disk; other nodes' shards do not.
    dl0 = _write_file(trainer_dir / "dataloader" / "rank_0.pt", 300)
    missing = [trainer_dir / f"__{rank}_0.distcp" for rank in range(1, 4)]
    for path in missing:
        path.unlink()
    expected = (1000 + 300) * 4 + 200 + 100 + 50
    assert _upload_total_bytes([r0, dl0], [r0, *missing, dl0], extra_files, metadata, num_nodes=4) == expected


@pytest.mark.parametrize("shared_fs", [True, False], ids=["shared_fs", "node_local"])
def test_multinode_upload_progress_bounds_and_eta(
    tmp_path: Path, remote: LocalStore, monkeypatch: pytest.MonkeyPatch, shared_fs: bool
) -> None:
    num_nodes = 4
    ranks_per_node = 2
    step = 7
    ckpt_dir = tmp_path / "run"
    step_dir = get_step_path(ckpt_dir, step)
    trainer_dir = step_dir / "trainer"

    # Node 0 has 2 shards of 1000 bytes each; each of the other 3 nodes has the same.
    _write_file(step_dir / "config.json", 200)
    _write_file(trainer_dir / "mapping.json", 100)
    _write_file(trainer_dir / ".metadata", 50)
    for rank in range(ranks_per_node):
        _write_file(trainer_dir / f"__{rank}_0.distcp", 1000)

    # Pre-populate other nodes' uploads in remote; only write them on node 0's disk for shared_fs.
    for rank in range(ranks_per_node, num_nodes * ranks_per_node):
        if shared_fs:
            _write_file(trainer_dir / f"__{rank}_0.distcp", 1000)
        obstore.put(remote, f"step_{step}/trainer/__{rank}_0.distcp", b"x" * 1000)

    def fake_split_rank_files(path: Path, ranks: range) -> tuple[list[Path], list[Path]]:
        return ([path / f"__{rank}_0.distcp" for rank in ranks], [])

    monkeypatch.setattr(ckpt_sync, "_split_rank_files", fake_split_rank_files)
    monkeypatch.setattr(ckpt_sync, "PROGRESS_WRITE_INTERVAL_SECONDS", 0.01)

    snapshots: list[dict] = []
    real_put_async = obstore.put_async
    shard_order = 0

    async def tracked_put_async(store, key, file, **kwargs):
        nonlocal shard_order
        # Stagger node 0's two shards so the first completes cleanly before the second, giving a mid-upload snapshot.
        if key.endswith(".distcp"):
            my_order = shard_order
            shard_order += 1
            await asyncio.sleep(0.02 if my_order == 0 else 0.08)
        result = await real_put_async(store, key, file, **kwargs)
        # Let the caller's post-put update run before sampling on the next put/yield.
        return result

    real_update = ckpt_sync._ProgressReporter.update
    shifted = False

    def capture_update(self, bytes_transferred: int, *, force: bool = False) -> None:
        nonlocal shifted
        if not shifted:
            # Backdate start so elapsed time yields a non-zero integer ETA in a fast test.
            self.started_at -= 10.0
            shifted = True
        real_update(self, bytes_transferred, force=force)
        progress = read_sync_progress(ckpt_dir)
        if progress is not None:
            snapshots.append(progress)

    monkeypatch.setattr(obstore, "put_async", tracked_put_async)
    monkeypatch.setattr(ckpt_sync._ProgressReporter, "update", capture_update)

    sync = CheckpointSync(remote, ckpt_dir, node_rank=0, num_nodes=num_nodes, ranks_per_node=ranks_per_node)
    sync.upload(step)

    expected_total = num_nodes * ranks_per_node * 1000 + 200 + 100 + 50
    assert snapshots
    assert all(s["bytes_total"] == expected_total for s in snapshots)
    assert all(0 <= s["bytes_transferred"] <= s["bytes_total"] for s in snapshots)

    # After extra files (300B) + 1 of node 0's 2 shards (1000 * 4 = 4000B) finish, progress is ~51% (not clamped to 100%).
    mid = next(s for s in snapshots if s["bytes_transferred"] == 4300)
    assert mid["bytes_transferred"] < mid["bytes_total"]
    assert mid["rate_bytes_per_sec"] > 0
    assert mid["eta_seconds"] is not None and mid["eta_seconds"] > 0
    assert mid["eta_seconds"] == int((expected_total - 4300) / mid["rate_bytes_per_sec"])
    assert read_sync_progress(ckpt_dir) is None


def test_large_shard_upload_heartbeat_prevents_stale_expiry(
    tmp_path: Path, remote: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = 4
    ckpt_dir = tmp_path / "run"
    step_dir = get_step_path(ckpt_dir, step)
    trainer_dir = step_dir / "trainer"
    shard = _write_file(trainer_dir / "__0_0.distcp", 4096)
    _write_file(trainer_dir / ".metadata", 50)

    monkeypatch.setattr(ckpt_sync, "_split_rank_files", lambda path, ranks: ([shard], []))
    monkeypatch.setattr(ckpt_sync, "PROGRESS_WRITE_INTERVAL_SECONDS", 0.05)

    max_age = 0.15
    real_put_async = obstore.put_async
    sampled: list[dict | None] = []

    async def slow_put_async(store, key, file, **kwargs):
        if key.endswith(".distcp"):
            # Outlasts max_age by >2x while a single shard is in flight.
            for _ in range(4):
                await asyncio.sleep(0.09)
                sampled.append(read_sync_progress(ckpt_dir, max_age_seconds=max_age))
        return await real_put_async(store, key, file, **kwargs)

    monkeypatch.setattr(obstore, "put_async", slow_put_async)

    sync = CheckpointSync(remote, ckpt_dir, node_rank=0, num_nodes=1, ranks_per_node=1)
    sync.upload(step)

    assert len(sampled) == 4
    assert all(entry is not None for entry in sampled)
    timestamps = [entry["updated_at"] for entry in sampled if entry is not None]
    assert timestamps[-1] > timestamps[0]
    assert read_sync_progress(ckpt_dir, max_age_seconds=max_age) is None


def test_slow_download_heartbeat_prevents_stale_expiry(
    tmp_path: Path, remote: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = 6
    ckpt_dir = tmp_path / "fresh"
    obstore.put(remote, f"step_{step}/trainer/__0_0.distcp", b"x" * 4096)
    obstore.put(remote, f"step_{step}/trainer/.metadata", b"meta")

    monkeypatch.setattr(ckpt_sync, "PROGRESS_WRITE_INTERVAL_SECONDS", 0.05)

    max_age = 0.15
    real_get_range_async = obstore.get_range_async
    sampled: list[dict | None] = []

    async def slow_get_range_async(store, key, *, start, end):
        for _ in range(4):
            await asyncio.sleep(0.09)
            sampled.append(read_sync_progress(ckpt_dir, max_age_seconds=max_age))
        return await real_get_range_async(store, key, start=start, end=end)

    monkeypatch.setattr(obstore, "get_range_async", slow_get_range_async)

    sync = CheckpointSync(remote, ckpt_dir, node_rank=0, num_nodes=1, ranks_per_node=1)
    assert sync.pull(step) == f"pulled {step}"

    assert len(sampled) == 4
    assert all(entry is not None and entry["direction"] == "download" for entry in sampled)
    timestamps = [entry["updated_at"] for entry in sampled if entry is not None]
    assert timestamps[-1] > timestamps[0]
    assert read_sync_progress(ckpt_dir, max_age_seconds=max_age) is None


def test_read_sync_progress_drops_stale_file(tmp_path: Path) -> None:
    (tmp_path / PROGRESS_FILE).write_text(
        json.dumps(
            {
                "step": 1,
                "direction": "upload",
                "bytes_transferred": 100,
                "bytes_total": 1000,
                "rate_bytes_per_sec": 10,
                "eta_seconds": 90,
                "updated_at": time.time() - 120,
            }
        )
    )
    assert read_sync_progress(tmp_path) is None
