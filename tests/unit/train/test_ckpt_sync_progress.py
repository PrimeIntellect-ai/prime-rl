from pathlib import Path

import obstore
import pytest
from obstore.store import LocalStore

from prime_rl.trainer import ckpt_sync
from prime_rl.trainer.ckpt_sync import (
    CheckpointSync,
    _upload_total_bytes,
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
    updates = []
    sync = CheckpointSync(
        remote, ckpt_dir, node_rank=0, num_nodes=num_nodes, ranks_per_node=ranks_per_node, on_progress=updates.append
    )
    sync.upload(step)

    assert updates[-1] is None
    snapshots = updates[:-1]
    expected_total = num_nodes * ranks_per_node * 1000 + 200 + 100 + 50
    assert snapshots
    assert all(s["bytes_total"] == expected_total for s in snapshots)
    assert all(0 <= s["bytes_transferred"] <= s["bytes_total"] for s in snapshots)

    # After extra files (300B) + 1 of node 0's 2 shards (1000 * 4 = 4000B) finish, progress is ~51% (not clamped to 100%).
    mid = next(s for s in snapshots if s["bytes_transferred"] == 4300)
    assert mid["bytes_transferred"] < mid["bytes_total"]
    assert mid["rate_bytes_per_sec"] > 0
    assert mid["eta_seconds"] == (expected_total - 4300) // mid["rate_bytes_per_sec"]
    assert not list(ckpt_dir.rglob(".sync_progress.json"))


def test_download_reports_and_clears_in_memory(tmp_path, remote):
    obstore.put(remote, "step_6/trainer/__0_0.distcp", b"x" * 4096)
    obstore.put(remote, "step_6/trainer/.metadata", b"meta")
    updates = []
    sync = CheckpointSync(remote, tmp_path, node_rank=0, num_nodes=1, ranks_per_node=1, on_progress=updates.append)
    assert sync.pull(6) == "pulled 6"
    assert updates[0]["direction"] == "download"
    assert updates[-2]["bytes_transferred"] == 4096
    assert updates[-1] is None
    assert not list(tmp_path.rglob(".sync_progress.json"))
