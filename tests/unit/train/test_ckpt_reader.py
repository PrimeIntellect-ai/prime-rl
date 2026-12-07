from pathlib import Path
from unittest.mock import patch

import obstore
import pytest
import torch
from obstore.exceptions import GenericError, NotFoundError
from obstore.store import LocalStore
from torch.distributed.checkpoint import FileSystemWriter
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import LoadItemType, ReadItem
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save

from prime_rl.trainer.ckpt_reader import StreamingObjectStoreReader, plan_spans
from prime_rl.trainer.ckpt_sync import read_sync_progress


def _make_read_item(name: str, item_type: LoadItemType = LoadItemType.TENSOR) -> ReadItem:
    idx = MetadataIndex(name)
    return ReadItem(
        type=item_type,
        dest_index=idx,
        dest_offsets=torch.Size([0]),
        storage_index=idx,
        storage_offsets=torch.Size([0]),
        lengths=torch.Size([4]),
    )


def test_plan_spans_coalesces_nearby_chunks_and_splits_on_gap_or_cap() -> None:
    a, b, c, d, big = (_make_read_item(name) for name in ("a", "b", "c", "d", "big"))
    dup_a = ReadItem(
        type=LoadItemType.TENSOR,
        dest_index=MetadataIndex("a_copy"),
        dest_offsets=torch.Size([0]),
        storage_index=a.storage_index,
        storage_offsets=torch.Size([0]),
        lengths=torch.Size([4]),
    )
    storage_data = {
        a.storage_index: _StorageInfo("__0_0.distcp", offset=0, length=100),
        b.storage_index: _StorageInfo("__0_0.distcp", offset=100, length=150),
        c.storage_index: _StorageInfo("__0_0.distcp", offset=300, length=50),  # gap 50 <= 64 -> coalesced
        d.storage_index: _StorageInfo("__0_0.distcp", offset=500, length=100),  # gap 150 > 64 -> new span
        big.storage_index: _StorageInfo("__0_0.distcp", offset=600, length=800),  # > max_span 512 -> standalone span
    }

    spans = plan_spans(
        [d, c, a, dup_a, big, b],
        storage_data,
        coalesce_gap_bytes=64,
        max_span_bytes=512,
    )

    assert [(s.start, s.end, len(s.chunks)) for s in spans] == [
        (0, 350, 3),
        (500, 600, 1),
        (600, 1400, 1),
    ]
    # Duplicate ReadItems targeting the same storage chunk share one _Chunk entry.
    assert len(spans[0].chunks[0].items) == 2


def test_plan_spans_rejects_transformed_storage() -> None:
    item = _make_read_item("x")
    storage_data = {item.storage_index: _StorageInfo("__0_0.distcp", 0, 16, transform_descriptors=("zstd",))}

    with pytest.raises(ValueError, match="transformed storage"):
        plan_spans([item], storage_data)


def test_streaming_reader_round_trips_tensors_and_bytes_with_tight_budget(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "remote"
    trainer_dir = ckpt_root / "step_5" / "trainer"
    trainer_dir.mkdir(parents=True)

    saved = {
        "model": {
            "w1": torch.arange(2048, dtype=torch.float32).reshape(64, 32),
            "w2": torch.linspace(-1.0, 1.0, 4096, dtype=torch.bfloat16).reshape(64, 64),
        },
        "optimizer": {
            "m1": torch.randn(64, 32),
            "step": 5,
        },
        "progress": {"step": 5, "total_tokens": 12345},
    }
    dcp_save(saved, storage_writer=FileSystemWriter(trainer_dir), no_dist=True)

    loaded = {
        "model": {
            "w1": torch.zeros_like(saved["model"]["w1"]),
            "w2": torch.zeros_like(saved["model"]["w2"]),
        },
        "optimizer": {
            "m1": torch.zeros_like(saved["optimizer"]["m1"]),
            "step": 0,
        },
        "progress": {"step": 0, "total_tokens": 0},
    }
    progress_dir = tmp_path / "local_ckpts"
    reader = StreamingObjectStoreReader(
        LocalStore(ckpt_root),
        "step_5/trainer",
        step=5,
        progress_dir=progress_dir,
        is_master=True,
        # Force multi-part range splitting and oversized-chunk budget admission.
        coalesce_gap_bytes=64,
        max_range_bytes=1024,
        max_in_flight_bytes=512,
    )
    dcp_load(loaded, storage_reader=reader, no_dist=True)

    assert torch.equal(loaded["model"]["w1"], saved["model"]["w1"])
    assert torch.equal(loaded["model"]["w2"], saved["model"]["w2"])
    assert torch.equal(loaded["optimizer"]["m1"], saved["optimizer"]["m1"])
    assert loaded["optimizer"]["step"] == 5
    assert loaded["progress"] == {"step": 5, "total_tokens": 12345}
    # Progress file is cleared once streaming finishes, and no .distcp shards were written locally.
    assert read_sync_progress(progress_dir) is None
    assert not list(progress_dir.glob("**/*.distcp"))


def test_streaming_reader_skips_unrequested_optimizer_shards(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "remote"
    trainer_dir = ckpt_root / "step_2" / "trainer"
    trainer_dir.mkdir(parents=True)

    # Save weights and optimizer into separate files via two write passes? Use CheckpointWriter-style small max_file_bytes
    # by saving with FileSystemWriter(thread_count=1) and verifying only model bytes are read when loading model-only.
    model_tensor = torch.arange(1024, dtype=torch.float32)
    optim_tensor = torch.arange(1024 * 64, dtype=torch.float32)  # 256 KiB optimizer tensor
    dcp_save(
        {"model": {"w": model_tensor}, "optim": {"m": optim_tensor}},
        storage_writer=FileSystemWriter(trainer_dir),
        no_dist=True,
    )

    fetched_bytes = 0
    real_get_range_async = obstore.get_range_async

    async def counting_get_range(store, key, *, start, end):
        nonlocal fetched_bytes
        fetched_bytes += end - start
        return await real_get_range_async(store, key, start=start, end=end)

    target = {"model": {"w": torch.zeros_like(model_tensor)}}
    reader = StreamingObjectStoreReader(LocalStore(ckpt_root), "step_2/trainer", coalesce_gap_bytes=0)
    with patch.object(obstore, "get_range_async", side_effect=counting_get_range):
        dcp_load(target, storage_reader=reader, no_dist=True)

    assert torch.equal(target["model"]["w"], model_tensor)
    # Optimizer tensor alone is 256 KiB; model-only load must fetch only the ~4 KiB model tensor entry.
    assert fetched_bytes < 32 * 1024


def test_streaming_reader_retries_transient_range_errors_and_fails_fast_on_not_found(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "remote"
    trainer_dir = ckpt_root / "step_1" / "trainer"
    trainer_dir.mkdir(parents=True)
    expected = torch.arange(128, dtype=torch.float32)
    dcp_save({"w": expected}, storage_writer=FileSystemWriter(trainer_dir), no_dist=True)

    real_get_range_async = obstore.get_range_async
    attempts = 0

    async def flaky_get_range(store, key, *, start, end):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise GenericError("transient R2 reset")
        return await real_get_range_async(store, key, start=start, end=end)

    target = {"w": torch.zeros_like(expected)}
    reader = StreamingObjectStoreReader(LocalStore(ckpt_root), "step_1/trainer", max_retries=3, retry_base_seconds=0.0)
    with patch.object(obstore, "get_range_async", side_effect=flaky_get_range):
        dcp_load(target, storage_reader=reader, no_dist=True)

    assert attempts == 2
    assert torch.equal(target["w"], expected)

    # Non-retryable NotFoundError must fail immediately on the first attempt.
    not_found_calls = 0

    async def missing_get_range(store, key, *, start, end):
        nonlocal not_found_calls
        not_found_calls += 1
        raise NotFoundError("missing shard")

    reader2 = StreamingObjectStoreReader(LocalStore(ckpt_root), "step_1/trainer", max_retries=4, retry_base_seconds=0.0)
    with (
        patch.object(obstore, "get_range_async", side_effect=missing_get_range),
        pytest.raises(CheckpointException, match="missing shard"),
    ):
        dcp_load({"w": torch.zeros_like(expected)}, storage_reader=reader2, no_dist=True)
    assert not_found_calls == 1


def test_streaming_reader_cancels_slow_siblings_on_failure_and_consumer_error(tmp_path: Path) -> None:
    import asyncio
    import time

    ckpt_root = tmp_path / "remote"
    trainer_dir = ckpt_root / "step_1" / "trainer"
    trainer_dir.mkdir(parents=True)
    w1 = torch.arange(1024, dtype=torch.float32)
    w2 = torch.arange(1024, dtype=torch.float32)
    dcp_save({"w1": w1, "w2": w2}, storage_writer=FileSystemWriter(trainer_dir), no_dist=True)

    # One span fails immediately while a sibling sleeps for 30s; read must fail fast (<2s), not wait.
    call_idx = 0

    async def fail_fast_with_slow_sibling(store, key, *, start, end):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if idx == 0:
            await asyncio.sleep(30.0)
        raise NotFoundError("boom")

    reader = StreamingObjectStoreReader(
        LocalStore(ckpt_root),
        "step_1/trainer",
        coalesce_gap_bytes=0,
        max_range_bytes=512,
        max_retries=1,
        retry_base_seconds=0.0,
    )
    t0 = time.monotonic()
    with (
        patch.object(obstore, "get_range_async", side_effect=fail_fast_with_slow_sibling),
        pytest.raises(CheckpointException, match="boom"),
    ):
        dcp_load({"w1": torch.zeros_like(w1), "w2": torch.zeros_like(w2)}, storage_reader=reader, no_dist=True)
    assert time.monotonic() - t0 < 2.0

    # Consumer-side failure (e.g. shape mismatch on first span) must cancel remaining slow fetches promptly.
    real_get_range_async = obstore.get_range_async
    call_idx = 0

    async def first_fast_second_slow(store, key, *, start, end):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if idx == 0:
            return await real_get_range_async(store, key, start=start, end=end)
        await asyncio.sleep(30.0)
        return await real_get_range_async(store, key, start=start, end=end)

    reader2 = StreamingObjectStoreReader(
        LocalStore(ckpt_root),
        "step_1/trainer",
        coalesce_gap_bytes=0,
        max_range_bytes=64,
    )
    t0 = time.monotonic()
    with (
        patch.object(obstore, "get_range_async", side_effect=first_fast_second_slow),
        pytest.raises(CheckpointException),
    ):
        # Wrong shape for w1 triggers consumer-side failure on the first span.
        dcp_load(
            {"w1": torch.zeros(1, dtype=torch.float32), "w2": torch.zeros_like(w2)},
            storage_reader=reader2,
            no_dist=True,
        )
    assert time.monotonic() - t0 < 2.0
