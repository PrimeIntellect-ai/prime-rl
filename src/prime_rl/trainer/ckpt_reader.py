"""Streaming PyTorch DCP ``StorageReader`` backed by ``obstore`` range reads.

Each rank reads only the byte ranges of its own DCP ``LoadPlan`` directly from object storage into trainer tensors,
without staging ``.distcp`` shards on disk. Nearby ranges within the same ``.distcp`` file are coalesced into bounded
spans, fetched concurrently under a strict per-rank host-memory budget, and pipelined into CPU/GPU target tensors.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import obstore
import torch
from obstore.exceptions import BaseError, NotFoundError, PermissionDeniedError, UnauthenticatedError
from obstore.store import ObjectStore
from torch.distributed._shard._utils import narrow_tensor_by_index
from torch.distributed.checkpoint import LoadPlan, LoadPlanner, StorageReader
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, StorageMeta
from torch.distributed.checkpoint.planner import LoadItemType, ReadItem
from torch.futures import Future

from prime_rl.trainer.ckpt_sync import SyncProgressReporter
from prime_rl.trainer.dcp_safety import load_dcp_metadata
from prime_rl.utils.ckpt_store import TRAINER_METADATA_FILE as METADATA_FILE
from prime_rl.utils.logger import get_logger

# Merge nearby ranges within one .distcp file so small tensors/metadata do not fire thousands of tiny HTTP GETs.
COALESCE_GAP_BYTES = 4 << 20
# Split large spans into concurrent 32 MiB byte ranges so R2/S3 saturates per-node NIC bandwidth.
MAX_RANGE_BYTES = 32 << 20
# Cap buffered raw bytes in host RAM per rank so multi-TB checkpoints with optimizer state never OOM host memory.
MAX_IN_FLIGHT_BYTES = 2 << 30
# Target aggregate in-flight range requests per node, divided evenly across local ranks.
NODE_PARTS_IN_FLIGHT = 256
MIN_PARTS_PER_RANK = 8
MAX_RANGE_RETRIES = 4
RETRY_BASE_SECONDS = 0.5

_NON_RETRYABLE_OBSTORE_ERRORS = (NotFoundError, PermissionDeniedError, UnauthenticatedError, FileNotFoundError)


@dataclass(frozen=True)
class _Chunk:
    relative_path: str
    offset: int
    length: int
    items: tuple[ReadItem, ...]

    @property
    def end(self) -> int:
        return self.offset + self.length

    @property
    def is_bytes(self) -> bool:
        return self.items[0].type == LoadItemType.BYTE_IO


@dataclass(frozen=True)
class _Span:
    relative_path: str
    start: int
    end: int
    chunks: tuple[_Chunk, ...]

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class _ReadySpan:
    span: _Span
    data: Any


@dataclass(frozen=True)
class _Failed:
    error: BaseException


@dataclass(frozen=True)
class _Done:
    pass


_QueueMessage = _ReadySpan | _Failed | _Done


def plan_spans(
    items: list[ReadItem],
    storage_data: dict[MetadataIndex, _StorageInfo],
    *,
    coalesce_gap_bytes: int = COALESCE_GAP_BYTES,
    max_span_bytes: int = MAX_RANGE_BYTES,
) -> list[_Span]:
    """Group ``ReadItem``s by unique storage chunk and coalesce nearby chunks per file into bounded byte spans."""
    grouped: dict[tuple[str, int, int], list[ReadItem]] = {}
    for item in items:
        info = storage_data[item.storage_index]
        if info.transform_descriptors:
            raise ValueError(f"{info.relative_path}: transformed storage {info.transform_descriptors} is not supported")
        key = (info.relative_path, info.offset, info.length)
        grouped.setdefault(key, []).append(item)

    per_file: dict[str, list[_Chunk]] = {}
    for (relative_path, offset, length), chunk_items in grouped.items():
        per_file.setdefault(relative_path, []).append(_Chunk(relative_path, offset, length, tuple(chunk_items)))

    spans: list[_Span] = []
    for relative_path in sorted(per_file):
        chunks = sorted(per_file[relative_path], key=lambda chunk: (chunk.offset, chunk.length))
        current: list[_Chunk] = []
        span_start = 0
        span_end = 0
        for chunk in chunks:
            if not current:
                current = [chunk]
                span_start = chunk.offset
                span_end = chunk.end
                continue
            gap = chunk.offset - span_end
            merged_end = max(span_end, chunk.end)
            if gap <= coalesce_gap_bytes and merged_end - span_start <= max_span_bytes:
                current.append(chunk)
                span_end = merged_end
            else:
                spans.append(_Span(relative_path, span_start, span_end, tuple(current)))
                current = [chunk]
                span_start = chunk.offset
                span_end = chunk.end
        if current:
            spans.append(_Span(relative_path, span_start, span_end, tuple(current)))
    return spans


class _ByteBudget:
    """Thread-safe host-RAM byte budget shared between the asyncio fetcher thread and the main trainer thread."""

    def __init__(self, limit: int, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        self._limit = max(1, limit)
        self._loop = loop
        self._stop = stop
        self._lock = threading.Lock()
        self._in_flight = 0
        self._wake = asyncio.Event()

    async def acquire(self, nbytes: int) -> None:
        while True:
            if self._stop.is_set():
                raise asyncio.CancelledError
            with self._lock:
                # Always admit when nothing is in flight so a single chunk larger than limit still makes progress.
                if self._in_flight == 0 or self._in_flight + nbytes <= self._limit:
                    self._in_flight += nbytes
                    return
                self._wake.clear()
            await self._wake.wait()

    def release(self, nbytes: int) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - nbytes)
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._wake.set)

    def wake(self) -> None:
        with self._lock:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._wake.set)


async def _get_range_with_retry(
    remote: ObjectStore,
    key: str,
    start: int,
    end: int,
    *,
    max_retries: int = MAX_RANGE_RETRIES,
    retry_base_seconds: float = RETRY_BASE_SECONDS,
) -> obstore.Bytes:
    for attempt in range(max_retries):
        try:
            part = await obstore.get_range_async(remote, key, start=start, end=end)
            expected = end - start
            if len(part) != expected:
                raise OSError(f"Short range read for {key}[{start}:{end}]: got {len(part)} bytes, expected {expected}")
            return part
        except _NON_RETRYABLE_OBSTORE_ERRORS:
            raise
        except (BaseError, TimeoutError, OSError) as err:
            if attempt + 1 >= max_retries:
                raise
            delay = retry_base_seconds * (2**attempt)
            get_logger().warning(
                f"Retrying range read {key}[{start}:{end}] after transient error ({attempt + 1}/{max_retries}): {err}"
            )
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


class StreamingObjectStoreReader(StorageReader):
    """Stream PyTorch DCP ``LoadPlan`` byte ranges directly from an ``obstore.ObjectStore`` into trainer tensors."""

    def __init__(
        self,
        remote: ObjectStore,
        prefix: str,
        *,
        metadata: Metadata | None = None,
        step: int | None = None,
        progress_dir: Path | None = None,
        world_size: int = 1,
        local_world_size: int = 1,
        is_master: bool = False,
        coalesce_gap_bytes: int = COALESCE_GAP_BYTES,
        max_range_bytes: int = MAX_RANGE_BYTES,
        max_in_flight_bytes: int = MAX_IN_FLIGHT_BYTES,
        parts_in_flight: int | None = None,
        max_retries: int = MAX_RANGE_RETRIES,
        retry_base_seconds: float = RETRY_BASE_SECONDS,
    ) -> None:
        super().__init__()
        self.remote = remote
        self.prefix = prefix.strip("/")
        self._metadata = metadata
        self.step = step
        self.progress_dir = progress_dir
        self.world_size = max(1, world_size)
        self.local_world_size = max(1, local_world_size)
        self.is_master = is_master
        self.coalesce_gap_bytes = coalesce_gap_bytes
        self.max_range_bytes = max_range_bytes
        self.max_in_flight_bytes = max_in_flight_bytes
        self.parts_in_flight = (
            parts_in_flight
            if parts_in_flight is not None
            else max(MIN_PARTS_PER_RANK, NODE_PARTS_IN_FLIGHT // self.local_world_size)
        )
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.storage_data: dict[MetadataIndex, _StorageInfo] = {}
        self.load_id = f"obstore://{self.prefix}"
        self._world_bytes: int | None = None

    def _object_key(self, relative_path: str) -> str:
        rel = relative_path.lstrip("/")
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def reset(self, checkpoint_id: Any = None) -> None:
        self.storage_data = {}
        self._world_bytes = None

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        if self._metadata is None:
            raw = bytes(obstore.get(self.remote, self._object_key(METADATA_FILE)).bytes())
            self._metadata = load_dcp_metadata(raw)
        if getattr(self._metadata, "storage_meta", None) is None:
            self._metadata.storage_meta = StorageMeta()
        self._metadata.storage_meta.load_id = self.load_id
        return self._metadata

    def set_up_storage_reader(self, metadata: Metadata, is_coordinator: bool, *args: Any, **kwargs: Any) -> None:
        self.storage_data = metadata.storage_data

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        self._world_bytes = sum(
            sum(
                span.length
                for span in plan_spans(
                    plan.items,
                    self.storage_data,
                    coalesce_gap_bytes=self.coalesce_gap_bytes,
                    max_span_bytes=self.max_range_bytes,
                )
            )
            for plan in plans
        )
        return plans

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Any) -> bool:
        return False

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        spans = plan_spans(
            plan.items,
            self.storage_data,
            coalesce_gap_bytes=self.coalesce_gap_bytes,
            max_span_bytes=self.max_range_bytes,
        )
        if spans:
            self._stream_spans(spans, planner)
        fut: Future[None] = Future()
        fut.set_result(None)
        return fut

    def _make_progress_reporter(self, local_total_bytes: int) -> tuple[SyncProgressReporter | None, float]:
        if not self.is_master or self.progress_dir is None or self.step is None:
            return None, 1.0
        if self._world_bytes is not None and local_total_bytes > 0:
            total_bytes = self._world_bytes
            scale = self._world_bytes / local_total_bytes
        else:
            total_bytes = local_total_bytes * self.world_size
            scale = float(self.world_size)
        return SyncProgressReporter(self.progress_dir, self.step, "download", total_bytes, enabled=True), scale

    def _stream_spans(self, spans: list[_Span], planner: LoadPlanner) -> None:
        local_total_bytes = sum(span.length for span in spans)
        reporter, progress_scale = self._make_progress_reporter(local_total_bytes)
        ready: queue.Queue[_QueueMessage] = queue.Queue()
        stop = threading.Event()
        budget_holder: list[_ByteBudget] = []
        cancel_holder: list[Callable[[], None]] = []
        setup_ready = threading.Event()

        def fetcher_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            budget = _ByteBudget(self.max_in_flight_bytes, loop, stop)
            active_tasks: set[asyncio.Task[None]] = set()

            def cancel_active() -> None:
                for task in list(active_tasks):
                    if not task.done():
                        task.cancel()

            def cancel_from_main() -> None:
                budget.wake()
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(cancel_active)

            budget_holder.append(budget)
            cancel_holder.append(cancel_from_main)
            setup_ready.set()
            try:
                loop.run_until_complete(
                    self._fetch_spans(spans, budget, active_tasks, ready, stop, reporter, progress_scale)
                )
            except BaseException as err:
                ready.put_nowait(_Failed(err))
            else:
                ready.put_nowait(_Done())
            finally:
                loop.close()

        thread = threading.Thread(target=fetcher_main, name="dcp-stream-fetch", daemon=True)
        thread.start()
        setup_ready.wait()
        budget = budget_holder[0]
        cancel_fetcher = cancel_holder[0]
        pin_cuda = torch.cuda.is_available()
        used_cuda = False
        try:
            while True:
                msg = ready.get()
                if isinstance(msg, _Done):
                    break
                if isinstance(msg, _Failed):
                    raise msg.error
                span, data = msg.span, msg.data
                del msg
                try:
                    if _place_span(span, data, planner, pin_cuda=pin_cuda):
                        used_cuda = True
                finally:
                    # Drop the span's raw bytes before releasing budget so host RSS reflects the budget cap.
                    del data
                    budget.release(span.length)
            if used_cuda:
                torch.cuda.synchronize()
                if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "memory"):
                    torch.accelerator.memory.empty_host_cache()
        finally:
            stop.set()
            cancel_fetcher()
            thread.join()
            if reporter is not None:
                reporter.clear()
            # Drain any spans queued right before cancellation so buffers release promptly.
            while not ready.empty():
                with contextlib.suppress(queue.Empty):
                    ready.get_nowait()

    async def _fetch_spans(
        self,
        spans: list[_Span],
        budget: _ByteBudget,
        tasks: set[asyncio.Task[None]],
        ready: queue.Queue[_QueueMessage],
        stop: threading.Event,
        reporter: SyncProgressReporter | None,
        progress_scale: float,
    ) -> None:
        parts_sem = asyncio.Semaphore(self.parts_in_flight)
        fetched_local = 0

        def on_bytes(count: int) -> None:
            nonlocal fetched_local
            if reporter is not None:
                fetched_local += count
                reporter.update(int(fetched_local * progress_scale))

        if reporter is not None:
            reporter.update(0, force=True)

        errors: list[BaseException] = []

        def cancel_remaining() -> None:
            for task in list(tasks):
                if not task.done():
                    task.cancel()

        def on_done(task: asyncio.Task[None]) -> None:
            tasks.discard(task)
            if not task.cancelled() and (err := task.exception()) is not None:
                errors.append(err)
                stop.set()
                budget.wake()
                cancel_remaining()

        async def fetch_one(span: _Span) -> None:
            try:
                data = await self._fetch_span(span, parts_sem, on_bytes)
                ready.put_nowait(_ReadySpan(span, data))
            except BaseException:
                budget.release(span.length)
                raise

        async with reporter.heartbeat() if reporter is not None else contextlib.nullcontext():
            try:
                for span in spans:
                    if stop.is_set() or errors:
                        break
                    await budget.acquire(span.length)
                    if stop.is_set() or errors:
                        budget.release(span.length)
                        break
                    task = asyncio.create_task(fetch_one(span))
                    tasks.add(task)
                    task.add_done_callback(on_done)
                if stop.is_set() or errors:
                    cancel_remaining()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                elif tasks:
                    await asyncio.gather(*tasks)
            except BaseException:
                cancel_remaining()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if errors:
                    raise errors[0]
                raise
            if errors:
                raise errors[0]

    async def _fetch_span(
        self,
        span: _Span,
        parts_sem: asyncio.Semaphore,
        on_bytes: Callable[[int], None],
    ) -> Any:
        if span.length == 0:
            return b""
        key = self._object_key(span.relative_path)
        if span.length <= self.max_range_bytes:
            async with parts_sem:
                part = await _get_range_with_retry(
                    self.remote,
                    key,
                    span.start,
                    span.end,
                    max_retries=self.max_retries,
                    retry_base_seconds=self.retry_base_seconds,
                )
            on_bytes(span.length)
            return part

        buf = bytearray(span.length)

        async def fetch_part(rel_start: int) -> None:
            rel_end = min(rel_start + self.max_range_bytes, span.length)
            async with parts_sem:
                part = await _get_range_with_retry(
                    self.remote,
                    key,
                    span.start + rel_start,
                    span.start + rel_end,
                    max_retries=self.max_retries,
                    retry_base_seconds=self.retry_base_seconds,
                )
            buf[rel_start:rel_end] = part
            on_bytes(rel_end - rel_start)

        await asyncio.gather(*(fetch_part(offset) for offset in range(0, span.length, self.max_range_bytes)))
        return buf


def _place_span(span: _Span, data: Any, planner: LoadPlanner, *, pin_cuda: bool) -> bool:
    """Decode every chunk in ``span`` and copy each ``ReadItem`` into its planner target tensor."""
    used_cuda = False
    with memoryview(data) as view:
        for chunk in span.chunks:
            rel_start = chunk.offset - span.start
            with view[rel_start : rel_start + chunk.length] as chunk_view:
                if chunk.is_bytes:
                    for item in chunk.items:
                        planner.load_bytes(item, io.BytesIO(chunk_view))
                    continue

                loaded = torch.load(io.BytesIO(chunk_view), map_location="cpu", weights_only=True)
            for item in chunk.items:
                narrowed = narrow_tensor_by_index(loaded, item.storage_offsets, item.lengths)
                target = planner.resolve_tensor(item).detach()
                if target.size() != narrowed.size():
                    raise AssertionError(
                        f"req {item.storage_index} mismatch sizes {target.size()} vs {narrowed.size()}"
                    )
                if target.is_cuda and pin_cuda:
                    target.copy_(narrowed.pin_memory(), non_blocking=True)
                    used_cuda = True
                else:
                    target.copy_(narrowed)
                planner.commit_tensor(item, target)
    return used_cuda
