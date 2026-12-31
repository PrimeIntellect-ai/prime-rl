"""Reads sparse weight updates from the trainer's memory (``docs/sparse-weight-updates.md``). Knows nothing about the
engine that applies them, so it is the reference for other engines.

ModelExpress's generator client installs whole tensors only. This uses its gRPC protocol for leases and metadata, as of
modelexpress 0.10.0.dev20261222, and NIXL for the reads."""

import base64
import hashlib
import json
import threading
import uuid
from collections import defaultdict
from contextlib import contextmanager, suppress
from math import prod
from typing import Iterator, NamedTuple

import grpc
import numpy as np
import torch
from modelexpress import auth
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress_rl import refit_pb2 as pb
from modelexpress_rl import refit_pb2_grpc as rpc

from prime_rl.utils.sparse_weights import (
    HEADER_BYTES,
    ITEMSIZES,
    PAGE,
    SCALE_BLOCKS,
    Header,
    Index,
    Layout,
    Update,
    checksum,
    held_pages,
    runs,
)

DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
}

READ_TIMEOUT_S = 60
LEASE_S = 20
"""How long the trainer waits for a reader that died. One that lives renews its lease four times as often."""

BATCH_BYTES = 512 * 1024**2
"""How much a worker reads at once when it reads all weights. It pins two buffers of this size then."""


def checkpoint_tensors(sent: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> dict[str, tuple[tuple, torch.dtype]]:
    """Shape and dtype in the checkpoint of the tensors that the trainer sends, whatever formats it sends them in."""
    found = {}
    for name, (shape, dtype) in sent.items():
        name, _, kind = name.partition(":")
        if kind in ("", *SCALE_BLOCKS):
            found[name] = shape, dtype if not kind else torch.bfloat16
    return found


class RemotePart(NamedTuple):
    """A part in the memory of a trainer rank: the buffer with its log of changes, and the copy of all its weights."""

    agent: str
    changes: int
    weights: int
    device: int


class RemoteBuffer(NamedTuple):
    """Memory of a trainer rank."""

    agent: str
    device: int
    address: int
    num_bytes: int


class HostBuffer(NamedTuple):
    memory: torch.Tensor
    registration: object


class TrainerMemory:
    """Finds the buffers of a version through ModelExpress, and reads ranges of them."""

    def __init__(self, server_url: str, device: int, version_uid: str):
        self._server_url = server_url
        self._channel = grpc.insecure_channel(server_url)
        try:
            self._service = rpc.RefitServiceStub(auth.with_auth(self._channel))
            self._trainer = self._trainer_of(version_uid)
            self._worker_id = f"sparse-{uuid.uuid4().hex}"
            self._manager = NixlTransferManager(agent_name=self._worker_id, device_id=device)
            self._manager.initialize()
        except Exception:
            self._channel.close()
            raise
        self._buffers_by_digest: dict[str, dict[str, RemoteBuffer]] = {}

    def _trainer_of(self, version_uid: str) -> tuple[str, int]:
        version = self._service.GetWeightVersion(pb.GetWeightVersionRequest(uid=version_uid)).version
        return version.trainer_mesh_id, version.trainer_mesh_generation

    def is_from_trainer_of(self, server_url: str, version_uid: str) -> bool:
        """Whether this reads from the trainer that offers a version. One that restarted has other memory."""
        return self._server_url == server_url and self._trainer == self._trainer_of(version_uid)

    @contextmanager
    def open(self, version_uid: str) -> Iterator[list[RemotePart]]:
        """The parts of a sparse version, as ``buffers``."""
        with self.buffers(version_uid) as buffers:
            yield [
                RemotePart(changes.agent, changes.address, buffers[f"weights.{number}"].address, changes.device)
                for name, changes in buffers.items()
                for kind, _, number in [name.partition(".")]
                if kind == "sparse"
            ]

    @contextmanager
    def buffers(self, version_uid: str) -> Iterator[dict[str, RemoteBuffer]]:
        """The memory of a version. The trainer leaves it as it is until the block ends."""
        model = self._service.GetWeightVersion(pb.GetWeightVersionRequest(uid=version_uid)).version.model_name
        worker = pb.WorkerRegistration(worker_id=self._worker_id, role=pb.WORKER_ROLE_GENERATOR, model_name=model)
        lease = {"version_id": version_uid, "worker_id": self._worker_id}

        def hold() -> str:
            self._service.RegisterWorker(pb.RegisterWorkerRequest(worker=worker, ttl_seconds=LEASE_S), timeout=LEASE_S)
            request = pb.RegisterVersionLeaseRequest(**lease, ttl_seconds=LEASE_S)
            return self._service.RegisterVersionLease(request, timeout=LEASE_S).lease.lease_id

        def keep_holding() -> None:
            while not is_done.wait(LEASE_S / 4):
                # If this keeps failing, the checksums find what the trainer changes during a read
                with suppress(grpc.RpcError):
                    hold()

        lease_id = hold()
        is_done = threading.Event()
        holder = threading.Thread(target=keep_holding, daemon=True)
        holder.start()
        try:
            listed = self._service.ListWeightVersionShards(pb.ListWeightVersionShardsRequest(version_id=version_uid))
            # Layouts are read once and then found by the place of their buffer, so that must not change
            shards = sorted(listed.shards, key=lambda shard: shard.logical_shard_id)
            yield {name: buffer for shard in shards for name, buffer in self._buffers_of(shard).items()}
        finally:
            is_done.set()
            holder.join()
            # It ends by itself too, so a failure here must not hide one of the read, or fail a good one
            with suppress(grpc.RpcError):
                request = pb.DeleteVersionLeaseRequest(**lease, lease_id=lease_id)
                self._service.DeleteVersionLease(request, timeout=LEASE_S)

    def _buffers_of(self, shard: pb.WeightVersionShard) -> dict[str, RemoteBuffer]:
        """The memory of one trainer rank, from the manifest that it serves itself. Stays the same between versions."""
        digest = shard.stable_metadata_digest
        if digest not in self._buffers_by_digest:
            with grpc.insecure_channel(shard.metadata_endpoint) as channel:
                request = pb.GetTrainerShardMetadataRequest(metadata_digest=digest)
                metadata = rpc.RefitWorkerServiceStub(channel).GetTrainerShardMetadata(request).metadata
            if hashlib.sha256(metadata).hexdigest() != digest:
                raise RuntimeError("A trainer rank's manifest does not match its digest")
            manifest = json.loads(metadata)
            agent = self._manager.add_remote_agent(base64.b64decode(manifest["agent_meta_b64"]))
            self._buffers_by_digest[digest] = {
                x["name"]: RemoteBuffer(
                    agent, int(shard["device_id"]), int(shard["addr"]), x["elsize"] * prod(x["full_shape"])
                )
                for x in manifest["tensors"]
                for shard in x["shards"]
            }
        return self._buffers_by_digest[digest]

    def buffer(self, num_bytes: int) -> HostBuffer:
        """Page-locked memory that reads can go to."""
        memory = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
        return HostBuffer(memory, self._manager.register_dram_buffer(memory))

    def larger(self, buffer: HostBuffer | None, num_bytes: int, *, headroom: bool = True) -> HostBuffer:
        """``buffer`` if it holds ``num_bytes``, else a new one."""
        if buffer is not None:
            if buffer.memory.numel() >= num_bytes:
                return buffer
            self._manager.deregister_memory(buffer.registration)
        # Room for a larger update: page-locking takes long
        return self.buffer(num_bytes + (num_bytes // 2 if headroom else 0))

    def post(self, ranges: list[tuple[str, int, int, torch.Tensor]]) -> list:
        """Start to fill each tensor (in a ``buffer``) from an address of a device of an agent. Ends in ``wait``."""
        by_agent = defaultdict(list)
        for agent, device, address, target in ranges:
            by_agent[agent].append((address, target.data_ptr(), target.numel(), device))
        return [
            self._manager.post_read_batch(agent, entries, mem_type="DRAM", local_mem_type="DRAM")
            for agent, entries in by_agent.items()
        ]

    def wait(self, posted: list) -> None:
        self._manager.await_read_batches(posted, timeout_seconds=READ_TIMEOUT_S)

    def read(self, ranges: list[tuple[str, int, int, torch.Tensor]]) -> None:
        self.wait(self.post(ranges))

    def close(self) -> None:
        try:
            self._manager.shutdown()
        finally:
            self._channel.close()


class PageChanges(NamedTuple):
    """The changes of the pages that a worker holds and that changed, one row per page. They stay in the reader's host
    memory until its next read. When a worker reads all weights, every element of a page counts as a change."""

    itemsize: int
    counts: np.ndarray
    offsets: np.ndarray
    """Address of each page's first u16 offset."""

    values: np.ndarray
    """Address of each page's first value."""

    starts: np.ndarray
    """Index of each page's first element in its tensor."""

    tensors: np.ndarray
    """Index of each page's tensor in ``SparseReader.tensors``."""

    checksums: np.ndarray


class SparseReader:
    def __init__(self, memory: TrainerMemory, version_uid: str):
        """Read what stays the same between versions: the layouts of all parts."""
        self.memory = memory
        self._index_buffer = self._changes_buffer = None
        with memory.open(version_uid) as remote:
            headers = self._read_headers(remote)
            views = self._read_index(
                [(part, header.layout_at, header.layout_bytes) for part, header in zip(remote, headers)]
            )
        for header, view in zip(headers, views):
            if checksum(view.numpy().view("<u8")) != header.layout_checksum:
                raise RuntimeError("A layout does not match its checksum")
        self.layouts = [Layout.decode(view.numpy().tobytes()) for view in views]
        if unknown := {layout.dtype for layout in self.layouts} - DTYPES.keys():
            raise NotImplementedError(f"This reader does not support {sorted(unknown)} weights")
        self.tensors = {
            piece.name: (piece.shape, DTYPES[layout.dtype]) for layout in self.layouts for piece in layout.pieces
        }
        """Shape and dtype of every tensor that the trainer sends, in the same order for every reader."""

        numbers = {name: number for number, name in enumerate(self.tensors)}
        self._piece_tensors = [np.array([numbers[piece.name] for piece in x.pieces]) for x in self.layouts]
        self._weights_buffers: list[HostBuffer] = []

    def hold(self, rows: dict[str, tuple[int, int]]) -> None:
        """Read only the pages with elements of these rows of the tensors from now on."""
        self._pages = [held_pages(layout, rows) for layout in self.layouts]

    def read(self, version_uid: str, version: int, held: int | None) -> tuple[list[PageChanges] | None, np.ndarray]:
        """The changes that lead from the held version to this one, to be written in their order, or None if the log
        does not have them all, and the checksum of every tensor after them. With None as the held one, all changes
        that the log has. They lead on from any version that is not older, and also from a mix of such versions, which
        a copy of an engine can be. The checksums say whether that was so."""
        with self.memory.open(version_uid) as remote:
            headers = self._read_headers(remote)
            chains = [header.updates_to(version, held) for header in headers]
            leads_on = None not in chains
            if not leads_on:
                # Only for the checksums
                chains = [header.updates_to(version, version) for header in headers]
            updates = [(number, update) for number, chain in enumerate(chains) for update in chain]
            views = self._read_index(
                [(remote[number], update.index_at, headers[number].index_bytes) for number, update in updates]
            )
            found = [
                (number, headers[number], update, self._check_index(headers[number], update, view))
                for (number, update), view in zip(updates, views)
            ]
            changes = self._read_changes(remote, found) if leads_on else None
        self.num_updates = max(map(len, chains), default=0)
        states = np.zeros(len(self.tensors), np.uint64)
        for number, _, update, index in found:
            if update.version == version:
                np.add.at(states, self._piece_tensors[number], index.states)
        return changes, states

    def _read_headers(self, remote: list[RemotePart]) -> list[Header]:
        views = self._read_index([(part, 0, HEADER_BYTES) for part in remote])
        return [Header.unpack(view.numpy()[: Header.STRUCT.size].tobytes()) for view in views]

    def _read_index(self, ranges: list[tuple[RemotePart, int, int]]) -> list[torch.Tensor]:
        """Bytes of the parts' buffers with changes, from a start on. They stay in place until the next call."""
        sizes = [size for _, _, size in ranges]
        self._index_buffer = self.memory.larger(self._index_buffer, sum(sizes))
        views = self._index_buffer.memory[: sum(sizes)].split(sizes)
        self.memory.read(
            [(part.agent, part.device, part.changes + start, view) for (part, start, _), view in zip(ranges, views)]
        )
        return list(views)

    def _check_index(self, header: Header, update: Update, view: torch.Tensor) -> Index:
        index = Index(view.numpy(), header.num_pages, header.num_pieces)
        if checksum(index.words) != update.index_checksum:
            raise RuntimeError("An index does not match its checksum")
        return index

    def _read_changes(
        self, remote: list[RemotePart], updates: list[tuple[int, Header, Update, Index]]
    ) -> list[PageChanges]:
        reads, changes, num_bytes = [], [], 0
        for number, header, update, index in updates:
            source, layout, tensors = remote[number], self.layouts[number], self._piece_tensors[number]
            itemsize = ITEMSIZES[layout.dtype]
            pages = self._pages[number]
            pages = pages[index.counts[pages] > 0]
            if not len(pages):
                continue
            first, counts = (x[pages].astype(np.int64) for x in (index.first, index.counts))
            begins, ends = runs(first, counts)
            # The offsets of each run, then its values, both at multiples of 8 bytes
            sizes = np.stack([2 * (ends - begins), itemsize * (ends - begins)], 1)
            padded = -(-sizes // 8) * 8
            placed = num_bytes + np.cumsum(padded).reshape(sizes.shape) - padded
            num_bytes += int(padded.sum())
            offsets_at, values_at = header.changes_at(update)
            addresses = np.stack([offsets_at + 2 * begins, values_at + itemsize * begins], 1)
            reads += zip(
                [source] * sizes.size,
                (source.changes + addresses).ravel().tolist(),
                placed.ravel().tolist(),
                sizes.ravel().tolist(),
            )
            run = np.searchsorted(begins, first, side="right") - 1
            offsets = placed[run, 0] + 2 * (first - begins[run])
            values = placed[run, 1] + itemsize * (first - begins[run])
            numbers = tensors[layout.page_pieces[pages]]
            starts = layout.page_starts[pages]
            changes.append(PageChanges(itemsize, counts, offsets, values, starts, numbers, index.checksums[pages]))
        self._changes_buffer = self.memory.larger(self._changes_buffer, max(num_bytes, 1))
        self.changes = memory = self._changes_buffer.memory[:num_bytes]
        self.memory.read(
            [(part.agent, part.device, address, memory[at : at + size]) for part, address, at, size in reads]
        )
        base = memory.data_ptr()
        return [part._replace(offsets=part.offsets + base, values=part.values + base) for part in changes]

    def read_all(self, version_uid: str, offsets: int) -> Iterator[list[PageChanges]]:
        """Every element of the pages that this worker holds, in batches. A batch stays in place until the next one is
        taken. ``offsets`` is the address of the numbers from 0 to ``PAGE`` as u16, the offsets of all pages."""
        while len(self._weights_buffers) < 2:
            self._weights_buffers.append(self.memory.buffer(BATCH_BYTES))
        with self.memory.open(version_uid) as remote:
            batches = (
                self._post_batch(remote, pages, self._weights_buffers[number % 2].memory, offsets)
                for number, pages in enumerate(self._batches())
            )
            batch = next(batches, None)
            while batch is not None:
                # The next one arrives while the caller works on this one
                following = next(batches, None)
                posted, changes = batch
                self.memory.wait(posted)
                yield changes
                batch = following

    def _batches(self) -> Iterator[list[tuple[int, np.ndarray]]]:
        """The held pages of each part, in batches of up to ``BATCH_BYTES``."""
        batch, room = [], BATCH_BYTES
        for number, (layout, pages) in enumerate(zip(self.layouts, self._pages)):
            page_bytes = PAGE * ITEMSIZES[layout.dtype]
            while len(pages):
                if room < page_bytes:
                    yield batch
                    batch, room = [], BATCH_BYTES
                taken, pages = np.split(pages, [min(room // page_bytes, len(pages))])
                batch.append((number, taken))
                room -= len(taken) * page_bytes
        if batch:
            yield batch

    def _post_batch(
        self, remote: list[RemotePart], batch: list[tuple[int, np.ndarray]], memory: torch.Tensor, offsets: int
    ) -> tuple[list, list[PageChanges]]:
        reads, changes, at = [], [], 0
        for number, pages in batch:
            layout, source = self.layouts[number], remote[number]
            itemsize = ITEMSIZES[layout.dtype]
            first = layout.page_places[pages]
            counts = layout.page_places[pages + 1] - first
            ends = np.cumsum(counts)
            placed = at + itemsize * (ends - counts)
            at = -(-(at + itemsize * int(ends[-1])) // 8) * 8
            begins, ends = runs(first, counts, max_gap=0)
            targets = placed[np.searchsorted(first, begins)]
            reads += [
                (
                    source.agent,
                    source.device,
                    source.weights + itemsize * begin,
                    memory[to:][: itemsize * (end - begin)],
                )
                for begin, end, to in zip(begins.tolist(), ends.tolist(), targets.tolist())
            ]
            numbers = self._piece_tensors[number][layout.page_pieces[pages]]
            changes.append(
                PageChanges(
                    itemsize,
                    counts,
                    np.full(len(pages), offsets),
                    memory.data_ptr() + placed,
                    layout.page_starts[pages],
                    numbers,
                    np.zeros(len(pages), np.uint64),
                )
            )
        return self.memory.post(reads), changes
