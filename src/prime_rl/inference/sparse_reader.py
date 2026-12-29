"""Reads sparse weight updates from the trainer's memory (``docs/sparse-weight-updates.md``). Knows nothing about the
engine that applies them, so it is the reference for other engines.

ModelExpress's generator client installs whole tensors only. This uses its gRPC protocol for leases and metadata, as of
modelexpress 0.10.0.dev20261222, and NIXL for the reads."""

import base64
import hashlib
import json
import uuid
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator, NamedTuple

import grpc
import numpy as np
import torch
from modelexpress import auth
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress_rl import refit_pb2 as pb
from modelexpress_rl import refit_pb2_grpc as rpc

from prime_rl.utils.sparse_weights import ITEMSIZES, PAGE, Header, Index, Layout, checksum, held_pages, runs

READ_TIMEOUT_S = 60
LEASE_S = 20
"""How long the trainer waits for a reader that died."""

BATCH_BYTES = 512 * 1024**2
"""How much a worker reads at once when it reads all weights. It pins two buffers of this size then."""


class RemotePart(NamedTuple):
    """A part in the memory of a trainer rank: the buffer with its changes, and the copy of all its weights."""

    agent: str
    changes: int
    weights: int
    device: int


class HostBuffer(NamedTuple):
    memory: torch.Tensor
    registration: object


class TrainerMemory:
    """Finds the buffers of a version through ModelExpress, and reads ranges of them."""

    def __init__(self, server_url: str, device: int, version_uid: str):
        self._channel = grpc.insecure_channel(server_url)
        self._service = rpc.RefitServiceStub(auth.with_auth(self._channel))
        self._trainer = self._trainer_of(version_uid)
        self._worker_id = f"sparse-{uuid.uuid4().hex}"
        self._manager = NixlTransferManager(agent_name=self._worker_id, device_id=device)
        self._manager.initialize()
        self._parts_by_digest: dict[str, list[RemotePart]] = {}

    def _trainer_of(self, version_uid: str) -> tuple[str, int]:
        version = self._service.GetWeightVersion(pb.GetWeightVersionRequest(uid=version_uid)).version
        return version.trainer_mesh_id, version.trainer_mesh_generation

    def is_from_trainer_of(self, version_uid: str) -> bool:
        """Whether this reads from the trainer that offers a version. One that restarted has other memory."""
        return self._trainer == self._trainer_of(version_uid)

    @contextmanager
    def open(self, version_uid: str) -> Iterator[list[RemotePart]]:
        """The parts of a version. The trainer leaves them as they are until the block ends, if ``renew`` is called
        within ``LEASE_S`` seconds."""
        model = self._service.GetWeightVersion(pb.GetWeightVersionRequest(uid=version_uid)).version.model_name
        worker = pb.WorkerRegistration(worker_id=self._worker_id, role=pb.WORKER_ROLE_GENERATOR, model_name=model)
        self._registration = pb.RegisterWorkerRequest(worker=worker, ttl_seconds=LEASE_S)
        lease = {"version_id": version_uid, "worker_id": self._worker_id}
        self._lease = pb.RegisterVersionLeaseRequest(**lease, ttl_seconds=LEASE_S)
        lease["lease_id"] = self.renew()
        try:
            listed = self._service.ListWeightVersionShards(pb.ListWeightVersionShardsRequest(version_id=version_uid))
            shards = sorted(listed.shards, key=lambda shard: (shard.metadata_endpoint, shard.stable_metadata_digest))
            yield [part for shard in shards for part in self._parts(shard)]
        finally:
            try:
                self._service.DeleteVersionLease(pb.DeleteVersionLeaseRequest(**lease))
            except grpc.RpcError:
                pass

    def renew(self) -> str:
        """Hold the open version for another ``LEASE_S`` seconds."""
        self._service.RegisterWorker(self._registration)
        return self._service.RegisterVersionLease(self._lease).lease.lease_id

    def _parts(self, shard: pb.WeightVersionShard) -> list[RemotePart]:
        """The parts of one trainer rank, from the manifest that it serves itself. Stays the same between versions."""
        digest = shard.stable_metadata_digest
        if digest not in self._parts_by_digest:
            with grpc.insecure_channel(shard.metadata_endpoint) as channel:
                request = pb.GetTrainerShardMetadataRequest(metadata_digest=digest)
                metadata = rpc.RefitWorkerServiceStub(channel).GetTrainerShardMetadata(request).metadata
            if hashlib.sha256(metadata).hexdigest() != digest:
                raise RuntimeError("A trainer rank's manifest does not match its digest")
            manifest = json.loads(metadata)
            agent = self._manager.add_remote_agent(base64.b64decode(manifest["agent_meta_b64"]))
            buffers = {x["name"]: x["shards"][0] for x in manifest["tensors"]}
            self._parts_by_digest[digest] = [
                RemotePart(agent, int(x["addr"]), int(buffers[f"weights.{number}"]["addr"]), int(x["device_id"]))
                for name, x in buffers.items()
                for kind, _, number in [name.partition(".")]
                if kind == "sparse"
            ]
        return self._parts_by_digest[digest]

    def buffer(self, num_bytes: int) -> HostBuffer:
        """Page-locked memory that reads can go to."""
        memory = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
        return HostBuffer(memory, self._manager.register_dram_buffer(memory))

    def larger(self, buffer: HostBuffer | None, num_bytes: int) -> HostBuffer:
        """``buffer`` if it holds ``num_bytes``, else a new one."""
        if buffer is not None:
            if buffer.memory.numel() >= num_bytes:
                return buffer
            self._manager.deregister_memory(buffer.registration)
        # Room for a larger update: page-locking takes long
        return self.buffer(num_bytes + num_bytes // 2)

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
        self._manager.shutdown()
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
        size = Header.STRUCT.size
        with memory.open(version_uid) as remote:
            buffer = memory.larger(None, size * len(remote))
            views = buffer.memory[: size * len(remote)].split(size)
            memory.read([(part.agent, part.device, part.changes, view) for part, view in zip(remote, views)])
            self.headers = [Header.unpack(view.numpy().tobytes()) for view in views]
            sizes = [header.layout_bytes for header in self.headers]
            self._index_buffer, self._changes_buffer = memory.larger(buffer, sum(sizes)), None
            views = self._index_buffer.memory[: sum(sizes)].split(sizes)
            memory.read(
                [
                    (part.agent, part.device, part.changes + header.layout_at, view)
                    for part, header, view in zip(remote, self.headers, views)
                ]
            )
        for header, view in zip(self.headers, views):
            if checksum(view.numpy().view("<u8")) != header.layout_checksum:
                raise RuntimeError("A layout does not match its checksum")
        self.layouts = [Layout.decode(view.numpy().tobytes()) for view in views]
        self.tensors = {piece.name: (piece.shape, layout.dtype) for layout in self.layouts for piece in layout.pieces}
        """Shape and dtype of every checkpoint tensor, in the same order for every reader."""

        numbers = {name: number for number, name in enumerate(self.tensors)}
        self._piece_tensors = [np.array([numbers[piece.name] for piece in x.pieces]) for x in self.layouts]
        self._weights_buffers: list[HostBuffer] = []

    def hold(self, rows: dict[str, tuple[int, int]]) -> None:
        """Read only the pages with elements of these rows of the tensors from now on."""
        self._pages = [held_pages(layout, rows) for layout in self.layouts]

    def read(self, version_uid: str, version: int, held: int | None) -> tuple[list[PageChanges] | None, np.ndarray]:
        """The changes of a version, or None if they do not lead on from the held one, and the checksum of every
        tensor after it. With None as the held one, the changes of a version that is its own base version lead on:
        there are none, and the checksums say whether the engine holds it."""
        with self.memory.open(version_uid) as remote:
            sizes = [header.layout_at for header in self.headers]
            self._index_buffer = self.memory.larger(self._index_buffer, sum(sizes))
            views = self._index_buffer.memory[: sum(sizes)].split(sizes)
            starts = [(part.agent, part.device, part.changes) for part in remote]
            self.memory.read([(*start, view) for start, view in zip(starts, views, strict=True)])
            headers, indexes = zip(*(self._check_index(*x, version) for x in zip(self.headers, views)))
            leads_on = all(x.base_version == (version if held is None else held) for x in headers)
            changes = self._read_changes(remote, indexes) if leads_on else None
        states = np.zeros(len(self.tensors), np.uint64)
        for tensors, index in zip(self._piece_tensors, indexes):
            np.add.at(states, tensors, index.states)
        return changes, states

    def _check_index(self, known: Header, view: torch.Tensor, version: int) -> tuple[Header, Index]:
        header = Header.unpack(view.numpy()[: Header.STRUCT.size].tobytes())
        if header.layout_checksum != known.layout_checksum or header.version != version:
            raise RuntimeError(f"Told to read v{version}, but found v{header.version} or another layout")
        index = Index(view.numpy()[header.index_at :], header.num_pages, header.num_pieces)
        if checksum(index.words) != header.index_checksum:
            raise RuntimeError("An index does not match its checksum")
        return header, index

    def _read_changes(self, remote: list[RemotePart], indexes: list[Index]) -> list[PageChanges]:
        reads, changes, num_bytes = [], [], 0
        for source, header, layout, tensors, pages, index in zip(
            remote, self.headers, self.layouts, self._piece_tensors, self._pages, indexes
        ):
            itemsize = ITEMSIZES[layout.dtype]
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
            addresses = np.stack([header.offsets_at + 2 * begins, header.values_at + itemsize * begins], 1)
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
        self.num_bytes = num_bytes
        self._changes_buffer = self.memory.larger(self._changes_buffer, max(num_bytes, 1))
        # Page-locking a new changes buffer can take seconds; renew the lease before posting RDMA reads.
        self.memory.renew()
        memory = self._changes_buffer.memory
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
                self.memory.renew()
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
