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

from prime_rl.utils.sparse_weights import ITEMSIZES, Header, Index, Layout, checksum, held_pages, runs

READ_TIMEOUT_S = 600
LEASE_S = 900


class Refused(Exception):
    """This worker cannot apply an update, and needs all weights."""


class RemotePart(NamedTuple):
    """A part's buffer in the memory of a trainer rank."""

    agent: str
    address: int
    device: int


class HostBuffer(NamedTuple):
    memory: torch.Tensor
    registration: object


class TrainerMemory:
    """Finds the buffers of a version through ModelExpress, and reads ranges of them."""

    def __init__(self, server_url: str, device: int):
        self._service = rpc.RefitServiceStub(auth.with_auth(grpc.insecure_channel(server_url)))
        self._worker_id = f"sparse-{uuid.uuid4().hex}"
        self._manager = NixlTransferManager(agent_name=self._worker_id, device_id=device)
        self._manager.initialize()
        self._parts_by_digest: dict[str, list[RemotePart]] = {}

    @contextmanager
    def open(self, version_uid: str) -> Iterator[list[RemotePart]]:
        """The parts of a version, which the trainer keeps in place until the block ends."""
        model = self._service.GetWeightVersion(pb.GetWeightVersionRequest(uid=version_uid)).version.model_name
        role = pb.WORKER_ROLE_GENERATOR
        worker = pb.WorkerRegistration(worker_id=self._worker_id, role=role, model_name=model)
        self._service.RegisterWorker(pb.RegisterWorkerRequest(worker=worker, ttl_seconds=LEASE_S))
        lease = {"version_id": version_uid, "worker_id": self._worker_id}
        request = pb.RegisterVersionLeaseRequest(**lease, ttl_seconds=LEASE_S)
        lease["lease_id"] = self._service.RegisterVersionLease(request).lease.lease_id
        try:
            listed = self._service.ListWeightVersionShards(pb.ListWeightVersionShardsRequest(version_id=version_uid))
            yield [part for shard in listed.shards for part in self._parts(shard)]
        finally:
            self._service.DeleteVersionLease(pb.DeleteVersionLeaseRequest(**lease))

    def _parts(self, shard: pb.WeightVersionShard) -> list[RemotePart]:
        """The parts of one trainer rank, from the manifest that it serves itself. Stays the same between versions."""
        digest = shard.stable_metadata_digest
        if digest not in self._parts_by_digest:
            with grpc.insecure_channel(shard.metadata_endpoint) as channel:
                request = pb.GetTrainerShardMetadataRequest(metadata_digest=digest)
                metadata = rpc.RefitWorkerServiceStub(channel).GetTrainerShardMetadata(request).metadata
            if hashlib.sha256(metadata).hexdigest() != digest:
                raise Refused("a trainer rank's manifest does not match its digest")
            manifest = json.loads(metadata)
            agent = self._manager.add_remote_agent(base64.b64decode(manifest["agent_meta_b64"]))
            buffers = [x["shards"][0] for x in manifest["tensors"] if x["name"].startswith("sparse.")]
            self._parts_by_digest[digest] = [RemotePart(agent, int(x["addr"]), int(x["device_id"])) for x in buffers]
        return self._parts_by_digest[digest]

    def buffer(self, num_bytes: int, previous: HostBuffer | None = None) -> HostBuffer:
        """Page-locked memory of at least ``num_bytes`` that reads can go to: ``previous``, if it is large enough."""
        if previous is not None:
            if previous.memory.numel() >= num_bytes:
                return previous
            self._manager.deregister_memory(previous.registration)
        # Room for a larger update: page-locking takes long
        memory = torch.empty(num_bytes + num_bytes // 2, dtype=torch.uint8, pin_memory=True)
        return HostBuffer(memory, self._manager.register_dram_buffer(memory))

    def read(self, ranges: list[tuple[RemotePart, int, torch.Tensor]]) -> None:
        """Fill each tensor (in a ``buffer``) from the bytes that begin at an offset of a part."""
        by_agent = defaultdict(list)
        for part, offset, target in ranges:
            entry = (part.address + offset, target.data_ptr(), target.numel(), part.device)
            by_agent[part.agent].append(entry)
        posted = [
            self._manager.post_read_batch(agent, entries, mem_type="DRAM", local_mem_type="DRAM")
            for agent, entries in by_agent.items()
        ]
        self._manager.await_read_batches(posted, timeout_seconds=READ_TIMEOUT_S)


class PageChanges(NamedTuple):
    """The changes of the pages that a worker holds and that changed, one row per page. They stay in the reader's host
    memory until its next read."""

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
            buffer = memory.buffer(size * len(remote))
            views = buffer.memory[: size * len(remote)].split(size)
            memory.read([(part, 0, view) for part, view in zip(remote, views)])
            self.headers = [Header.unpack(view.numpy().tobytes()) for view in views]
            sizes = [header.layout_bytes for header in self.headers]
            self._index_buffer, self._changes_buffer = memory.buffer(sum(sizes), buffer), None
            views = self._index_buffer.memory[: sum(sizes)].split(sizes)
            memory.read([(part, header.layout_at, view) for part, header, view in zip(remote, self.headers, views)])
        for header, view in zip(self.headers, views):
            if checksum(view.numpy().view("<u8")) != header.layout_checksum:
                raise Refused("a layout does not match its checksum")
        self.layouts = [Layout.decode(view.numpy().tobytes()) for view in views]
        self.tensors = {piece.name: (piece.shape, layout.dtype) for layout in self.layouts for piece in layout.pieces}
        """Shape and dtype of every checkpoint tensor, in the same order for every reader."""

        numbers = {name: number for number, name in enumerate(self.tensors)}
        self._piece_tensors = [np.array([numbers[piece.name] for piece in x.pieces]) for x in self.layouts]

    def hold(self, rows: dict[str, tuple[int, int]]) -> None:
        """Read only the pages with elements of these rows of the tensors from now on."""
        self._pages = [held_pages(layout, rows) for layout in self.layouts]

    def read(self, version_uid: str, version: int, held_version: int | None) -> tuple[list[PageChanges], np.ndarray]:
        """The changes of a version that leads on from the held one, and the checksum of every tensor after it."""
        with self.memory.open(version_uid) as remote:
            sizes = [header.layout_at for header in self.headers]
            self._index_buffer = self.memory.buffer(sum(sizes), self._index_buffer)
            views = self._index_buffer.memory[: sum(sizes)].split(sizes)
            self.memory.read([(part, 0, view) for part, view in zip(remote, views, strict=True)])
            indexes = [self._check_index(*x, version, held_version) for x in zip(self.headers, views)]
            changes = self._read_changes(remote, indexes)
        states = np.zeros(len(self.tensors), np.uint64)
        for tensors, index in zip(self._piece_tensors, indexes):
            np.add.at(states, tensors, index.states)
        return changes, states

    def _check_index(self, known: Header, view: torch.Tensor, version: int, held_version: int | None) -> Index:
        header = Header.unpack(view.numpy()[: Header.STRUCT.size].tobytes())
        if header.layout_checksum != known.layout_checksum:
            raise Refused("the trainer's layout changed")
        # A version that starts from itself has no changes, and only says what the weights must be
        if header.version != version or header.base_version not in (version, held_version):
            offered = f"the changes from v{header.base_version} to v{header.version}"
            raise Refused(f"it holds v{held_version} and was told to apply v{version}, but found {offered}")
        index = Index(view.numpy()[header.index_at :], header.num_pages, header.num_pieces)
        if checksum(index.words) != header.index_checksum:
            raise Refused("an index does not match its checksum")
        return index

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
            sources = np.stack([header.offsets_at + 2 * begins, header.values_at + itemsize * begins], 1)
            reads += zip(
                [source] * sizes.size, sources.ravel().tolist(), placed.ravel().tolist(), sizes.ravel().tolist()
            )
            run = np.searchsorted(begins, first, side="right") - 1
            offsets = placed[run, 0] + 2 * (first - begins[run])
            values = placed[run, 1] + itemsize * (first - begins[run])
            numbers = tensors[layout.page_pieces[pages]]
            starts = layout.page_starts[pages]
            changes.append(PageChanges(itemsize, counts, offsets, values, starts, numbers, index.checksums[pages]))
        self.num_bytes = num_bytes
        self._changes_buffer = self.memory.buffer(max(num_bytes, 1), self._changes_buffer)
        memory = self._changes_buffer.memory
        self.memory.read([(source, offset, memory[at : at + size]) for source, offset, at, size in reads])
        base = memory.data_ptr()
        return [part._replace(offsets=part.offsets + base, values=part.values + base) for part in changes]
