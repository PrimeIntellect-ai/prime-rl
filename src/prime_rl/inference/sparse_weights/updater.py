"""Brings the live weights of an engine to the trainer's versions (``docs/sparse-weight-updates.md``): which changes to
use, whether they are right, and when to read all weights instead. The same for every engine."""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from math import prod
from typing import Iterator

import numpy as np
import torch
from torch.distributed import ProcessGroup

from prime_rl.inference.sparse_weights.held import HeldWeights
from prime_rl.inference.sparse_weights.reader import PageChanges, SparseReader
from prime_rl.utils.sparse_weights import PAGE

MAX_FULL_READS = 3
"""How often a worker reads all weights for one version before it gives up."""


def gpu_memory(num_bytes: int, device: torch.device) -> torch.Tensor | None:
    """Memory for ``num_bytes``, or None if the GPU has little room."""
    # Updates tend to grow a bit each time. PyTorch would then take new memory for every one, and keep all of it.
    size = 1 << (num_bytes - 1).bit_length()
    if torch.cuda.mem_get_info(device)[0] < 2 * size:
        return None
    return torch.empty(size, dtype=torch.uint8, device=device)[:num_bytes]


class WorkerGroup:
    """Workers of an engine that have to agree. They compare values on ``device``, which their group must support."""

    def __init__(self, group: ProcessGroup, device: torch.device):
        self.group, self.device = group, device

    def sum(self, values: torch.Tensor) -> torch.Tensor:
        """The sum over the workers."""
        if self.group.size() == 1:
            return values
        values = values.clone()
        torch.distributed.all_reduce(values, group=self.group)
        return values

    def anywhere(self, flag: bool) -> bool:
        """Whether ``flag`` is set on one of the workers."""
        return bool(self.sum(torch.tensor(int(flag), device=self.device)))

    @contextmanager
    def together(self) -> Iterator[None]:
        """Raise on every worker if one of them does, so that none waits for it in a collective."""
        error = None
        try:
            yield
        except Exception as caught:
            error = caught
        failed = self.anywhere(error is not None)
        if error is not None:
            raise error
        if failed:
            raise RuntimeError("Another worker of the engine failed")


class SparseUpdater:
    """Brings the live weights of this worker to the trainer's versions."""

    @torch.no_grad()
    def __init__(
        self,
        reader: SparseReader,
        weights: HeldWeights,
        shards: WorkerGroup,
        engine: WorkerGroup,
        logger: logging.Logger,
    ):
        """``shards``: the workers that share the tensors among them. ``engine``: all that pause and resume together,
        on the CPU, as the first collective of a group on GPUs takes seconds."""
        self.reader, self.weights, self.shards, self.engine, self.logger = reader, weights, shards, engine, logger
        self.device = weights.device
        self.held_version: int | None = None
        """The version in the live weights, None if that is unknown, as after a load from disk or from another
        engine."""
        self.sums: torch.Tensor | None = None
        """The checksums of the elements of every tensor that this worker holds, at that version."""

        with shards.together():
            self.stream = torch.cuda.Stream(self.device)
            reader.hold(weights.rows())
            numel = torch.tensor([prod(shape) for shape, _ in reader.tensors.values()], device=self.device)
            held = weights.elements()
        # Workers that share a tensor compare its checksum if each holds all of it, or all hold it once
        self.whole, self.once = held == numel, shards.sum(held) == numel
        self.held, self.numel, self.partial = held, numel, (held > 0) & ~self.whole & ~self.once
        self.in_engine: torch.Tensor | None = None
        """The tensors that only all workers of the engine hold together, such as one with all experts of a layer.
        Known from the first update on."""
        self.not_compared = False
        """Whether the checksums cannot tell if this worker holds the trainer's weights."""
        if wide := weights.wide:
            logger.info("%d weights are in a narrower dtype than the trainer's, such as %s", len(wide), min(wide))
        self.every_offset = torch.arange(PAGE, dtype=torch.int32, device=self.device).to(torch.int16)
        self._changes: torch.Tensor | None = None
        """The memory of the pulled changes, if they are on the GPU."""
        self._thread = ThreadPoolExecutor(1)
        self._pull: Future

    def close(self) -> None:
        self._thread.shutdown()
        self.reader.memory.close()

    def forget_version(self) -> None:
        """Something else wrote the live weights: compare all of them at the next update."""
        self.held_version = self.sums = None

    def _mismatch(self, sums: torch.Tensor, expected: torch.Tensor) -> str | None:
        """Which weights of the ``shards`` do not have the trainer's checksums, None if all do."""
        wrong = self.whole & (sums != expected)
        wrong |= self.once & (self.shards.sum(sums) != expected)
        wrong = wrong.nonzero().flatten().tolist()
        if not self.shards.anywhere(bool(wrong)):
            return None
        if not wrong:
            return "weights of another worker differ from the trainer's"
        return f"{len(wrong)} weights differ from the trainer's, such as {self.weights.names[wrong[0]]}"

    def _find_in_engine(self) -> None:
        """Find out which of the tensors that the ``shards`` cannot compare alone the engine can."""
        partial = self.partial.to(self.engine.device)
        held, holders = self.engine.sum(torch.stack([self.held.to(partial.device), partial.long()]))
        once = (holders > 0) & (held == self.numel.to(partial.device))
        self.in_engine, rest = once.nonzero().flatten(), (partial & ~once).nonzero().flatten()
        self.not_compared = len(rest) > 0
        if self.not_compared:
            example = self.weights.names[rest[0]]
            self.logger.warning("%d weights are not compared after an update, such as %s", len(rest), example)

    def _mismatch_in_engine(self, expected: torch.Tensor) -> str | None:
        """``_mismatch`` of the tensors in ``in_engine``. The same on all workers."""
        if not len(self.in_engine):
            return None
        numbers = self.in_engine.to(self.device)
        sums = self.engine.sum(self.sums[numbers].to(self.engine.device))
        wrong = self.in_engine[sums != expected[numbers].to(self.engine.device)]
        if not len(wrong):
            return None
        return f"{len(wrong)} weights of the engine differ from the trainer's, such as {self.weights.names[wrong[0]]}"

    def start_pull(self, version_uid: str, version: int) -> None:
        """Read what a version changed, in a thread next to the engine."""
        self._pull = self._thread.submit(self.pull, version_uid, version)

    def pull_done(self) -> bool:
        """Whether the read has ended. Raises what it raised."""
        if self._pull.done():
            self._pull.result()
        return self._pull.done()

    @torch.no_grad()
    def pull(self, version_uid: str, version: int) -> None:
        """Read the changes that lead to a version from the trainer and check them. Leaves the live weights alone."""
        start = time.perf_counter()
        torch.cuda.set_device(self.device)
        changes, states = self.reader.read(version_uid, version, self.held_version)
        read_s = time.perf_counter() - start
        with torch.cuda.stream(self.stream):
            pages = None if changes is None else [self.weights.prepare(part) for part in self._to_gpu(changes)]
            if pages is not None and not all([self.weights.is_intact(part) for part in pages]):
                self.logger.warning("The changes of v%d do not match their checksums", version)
                pages = None
            expected = torch.from_numpy(states.view(np.int64)).to(self.device)
            # Several updates can change the same element, and the later ones do not replace what is live now
            is_one = pages is not None and self.sums is not None and self.reader.num_updates == 1
            sums = self.sums + self.weights.added(pages) if is_one else None
        self.stream.synchronize()
        self._pulled = version_uid, version, pages, sums, expected
        if pages is not None:
            num_gb, check_s = self.reader.changes.numel() / 1e9, time.perf_counter() - start - read_s
            message = "Pulled the changes of v%d: %.4f GB in %.3fs, checked in %.3fs"
            self.logger.info(message, version, num_gb, read_s, check_s)

    def _to_gpu(self, changes: list[PageChanges]) -> list[PageChanges]:
        """The changes in GPU memory, which shortens the pause, or where they are if there is little room."""
        data = self.reader.changes
        self._changes = gpu_memory(data.numel(), self.device)
        if self._changes is None:
            return changes
        self._changes.copy_(data)
        moved = self._changes.data_ptr() - data.data_ptr()
        return [part._replace(offsets=part.offsets + moved, values=part.values + moved) for part in changes]

    def _read_all_from_trainer(self, version_uid: str) -> None:
        """Write every weight that this worker holds from the trainer's copy into the live weights. The checksums
        of the version tell afterwards whether they are right, wherever they came from."""
        for changes in self.reader.read_all(version_uid, self.every_offset.data_ptr()):
            self.weights.write([self.weights.prepare(part) for part in changes])
            torch.cuda.current_stream().synchronize()

    @torch.no_grad()
    def apply(self) -> None:
        """Bring the live weights to the pulled version. Raises on all ranks of a data parallel engine if one
        fails: vLLM resumes them only as a whole, so the others would wait for the one that stays paused."""
        version_uid, version, _, _, expected = self._pulled
        if self.in_engine is None:
            self._find_in_engine()
        with self.engine.together():
            self._apply()
        for reads in range(MAX_FULL_READS + 1):
            if (mismatch := self._mismatch_in_engine(expected)) is None:
                return
            if reads < MAX_FULL_READS:
                with self.engine.together():
                    self.sums = self._read_all(version_uid, version, expected, mismatch)
        self.forget_version()
        raise RuntimeError(f"After reading all weights of v{version} {MAX_FULL_READS} times, {mismatch}")

    def _apply(self) -> None:
        """Write the changes of the pulled version, or all weights if they do not lead on from what is here. Returns
        only if the checksums are then the trainer's."""
        version_uid, version, pages, sums, expected = self._pulled
        is_unknown = self.held_version is None and self.not_compared
        self._pulled = self.held_version = self.sums = None
        mismatch = "its changes do not lead on from the weights here"
        if not self.shards.anywhere(pages is None or is_unknown):
            start = time.perf_counter()
            is_checked = not self.shards.anywhere(sums is None)
            # Known before anything is written if the checksums of the live weights are
            mismatch = self._mismatch(sums, expected) if is_checked else None
            if mismatch is None:
                with self.shards.together():
                    self.weights.write(pages)
                    if is_checked and self.weights.added(pages).any():
                        raise RuntimeError(f"The changes of v{version} did not reach the live weights")
                    self.weights.finish()
                    sums = sums if is_checked else self.weights.checksums()
                mismatch = None if is_checked else self._mismatch(sums, expected)
            seconds, known = time.perf_counter() - start, "their" if is_checked else "all"
            self.logger.info("Wrote the changes of v%d in %.3fs, with %s checksums compared", version, seconds, known)
        if mismatch is not None:
            sums = self._read_all(version_uid, version, expected, mismatch)
        self.held_version, self.sums, self._changes = version, sums, None

    def _read_all(self, version_uid: str, version: int, expected: torch.Tensor, mismatch: str) -> torch.Tensor:
        """Read all weights until the ``shards`` have the trainer's checksums, and return those."""
        for _ in range(MAX_FULL_READS):
            self.logger.info("Reading all weights of v%d: %s", version, mismatch)
            start = time.perf_counter()
            with self.shards.together():
                self._read_all_from_trainer(version_uid)
                self.weights.finish()
                sums = self.weights.checksums()
            self.logger.info("Read all weights of v%d in %.3fs", version, time.perf_counter() - start)
            if (mismatch := self._mismatch(sums, expected)) is None:
                return sums
        raise RuntimeError(f"After reading all weights of v{version} {MAX_FULL_READS} times, {mismatch}")
