"""Demultiplex checkpoint worker stdout. Only command replies queue up."""

import queue
import threading
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import msgspec

from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from torch.distributed import Store


class SyncReplies:
    def __init__(self, node: int, nodes: int, store: "Store | None") -> None:
        self.node = node
        self.nodes = nodes
        self.store = store
        self.answers: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._failed: set[int] = set()

    def consume(self, lines: Iterable[str], report: Callable[[dict | None], None]) -> None:
        try:
            for line in lines:
                kind, _, value = line.strip().partition(" ")
                if kind == "transfer":
                    report(msgspec.json.decode(value))
                elif kind in ("finished", "failed"):
                    self._finish(int(value), failed=kind == "failed")
                else:
                    self.answers.put(line.strip())
        finally:
            self.answers.put("")
            report(None)

    def released(self) -> set[int]:
        """Only rank zero can hand off, after every peer has stopped writing this step."""
        with self._lock:
            failed = self._failed.copy()
        if self.nodes == 1:
            return failed
        assert self.store is not None
        return {
            step for step in failed if self.store.check([f"ckpt/{step}/done/{node}" for node in range(1, self.nodes)])
        }

    def _finish(self, step: int, *, failed: bool) -> None:
        if self.node:
            assert self.store is not None
            try:
                self.store.set(f"ckpt/{step}/done/{self.node}", "1")
            except RuntimeError as error:
                # Keep draining stdout. Missing acknowledgements block recovery.
                get_logger().warning(f"Could not acknowledge checkpoint {step} on node {self.node}: {error}")
        elif failed:
            with self._lock:
                self._failed.add(step)
