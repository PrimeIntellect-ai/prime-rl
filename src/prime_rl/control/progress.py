"""Latest component progress. Producers only replace an in-memory snapshot."""

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any, Literal, Required, TypedDict

COUNTER_INTERVAL = 0.25


class InferenceProgress(TypedDict, total=False):
    phase: Required[Literal["starting", "serving", "updating_weights", "degraded"]]
    weightVersion: Required[int]
    enginesTotal: Required[int]
    updatingTo: int
    lastSyncSeconds: float


class Progress:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}
        self._latest: dict[str, Any] = {"phase": "starting"}

    async def snapshots(self) -> AsyncIterator[dict]:
        """Yield the current snapshot, then the latest one after each change."""
        loop = asyncio.get_running_loop()
        changed = asyncio.Event()
        previous = None
        while True:
            with self._lock:
                latest = self._latest
                if latest is previous:
                    self._waiters[changed] = loop
            if latest is not previous:
                previous = latest
                yield latest
                continue
            try:
                await changed.wait()
            finally:
                with self._lock:
                    self._waiters.pop(changed, None)
                changed.clear()

    def report(
        self,
        phase: str,
        *,
        step: int | None = None,
        batch: tuple[int, int] | None = None,
        evaluations: list[tuple[str, int, int, int]] | None = None,
        inflight_train: int = 0,
        inflight_eval: int = 0,
        inference: InferenceProgress | None = None,
    ) -> None:
        snapshot: dict[str, Any] = {"phase": phase, "step": step}
        if batch is not None:
            snapshot["train"] = {"current": batch[0], "total": batch[1], "inflight": inflight_train}
            snapshot["evalInflight"] = inflight_eval
            snapshot["evaluations"] = [
                {"name": name, "step": epoch, "current": current, "total": total}
                for name, epoch, current, total in evaluations or ()
            ]
        if inference is not None:
            snapshot["inference"] = inference
        with self._lock:
            if "transfer" in self._latest:
                snapshot["transfer"] = self._latest["transfer"]
            self._publish(snapshot)

    def report_transfer(self, transfer: dict | None) -> None:
        with self._lock:
            snapshot = self._latest.copy()
            if transfer is None:
                snapshot.pop("transfer", None)
            else:
                snapshot["transfer"] = transfer
            self._publish(snapshot)

    @property
    def transfer(self) -> dict | None:
        with self._lock:
            return self._latest.get("transfer")

    def _publish(self, snapshot: dict) -> None:
        if snapshot == self._latest:
            return
        self._latest = snapshot
        for event, loop in self._waiters.items():
            loop.call_soon_threadsafe(event.set)
        self._waiters.clear()
