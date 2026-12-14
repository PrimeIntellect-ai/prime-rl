"""Latest component progress. Producers only replace an in-memory snapshot."""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Callable
from typing import Any

COUNTER_INTERVAL = 0.25


class Progress:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}
        self._latest: dict[str, Any] = {"phase": "starting"}

    def report(
        self,
        phase: str,
        *,
        step: int | None = None,
        batch: tuple[int, int] | None = None,
        evaluations: list[tuple[str, int, int, int]] | None = None,
        inflight_train: int = 0,
        inflight_eval: int = 0,
    ) -> None:
        snapshot: dict[str, Any] = {"phase": phase, "step": step}
        if batch is not None:
            snapshot["train"] = {"current": batch[0], "total": batch[1], "inflight": inflight_train}
            snapshot["evalInflight"] = inflight_eval
            snapshot["evaluations"] = [
                {"name": name, "step": epoch, "current": current, "total": total}
                for name, epoch, current, total in evaluations or ()
            ]
        with self._lock:
            if snapshot == self._latest:
                return
            self._latest = snapshot
            for event, loop in self._waiters.items():
                loop.call_soon_threadsafe(event.set)
            self._waiters.clear()

    async def stream(self, read_transfer: Callable[[], dict | None] | None = None) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        previous = transfer = None
        next_read = 0.0
        while True:
            if read_transfer is not None and loop.time() >= next_read:
                transfer = await asyncio.to_thread(read_transfer)
                next_read = loop.time() + COUNTER_INTERVAL
            with self._lock:
                latest = self._latest
            sample = {**latest, "transfer": transfer} if transfer is not None else latest
            if sample != previous:
                yield json.dumps(sample, separators=(",", ":")).encode() + b"\n"
                previous = sample
            else:
                yield b"\n"

            changed = asyncio.Event()
            with self._lock:
                if latest is not self._latest:
                    continue
                self._waiters[changed] = loop
            try:
                async with asyncio.timeout_at(next_read if read_transfer is not None else loop.time() + 5):
                    await changed.wait()
            except TimeoutError:
                pass
            finally:
                with self._lock:
                    self._waiters.pop(changed, None)
