"""Latest component progress. Producers only replace an in-memory snapshot."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any


class Progress:
    def __init__(self) -> None:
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
        self._latest = snapshot

    async def stream(self, read_transfer: Callable[[], dict | None] | None = None) -> AsyncIterator[bytes]:
        previous = None
        while True:
            sample = self._latest
            if read_transfer is not None:
                transfer = await asyncio.to_thread(read_transfer)
                if transfer is not None:
                    sample = {**sample, "transfer": transfer}
            if sample != previous:
                yield json.dumps(sample, separators=(",", ":")).encode() + b"\n"
                previous = sample
            else:
                yield b"\n"
            await asyncio.sleep(1)
