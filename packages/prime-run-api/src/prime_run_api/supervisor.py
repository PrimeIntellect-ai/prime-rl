import asyncio
import logging
import time

import httpx
from obstore.exceptions import BaseError

from .actions import ActionConflict, advance
from .checkpoints import CheckpointStore, merge_checkpoints
from .state import RunState

logger = logging.getLogger(__name__)
TERMINAL = {"completed", "failed", "paused"}


class Supervisor:
    def __init__(self, state: RunState, store: CheckpointStore, targets: dict[str, str]):
        self.state = state
        self.store = store
        self.targets = targets
        self.wake = asyncio.Event()
        self._refresh = asyncio.Lock()
        self._stored = {}
        self._last_read = 0.0

    async def observe(self, client: httpx.AsyncClient) -> None:
        while True:
            self.wake.clear()
            if self.state.data["state"] in TERMINAL:
                await self.wake.wait()
                continue
            try:
                await self._tick(client)
            except (httpx.HTTPError, TimeoutError, BaseError, OSError, ValueError, KeyError) as exc:
                logger.warning("Observation failed (%s); retaining last snapshot", type(exc).__name__)
            pending = (self.state.data["action"] or {}).get("state") == "pending"
            active = any(c["phase"] in {"uploading", "downloading"} for c in self.state.data["checkpoints"])
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=1 if pending else 2 if active else 10)
            except TimeoutError:
                pass

    async def reconcile(self, lifecycle: str, trainer_done: bool) -> None:
        async with self._refresh:
            if self.state.data["state"] in TERMINAL:
                return
            if trainer_done and self.state.data.get("trainer_done") and lifecycle == self.state.data["state"]:
                return
            if trainer_done or lifecycle in TERMINAL:
                rows = await self._list()
                checkpoints = merge_checkpoints(rows, self.state.data["checkpoints"], True)
                self.state.update(state=lifecycle, checkpoints=checkpoints, trainer_done=True)
            elif self.state.data["state"] == "starting" and lifecycle == "running":
                self.state.update(state=lifecycle)

    def refresh_store(self) -> None:
        self._last_read = 0
        self.wake.set()

    async def _list(self) -> dict:
        async with asyncio.timeout(5):
            self._stored = await self.store.list()
        self._last_read = time.monotonic()
        return self._stored

    async def _tick(self, client: httpx.AsyncClient) -> None:
        if not self.state.data.get("trainer_done"):
            await self._observe_upload(client)
        try:
            await advance(self.state, client, self.targets)
        except ActionConflict as error:
            action = self.state.data["action"]
            self.state.update(action=action | {"state": "failed", "error": str(error)}, state="running")

    async def _observe_upload(self, client: httpx.AsyncClient) -> None:
        try:
            response = await client.get(self.targets["trainer"] + "/v1/checkpoints")
            response.raise_for_status()
            live = response.json()["checkpoints"]
            health = "reachable"
        except (httpx.HTTPError, ValueError, KeyError):
            live, health = [], "unreachable"
        async with self._refresh:
            if self.state.data.get("trainer_done") or self.state.data["state"] in TERMINAL:
                return
            previous = self.state.data["checkpoints"]
            active = any(c.get("phase") == "uploading" for c in previous + live)
            if time.monotonic() - self._last_read >= (2 if active else 30) or not self._last_read:
                await self._list()
            # Direct uploader observations take precedence over a stale trainer poll.
            reported = {
                event["step"]
                for event in self.state.data.get("activity", {}).values()
                if event["component"] == "uploader" and "step" in event
            }
            live = [c for c in live if c["step"] not in reported] + [
                c for c in self.state.data["checkpoints"] if c["step"] in reported
            ]
            checkpoints = merge_checkpoints(self._stored, live, False)
            self.state.update(checkpoints=checkpoints, components={"trainer": health})
