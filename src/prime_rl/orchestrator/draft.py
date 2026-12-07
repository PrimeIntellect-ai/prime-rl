import time
from pathlib import Path

from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.utils.logger import format_time, get_logger


class DraftLoader(Reconfigurable):
    """Keeps every policy engine on the configured draft. A changed draft loads at the next policy weight
    sync, while the engines are paused. Drafts only change speed, never the sampled distribution, so a
    failed load restores the last good draft and the run continues; ``take_rejected`` hands the failed
    draft to the orchestrator, which reverts the config."""

    def __init__(self, admin_plane: AdminPlane, served: Path, draft: Path):
        self.admin_plane = admin_plane
        self.served: Path | None = served
        """The draft every engine serves; None when a failed load left them uncertain."""
        self.good = served
        self.draft = draft
        self.requested = served
        """The draft engines that pull their weights were asked for last."""
        self.requested_at = 0.0
        self.rejected: Path | None = None
        self.loads = 0
        self.failures = 0
        self.load_time = 0.0

    def reconfigure(self, update: ConfigUpdate) -> None:
        self.draft = update.config.speculative_decoding.draft

    async def sync(self) -> None:
        if self.draft == self.served:
            return
        draft = self.draft
        if await self.load(draft):
            self.good = draft
            return
        self.draft = self.good
        if draft != self.good:
            self.rejected = draft
            await self.load(self.good)

    async def load(self, draft: Path) -> bool:
        start = time.perf_counter()
        try:
            await self.admin_plane.update_draft_weights(draft)
            digests = set(await self.admin_plane.draft_digests())
            if len(digests) != 1:
                raise RuntimeError(f"engines report {len(digests)} different draft fingerprints")
        except Exception as error:
            self.served = None
            self.failures += 1
            get_logger().error(f"Failed to load draft {draft} on every engine: {error!r}")
            return False
        self.served = draft
        self.loads += 1
        self.load_time = time.perf_counter() - start
        get_logger().success(f"Loaded draft {draft} on every engine in {format_time(self.load_time)}")
        return True

    async def sync_pulled(self, step: int) -> None:
        """Engines that pull their weights load a draft in the pause of their own next switch: ask them for the
        configured draft, then follow what they report. A draft any engine failed to load is rejected, and the
        engines are asked for the last good one."""
        if self.draft != self.requested:
            draft = self.draft
            try:
                await self.admin_plane.request_pulled_draft(draft)
            except Exception as error:
                get_logger().error(f"Engines refused draft {draft}: {error!r}")
                self._reject(draft)
                return
            self.requested, self.requested_at = draft, time.perf_counter()
        if self.requested == self.served:
            return
        name = self.requested.as_posix()
        try:
            states = await self.admin_plane.pulled_draft_states()
            if any(state["rejected"] == name for state in states):
                raise RuntimeError("an engine failed to load it")
            if not states or any(state["served"] != name for state in states):
                return
            digests = set(await self.admin_plane.draft_digests())
            if len(digests) != 1:
                raise RuntimeError(f"engines report {len(digests)} different draft fingerprints")
        except Exception as error:
            get_logger().error(f"Failed to load draft {self.requested} on every engine: {error!r}")
            self.served = None
            self._reject(self.requested)
            return
        self.served = self.good = self.requested
        self.loads += 1
        self.load_time = time.perf_counter() - self.requested_at
        get_logger().success(f"Engines serve draft {self.served}, {format_time(self.load_time)} after asking")

    def _reject(self, draft: Path) -> None:
        self.failures += 1
        self.draft = self.good
        if draft != self.good:
            self.rejected = draft

    def take_rejected(self) -> Path | None:
        rejected, self.rejected = self.rejected, None
        return rejected

    def gauges(self) -> dict[str, float]:
        return {
            "speculator/draft_loads": float(self.loads),
            "speculator/draft_load_failures": float(self.failures),
            "speculator/draft_load_time": self.load_time,
        }
