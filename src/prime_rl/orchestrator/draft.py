import time
from pathlib import Path

from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.transports.weights.base import FINISHED_MARKER
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import get_all_ckpt_steps, get_step_path, marker_exists
from prime_rl.utils.specdec import check_draft_swap, local_draft_dir


class DraftLoader(Reconfigurable):
    """Keeps every policy engine on the configured draft. A changed draft loads at the next policy weight
    sync, while the engines are paused. Drafts only change speed, never the sampled distribution, so a
    failed load restores the last good draft and the run continues; ``take_rejected`` hands the failed
    draft to the orchestrator, which reverts the config.

    With ``follow``, the trainer's directory of published drafts, each sync first takes the newest complete draft
    published since the last one it took, once it passes the swap check against the launch draft."""

    def __init__(self, admin_plane: AdminPlane, served: Path, draft: Path, follow: Path | None = None):
        self.admin_plane = admin_plane
        self.launch = served
        self.follow = follow
        self.followed_step = -1
        self.served: Path | None = served
        """The draft every engine serves; None when a failed load left them uncertain."""
        self.good = served
        self.draft = draft
        self.rejected: Path | None = None
        self.loads = 0
        self.failures = 0
        self.load_time = 0.0

    def reconfigure(self, update: ConfigUpdate) -> None:
        self.draft = update.config.speculative_decoding.draft

    async def sync(self) -> None:
        if self.follow is not None:
            self.follow_trainer()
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

    def follow_trainer(self) -> None:
        published = [
            step
            for step in get_all_ckpt_steps(self.follow)
            if step > self.followed_step and marker_exists(get_step_path(self.follow, step) / FINISHED_MARKER)
        ]
        if not published:
            return
        self.followed_step = max(published)
        draft = get_step_path(self.follow, self.followed_step)
        try:
            check_draft_swap(local_draft_dir(str(self.launch)), draft)
        except (OSError, ValueError) as error:
            self.failures += 1
            get_logger().error(f"Not serving the trainer's draft {draft}: {error}")
            return
        self.draft = draft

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

    def take_rejected(self) -> Path | None:
        rejected, self.rejected = self.rejected, None
        return rejected

    def gauges(self) -> dict[str, float]:
        return {
            "speculator/draft_loads": float(self.loads),
            "speculator/draft_load_failures": float(self.failures),
            "speculator/draft_load_time": self.load_time,
        }
