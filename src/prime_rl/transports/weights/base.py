"""What both sides of a weight broadcast share. The trainer imports ``sender``, its consumer ``receiver``."""

import asyncio
import shutil
import time
from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.utils.pathing import get_all_ckpt_steps, get_broadcast_dir, get_step_path
from prime_rl.utils.wiring import Wiring

# Broadcast-dir sentinels. Every transport goes through the same four stages:
# the trainer resets the step dir and raises ``.sender_ready``, the consumer
# joins the transfer and replies ``.receiver_ready``, the trainer raises
# ``.started`` and moves the weights, then raises ``.finished`` — for
# filesystem, the weights are fully on disk.
SENDER_READY_MARKER = ".sender_ready"
RECEIVER_READY_MARKER = ".receiver_ready"
STARTED_MARKER = ".started"
FINISHED_MARKER = ".finished"

# ModelExpress adds two: the trainer names the version it offers in ``.mx_version``, and the
# consumer confirms its installation in ``.installed``.
VERSION_MARKER = ".mx_version"
INSTALLED_MARKER = ".installed"

# After the version in ``.mx_version``: it holds only what changed since the version before. After the version in
# ``.installed``: an engine could not apply that, so the trainer offers the step again in full.
SPARSE_KIND = " sparse"
REFUSED = " refused"

# Seconds between two looks for a marker. The trainer is blocked during a broadcast, and an update waits for several
# markers in a row.
MARKER_POLL_INTERVAL = 0.01


class MarkerPoll:
    """Paces a consumer's looks for markers. Each look blocks the event loop for a few calls to a shared filesystem, so
    a wait that lasts more than a second looks less often."""

    def __init__(self) -> None:
        self.restart()

    def restart(self) -> None:
        """Start the next wait."""
        self._start = time.monotonic()

    async def sleep(self) -> None:
        waited = time.monotonic() - self._start
        await asyncio.sleep(MARKER_POLL_INTERVAL if waited < 1 else 10 * MARKER_POLL_INTERVAL)


def modelexpress_host(config: ModelExpressWeightBroadcastConfig) -> str:
    """The host of the ModelExpress server: the configured one, else the run's own."""
    return config.host or Wiring.from_env().host("modelexpress-server")


def prune_broadcasts_beyond(output_dir: Path, step: int) -> None:
    """Remove broadcast dirs beyond ``step``. Resume hygiene, run by the
    trainer master before its startup broadcast: stale leftovers of a longer
    crashed run would otherwise steer the consumer past the resume point."""
    broadcast_dir = get_broadcast_dir(output_dir)
    for old_step in get_all_ckpt_steps(broadcast_dir):
        if old_step > step:
            shutil.rmtree(get_step_path(broadcast_dir, old_step), ignore_errors=True)


def latest_finished_broadcast(output_dir: Path) -> int:
    """The newest version whose broadcast finished, -1 if none."""
    broadcast_dir = get_broadcast_dir(output_dir)
    finished = [
        step
        for step in get_all_ckpt_steps(broadcast_dir)
        if (get_step_path(broadcast_dir, step) / FINISHED_MARKER).exists()
    ]
    return max(finished, default=-1)
