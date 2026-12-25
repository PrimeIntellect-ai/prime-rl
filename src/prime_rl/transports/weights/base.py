"""What both sides of a weight broadcast share. The trainer imports ``sender``, its consumer ``receiver``."""

import shutil
from pathlib import Path

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.utils.pathing import get_all_ckpt_steps, get_broadcast_dir, get_step_path
from prime_rl.utils.wiring import Wiring

# Broadcast-dir sentinels. Every transport goes through the same four stages:
# the trainer resets the step dir and raises ``.sender_ready``, the consumer
# joins the transfer and replies ``.receiver_ready`` (for NCCL with the
# engines paused inside the receive RPC), the trainer raises ``.started`` and
# moves the weights, then raises ``.finished`` — for filesystem, the weights
# are fully on disk.
SENDER_READY_MARKER = ".sender_ready"
RECEIVER_READY_MARKER = ".receiver_ready"
STARTED_MARKER = ".started"
FINISHED_MARKER = ".finished"

# ModelExpress adds two: the trainer names the version it offers in ``.mx_version``, and the
# consumer confirms its installation in ``.installed``.
VERSION_MARKER = ".mx_version"
INSTALLED_MARKER = ".installed"


def trainer_host() -> str:
    """The host of the trainer's rank 0, where the NCCL weight broadcast meets."""
    return Wiring.from_env().host("trainer")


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
