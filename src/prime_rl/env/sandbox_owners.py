"""Ownership of Prime sandboxes provisioned by launcher-managed env pools."""

import asyncio
import fcntl
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from prime_rl.utils.logger import get_logger

REAP_CONCURRENCY = 32
"""Pools whose sandboxes are deleted at once. Each attempt of a large run leaves one marker per
env-pool replica (~1,700 on INTELLECT-4), and one bulk delete is a round trip to the sandbox
API, so a sequential reap of two attempts took ~33 min. The cap keeps the API under its rate
limits."""


def _label(marker: Path) -> str:
    # Copying a run directory must not give the copy ownership of the source's VMs.
    return "prl-pool-" + uuid.uuid5(uuid.NAMESPACE_URL, marker.as_uri()).hex


@contextmanager
def register_sandbox_pool(config_dir: Path) -> Generator[str]:
    """Record the pool before it can provision a VM. Every replica gets its own label."""
    directory = config_dir.resolve() / "sandbox-owners"
    directory.mkdir(exist_ok=True)
    marker = directory / uuid.uuid4().hex
    with marker.open("x") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not marker.exists():
            raise RuntimeError(f"Sandbox pool ownership was already reclaimed: {marker}")
        yield _label(marker)


async def reap_previous_sandbox_pools(config_dir: Path) -> None:
    """Terminate VMs from earlier attempts in this run. Snapshots have a separate ledger."""
    # A failed reap must not stop the resume: stranded sandboxes still end at their
    # idle timeout. A marker stays until its sandboxes are gone, so the next resume
    # tries again.
    try:
        await _reap(config_dir)
    except Exception as e:  # noqa: BLE001 - see above
        get_logger().warning(f"Failed to reap the sandboxes of earlier attempts - {e!r}")


async def _reap(config_dir: Path) -> None:
    attempt = config_dir.resolve().parent
    number = attempt.name.removeprefix("attempt_")
    if not attempt.name.startswith("attempt_") or not number.isdecimal():
        return
    markers = [
        marker
        for directory in attempt.parent.glob("attempt_*")
        if directory.name.removeprefix("attempt_").isdecimal()
        and int(directory.name.removeprefix("attempt_")) < int(number)
        for marker in (directory / "resolved" / "sandbox-owners").glob("*")
    ]
    if not markers:
        return

    from prime_sandboxes import AsyncSandboxClient

    t0 = time.perf_counter()
    gate = asyncio.Semaphore(REAP_CONCURRENCY)
    async with AsyncSandboxClient() as client:
        # One marker's error must not close the client under the other reaps still in flight.
        results = await asyncio.gather(
            *(_reap_marker(client, marker, gate) for marker in markers), return_exceptions=True
        )
    counts = []
    for marker, result in zip(markers, results):
        if isinstance(result, BaseException):
            get_logger().warning(f"Failed to reap the sandboxes of {marker} - {result!r}")
            result = None
        counts.append(result)
    get_logger().info(
        f"Reaped {sum(1 for n in counts if n is not None)}/{len(markers)} sandbox pools of earlier attempts "
        f"({sum(n or 0 for n in counts)} sandboxes) in {time.perf_counter() - t0:.0f}s"
    )


async def _reap_marker(client, marker: Path, gate: asyncio.Semaphore) -> int | None:
    """Delete one dead pool's sandboxes and its marker. Returns the number of sandboxes it
    terminated, or None when the marker stays (pool still serving, or the delete failed)."""
    async with gate:
        # Even an older attempt can still be serving. Only a dead pool releases its lock.
        # A lock held on another node may not be visible here; after a requeue the
        # earlier attempt's processes are gone anyway.
        # Opened writable: on NFS an exclusive flock is a POSIX write lock.
        try:
            owner = marker.open("r+")
        except OSError as e:
            get_logger().warning(f"Not reaping the sandboxes of {marker}: cannot open it - {e!r}")
            return None
        with owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                get_logger().warning(f"Not reaping the sandboxes of {marker}: its pool is still serving")
                return None
            except OSError as e:
                get_logger().warning(f"Not reaping the sandboxes of {marker}: cannot lock it - {e!r}")
                return None
            try:
                result = await client.bulk_delete(labels=[_label(marker)])
            except Exception as e:  # noqa: BLE001 - cleanup is best-effort, see above
                get_logger().warning(f"Failed to terminate the sandboxes of {marker} - {e!r}")
                return None
            if result.failed:
                get_logger().warning(f"Failed to terminate sandboxes of {marker}: {result.failed}")
                return None
            if result.succeeded:
                get_logger().info(
                    f"Requested termination of {len(result.succeeded)} sandboxes from {marker.parent.parent.parent.name}"
                )
            marker.unlink(missing_ok=True)
            return len(result.succeeded or [])
