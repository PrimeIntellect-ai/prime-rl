import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prime_sandboxes import AsyncSandboxClient

from prime_rl.env.sandbox_owners import reap_previous_sandbox_pools, register_sandbox_pool


@pytest.mark.asyncio
async def test_resume_claims_only_dead_pools_of_earlier_attempts(tmp_path):
    old, new = (tmp_path / f"attempt_{n}" / "resolved" for n in (1, 2))
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    markers = old / "sandbox-owners"
    with register_sandbox_pool(new), patch.object(AsyncSandboxClient, "bulk_delete", new_callable=AsyncMock) as delete:
        with register_sandbox_pool(old) as label:
            # A pool that still serves keeps its sandboxes.
            await reap_previous_sandbox_pools(new)
            delete.assert_not_awaited()

        # A failed delete does not stop the resume, and the next resume tries again.
        delete.side_effect = RuntimeError("unavailable")
        await reap_previous_sandbox_pools(new)
        delete.side_effect = None
        delete.return_value.failed = [{"error": "unavailable"}]
        await reap_previous_sandbox_pools(new)
        assert len(list(markers.iterdir())) == 1
        delete.return_value.failed = []
        delete.return_value.succeeded = ["old-box"]
        await reap_previous_sandbox_pools(new)
        assert not list(markers.iterdir())
        await reap_previous_sandbox_pools(new)
        assert delete.await_count == 3
        delete.assert_awaited_with(labels=[label])


@pytest.mark.asyncio
async def test_a_reap_that_cannot_lock_or_reach_prime_does_not_stop_the_resume(tmp_path):
    old, new = (tmp_path / f"attempt_{n}" / "resolved" for n in (1, 2))
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    with register_sandbox_pool(old):
        pass
    markers = old / "sandbox-owners"
    with patch.object(AsyncSandboxClient, "bulk_delete", new_callable=AsyncMock) as delete:
        # NFS answers an exclusive flock on a descriptor it cannot write with EBADF.
        with patch("prime_rl.env.sandbox_owners.fcntl.flock", side_effect=OSError(9, "Bad file descriptor")):
            await reap_previous_sandbox_pools(new)
        delete.assert_not_awaited()
        with patch.object(AsyncSandboxClient, "__aenter__", side_effect=RuntimeError("no API key")):
            await reap_previous_sandbox_pools(new)
        delete.assert_not_awaited()
    assert len(list(markers.iterdir())) == 1


@pytest.mark.asyncio
async def test_reap_deletes_many_pools_concurrently(tmp_path):
    from prime_rl.env import sandbox_owners

    old, new = (tmp_path / f"attempt_{n}" / "resolved" for n in (1, 2))
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    for _ in range(100):
        with register_sandbox_pool(old):
            pass
    markers = old / "sandbox-owners"
    running = peak = 0

    async def delete(labels):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return SimpleNamespace(failed=[], succeeded=["box"])

    with patch.object(AsyncSandboxClient, "bulk_delete", side_effect=delete) as bulk_delete:
        await reap_previous_sandbox_pools(new)
    assert bulk_delete.await_count == 100
    assert not list(markers.iterdir())
    assert 1 < peak <= sandbox_owners.REAP_CONCURRENCY
