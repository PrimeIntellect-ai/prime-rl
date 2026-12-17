"""Coordinate policy switches across vLLM API processes and the pod termination hook."""

import argparse
import asyncio
import fcntl
import os
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path


class SwitchGate:
    """Holds against this server's switches (``/weight_pull/hold``), across its API server processes: any of them
    may take a hold, while one runs the puller. A hold waits out a switch in progress, and no switch starts while a
    hold lasts. A file lock on the host, keyed by the server's port."""

    def __init__(self, port: int):
        self.path = Path(tempfile.gettempdir()) / f"prime-rl-weight-pull-{port}"

    @asynccontextmanager
    async def locked(self) -> AsyncIterator[int]:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_EX)
            yield fd
        finally:
            # Closing the file releases the lock
            os.close(fd)

    @staticmethod
    def held(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        deadline = os.read(fd, 64)
        return bool(deadline) and float(deadline) > time.monotonic()

    @staticmethod
    def hold(fd: int, seconds: float) -> None:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, repr(time.monotonic() + seconds).encode())


async def drain(port: int):
    # Wait for the current read to release its MX lease. Keep serving while
    # EndpointSlice removal propagates through DNS to the router.
    gate = SwitchGate(port)
    async with gate.locked() as fd:
        gate.hold(fd, 180)
    await asyncio.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    asyncio.run(drain(parser.parse_args().port))
