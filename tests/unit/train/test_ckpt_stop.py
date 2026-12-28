import atexit
import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from multiprocessing.connection import Connection
from typing import Any, cast

import pytest
from torch.distributed import TCPStore

from prime_rl.trainer.ckpt import CheckpointManager, PendingSave
from prime_rl.utils.logger import get_logger
from prime_rl.utils.utils import clean_exit

STOPPED = 128 + signal.SIGTERM


class Sync:
    """A checkpoint sync process that has uploads queued, and exits with ``code`` once it has run them."""

    def __init__(self, events: Connection, code: int):
        self.events = events
        self.code = code
        self.stdin = self

    def write(self, text: str) -> None:
        self.events.send(f"sync {text.strip()}")

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def poll(self) -> int | None:
        return None

    def wait(self) -> int:
        time.sleep(0.3)
        self.events.send("sync done")
        return self.code


class Trainer:
    """A trainer process: a checkpoint manager that stops on SIGTERM, and what it did."""

    def __init__(self, events: Connection):
        self.events = events
        self.manager = manager = CheckpointManager.__new__(CheckpointManager)
        manager.logger = get_logger()
        manager._work = threading.RLock()
        manager._stopping = manager._stop_deferred = manager._closed = False
        manager.pending = manager.sync = manager.remote = manager.deleter = manager._reply_thread = None
        manager._register = lambda step: events.send(f"registered {step}")
        manager.finish_on_sigterm()

    def write(self, step: int, seconds: float) -> None:
        """Start a background write of ``step`` that takes ``seconds``."""
        write = ThreadPoolExecutor(1).submit(time.sleep, seconds)
        self.manager.pending = PendingSave(step=step, staging=None, write=write, start_time=time.perf_counter())

    def join_engines(self) -> None:
        """Wait for a peer that never joins, in C++, where Python runs no signal handler."""
        self.events.send("ready")
        TCPStore("127.0.0.1", 0, 2, True, timedelta(seconds=60))

    def train(self) -> None:
        self.events.send("ready")
        while True:
            time.sleep(0.01)


WAITS = pytest.mark.parametrize("wait", [Trainer.join_engines, Trainer.train], ids=["blocked", "training"])


def stop_trainer(body: Callable[[Trainer], None]) -> tuple[int | None, list[str]]:
    """SIGTERM a trainer process that runs ``body`` once it is ready. Returns its exit code and what it did since."""
    receiver, sender = multiprocessing.Pipe(duplex=False)

    def run() -> None:
        atexit._clear()  # the hooks of the test process
        clean_exit(lambda: body(Trainer(sender)))()

    process = multiprocessing.get_context("fork").Process(target=run)
    process.start()
    sender.close()
    try:
        assert receiver.recv() == "ready"
        time.sleep(0.2)
        assert process.pid is not None
        os.kill(process.pid, signal.SIGTERM)
        process.join(timeout=10)
        exit_code = process.exitcode
    finally:
        process.kill()
        process.join()
    events = []
    while True:
        try:
            events.append(receiver.recv())
        except EOFError:
            return exit_code, events


@WAITS
def test_sigterm_stops_a_trainer_with_nothing_to_finish(wait):
    assert stop_trainer(wait) == (STOPPED, [])


@WAITS
@pytest.mark.parametrize("sync_code", [0, 1], ids=["uploaded", "upload-failed"])
def test_sigterm_finishes_the_checkpoint_in_flight_and_its_uploads(wait, sync_code: int):
    def body(trainer: Trainer) -> None:
        trainer.write(7, 0.5)
        trainer.manager.sync = cast(Any, Sync(trainer.events, sync_code))
        wait(trainer)

    assert stop_trainer(body) == (STOPPED, ["registered 7", "sync exit", "sync done"])


def test_sigterm_during_a_save_stops_the_trainer_once_the_save_ends():
    def body(trainer: Trainer) -> None:
        with trainer.manager._finishing():
            trainer.events.send("ready")
            time.sleep(0.5)
            trainer.write(7, 0.3)
            trainer.events.send("save ended")
        trainer.events.send("trained on")

    assert stop_trainer(body) == (STOPPED, ["save ended", "registered 7"])


def test_an_error_during_a_stop_does_not_cut_it_short():
    def body(trainer: Trainer) -> None:
        trainer.write(7, 0.5)
        try:
            trainer.train()
        finally:
            raise RuntimeError("the peers are gone")

    assert stop_trainer(body) == (STOPPED, ["registered 7"])


def test_a_stop_runs_the_exit_hooks():
    def body(trainer: Trainer) -> None:
        atexit.register(trainer.events.send, "hook")
        trainer.join_engines()

    assert stop_trainer(body) == (STOPPED, ["hook"])
