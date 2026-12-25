import signal
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pytest

from prime_rl.trainer.ckpt import CheckpointManager, PendingSave
from prime_rl.utils.logger import get_logger


def manager_writing(step: int, seconds: float) -> tuple[CheckpointManager, list[int]]:
    """A checkpoint manager whose background write of ``step`` takes ``seconds``."""
    manager = CheckpointManager.__new__(CheckpointManager)
    manager.logger = get_logger()
    manager.busy = 0
    manager.stop_signal = None
    manager.sync = None
    manager.remote = None
    manager.deleter = None
    manager._reply_thread = None
    registered: list[int] = []
    manager._register = lambda step: registered.append(step)
    write = ThreadPoolExecutor(1).submit(time.sleep, seconds)
    manager.pending = PendingSave(step=step, staging=None, write=write, start_time=time.perf_counter())
    return manager, registered


def test_sigterm_finishes_the_checkpoint_in_flight_before_the_trainer_exits():
    manager, registered = manager_writing(7, 1.0)
    with pytest.raises(SystemExit) as exc:
        manager._on_stop_signal(signal.SIGTERM, None)
    assert exc.value.code == 128 + signal.SIGTERM
    assert registered == [7]


def test_sigterm_during_a_save_stops_the_trainer_once_the_save_ends():
    manager, registered = manager_writing(7, 1.0)
    save_ended = False
    with pytest.raises(SystemExit) as exc:
        with manager._finishing():
            manager._on_stop_signal(signal.SIGTERM, None)
            save_ended = True
    assert save_ended
    assert exc.value.code == 128 + signal.SIGTERM
    assert registered == [7]


class Sync:
    """A checkpoint sync process that has uploads queued, and exits with ``code`` once it has run them."""

    def __init__(self, code: int):
        self.code = code
        self.commands: list[str] = []
        self.waited = False
        self.stdin = self

    def write(self, text: str) -> None:
        self.commands.append(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def poll(self) -> int | None:
        return None

    def wait(self) -> int:
        self.waited = True
        return self.code


@pytest.mark.parametrize("code", [0, 1], ids=["uploaded", "upload-failed"])
def test_sigterm_finishes_the_uploads_of_the_checkpoint_before_the_trainer_exits(code: int):
    manager, registered = manager_writing(7, 0.1)
    sync = Sync(code)
    manager.sync = cast(Any, sync)
    with pytest.raises(SystemExit) as exc:
        manager._on_stop_signal(signal.SIGTERM, None)
    assert exc.value.code == 128 + signal.SIGTERM
    assert registered == [7]
    assert sync.commands[-1] == "exit\n" and sync.waited
