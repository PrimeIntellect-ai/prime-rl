import asyncio
import sys
from types import SimpleNamespace

import pytest

from prime_rl.utils import utils


@pytest.fixture(autouse=True)
def _clean_exit_callbacks():
    utils._exit_callbacks.clear()
    yield
    utils._exit_callbacks.clear()


def _fake_dist(monkeypatch, *, initialized: bool):
    destroyed: list[bool] = []
    fake = SimpleNamespace(
        is_initialized=lambda: initialized,
        destroy_process_group=lambda: destroyed.append(True),
    )
    monkeypatch.setitem(sys.modules, "torch.distributed", fake)
    return destroyed


def _stub_exit_now(monkeypatch):
    codes: list[int] = []

    def fake_exit_now(code: int) -> None:
        codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(utils, "_exit_now", fake_exit_now)
    return codes


def test_clean_exit_sync_keyboard_interrupt_skips_callbacks_and_destroys_nothing(monkeypatch):
    destroyed = _fake_dist(monkeypatch, initialized=True)
    exit_codes = _stub_exit_now(monkeypatch)
    callback_called = False

    def cb() -> bool:
        nonlocal callback_called
        callback_called = True
        return False

    @utils.clean_exit
    def fn():
        utils.register_exit_callback(cb)
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc_info:
        fn()

    assert exc_info.value.code == 130
    assert exit_codes == [130]
    assert not callback_called
    assert not destroyed
    assert utils._exit_callbacks == []


def test_clean_exit_sync_keyboard_interrupt_without_dist_reraises_and_skips_callbacks(monkeypatch):
    destroyed = _fake_dist(monkeypatch, initialized=False)
    exit_codes = _stub_exit_now(monkeypatch)
    callback_called = False

    def cb() -> bool:
        nonlocal callback_called
        callback_called = True
        return False

    @utils.clean_exit
    def fn():
        utils.register_exit_callback(cb)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fn()

    assert exit_codes == []
    assert not callback_called
    assert not destroyed
    assert utils._exit_callbacks == []


def test_clean_exit_async_keyboard_interrupt_skips_callbacks_and_destroys_nothing(monkeypatch):
    destroyed = _fake_dist(monkeypatch, initialized=True)
    exit_codes = _stub_exit_now(monkeypatch)
    callback_called = False

    def cb() -> bool:
        nonlocal callback_called
        callback_called = True
        return False

    @utils.clean_exit
    async def fn():
        utils.register_exit_callback(cb)
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(fn())

    assert exc_info.value.code == 130
    assert exit_codes == [130]
    assert not callback_called
    assert not destroyed
    assert utils._exit_callbacks == []


def test_clean_exit_async_keyboard_interrupt_without_dist_reraises_and_skips_callbacks(monkeypatch):
    destroyed = _fake_dist(monkeypatch, initialized=False)
    exit_codes = _stub_exit_now(monkeypatch)
    callback_called = False

    def cb() -> bool:
        nonlocal callback_called
        callback_called = True
        return False

    @utils.clean_exit
    async def fn():
        utils.register_exit_callback(cb)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(fn())

    assert exit_codes == []
    assert not callback_called
    assert not destroyed
    assert utils._exit_callbacks == []


def test_clean_exit_sync_exception_runs_callbacks_before_fast_exit(monkeypatch):
    _fake_dist(monkeypatch, initialized=True)
    monkeypatch.setattr(utils.wandb, "finish", lambda **_: None)
    events: list[str] = []

    def cb() -> bool:
        events.append("callback")
        return False

    def fake_exit_now(code: int) -> None:
        events.append(f"exit_now:{code}")
        raise SystemExit(code)

    monkeypatch.setattr(utils, "_exit_now", fake_exit_now)

    @utils.clean_exit
    def fn():
        utils.register_exit_callback(cb)
        raise RuntimeError("boom")

    with pytest.raises(SystemExit) as exc_info:
        fn()

    assert exc_info.value.code == 1
    assert events == ["callback", "exit_now:1"]


def test_clean_exit_sync_system_exit_still_runs_callbacks_and_teardown(monkeypatch):
    destroyed = _fake_dist(monkeypatch, initialized=True)
    exit_codes = _stub_exit_now(monkeypatch)
    events: list[str] = []

    def cb() -> bool:
        events.append("callback")
        return False

    @utils.clean_exit
    def fn():
        utils.register_exit_callback(cb)
        sys.exit(0)

    with pytest.raises(SystemExit) as exc_info:
        fn()

    assert exc_info.value.code == 0
    assert exit_codes == []
    assert events == ["callback"]
    assert destroyed == [True]
