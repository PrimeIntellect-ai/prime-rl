import functools
import importlib
import inspect
import math
import os
import sys
from contextlib import contextmanager
from typing import Any, Callable

from prime_rl.utils.logger import get_logger


def import_object(dotted_path: str) -> Any:
    """Import an object from a dotted path like 'my_module.submodule.MyClass'."""
    module_path, _, name = dotted_path.rpartition(".")
    module = importlib.import_module(module_path)
    return getattr(module, name)


_exit_callbacks: list[Callable[[], bool]] = []


def register_exit_callback(callback: Callable[[], bool]) -> None:
    """Run ``callback`` once when a ``clean_exit`` function returns or fails (not on ``KeyboardInterrupt``), before
    the process group is destroyed. It returns whether a background thread is still inside a collective, in which
    case the process exits without destroying the process group."""
    _exit_callbacks.append(callback)


def _run_exit_callbacks() -> bool:
    """Run the exit callbacks; returns whether any left a background thread inside a collective."""
    in_collective = False
    while _exit_callbacks:
        in_collective |= _exit_callbacks.pop()()
    return in_collective


def _exit_now(code: int) -> None:
    """Exit without destroying the process group or joining background threads, which would wait for collectives
    other ranks may never join."""
    get_logger().complete()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _process_group_initialized() -> bool:
    dist = sys.modules.get("torch.distributed")
    return dist is not None and dist.is_initialized()


def _finish_exit() -> None:
    if _run_exit_callbacks():
        _exit_now(1)
    destroy_process_group()


def _handle_keyboard_interrupt() -> None:
    """Exit immediately without waiting on exit callbacks, process-group teardown, or background threads when
    distributed is initialized (those can block on in-flight collectives)."""
    _exit_callbacks.clear()
    if _process_group_initialized():
        _exit_now(130)


def destroy_process_group() -> None:
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_initialized():
        dist.destroy_process_group()


def _finish_wandb(exit_code: int | None = None) -> None:
    # Env workers and runs without a W&B monitor never load the SDK.
    if (wandb := sys.modules.get("wandb")) is not None:
        wandb.finish(exit_code=exit_code)


def clean_exit(func: Callable) -> Callable:
    """
    A decorator that ensures the a torch.distributed process group is properly
    cleaned up after the decorated function runs or raises an exception. Torch is
    looked up lazily: a process that never imported it (eval) has no group.
    """
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            interrupted = False
            try:
                ret = await func(*args, **kwargs)
                _finish_wandb()
                return ret
            except KeyboardInterrupt:
                interrupted = True
                _handle_keyboard_interrupt()
                raise
            except Exception:
                get_logger().opt(exception=True).error(f"Fatal error in {getattr(func, '__name__', repr(func))}")
                _finish_wandb(exit_code=1)
                # sys.exit raises SystemExit so the finally block still runs.
                # raise alone doesn't terminate the process in an async context —
                # the event loop swallows it and the process hangs indefinitely.
                sys.exit(1)
            finally:
                if not interrupted:
                    _finish_exit()

        return async_wrapper
    else:

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            interrupted = False
            try:
                ret = func(*args, **kwargs)
                _finish_wandb()
                return ret
            except KeyboardInterrupt:
                interrupted = True
                _handle_keyboard_interrupt()
                raise
            except Exception:
                get_logger().opt(exception=True).error(f"Fatal error in {getattr(func, '__name__', repr(func))}")
                _finish_wandb(exit_code=1)
                # Before the exit below skips the finally block. A callback may wait on other ranks' background
                # threads (an async checkpoint write), which keep running while their main threads are stuck.
                _run_exit_callbacks()
                if _process_group_initialized():
                    # A failed rank exits now, so the launcher tears the job down: destroying the process group
                    # (and joining background threads at exit) waits for collectives the other ranks may never
                    # join, until the NCCL watchdog fires.
                    _exit_now(1)
                # sys.exit raises SystemExit so the finally block still runs.
                sys.exit(1)
            finally:
                if not interrupted:
                    _finish_exit()

        return sync_wrapper


def format_num(num: float | int, precision: int = 2) -> str:
    """
    Format a number in human-readable format with abbreviations.
    """
    sign = "-" if num < 0 else ""
    num = abs(num)
    if num < 1e3:
        return f"{sign}{num:.{precision}f}" if isinstance(num, float) else f"{sign}{num}"
    elif num < 1e6:
        return f"{sign}{num / 1e3:.{precision}f}K"
    elif num < 1e9:
        return f"{sign}{num / 1e6:.{precision}f}M"
    else:
        return f"{sign}{num / 1e9:.{precision}f}B"


def sanitize(obj: Any) -> tuple[Any, list[str]]:
    """Recursively drop non-finite floats (NaN/inf), which are not valid JSON.
    Returns the sanitized object and the dotted paths of the dropped values."""
    dropped_paths: list[str] = []

    def keep(item: Any, path: str) -> bool:
        if isinstance(item, float) and not math.isfinite(item):
            dropped_paths.append(path)
            return False
        return True

    def walk(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            return {
                key: walk(item, child)
                for key, item in value.items()
                if keep(item, child := f"{path}.{key}" if path else key)
            }
        if isinstance(value, list):
            return [walk(item, child) for index, item in enumerate(value) if keep(item, child := f"{path}[{index}]")]
        return value

    return walk(obj, ""), dropped_paths


def get_free_port() -> int:
    """Find and return a free port"""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))  # Bind to any available port
        s.listen(1)
        port = s.getsockname()[1]
    return port


@contextmanager
def default_dtype(dtype):
    import torch

    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)
