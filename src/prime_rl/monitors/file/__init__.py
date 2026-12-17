from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prime_rl.monitors.file.monitor import FileMonitor

__all__ = ["FileMonitor"]


def __getattr__(name: str):
    if name == "FileMonitor":
        from prime_rl.monitors.file.monitor import FileMonitor

        return FileMonitor
    raise AttributeError(name)
