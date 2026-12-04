import os

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class LogConfig(BaseConfig):
    """Logging of one process."""

    level: str = Field(default_factory=lambda: os.environ.get("PRIME_LOG_LEVEL", "info"))
    """Log level for the process and the verifiers library it runs, env worker pools included.
    Defaults to ``$PRIME_LOG_LEVEL`` if set, else ``info``."""

    json_logging: bool = False
    """Emit newline-delimited JSON logs for aggregation (Loki, Grafana, etc.)."""


class PeriodicLogConfig(LogConfig):
    """Logging of a process that also logs a periodic view of its rollout pipeline."""

    interval: float = Field(10.0, gt=0)
    """Interval (seconds) for the periodic pipeline log."""


class TrainerLogConfig(LogConfig):
    """Logging of the trainer."""

    ranks_filter: list[int] = [0]
    """Trainer ranks to show in console output. Passed to ``torchrun --local-ranks-filter``."""


class SupervisedLogConfig(TrainerLogConfig):
    """Logging of the ``sft`` and ``pretrain`` trainer."""

    log_data: bool = False
    """Log the first data sample at startup."""
