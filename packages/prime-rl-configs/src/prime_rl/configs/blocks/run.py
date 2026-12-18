from typing import Annotated, TypeAlias

from pydantic import AfterValidator, Field

from prime_rl.configs.base import BaseConfig

# Launcher-managed env vars that a component's `env_vars` must not set: the process's GPUs, the
# run's identity, which also names its W&B run, the wiring, the admin token and the attempt. A
# process sets its `env_vars` over the env its launcher gives it, so they would override the
# launcher's values — reject them instead.
PROTECTED_ENV_VARS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "PRL_RUN_ID",
        "PRL_RUN_NAME",
        "WANDB_RUN_ID",
        "PRL_HOSTS",
        "PRL_COMPONENT",
        "PRL_NODE_RANK",
        "PRL_OWN_IP",
        "PRL_ADMIN_TOKEN",
        "PRL_ADMIN_TOKEN_SHA256",
        "PRL_ATTEMPT_CONFIG_DIR",
        "PRL_ATTEMPT_LOG_DIR",
        "PRL_LOG_FILE",
    }
)


def reject_protected_env_vars(env_vars: dict[str, str]) -> dict[str, str]:
    clobbered = sorted(PROTECTED_ENV_VARS & env_vars.keys())
    if clobbered:
        raise ValueError(
            f"env_vars cannot set launcher-managed vars {clobbered} — set by the launcher, not overridable"
        )
    return env_vars


EnvVars: TypeAlias = Annotated[dict[str, str], AfterValidator(reject_protected_env_vars)]
"""A per-component `env_vars` mapping, validated to not clobber `PROTECTED_ENV_VARS`."""


class RunConfig(BaseConfig):
    """Identity of a run: its name and its directory."""

    name: str | None = None
    """Run name. Auto-generated as ``<envs>--<model>--<short-id>`` when unset, so every launch gets a fresh, readable run directory; set an explicit name (e.g. an experiment name) to get a predictable run directory, which is also required to resume a previous run. Unless set explicitly, the W&B run name and the Prime platform run name inherit it."""

    dir: str | None = None
    """Run directory name — the run writes all its artifacts to ``output_dir / dir``. Defaults to ``run.name``; set it only when the directory should differ from the display name."""


class ControlConfig(BaseConfig):
    """The control API of a process: the HTTP server that accepts commands while the run goes on."""

    host: str = "0.0.0.0"
    """Address the control API binds to."""

    port: int = Field(8040, ge=1, le=65535)
    """Port the control API listens on."""

    admin_token_var: str = "PRIME_RL_ADMIN_TOKEN"
    """Name of the environment variable holding the run's admin token. When it, or ``<name>_SHA256`` holding the token's SHA-256 digest, is set, every control request must carry the token in the ``X-Prime-Admin-Token`` header."""


class GCConfig(BaseConfig):
    """Scheduled Python garbage collection."""

    interval: int = Field(50, ge=1)
    """Run a scheduled garbage collection every N training steps, in place of Python's automatic collections that would run at unpredictable times."""


class HeartbeatConfig(BaseConfig):
    """Heartbeat pings to an uptime monitor (e.g. Better Stack) while the process makes progress."""

    url: str
    """URL to send the heartbeat to."""

    min_interval: float = Field(30.0, gt=0)
    """Minimum seconds between pings. Beats can arrive far more often (evals beat once
    per landed episode); surplus beats are dropped to stay under Better Stack's heartbeat
    rate limit. Size it well under the monitor's period."""
