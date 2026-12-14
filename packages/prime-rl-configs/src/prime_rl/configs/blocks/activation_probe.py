"""Activation probes: user modules that score the model's hidden states during a run."""

from typing import Any

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class ActivationProbeConfig(BaseConfig):
    """One ``[[activation_probe]]`` entry. A probe is an ``nn.Module`` whose ``layers`` lists the HF
    ``output_hidden_states`` indices it reads and whose ``forward(hidden_states, tokens, mask)`` returns scores per
    sample or per token. The interface is documented in ``prime_rl.trainer.activation_probe``."""

    import_path: str = Field(pattern=r"^[\w.]+\.\w+$")
    """Import path of the class or function that builds the probe, e.g. ``my_probes.RefusalProbe``. Every trainer or
    engine node that runs it must be able to import it, e.g. via ``PYTHONPATH`` in ``[trainer.env_vars]``, or for the
    engines in ``[env_vars]`` on SLURM and in the shell that starts a local ``uv run inference``."""

    name: str | None = None
    """Metric prefix: metrics are logged as ``activation_probe/<name>``. Defaults to the last part of
    ``import_path``."""

    kwargs: dict[str, Any] = {}
    """Arguments for the class or function that builds the probe, e.g. a weights path."""

    @property
    def metric_name(self) -> str:
        return self.name or self.import_path.rpartition(".")[2]


def check_probe_names(probes: list[ActivationProbeConfig]) -> list[ActivationProbeConfig]:
    """Reject entries with the same metric name."""
    names = [probe.metric_name for probe in probes]
    if len(set(names)) != len(names):
        raise ValueError(f"Activation probe names {names} collide; set a distinct `name` on each")
    return probes
