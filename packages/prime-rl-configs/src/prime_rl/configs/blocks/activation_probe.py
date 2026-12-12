"""Activation probes: user modules that score the model's hidden states during a run."""

from typing import Any

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class ActivationProbeConfig(BaseConfig):
    """One ``[[activation_probe]]`` entry. A probe is an ``nn.Module`` whose ``layers`` lists the HF
    ``output_hidden_states`` indices it reads and whose ``forward(hidden_states, tokens, mask)`` returns scores per
    sample or per token. The interface is documented in ``prime_rl.trainer.activation_probe``."""

    import_path: str = Field(pattern=r"^[\w.]+\.\w+$")
    """Import path of the probe, or of a class or function that builds it, e.g. ``my_probes.RefusalProbe``. Every
    trainer node must be able to import it, e.g. via ``PYTHONPATH`` in ``[trainer.env_vars]``."""

    name: str | None = Field(None, pattern=r"^[^/]+$")
    """Metric prefix: metrics are logged as ``activation_probe/<name>``. Defaults to the probe's ``name`` attribute,
    else the last part of ``import_path``. Cannot contain ``/``."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Arguments for the class or function that builds the probe, e.g. a weights path. Not allowed when
    ``import_path`` names a module instance."""


def check_probe_names(probes: list[ActivationProbeConfig]) -> list[ActivationProbeConfig]:
    """Reject entries with the same ``name``, or the same ``import_path`` and no ``name``. The trainer checks the final
    names again after loading the probes."""
    keys = [probe.name or probe.import_path for probe in probes]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Activation probe entries {keys} collide; set a distinct `name` on each")
    return probes
