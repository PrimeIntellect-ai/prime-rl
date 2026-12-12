"""Activation probes: user modules that read the model's hidden states during the run and report what they score."""

from typing import Any

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class ActivationProbeConfig(BaseConfig):
    """One ``[[activation_probe]]`` entry. The probe is an ``nn.Module`` with ``layers`` (the indices of HF
    ``output_hidden_states`` it reads: 0 is the embeddings, ``k`` the residual stream after decoder layer ``k - 1``, -1
    the final normed state) and ``forward(hidden_states, tokens, mask)``, called once per sample with the sample's
    HF-style hidden states tuple (tensors in the model's own dtype at ``layers``, None elsewhere), its token ids and its
    loss mask, returning ``[K]`` (per sample) or ``[seq_len, K]`` (per token). Optional ``names`` names its K
    outputs."""

    import_path: str = Field(pattern=r"^[\w.]+\.\w+$")
    """Import path of the probe module, or of a class or function that builds it (``my_probes.RefusalProbe``). It
    must be importable on every trainer node, e.g. through ``PYTHONPATH`` in ``[trainer.env_vars]``."""

    name: str | None = Field(None, pattern=r"^[^/]+$")
    """Name of the probe's metrics. If None, the probe's own ``name`` attribute, else the last part of
    ``import_path``. Metrics are ``activation_probe/<name>`` for a single unnamed output,
    ``activation_probe/<name>/<k>`` for several, and ``activation_probe/<name>/<output name>`` with ``names``. It
    cannot contain ``/``."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments for the class or function that builds the probe, e.g. a weights path. An ``import_path``
    that names a module instance takes none."""


def check_probe_names(probes: list[ActivationProbeConfig]) -> list[ActivationProbeConfig]:
    """Reject entries whose metric names surely collide: the same ``name``, or the same ``import_path`` without one.
    The trainer checks the resolved names again once it has loaded the probes."""
    keys = [probe.name or probe.import_path for probe in probes]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Activation probe entries {keys} collide; set a distinct `name` on each")
    return probes
