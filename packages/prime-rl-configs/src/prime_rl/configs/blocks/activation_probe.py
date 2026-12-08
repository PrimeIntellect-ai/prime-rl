"""Activation probes: user modules that read the model's hidden states during the run and report what they score."""

from prime_rl.configs.base import BaseConfig


class ActivationProbeConfig(BaseConfig):
    """One ``[[activation_probe]]`` entry. The probe is an ``nn.Module`` with ``layers`` (indices into HF
    ``output_hidden_states``: 0 is the embeddings, ``k`` the residual stream after decoder layer ``k - 1``, -1 the final
    normed state) and ``forward(*hiddens, mask)``, called once per sample with one fp32 ``[seq_len, hidden]`` tensor per
    entry of ``layers`` and the sample's loss mask, returning ``[K]`` (per sample) or ``[seq_len, K]`` (per token).
    Optional ``names`` names its K outputs."""

    import_path: str
    """Import path of the probe module, or of a class or function that builds it (``my_probes.RefusalProbe``). It
    must be importable on every trainer node, e.g. through ``PYTHONPATH`` in ``[trainer.env_vars]``."""

    name: str | None = None
    """Name of the probe's metrics. If None, the probe's own ``name`` attribute, else the last part of
    ``import_path``. Metrics are ``activation_probe/<name>`` for a single unnamed output,
    ``activation_probe/<name>/<k>`` for several, and ``activation_probe/<name>/<output name>`` with ``names``."""
