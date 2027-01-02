from collections.abc import Iterable
from functools import wraps

import torch


def patch_nemotron4_expert_loading() -> None:
    """Load Nemotron Shortcut's experts through the loaders on their parameters, as vLLM loads every other weight.

    vLLM 0.35 calls the experts' own loader instead. Weight updates wrap the loaders on the parameters to see what an
    update writes, so they do not see the experts, which then keep wrong weights.
    Backport of vllm-project/vllm#71540: remove with vLLM 0.36.
    """
    from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoE

    original = NemotronShortcutMoE.load_weights
    if getattr(original, "_prime_rl_uses_parameter_loaders", False):
        return

    @wraps(original)
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        experts = self.experts.routed_experts
        # Hides the method from the original, while the loaders on the parameters stay bound to it
        experts.weight_loader = lambda param, *args, **kwargs: param.weight_loader(param, *args, **kwargs)
        try:
            return original(self, weights)
        finally:
            del experts.weight_loader

    load_weights._prime_rl_uses_parameter_loaders = True
    NemotronShortcutMoE.load_weights = load_weights
