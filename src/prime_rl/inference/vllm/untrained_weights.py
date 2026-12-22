from functools import wraps

from torch import nn


def untrained_groups(model: nn.Module) -> list[set[str]]:
    """The parameters that the trainer may leave out of an update, in groups that it sends whole or not at all: n-gram
    tables, which it freezes on request and for LoRA, and the vision parts of DeepSeek-V4.1, which it drops."""
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding

    groups = [
        {f"{prefix}.{name}" for name, _ in module.named_parameters()}
        for prefix, module in model.named_modules()
        if isinstance(module, (ParallelEngramEmbedding, Qwen4ExpPLEEmbedding))
    ]
    if isinstance(model, DeepseekV41ForCausalLM):
        vision = ("vision.", "aligner.", "image_")
        groups.append(
            {name for name, _ in model.named_parameters() if name.startswith(vision) or name.endswith(".gate.bias_vl")}
        )
    return groups


def patch_untrained_weight_capture() -> None:
    """Let a ModelExpress update leave weights out that the trainer does not train: the engine keeps the ones it
    loaded. ModelExpress otherwise requires a write to every parameter. A group of which only a part is written still
    fails the update."""
    from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller

    original_capture = _VllmInstaller.capture
    if getattr(original_capture, "_prime_rl_skips_untrained_weights", False):
        return

    @wraps(original_capture)
    def capture(self, manifest):
        result, parameter_layout = original_capture(self, manifest)
        written = {copy.param_name for copy in result.copies}
        skipped = {name for group in untrained_groups(self._model) if group.isdisjoint(written) for name in group}
        return result, {name: layout for name, layout in parameter_layout.items() if name not in skipped}

    capture._prime_rl_skips_untrained_weights = True
    _VllmInstaller.capture = capture
