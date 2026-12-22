from functools import wraps


def patch_frozen_ngram_capture() -> None:
    """Let a ModelExpress update leave the n-gram tables of DeepSeek-V4.1 and Qwen3.8 out.

    The trainer does not send frozen tables, and LoRA freezes them too, so the engine keeps the ones it loaded. ModelExpress otherwise
    requires a write to every parameter. A table of which only a part is written still fails the update.
    """
    from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding

    original_capture = _VllmInstaller.capture
    if getattr(original_capture, "_prime_rl_skips_frozen_tables", False):
        return

    @wraps(original_capture)
    def capture(self, manifest):
        result, parameter_layout = original_capture(self, manifest)
        written = {copy.param_name for copy in result.copies}
        frozen = set()
        for prefix, module in self._model.named_modules():
            if isinstance(module, (ParallelEngramEmbedding, Qwen4ExpPLEEmbedding)):
                names = {f"{prefix}.{name}" for name, _ in module.named_parameters()}
                if names.isdisjoint(written):
                    frozen |= names
        return result, {name: layout for name, layout in parameter_layout.items() if name not in frozen}

    capture._prime_rl_skips_frozen_tables = True
    _VllmInstaller.capture = capture
