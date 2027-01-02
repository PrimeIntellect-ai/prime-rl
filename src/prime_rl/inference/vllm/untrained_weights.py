from collections import defaultdict
from functools import wraps

from torch import nn


def untrained_groups(model: nn.Module) -> list[set[str]]:
    """The parameters that the trainer may leave out of an update, in groups that it sends whole or not at all: n-gram
    tables, which it freezes on request and for LoRA, and the vision parts of DeepSeek-V4.1 and Nemotron Shortcut, which
    it drops. A parameter that several modules hold is in its group under each of its names."""
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM
    from vllm.models.nemotron_shortcut import NemotronShortcutForConditionalGeneration
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding

    names = defaultdict(set)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        names[id(parameter)].add(name)
    groups = [
        list(module.parameters())
        for module in model.modules()
        if isinstance(module, (ParallelEngramEmbedding, Qwen4ExpPLEEmbedding))
    ]
    if isinstance(model, DeepseekV41ForCausalLM):
        vision = ("vision.", "aligner.", "image_")
        groups.append(
            [
                parameter
                for name, parameter in model.named_parameters()
                if name.startswith(vision) or name.endswith(".gate.bias_vl")
            ]
        )
    if isinstance(model, NemotronShortcutForConditionalGeneration):
        # Empty when the engine serves text only
        groups.append([*model.vision_tower.parameters(), *model.multi_modal_projector.parameters()])
    return [set().union(*(names[id(parameter)] for parameter in group)) for group in groups]


def owned_ngram_tables(model: nn.Module) -> set[str]:
    """The n-gram tables that this replica loads itself. Data-parallel replicas that share a table in CPU memory leave
    it to the first of them."""
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLESharedHostEmbedding

    return {
        f"{name}.{leaf}"
        for name, module in model.named_modules()
        if isinstance(module, (ParallelEngramEmbedding, Qwen4ExpPLEEmbedding))
        and not (isinstance(module, Qwen4ExpPLESharedHostEmbedding) and module._shared_group.rank_in_group != 0)
        for leaf, _ in module.named_parameters()
    }


def skipped_weights(model: nn.Module, written: set[str], load_format: str) -> frozenset[str]:
    """The parameters that the trainer left out of an update that writes to ``written``. Fails if n-gram tables or the
    vision weights of Nemotron Shortcut are among them and the engine started from placeholder weights: they would stay
    random."""
    from vllm.models.nemotron_shortcut import NemotronShortcutForConditionalGeneration

    skipped = frozenset().union(*(group for group in untrained_groups(model) if group.isdisjoint(written)))
    if load_format == "dummy" and skipped & owned_ngram_tables(model):
        raise ValueError(
            "The inference server started from placeholder weights, and the trainer's update has no n-gram tables "
            "because they are frozen: start inference from the HF model that holds them"
        )
    # This model's only group, which is empty when the engine serves text only
    if load_format == "dummy" and skipped and isinstance(model, NemotronShortcutForConditionalGeneration):
        raise ValueError(
            "The inference server started from placeholder weights, and the trainer's update has no vision weights: "
            "set `inference.vllm.language_model_only = true`, or start inference from the HF model that holds them"
        )
    return skipped


def drop_unbuilt_parameters(model: nn.Module) -> None:
    """Remove the parameters that vLLM never gave storage, such as DeepSeek-V4.1's image vectors when it serves text
    only. The engine does not read them, and ModelExpress takes a parameter without storage for a failed update."""
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

    for module in model.modules():
        for name in [name for name, parameter in module.named_parameters(recurse=False) if parameter.is_meta]:
            delattr(module, name)
            # A reload would restore the parameter from here
            if (info := LAYERWISE_INFO.get(module)) is not None:
                info.restore_metadata[0].pop(name, None)


def patch_untrained_weight_capture() -> None:
    """Let a ModelExpress update leave weights out that the trainer does not train: the engine keeps the ones it
    loaded. ModelExpress otherwise requires a write to every parameter. A group of which only a part is written still
    fails the update."""
    from modelexpress_rl.inference.engines.vllm.install_plan import _InstallExecution
    from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

    original_capture = _VllmInstaller.capture
    original_slots = _VllmInstaller._runtime_alias_slots
    original_begin = _InstallExecution._begin_source_owner
    if getattr(original_capture, "_prime_rl_skips_untrained_weights", False):
        return

    def untrained_weights(self) -> frozenset[str]:
        return self.__dict__.get("_prime_rl_untrained_weights", frozenset())

    @wraps(original_slots)
    def runtime_alias_slots(self, aliases, layerwise_info):
        # ModelExpress plans no write to these slots and requires none
        return original_slots(aliases, layerwise_info) | untrained_weights(self)

    @wraps(original_capture)
    def capture(self, manifest):
        captured = original_capture(self, manifest)
        written = {copy.param_name for copy in captured[0].copies}
        skipped = skipped_weights(self._model, written, self._vllm_config.load_config.load_format)
        if skipped != untrained_weights(self):
            # Only a capture shows which engine weights the trainer sends, so plan again without the others
            self._prime_rl_untrained_weights = skipped
            self.source_install_plan = None
            captured = original_capture(self, manifest)
        return captured

    @wraps(original_begin)
    def begin_source_owner(self, owner):
        original_begin(self, owner)
        # The update allocated the layer's tensors anew, and will copy each one back into the live tensor
        info = LAYERWISE_INFO.get(owner.layer)
        if info is None or info.kernel_tensors is None:
            return
        slots = self._captured.engine.runtime.runtime_alias_slots
        kept = {leaf: live for leaf, live in info.kernel_tensors[0].items() if f"{owner.path}.{leaf}" in slots}
        if not kept:
            return
        # An execution serves one update. The search walks the whole model, too slow to repeat for every layer.
        if not hasattr(self, "_prime_rl_untrained_weights"):
            self._prime_rl_untrained_weights = set().union(*untrained_groups(self._model))
        for leaf, live in kept.items():
            if f"{owner.path}.{leaf}" in self._prime_rl_untrained_weights and getattr(owner.layer, leaf) is not live:
                getattr(owner.layer, leaf).data.copy_(live)

    capture._prime_rl_skips_untrained_weights = True
    _VllmInstaller.capture = capture
    _VllmInstaller._runtime_alias_slots = runtime_alias_slots
    _InstallExecution._begin_source_owner = begin_source_owner
