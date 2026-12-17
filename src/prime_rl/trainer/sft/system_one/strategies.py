"""The System One strategy of each decision model, by architecture name."""

from transformers import PretrainedConfig

from prime_rl.trainer.sft.system_one.clef_flash import ClefFlashStrategy
from prime_rl.trainer.sft.system_one.data import SystemOneStrategy
from prime_rl.trainer.sft.system_one.nemotron_decision import NemotronDecisionStrategy
from prime_rl.trainer.sft.system_one.next_token import NextTokenStrategy
from prime_rl.trainer.sft.system_one.slot_lm import SlotLMStrategy

SYSTEM_ONE_STRATEGIES: dict[str, type[SystemOneStrategy]] = {
    "ClefFlashForJointSchema": ClefFlashStrategy,
    "NemotronForDecision": NemotronDecisionStrategy,
    "Qwen3_5ForConditionalGeneration": NextTokenStrategy,
    "Qwen3_5ForSlotDecision": SlotLMStrategy,
}
"""Architecture name -> strategy."""


def get_system_one_strategy_cls(model_config: PretrainedConfig) -> type[SystemOneStrategy]:
    """The strategy of the model's first architecture."""
    architectures = model_config.architectures or []
    if architectures and architectures[0] in SYSTEM_ONE_STRATEGIES:
        return SYSTEM_ONE_STRATEGIES[architectures[0]]
    raise ValueError(
        f"System One data trains a decision model, an architecture with a System One strategy, but the model's "
        f"architectures {architectures} do not start with one. Strategies are registered for "
        f"{sorted(SYSTEM_ONE_STRATEGIES)} in SYSTEM_ONE_STRATEGIES."
    )
