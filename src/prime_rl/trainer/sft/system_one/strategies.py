from transformers import PretrainedConfig

from prime_rl.trainer.sft.system_one.data import SystemOneStrategy

SYSTEM_ONE_STRATEGIES: dict[str, type[SystemOneStrategy]] = {}  # architecture name -> strategy


def get_system_one_strategy_cls(model_config: PretrainedConfig) -> type[SystemOneStrategy]:
    if (architectures := model_config.architectures or []) and architectures[0] in SYSTEM_ONE_STRATEGIES:
        return SYSTEM_ONE_STRATEGIES[architectures[0]]
    raise ValueError(
        f"System One data trains an architecture with a System One strategy, but the model's architectures "
        f"{architectures} do not start with one. Strategies are registered for {sorted(SYSTEM_ONE_STRATEGIES)}."
    )
