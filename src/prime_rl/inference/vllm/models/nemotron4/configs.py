# SPDX-License-Identifier: Apache-2.0
"""Nemotron Shortcut configs for vLLM, which has the model but takes its config classes from a checkpoint's remote code.

They follow the stand-in of vLLM's own tests (tests/models/nemotron_shortcut/configuration_nemotron4.py) and keep every
field they are given, since vLLM reads the fields as attributes. An export written by the trainer may have no remote
code, and loads through them. They also replace the remote code of a checkpoint that has it: vLLM prefers registered
classes.
"""

from transformers import AutoConfig
from transformers.configuration_utils import PreTrainedConfig
from transformers.models.pixtral import PixtralVisionConfig


class Nemotron4TextConfig(PreTrainedConfig):
    model_type = "nemotron4_text"
    base_config_key = "text_config"

    tie_word_embeddings: bool = False
    index_topk: int | None = None
    """vLLM reads this field even if the config leaves it out, which means full attention."""

    def __post_init__(self, **kwargs) -> None:
        # The layer count comes from `layer_types`, which may follow it in the file
        num_hidden_layers = kwargs.pop("num_hidden_layers", None)
        super().__post_init__(**kwargs)
        if num_hidden_layers is not None and num_hidden_layers != len(self.layer_types):
            raise ValueError(
                f"num_hidden_layers={num_hidden_layers}, but layer_types has {len(self.layer_types)} layers"
            )

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @num_hidden_layers.setter
    def num_hidden_layers(self, value: int) -> None:
        self.layer_types = self.layer_types[:value]

    def validate_layer_type(self) -> None:
        """Transformers' own check does not know the block types of this model."""


class Nemotron4Config(PreTrainedConfig):
    model_type = "nemotron4"
    sub_configs = {"text_config": Nemotron4TextConfig, "vision_config": PixtralVisionConfig}

    def __init__(self, text_config: dict | None = None, vision_config: dict | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.text_config = Nemotron4TextConfig(**(text_config or {}))
        self.vision_config = PixtralVisionConfig(**(vision_config or {}))


def register_nemotron4_configs() -> None:
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    if Nemotron4Config.model_type in _CONFIG_REGISTRY:
        return
    for config_cls in (Nemotron4Config, Nemotron4TextConfig):
        AutoConfig.register(config_cls.model_type, config_cls, exist_ok=True)
        _CONFIG_REGISTRY[config_cls.model_type] = config_cls
