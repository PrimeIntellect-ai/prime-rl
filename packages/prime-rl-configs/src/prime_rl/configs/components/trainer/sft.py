from pydantic import Field, model_validator
from renderers import AutoRendererConfig, DefaultRendererConfig, RendererConfig
from renderers.base import MODEL_RENDERER_MAP

from prime_rl.configs.base import BaseConfig, ComponentConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection
from prime_rl.configs.components.trainer.data import LossMaskConfig, SFTColumnsConfig, SFTDataConfig, SFTValConfig


class ClefConfig(BaseConfig):
    brier_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Loss per labelled question: cross-entropy + ``brier_weight`` * Brier score."""


class SFTTrainerSection(SupervisedTrainerSection):
    """The SFT trainer fields, at the top level of the ``sft`` entrypoint."""

    renderer: RendererConfig = AutoRendererConfig()
    """Renderer config. The ``auto`` renderer selects one from the tokenizer model name."""

    data: SFTDataConfig = SFTDataConfig()
    """Training data and its batching."""

    val: SFTValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    clef: ClefConfig | None = None
    """Train Clef-Flash on the Clef records of the sources. If None, train on chat samples."""

    @model_validator(mode="after")
    def validate_typed_renderer(self):
        """Require a typed renderer whenever SFT renders real samples."""
        if self.clef is not None or (self.data.fake is not None and self.val is None):
            return self

        model_id = self.tokenizer.name or self.model.name
        if isinstance(self.renderer, AutoRendererConfig):
            if model_id in MODEL_RENDERER_MAP:
                return self
            reason = f"no typed renderer is registered for {model_id!r}"
        elif isinstance(self.renderer, DefaultRendererConfig):
            reason = "renderer.name='default' selects DefaultRenderer"
        else:
            return self

        raise ValueError(
            f"SFT requires a typed renderer with sampled-token and content attribution, but {reason}. "
            "Implement and register the renderer in the renderers package, or explicitly select an existing "
            "typed renderer only when its template is verified to match."
        )

    @model_validator(mode="after")
    def validate_vlm_constraints(self):
        if self.model.vlm is None:
            return self
        if self.data.micro_batch_size != 1:
            raise ValueError("VLM SFT requires data.micro_batch_size = 1.")
        if self.val is not None and self.val.data.micro_batch_size != 1:
            raise ValueError("VLM SFT requires val.data.micro_batch_size = 1.")
        return self

    @model_validator(mode="after")
    def validate_clef(self):
        if self.clef is None:
            return self
        refused = {
            "data.fake": self.data.fake is not None,
            "[renderer]": self.renderer != AutoRendererConfig(),
            "tokenizer.name": self.tokenizer.name not in (None, self.model.name),
            "[model.vlm]": self.model.vlm is not None,
            "[model.lora]": self.model.lora is not None,
            "[model.quantization]": self.model.quantization is not None,
            "model.cp > 1": self.model.cp > 1,
            "model.init.type = 'scratch'": self.model.init.type == "scratch",
            "[eval]": self.eval is not None,
        }
        for prefix, data in {"data": self.data, **({"val.data": self.val.data} if self.val else {})}.items():
            refused[f"{prefix}.columns"] = data.columns != SFTColumnsConfig()
            refused[f"{prefix}.loss_mask"] = data.loss_mask != LossMaskConfig()
            for source in data.source:
                refused[f"columns of {prefix}.source {source.name!r}"] = source.columns != SFTColumnsConfig()
                refused[f"renderer of {prefix}.source {source.name!r}"] = bool(source.renderer)
        if names := [name for name, value in refused.items() if value]:
            raise ValueError(f"[clef] does not support {', '.join(names)}")
        return self


class SFTTrainerConfig(SFTTrainerSection, ComponentConfig):
    """Config of the SFT trainer process. The ``sft`` launcher builds it from the top-level trainer fields."""

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport for online evals. None without online evals."""
