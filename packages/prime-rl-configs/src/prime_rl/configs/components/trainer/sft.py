from pydantic import model_validator
from renderers import AutoRendererConfig, DefaultRendererConfig, RendererConfig
from renderers.base import MODEL_RENDERER_MAP

from prime_rl.configs.base import ComponentConfig
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection
from prime_rl.configs.components.trainer.data import (
    DataConfig,
    SFTCrossEntropyLossConfig,
    SFTDataConfig,
    SFTLossConfig,
    SFTValConfig,
)


class SFTTrainerSection(SupervisedTrainerSection):
    """The SFT trainer fields, at the top level of the ``sft`` entrypoint."""

    renderer: RendererConfig = AutoRendererConfig()
    """Renderer config. The ``auto`` renderer selects one from the tokenizer model name."""

    data: DataConfig = SFTDataConfig()
    """Training data and its batching."""

    val: SFTValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    loss: SFTLossConfig = SFTCrossEntropyLossConfig()
    """The training loss. Defaults to ``decision`` with System One data, else ``ce``."""

    @model_validator(mode="before")
    @classmethod
    def fill_defaults_from_data(cls, data):
        if not isinstance(data, dict):
            return data
        # A dict, or a config whose fields iterate as pairs
        train_data = dict(data.get("data") or {})
        system_one = train_data.get("type") == "system_one"
        val = data.get("val")
        if isinstance(val, dict) and isinstance(val_data := val.get("data"), dict):
            val_data.setdefault("type", train_data.get("type", "sft"))
            if system_one and "seq_len" in train_data:
                val_data.setdefault("seq_len", train_data["seq_len"])
        if system_one and isinstance(loss := data.setdefault("loss", {}), dict):
            loss.setdefault("type", "decision")
        return data

    @model_validator(mode="after")
    def validate_system_one_data(self):
        if self.val is not None and self.val.data.type != self.data.type:
            raise ValueError(f'val.data.type ("{self.val.data.type}") must equal data.type ("{self.data.type}")')
        if self.data.type != "system_one":
            if self.loss.type == "decision":
                raise ValueError(f'loss.type = "decision" needs data.type = "system_one", got "{self.data.type}"')
            return self
        refusals = {
            'loss.type = "ce": its targets are per question. Remove [loss]': self.loss.type == "ce",
            "[model.lora]: a readout next to adapters is undefined and unservable": self.model.lora is not None,
            "[eval]: vLLM serves a decision model as a pooling model, which generates no text": self.eval is not None,
            "model.cp > 1 yet": self.model.cp > 1,
            "[model.vlm] yet": self.model.vlm is not None,
            "[renderer]: the model's strategy owns any chat template": self.renderer != AutoRendererConfig(),
        }
        for refused, condition in refusals.items():
            if condition:
                raise ValueError(f'data.type = "system_one" does not support {refused}.')
        if self.val is not None and self.val.data.seq_len != self.data.seq_len:
            raise ValueError(f"val.data.seq_len must equal data.seq_len ({self.data.seq_len}), or be left unset")
        return self

    @model_validator(mode="after")
    def validate_typed_renderer(self):
        """Require a typed renderer whenever SFT renders real samples."""
        if self.data.type == "system_one" or (self.data.fake is not None and self.val is None):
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


class SFTTrainerConfig(SFTTrainerSection, ComponentConfig):
    """Config of the SFT trainer process. The ``sft`` launcher builds it from the top-level trainer fields."""

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport for online evals. None without online evals."""
