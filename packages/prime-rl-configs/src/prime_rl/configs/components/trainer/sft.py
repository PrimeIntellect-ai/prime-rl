from pydantic import model_validator
from renderers import AutoRendererConfig, DefaultRendererConfig, RendererConfig
from renderers.base import MODEL_RENDERER_MAP

from prime_rl.configs.base import AdminTokenUse, ComponentConfig, LaunchPort, Placement
from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.configs.components.trainer.base import SupervisedTrainerSection, trainer_ports
from prime_rl.configs.components.trainer.data import SFTDataConfig, SFTValConfig


class SFTTrainerSection(SupervisedTrainerSection):
    """The SFT trainer fields, at the top level of the ``sft`` entrypoint."""

    renderer: RendererConfig = AutoRendererConfig()
    """Renderer config. The ``auto`` renderer selects one from the tokenizer model name."""

    data: SFTDataConfig = SFTDataConfig()
    """Training data and its batching."""

    val: SFTValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    @model_validator(mode="after")
    def validate_val_system_one(self):
        val = self.val.data.system_one if self.val is not None else None
        if val is not None and (self.data.system_one is None or val.brier_weight != 0):
            raise ValueError("val.data.system_one needs data.system_one and sets only its columns")
        return self

    @model_validator(mode="after")
    def validate_typed_renderer(self):
        """Require a typed renderer whenever SFT renders real samples."""
        if self.data.system_one is not None or (self.data.fake is not None and self.val is None):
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

    role = "trainer"
    command = ["python", "-m", "prime_rl.components.torchrun", "prime_rl.trainer.sft.train"]
    kind = "task"

    def admin_token_use(self) -> AdminTokenUse:
        return AdminTokenUse(checks=self.control.admin_token_var if self.control else None)

    def ports(self, placement: Placement) -> list[LaunchPort]:
        return trainer_ports(self.control, self.weight_broadcast, placement)

    weight_broadcast: WeightBroadcastConfig | None = None
    """Weight transport for online evals. None without online evals."""
