from pydantic import model_validator
from renderers import AutoRendererConfig, RendererConfig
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

    kv_programming: bool = False
    """Enable Inkling-2 MVCC KV-mutation replay during SFT forward passes.
    Auto-enabled when any training or validation source sets ``format = 'mvcc_jsonl'``."""

    @model_validator(mode="after")
    def auto_setup_kv_programming(self):
        """Auto-enable ``kv_programming`` when any SFT source uses ``format = 'mvcc_jsonl'``."""
        has_mvcc_train = self.data.fake is None and any(s.format == "mvcc_jsonl" for s in self.data.source)
        has_mvcc_val = self.val is not None and any(s.format == "mvcc_jsonl" for s in self.val.data.source)
        if has_mvcc_train or has_mvcc_val:
            self.kv_programming = True
        return self

    @model_validator(mode="after")
    def validate_typed_renderer(self):
        """Require a renderer for the model whenever SFT renders real samples."""
        train_needs_renderer = self.data.fake is None and any(s.format != "mvcc_jsonl" for s in self.data.source)
        val_needs_renderer = self.val is not None and any(s.format != "mvcc_jsonl" for s in self.val.data.source)
        if not train_needs_renderer and not val_needs_renderer:
            return self

        model_id = self.tokenizer.name or self.model.name
        if not isinstance(self.renderer, AutoRendererConfig) or model_id in MODEL_RENDERER_MAP:
            return self

        raise ValueError(
            "SFT requires a typed renderer with sampled-token and content attribution, "
            f"but no typed renderer is registered for {model_id!r}. "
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
