"""Clef-Flash: Qwen3.5 with Clef's joint schema head at ``pooler.head``."""

import functools
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import file_exists, hf_hub_download, is_offline_mode, try_to_load_from_cache
from huggingface_hub.errors import HTTPError
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.nn.utils import parametrize
from transformers import PretrainedConfig

from prime_rl.trainer.models.conversion_ops import MapValue, Rename
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import (
    JOINT_HEAD_WEIGHTS,
    JointSchemaHead,
    joint_schema_indices,
    parse_joint_schema,
    segment_mean,
)
from prime_rl.trainer.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from prime_rl.utils.logger import get_logger

JOINT_HEAD_CONFIG = "joint_head_config.json"
HEAD = "pooler.head."
SCALARS = ("prior_logit_scale", "joint_logit_scale", "residual_gate")


def joint_head_config_exists(name: str) -> bool:
    if (path := Path(name)).exists():
        return (path / JOINT_HEAD_CONFIG).is_file()
    cached = try_to_load_from_cache(repo_id=name, filename=JOINT_HEAD_CONFIG)
    if isinstance(cached, str):
        return True
    if cached is not None:
        return False
    # Offline the Hub cannot be asked; without a cache answer the file counts as absent, so stock Qwen3.5 loads
    if is_offline_mode():
        return False
    return joint_head_config_on_the_hub(name)


@functools.cache
def joint_head_config_on_the_hub(name: str) -> bool:
    """Asked once per process, so every caller sees the same answer."""
    try:
        return file_exists(name, JOINT_HEAD_CONFIG)
    except HTTPError as error:
        # Any request error, so a stock Qwen3.5 run needs no Hub; a Clef run is still refused at its [clef] check
        get_logger().warning(
            f"Could not ask the Hub whether {name} has {JOINT_HEAD_CONFIG}, so it loads as stock Qwen3.5: {error}"
        )
        return False


def read_joint_head_config(name: str, config: PretrainedConfig) -> dict | None:
    """The content of ``joint_head_config.json`` next to a stock Qwen3.5 config, or None if the model is not
    Clef-Flash."""
    if getattr(config, "model_type", None) != "qwen3_5":
        return None
    if getattr(config, "architectures", None) != ["Qwen3_5ForConditionalGeneration"]:
        return None
    if not joint_head_config_exists(name):
        return None
    path = Path(name) / JOINT_HEAD_CONFIG
    if not path.is_file():
        path = Path(hf_hub_download(name, JOINT_HEAD_CONFIG))
    return json.loads(path.read_text())


def apply_joint_head_config(config: PretrainedConfig, head_config: dict) -> None:
    """Select Clef-Flash on the in-memory config."""
    config.architectures = ["ClefFlashForJointSchema"]
    config.joint_head_config = head_config


def prime_name(scalar: str) -> str:
    """Where the class holds one of the head's scalars."""
    return f"{HEAD}parametrizations.{scalar}.original"


def to_vector(scalar: Tensor) -> Tensor:
    return scalar.reshape(1)


def to_scalar(vector: Tensor) -> Tensor:
    return vector.reshape(())


class OneElement(nn.Module):
    """A 0-dimensional parameter held as one element, as FSDP refuses 0-dimensional parameters."""

    def forward(self, vector: Tensor) -> Tensor:
        return to_scalar(vector)

    def right_inverse(self, scalar: Tensor) -> Tensor:
        return to_vector(scalar)


class ClefFlashForJointSchema(Qwen3_5ForCausalLM):
    """Qwen3.5 with Clef's joint schema head, whose lexical prior reads the frozen LM head's rows."""

    def __init__(self, config) -> None:
        if getattr(config, "tie_word_embeddings", False):
            raise ValueError(
                "ClefFlashForJointSchema freezes its LM head, so it must be untied from the input embedding"
            )
        # The head's constructor refuses a missing or unknown key
        head_size = config.joint_head_config.get("hidden_size")
        if head_size is not None and head_size != config.text_config.hidden_size:
            raise ValueError(
                f"{JOINT_HEAD_CONFIG} has hidden_size {head_size}, but the backbone's is {config.text_config.hidden_size}"
            )
        super().__init__(config)
        self.pooler = nn.Module()
        self.pooler.head = JointSchemaHead(**config.joint_head_config)
        for scalar in SCALARS:
            parametrize.register_parametrization(self.pooler.head, scalar, OneElement())
        # Only the lexical prior reads the LM head, and it is not trained
        self.lm_head.weight.requires_grad_(False)

    @classmethod
    def conversion_chain(cls, config):
        scalars = [
            op
            for scalar in SCALARS
            for op in (
                Rename(f"{HEAD}{scalar}", prime_name(scalar)),
                MapValue(prime_name(scalar), to_vector, to_scalar),
            )
        ]
        return [*super().conversion_chain(config), *scalars]

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        *,
        seq_lens: Tensor,
        clef: list[dict],
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        mm_token_type_ids: Tensor | None = None,
    ) -> Tensor:
        """The ``[O_total]`` float32 option logits of every record in the row, record by record."""
        if self.is_vlm:
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                seq_lens=seq_lens,
            )
        else:
            outputs = self.model(input_ids=input_ids, position_ids=position_ids, seq_lens=seq_lens)
        hidden_states = outputs.last_hidden_state[0]

        # Records end where their own lengths say: the row's last segment also holds the packing's padding
        logits, start = [], 0
        for record in clef:
            end = start + record["len"]
            parsed = parse_joint_schema({"joint_schema": record["joint_schema"]}, record["len"])
            if parsed is None:
                raise ValueError(f"Record {record['id']} has an invalid joint schema")
            schema, lexical_ids, lexical_span_ids = joint_schema_indices(*parsed, hidden_states.device)
            lexical = segment_mean(
                F.embedding(input_ids[0, start:end][lexical_ids], self.lm_head.weight),
                lexical_span_ids,
                schema.span_lengths[len(parsed[0]) :],
            )
            logits.append(self.pooler.head(hidden_states[start:end], lexical, schema).float())
            start = end
        return torch.cat(logits)


def load_joint_head(model: nn.Module, directory: Path) -> None:
    """Load ``joint_head.safetensors`` from ``directory`` into the model's head."""
    head = {f"{HEAD}{name}": tensor for name, tensor in load_file(Path(directory) / JOINT_HEAD_WEIGHTS).items()}
    model.convert_to_prime(head)
    expected = {f"{HEAD}{name}" for name in model.pooler.head.state_dict()}
    if head.keys() != expected:
        raise ValueError(
            f"{JOINT_HEAD_WEIGHTS} in {directory} does not hold the head's tensors: "
            f"missing {sorted(expected - head.keys())}, unexpected {sorted(head.keys() - expected)}"
        )
    # Into the head alone: the whole model's load would expect the fused projections' unfused entries
    set_model_state_dict(
        model.pooler.head,
        {name.removeprefix(HEAD): tensor for name, tensor in head.items()},
        options=StateDictOptions(full_state_dict=True, strict=True),
    )
