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

from prime_rl.trainer.models.conversion_ops import MapValue, Rename, apply_hf_to_prime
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


@functools.cache
def joint_head_config_on_the_hub(name: str) -> bool:
    try:
        return file_exists(name, JOINT_HEAD_CONFIG)
    except HTTPError as error:
        # A stock Qwen3.5 run needs no Hub; a Clef run is still refused at its [clef] check
        get_logger().warning(f"Could not ask the Hub for {name}'s {JOINT_HEAD_CONFIG}, so it loads as Qwen3.5: {error}")
        return False


def read_joint_head_config(name: str, config: PretrainedConfig) -> dict | None:
    if getattr(config, "architectures", None) != ["Qwen3_5ForConditionalGeneration"] or config.model_type != "qwen3_5":
        return None
    path = Path(name) / JOINT_HEAD_CONFIG
    if not Path(name).exists():
        cached = try_to_load_from_cache(repo_id=name, filename=JOINT_HEAD_CONFIG)
        if not isinstance(cached, str) and (
            cached is not None or is_offline_mode() or not joint_head_config_on_the_hub(name)
        ):
            return None
        path = Path(hf_hub_download(name, JOINT_HEAD_CONFIG))
    return json.loads(path.read_text()) if path.is_file() else None


# A 0-dimensional parameter held as one element, as FSDP refuses 0-dimensional parameters
class OneElement(nn.Module):
    def forward(self, vector: Tensor) -> Tensor:
        return vector.reshape(())

    def right_inverse(self, scalar: Tensor) -> Tensor:
        return scalar.reshape(1)


class ClefFlashForJointSchema(Qwen3_5ForCausalLM):
    def __init__(self, config) -> None:
        if getattr(config, "tie_word_embeddings", False):
            raise ValueError("ClefFlashForJointSchema freezes its LM head, so it must be untied from the embedding")
        size, hidden = config.joint_head_config.get("hidden_size"), config.text_config.hidden_size
        if size not in (None, hidden):
            raise ValueError(f"{JOINT_HEAD_CONFIG} has hidden_size {size}, but the backbone's is {hidden}")
        super().__init__(config)
        self.pooler = nn.Module()
        self.pooler.head = JointSchemaHead(**config.joint_head_config)
        for scalar in SCALARS:
            parametrize.register_parametrization(self.pooler.head, scalar, OneElement())
        self.lm_head.weight.requires_grad_(False)

    @classmethod
    def conversion_chain(cls, config):
        chain, one = [*super().conversion_chain(config)], OneElement()
        for scalar in SCALARS:
            name = f"{HEAD}parametrizations.{scalar}.original"
            chain += [Rename(f"{HEAD}{scalar}", name), MapValue(name, one.right_inverse, one.forward)]
        return chain

    def forward(self, input_ids: Tensor, position_ids: Tensor, *, seq_lens: Tensor, clef: list[dict]) -> Tensor:
        hidden = self.model(input_ids=input_ids, position_ids=position_ids, seq_lens=seq_lens).last_hidden_state[0]
        # Records end where their own lengths say: the row's last segment also holds the packing's padding
        logits, start = [], 0
        for record in clef:
            end = start + record["len"]
            if (parsed := parse_joint_schema({"joint_schema": record["joint_schema"]}, record["len"])) is None:
                raise ValueError(f"Record {record['id']} has an invalid joint schema")
            schema, lexical_ids, lexical_span_ids = joint_schema_indices(*parsed, hidden.device)
            embeddings = F.embedding(input_ids[0, start:end][lexical_ids], self.lm_head.weight)
            lexical = segment_mean(embeddings, lexical_span_ids, schema.span_lengths[len(parsed[0]) :])
            logits.append(self.pooler.head(hidden[start:end], lexical, schema).float())
            start = end
        return torch.cat(logits)


def load_joint_head(model: nn.Module, directory: Path) -> None:
    head = {f"{HEAD}{name}": tensor for name, tensor in load_file(Path(directory) / JOINT_HEAD_WEIGHTS).items()}
    apply_hf_to_prime(head, model.conversion_chain(model.config))
    head = {name.removeprefix(HEAD): tensor for name, tensor in head.items()}
    expected = model.pooler.head.state_dict().keys()
    missing, unexpected = sorted(expected - head.keys()), sorted(head.keys() - expected)
    if missing or unexpected:
        raise ValueError(f"{JOINT_HEAD_WEIGHTS} in {directory} is missing {missing} and has unexpected {unexpected}")
    # Into the head alone: the whole model's load would expect the fused projections' unfused entries
    set_model_state_dict(model.pooler.head, head, options=StateDictOptions(full_state_dict=True, strict=True))
