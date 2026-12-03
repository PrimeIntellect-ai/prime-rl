# Written for this PR, except two literals copied from vLLM v0.34.0 (Apache-2.0, Copyright contributors to the vLLM
# project), between "# --- Begin vLLM v0.34.0 copy" and "# --- End vLLM copy ---", and four blocks ported from it,
# each between "# --- Begin port of vLLM v0.34.0" and "# --- End port ---". Each marker gives the source lines and
# what differs.
import copy
import functools
import json
from pathlib import Path

from huggingface_hub import file_exists, hf_hub_download, is_offline_mode, try_to_load_from_cache
from huggingface_hub.errors import HTTPError
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.nn.utils import parametrize
from transformers import PretrainedConfig

from prime_rl.trainer.models.conversion_ops import MapValue, Rename
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import JOINT_HEAD_WEIGHTS, JointSchemaHead
from prime_rl.trainer.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from prime_rl.utils.logger import get_logger

# --- Begin vLLM v0.34.0 copy: the literals "joint_head_config.json" of
# vllm/transformers_utils/model_arch_config_convertor.py:635 and "pooler.head." of
# vllm/model_executor/models/clef_flash.py:38, unchanged ---
JOINT_HEAD_CONFIG = "joint_head_config.json"
HEAD = "pooler.head."
# --- End vLLM copy ---
SCALARS = ("prior_logit_scale", "joint_logit_scale", "residual_gate")


# --- Begin port of vLLM v0.34.0 vllm/transformers_utils/repo_utils.py:262-283 (file_or_path_exists) and
# :497-522 (get_hf_file_to_dict), behind the architecture check and file_or_path_exists call of
# vllm/transformers_utils/model_arch_config_convertor.py:630-636 (Qwen3_5ModelArchConfigConvertor.__init__): it also
# requires model_type "qwen3_5"; it takes the trainer's model name rather than hf_config.name_or_path, and no
# revision; offline without a cached answer it is not Clef-Flash (vLLM asks the Hub, which fails offline); a Hub error
# is a warning and not Clef-Flash (vLLM raises it); the Hub's answer is cached per name ---
@functools.cache
def joint_head_config_on_the_hub(name: str) -> bool:
    try:
        return file_exists(name, JOINT_HEAD_CONFIG)
    except HTTPError as error:
        # A stock Qwen3.5 run needs no Hub; a System One run is still refused by its strategy lookup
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


# --- End port ---


# --- Begin port of vLLM v0.34.0 vllm/transformers_utils/model_arch_config_convertor.py:637-640
# (Qwen3_5ModelArchConfigConvertor.__init__): the same rewrite of the config in memory, from read_joint_head_config's
# result, and it returns whether it rewrote ---
def detect_clef_flash(name: str, config: PretrainedConfig) -> bool:
    """vLLM's detection: a stock Qwen3.5 beside joint_head_config.json is ClefFlashForJointSchema, rewritten so in
    memory with the file's contents."""
    if (joint_head_config := read_joint_head_config(name, config)) is None:
        return False
    config.architectures, config.joint_head_config = ["ClefFlashForJointSchema"], joint_head_config
    return True


# --- End port ---


def release_config(config: PretrainedConfig, directory: Path) -> PretrainedConfig:
    """A copy of a detected config as its release has it: a stock config.json, with the head's config written to
    joint_head_config.json in ``directory``, where vLLM detects it."""
    config = copy.deepcopy(config)
    (directory / JOINT_HEAD_CONFIG).write_text(json.dumps(vars(config).pop("joint_head_config"), indent=2) + "\n")
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    return config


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
        # --- Begin port of vLLM v0.34.0 vllm/model_executor/models/clef_flash.py:30-33
        # (ClefFlashForJointSchema.__init__): the pooler is a bare module holding only the head, as
        # ClefFlashStrategy.option_logits runs JointSchemaPooler's per-prompt forward ---
        self.pooler = nn.Module()
        self.pooler.head = JointSchemaHead(**config.joint_head_config)
        # --- End port ---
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


# --- Begin port of vLLM v0.34.0 vllm/model_executor/models/clef_flash.py:34-41 (ClefFlashForJointSchema.__init__,
# secondary_weights): the same file under the same prefix, loaded by this function after the backbone rather than by
# a DefaultModelLoader.Source; the names go through the model's conversion chain, the tensors load into the head
# alone, and a missing or unexpected tensor is an error ---
def load_joint_head(model: nn.Module, directory: Path) -> None:
    head = {f"{HEAD}{name}": tensor for name, tensor in load_file(Path(directory) / JOINT_HEAD_WEIGHTS).items()}
    model.convert_to_prime(head)
    head = {name.removeprefix(HEAD): tensor for name, tensor in head.items()}
    expected = model.pooler.head.state_dict().keys()
    missing, unexpected = sorted(expected - head.keys()), sorted(head.keys() - expected)
    if missing or unexpected:
        raise ValueError(f"{JOINT_HEAD_WEIGHTS} in {directory} is missing {missing} and has unexpected {unexpected}")
    # Into the head alone: the whole model's load would expect the fused projections' unfused entries
    set_model_state_dict(model.pooler.head, head, options=StateDictOptions(full_state_dict=True, strict=True))


# --- End port ---
