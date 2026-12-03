# Written for this PR, except that JOINT_HEAD_CONFIG has the head sizes of a vLLM v0.34.0 test (Apache-2.0, Copyright
# contributors to the vLLM project), as its "# vLLM:" comment says.
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from torch import nn
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_5 import configuration_qwen3_5 as hf_configuration
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf_modeling

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer import model as trainer_model
from prime_rl.trainer.model import get_model, load_dcp_from_hf
from prime_rl.trainer.models.qwen3_5 import Qwen3_5Config
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import JointSchemaHead
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import HEAD, SCALARS

HIDDEN, VOCAB = 64, 288
VISION_TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
# vLLM: the same head sizes as vLLM v0.34.0's Clef pooler test, tests/models/multimodal/pooling/test_clef_omni.py:23
# (HIDDEN = 64) and 84-91 (JointSchemaHead(hidden_size=HIDDEN, width=32, ...))
JOINT_HEAD_CONFIG = dict(hidden_size=HIDDEN, width=32, routing_layers=2, layers=2, heads=4, feedforward=48)
STOCK = ["Qwen3_5ForConditionalGeneration"]
QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
    "team": {"type": "choice", "instructions": "Who handles it?", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "This week", "Today"]},
}


def tokenizer() -> PreTrainedTokenizerFast:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    model = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
    model.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    model.decoder = decoders.ByteLevel()
    special = {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "additional_special_tokens": ["<|im_start|>"]}
    tokens = PreTrainedTokenizerFast(tokenizer_object=model, **special)
    tokens.add_tokens(["<think>", "</think>"])
    tokens.add_tokens(VISION_TOKENS, special_tokens=True)
    return tokens


def tiny_config() -> Qwen3_5Config:
    text = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, head_dim=16, max_position_embeddings=4096)
    text |= dict(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], mtp_num_hidden_layers=0)
    text |= dict(num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=2, linear_num_value_heads=4)
    text |= dict(linear_key_head_dim=16, linear_value_head_dim=16)
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=HIDDEN)
    ids = tokenizer().convert_tokens_to_ids(VISION_TOKENS)
    tokens = dict(zip(["vision_start_token_id", "vision_end_token_id", "image_token_id", "video_token_id"], ids))
    return Qwen3_5Config(text_config=text, vision_config=vision, architectures=STOCK, **tokens)


def write_release(directory: Path, config: Qwen3_5Config | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = config or tiny_config()
    config.save_pretrained(directory)
    (directory / "joint_head_config.json").write_text(json.dumps(JOINT_HEAD_CONFIG))
    torch.manual_seed(0)
    model = hf_modeling.Qwen3_5ForConditionalGeneration(hf_configuration.Qwen3_5Config(**config.to_dict()))
    backbone = {name: tensor.bfloat16() for name, tensor in model.state_dict().items()}
    index = {n: f"model-0000{1 if n.startswith('model.visual.') else 2}-of-00002.safetensors" for n in backbone}
    for file in set(index.values()):
        save_file({n: backbone[n] for n in index if index[n] == file}, directory / file, metadata={"format": "pt"})
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    torch.manual_seed(1)
    # The scalars start at zero; random values make them matter in parity tests
    head = JointSchemaHead(**JOINT_HEAD_CONFIG).state_dict()
    head = {name: (torch.randn(()) if tensor.dim() == 0 else tensor).bfloat16() for name, tensor in head.items()}
    save_file(head, directory / "joint_head.safetensors", metadata={"format": "pt"})
    # Qwen3VLProcessor does not load without a video processor
    image = dict(image_mean=[0.5] * 3, image_std=[0.5] * 3, patch_size=16, image_processor_type="Qwen2VLImageProcessor")
    video = {"video_processor_type": "Qwen3VLVideoProcessor"}
    processor = {"image_processor": image, "processor_class": "Qwen3VLProcessor", "video_processor": video}
    (directory / "processor_config.json").write_text(json.dumps(processor))
    tokenizer().save_pretrained(directory)


def meta_model(directory: Path | str, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    return get_model(ModelConfig(name=str(directory), attn="flash_attention_2"), dtype)


def load_on_cpu(model: nn.Module, directory: Path | str, monkeypatch=None) -> None:
    """Load with the trainer's loader on the CPU, in one process without a process group if given ``monkeypatch``."""
    patch = monkeypatch.setattr if monkeypatch else setattr
    patch(model, "to_empty", lambda device: nn.Module.to_empty(model, device="cpu"))
    if monkeypatch:
        monkeypatch.setattr("torch.distributed.barrier", lambda *args, **kwargs: None)
        monkeypatch.setattr(trainer_model, "wait_for_master", lambda *args, **kwargs: None)
        monkeypatch.setattr(trainer_model, "get_dcp_group", lambda: None)
    load_dcp_from_hf(model, ModelConfig(name=str(directory), attn="flash_attention_2"))


def class_name(name: str) -> str:
    if name.startswith(("model.", "lm_head.")):
        return name
    return f"{HEAD}parametrizations.{name}.original" if name in SCALARS else f"{HEAD}{name}"
