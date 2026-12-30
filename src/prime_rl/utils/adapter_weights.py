"""A LoRA adapter as the trainer holds it in its host memory and the engines read it: a checksum of all that follows, the
size of a safetensors file, and the file, with the adapter's PEFT config in its metadata. Little-endian u64 words."""

import json

import numpy as np
import torch
from safetensors.torch import save

from prime_rl.utils.sparse_weights import checksum

ADAPTER_BUFFER = "adapter"
"""The name of this memory among a version's tensors."""

FILE_AT = 16


def pack_adapter(tensors: dict[str, torch.Tensor], config: dict, memory: torch.Tensor | None = None) -> torch.Tensor:
    """Write an adapter to ``memory``, which an earlier one took, or to new memory, which is page-locked with a GPU."""
    tensors = {name: tensor.contiguous() for name, tensor in tensors.items()}
    file = save(tensors, metadata={"peft_config": json.dumps(config)})
    if memory is None:
        num_bytes = FILE_AT + len(file) + -len(file) % 8
        memory = torch.zeros(num_bytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    words = memory.numpy().view("<u8")
    memory.numpy()[FILE_AT : FILE_AT + len(file)] = np.frombuffer(file, np.uint8)
    words[1] = len(file)
    words[0] = checksum(words[1:])
    return memory


def unpack_adapter(memory: torch.Tensor) -> bytes:
    """A copy of the safetensors file."""
    words = memory.numpy().view("<u8")
    if words[0] != checksum(words[1:]):
        raise RuntimeError("The adapter does not match its checksum: the trainer changed it during the read")
    return memory[FILE_AT : FILE_AT + int(words[1])].numpy().tobytes()


def peft_config_of(file: bytes) -> dict:
    header = json.loads(file[8 : 8 + int.from_bytes(file[:8], "little")])
    return json.loads(header["__metadata__"]["peft_config"])
