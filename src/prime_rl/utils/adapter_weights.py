"""A LoRA adapter as the trainer holds it in its host memory and the engines read it: a checksum of all that follows, the
size of a safetensors file, and the file, with the adapter's PEFT config in its metadata. Little-endian u64 words."""

import json

import numpy as np
import torch

from prime_rl.utils.sparse_weights import checksum

ADAPTER_BUFFER = "adapter"
"""The name of this memory among a version's tensors."""

FILE_AT = 16
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
NAMES = {dtype: name for name, dtype in DTYPES.items()}


def pack_adapter(tensors: dict[str, torch.Tensor], config: dict, memory: torch.Tensor | None = None) -> torch.Tensor:
    """Write an adapter to ``memory``, which an earlier one took, or to new memory, which is page-locked with a GPU."""
    # Large types first, so that every tensor is aligned
    tensors = dict(sorted(tensors.items(), key=lambda item: (-item[1].itemsize, item[0])))
    header, end = {"__metadata__": {"peft_config": json.dumps(config)}}, 0
    for name, tensor in tensors.items():
        start, end = end, end + tensor.nbytes
        header[name] = {"dtype": NAMES[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [start, end]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    data_at = FILE_AT + 8 + len(encoded)
    if memory is None:
        num_bytes = data_at + end + -end % 8
        memory = torch.zeros(num_bytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    memory.numpy()[FILE_AT + 8 : data_at] = np.frombuffer(encoded, np.uint8)
    # From the GPU right to their place: an adapter on experts has tens of thousands of tensors
    places = memory[data_at : data_at + end].split([tensor.nbytes for tensor in tensors.values()])
    for tensor, place in zip(tensors.values(), places):
        place.view(tensor.dtype).view(tensor.shape).copy_(tensor, non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()
    words = memory.numpy().view("<u8")
    words[1:3] = data_at + end - FILE_AT, len(encoded)
    words[0] = checksum(words[1:])
    return memory


def unpack_adapter(memory: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict]:
    """The tensors, in a copy of the memory, and the PEFT config. Mostly without Python's lock, so that a thread can do
    it next to an engine."""
    words = memory.numpy().view("<u8")
    if words[0] != checksum(words[1:]):
        raise RuntimeError("The adapter does not match its checksum: the trainer changed it during the read")
    file = memory[FILE_AT : FILE_AT + int(words[1])].clone()
    data_at = 8 + int(words[2])
    header = json.loads(file[8:data_at].numpy().tobytes())
    config = json.loads(header.pop("__metadata__")["peft_config"])
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        tensors[name] = file[data_at + start : data_at + end].view(DTYPES[entry["dtype"]]).view(entry["shape"])
    return tensors, config
