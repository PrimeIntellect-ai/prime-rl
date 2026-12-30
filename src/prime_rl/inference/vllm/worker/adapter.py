from safetensors.torch import load
from vllm.lora.request import LoRARequest, _TensorLoRARequest
from vllm.lora.worker_manager import WorkerLoRAManager

from prime_rl.inference.adapter_reader import AdapterReader
from prime_rl.utils.adapter_weights import peft_config_of

ADAPTER_PATH = "modelexpress:"
"""What the paths of adapters start with that a worker holds in memory. The version's id follows: vLLM tells the cached
KV of two adapters with one name apart by their paths."""


def load_adapters_from_memory(manager: WorkerLoRAManager, reader: AdapterReader) -> None:
    """Make a worker's LoRA manager take adapters with an ``ADAPTER_PATH`` from the reader. It also loads an adapter
    again if it dropped it for another one."""
    load_adapter = manager._load_adapter

    def _load_adapter(request: LoRARequest):
        if request.lora_path.startswith(ADAPTER_PATH):
            fields = {name: getattr(request, name) for name in LoRARequest.__struct_fields__}
            # New tensors each time: vLLM scales them in place
            tensors, config = load(reader.file), peft_config_of(reader.file)
            request = _TensorLoRARequest(**fields, _lora_tensors=tensors, _peft_config=config)
        return load_adapter(request)

    manager._load_adapter = _load_adapter
