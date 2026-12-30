from vllm.lora.lora_model import _is_remote_expert_key
from vllm.lora.request import LoRARequest, _TensorLoRARequest
from vllm.lora.worker_manager import WorkerLoRAManager

from prime_rl.inference.adapter_reader import AdapterReader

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
            tensors, config = reader.adapter
            experts, dtype = manager._adapter_manager.moe_ep_load_spec, manager.lora_config.lora_dtype
            # Copies, because vLLM scales what it gets in place, and only of the experts that this worker holds
            tensors = {
                name: tensor.to(dtype, copy=True)
                for name, tensor in tensors.items()
                if experts is None or not _is_remote_expert_key(name, experts)
            }
            request = _TensorLoRARequest(**fields, _lora_tensors=tensors, _peft_config=config)
        return load_adapter(request)

    manager._load_adapter = _load_adapter
