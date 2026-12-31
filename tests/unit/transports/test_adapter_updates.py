"""A LoRA adapter on its way from the trainer's memory into vLLM, without ModelExpress in between."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("vllm")

from prime_rl.utils.adapter_weights import pack_adapter, unpack_adapter  # noqa: E402

CONFIG = {"peft_type": "LORA", "r": 3, "lora_alpha": 12.0, "target_modules": ["q_proj", "down_proj"], "bias": "none"}


def adapter(seed: int) -> dict[str, torch.Tensor]:
    """Tensors that are not contiguous, in a file whose size is no multiple of 8 bytes."""
    generator = torch.Generator().manual_seed(seed)
    shapes = {"q_proj.lora_A": (7, 3), "q_proj.lora_B": (3, 8), "down_proj.lora_A": (8, 3), "down_proj.lora_B": (3, 10)}
    return {
        f"model.layers.0.{name}.weight": torch.randn(*shape, generator=generator, dtype=torch.bfloat16).T
        for name, shape in shapes.items()
    }


def test_an_adapter_that_changed_during_the_read_is_rejected():
    memory = pack_adapter(adapter(0), CONFIG)
    unpack_adapter(memory)
    memory[-20] ^= 1
    with pytest.raises(RuntimeError, match="does not match its checksum"):
        unpack_adapter(memory)


def test_vllm_loads_an_adapter_from_memory_as_from_files(tmp_path, monkeypatch):
    from vllm.lora import lora_model
    from vllm.lora.request import LoRARequest
    from vllm.lora.worker_manager import WorkerLoRAManager

    from prime_rl.inference.vllm.worker.adapter import ADAPTER_PATH, load_adapters_from_memory

    # Works without a GPU, and vLLM then keeps the very tensors that it gets
    monkeypatch.setattr(lora_model, "PIN_MEMORY", False)
    manager = WorkerLoRAManager.__new__(WorkerLoRAManager)
    manager.max_position_embeddings = 128
    manager.vocab_size = 32
    manager._lora_model_cls = lora_model.LoRAModel
    manager.lora_config = SimpleNamespace(
        lora_dtype=torch.bfloat16, max_lora_rank=8, bias_enabled=False, enable_mm_encoder_lora=False
    )
    manager._adapter_manager = SimpleNamespace(
        supported_lora_modules=["q_proj", "down_proj", "odd"],
        packed_modules_mapping={},
        unsupported_lora_modules=set(),
        moe_ep_load_spec=None,
        model=torch.nn.Module(),
        _validate_moe_lora_format=lambda lora: None,
        _validate_classification_head_lora=lambda lora: None,
        warn_disabled_embedding_modules=lambda lora: None,
    )
    reader = SimpleNamespace(adapter=None)
    load_adapters_from_memory(manager, reader)

    memory = None
    for version in (0, 1):
        tensors = adapter(version)
        path = tmp_path / str(version)
        path.mkdir()
        save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, path / "adapter_model.safetensors")
        (path / "adapter_config.json").write_text(json.dumps(CONFIG))
        memory = pack_adapter(tensors, CONFIG, memory)
        reader.adapter = unpack_adapter(memory)
        from_files = manager._load_adapter(LoRARequest("policy", 1, str(path))).loras
        for _ in range(2):
            from_memory = manager._load_adapter(LoRARequest("policy", 1, f"{ADAPTER_PATH}{version}")).loras
            assert from_memory.keys() == from_files.keys()
            for name, expected in from_files.items():
                layer = from_memory[name]
                assert layer.scaling == expected.scaling == 4
                assert torch.equal(layer.lora_a, expected.lora_a) and torch.equal(layer.lora_b, expected.lora_b)
                # vLLM scales the tensors that it got in place, which must not change the ones of the next load
                layer.lora_b *= layer.scaling
