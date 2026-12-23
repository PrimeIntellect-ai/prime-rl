"""Strict Flash worker path. One TP1, DP8/EP8 engine per host."""

import os
import re
import sys
from types import MethodType

import experts
import torch

_EXPERT = re.compile(r"(?:model\.)?layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight")


def repack_stream(weights, layers, rank, *, reload):
    """Copy each rank's BF16 shards before the NCCL receive bucket can be reused.

    Layerwise reload runs under the policy-update barrier. Reject incomplete updates
    before resuming generation. On reload the routed expert weights go exclusively to LLEP.
    """
    from prime_rl.trainer.models.layers.mega_moe import MegaMoeMXFP8ExpertWeights

    pending = {}
    done = set()
    for key, tensor in weights:
        match = _EXPERT.fullmatch(key)
        if match:
            layer, eid, w = map(int, match.groups())
            if rank * 32 <= eid < (rank + 1) * 32:
                if layer in done or layer >= len(layers):
                    raise RuntimeError(f"Unexpected expert {key}")
                if layer not in pending:
                    pending[layer] = (
                        torch.empty(32, 4096, 4096, dtype=torch.bfloat16, device="cuda"),
                        torch.empty(32, 4096, 2048, dtype=torch.bfloat16, device="cuda"),
                        set(),
                    )
                gate, down, seen = pending[layer]
                e = eid % 32
                dst = down[e] if w == 2 else gate[e, :2048] if w == 1 else gate[e, 2048:]
                if tensor.shape != dst.shape or tensor.dtype != dst.dtype or (e, w) in seen:
                    raise ValueError(f"Unexpected weight for {key}: {tensor.dtype} {tensor.shape}")
                dst.copy_(tensor)
                seen.add((e, w))
                if len(seen) == 96:
                    packed = MegaMoeMXFP8ExpertWeights.build(gate, down, for_backward=False)
                    if reload:
                        # Graphs retain the original pointers across policy updates.
                        current = layers[layer].ffn._packed
                        for old, new in zip((*current.l1, *current.l2), (*packed.l1, *packed.l2), strict=True):
                            old.copy_(new)
                        del old, new
                    else:
                        layers[layer].ffn._packed = packed
                    del packed
                    done.add(layer)
                    del pending[layer], gate, down, dst
            if reload:
                continue
        elif reload and ".ffn.experts." in key:
            raise RuntimeError(f"Unexpected expert key {key}")
        yield key, tensor
    if pending or len(done) != len(layers):
        raise RuntimeError(f"Incomplete policy update: packed {len(done)}/{len(layers)} layers")
    print(f"Parity rank {rank}: repacked {len(done)} expert layers", flush=True)


def install_worker():
    from vllm.distributed import get_ep_group
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4ForCausalLM

    if getattr(DeepseekV4ForCausalLM, "_parity_hook", False):
        return
    native_weights = DeepseekV4ForCausalLM.load_weights
    native_model = BaseModelLoader.load_model

    def weights(self, weights):
        # Import once the engine has chosen vLLM's own DeepGEMM.
        if os.environ["MEGA_PATH"] not in sys.path:
            sys.path.insert(0, os.environ["MEGA_PATH"])
        group = get_ep_group().device_group
        if group.size() != 8 or len(self.model.layers) != 43:
            raise ValueError("Flash parity requires 43 layers and EP8")
        stream = repack_stream(weights, self.model.layers, group.rank(), reload=getattr(self, "_live_parity", False))
        return native_weights(self, stream)

    def load(self, *args, **kwargs):
        model = native_model(self, *args, **kwargs)
        if isinstance(model, DeepseekV4ForCausalLM):
            install_target(model)
        return model

    DeepseekV4ForCausalLM.load_weights = weights
    DeepseekV4ForCausalLM._parity_hook = True
    BaseModelLoader.load_model = load


@torch.no_grad()
def install_target(model):
    import ds4_attn
    import ds4_index
    import ds4_projection
    import ds4_rope
    import mhc
    import numerics

    model.logits_processor.head_dtype = torch.float32
    numerics.install_vllm()
    ds4_index.install()
    mhc.install(model)
    ds4_projection.install()
    ds4_attn.install()
    ds4_rope.install(model)
    state = experts.initialize()
    for i, layer in enumerate(model.model.layers):
        m = layer.ffn
        if not hasattr(m, "_packed"):
            raise RuntimeError(f"Flash layer {i} has no packed experts")
        # Native FlashInfer weights are used during initial model construction only.
        # Keep the shared MLP and gate in the ordinary layerwise reload path.
        retained = set(m.shared_experts.modules()) | set(m.gate.modules())
        for module in m.experts.modules():
            if module not in retained:
                module._skip_layerwise_reload = True
        m._state = state
        m._number = i
        m._capture = None
        m.forward = MethodType(experts.forward, m)
    model._live_parity = True
    print("Installed Flash parity on target, EP rank", state.group.rank(), flush=True)
