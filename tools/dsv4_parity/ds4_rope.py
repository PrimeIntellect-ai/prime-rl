"""Compute trainer-equivalent RoPE tables in the eager vLLM worker."""

import copy

import torch


@torch.no_grad()
def generate(config, device, length):
    from prime_rl.trainer.models.deepseek_v4.rotary import DeepseekV4RotaryEmbedding

    # PrimeRL post-meta init runs with CPU as the implicit device, and
    # passes a CUDA device explicitly for the inverse frequencies. This
    # matters for the unqualified torch.arange in Transformers' YaRN ramp.
    config = copy.deepcopy(config)
    config.max_position_embeddings = length
    with torch.device("cpu"):
        rope = DeepseekV4RotaryEmbedding(config, device=device)
    return {key: rope.cos_sin_cache(key) for key in ("main", "compress")}


@torch.no_grad()
def install(model, *, length=None):
    """Call once per worker, before filling caches or capturing graphs."""
    caches = {}
    for layer in model.model.layers:
        att = layer.attn
        key = "compress" if att.compress_ratio > 1 else "main"
        dst = att.rotary_emb.cos_sin_cache
        assert dst.dtype == torch.float32 and dst.is_cuda
        if dst.data_ptr() in caches:
            assert caches[dst.data_ptr()][0] == key
        else:
            caches[dst.data_ptr()] = (key, dst)
    device = next(iter(caches.values()))[1].device
    count = max(dst.shape[0] for key, dst in caches.values()) if length is None else length
    tables = generate(model.config, device, count)
    for key, dst in caches.values():
        n = min(count, dst.shape[0])
        dst[:n].copy_(tables[key][:n])
