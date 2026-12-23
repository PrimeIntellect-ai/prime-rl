"""Eager DEP8 single-node reference. Load local experts of a frozen Flash checkpoint
once in PrimeRL's packed format, then use identical expert dispatch and combine."""

import json
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from safetensors import safe_open


def initialize():
    pkg = os.environ["MEGA_PATH"]
    sys.path.insert(0, pkg)
    from deep_gemm.llep import LLEPMegaMoE, LLEPOptions
    from vllm.distributed import get_ep_group

    g = get_ep_group().device_group
    print("EP", g.rank(), g.size(), "GPU", torch.cuda.current_device(), flush=True)
    assert g.size() == 8
    torch.cuda.empty_cache()
    return LLEPMegaMoE(g, 256, 6, 4096, 2048, 4096, 116, LLEPOptions(max_recv=1.3), precision="mxfp8")


@torch.no_grad()
def pack(rank, layers):
    from prime_rl.trainer.models.layers.mega_moe import MegaMoeMXFP8ExpertWeights

    root = Path(os.environ["WEIGHTS"])
    keys = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for l in range(layers):
        gateup = torch.empty(32, 4096, 4096, dtype=torch.bfloat16, device="cuda")
        down = torch.empty(32, 4096, 2048, dtype=torch.bfloat16, device="cuda")
        parts = {}
        for e in range(32):
            for w, dst in [(1, gateup[e, :2048]), (3, gateup[e, 2048:]), (2, down[e])]:
                k = f"layers.{l}.ffn.experts.{rank * 32 + e}.w{w}.weight"
                parts.setdefault(keys[k], []).append((k, dst))
        for fn, rows in parts.items():
            with safe_open(root / fn, framework="pt", device="cpu") as f:
                for k, dst in rows:
                    src = f.get_tensor(k)
                    assert src.dtype == dst.dtype and src.shape == dst.shape
                    dst.copy_(src)
        yield MegaMoeMXFP8ExpertWeights.build(gateup, down, for_backward=False)
        if l % 5 == 0:
            print("packed", l, "freeGiB", round(torch.cuda.mem_get_info()[0] / 2**30, 1), flush=True)


def forward(self, x, input_ids=None, mega_gate_metadata=None):
    from prime_rl.trainer.models.kernels.mega_moe_mxfp8 import (
        mx_cast,
        pack_ue8m0_k_major,
    )

    state = self._state
    assert x.ndim == 2 and 0 < x.size(0) <= 16384
    w = self._packed
    gate = self.gate
    logits = torch.mm(x, gate.weight.t(), out_dtype=torch.float32)
    scores = F.softplus(logits).sqrt()
    if gate.tid2eid is not None:
        ids = gate.tid2eid[input_ids].long()
    else:
        ids = torch.topk(scores + gate.e_score_correction_bias.float(), k=6, dim=1).indices
    if self._capture is not None:
        if hasattr(self._capture, "device_buffer"):
            self._capture.device_buffer[: x.shape[0], self._number].copy_(ids)
        else:
            self._capture.capture(self._number, ids.contiguous())
    values = scores.gather(1, ids)
    probs = (values / (values.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5

    # Symmetric-buffer kernels must execute the same number of calls across ranks.
    from vllm.forward_context import get_forward_context

    meta = get_forward_context().dp_metadata
    n = x.shape[0]
    max_n = int(meta.num_tokens_across_dp_cpu.max()) if meta is not None else n
    if max_n < n or max_n > 16384:
        raise RuntimeError(f"Invalid DP counts {max_n=} {n=}")
    rows = x
    if max_n > n:
        pad = max_n - n
        rows = F.pad(x, (0, 0, 0, pad))
        ids = torch.cat([ids, torch.arange(pad * 6, device=x.device).reshape(-1, 6) % 256])
        probs = F.pad(probs, (0, 0, 0, pad))

    def run_chunk(rows, selections, weights):
        vids, foreign, plan_id = state.plan(selections.contiguous())
        q, scale = mx_cast(rows.contiguous(), along_rows=False)
        return state.forward_mxfp8(q, pack_ue8m0_k_major(scale), vids, foreign, plan_id, weights, w.l1, w.l2, 10.0)

    out = [run_chunk(*chunk) for chunk in zip(rows.split(4096), ids.split(4096), probs.split(4096), strict=True)]
    y = out[0] if len(out) == 1 else torch.cat(out, 0)
    shared = self.shared_experts
    gu, _ = shared.gate_up_proj(x)
    g, u = gu.chunk(2, -1)
    act = F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)
    z, _ = shared.down_proj(act)
    return y[:n] + z


def install(model, capture):
    state = initialize()
    layers = model.model.layers
    assert len(layers) == 43
    weights = pack(state.group.rank(), len(layers))
    for i, (layer, packed) in enumerate(zip(layers, weights, strict=True)):
        m = layer.ffn
        m._packed = packed
        m._number = i
        m._state = state
        m._capture = capture
        m.forward = MethodType(forward, m)
