"""Use PrimeRL's mHC kernels and RMSNorm on one isolated vLLM V4 replica, TP=1."""

from types import MethodType

import torch
from quack import rmsnorm

from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_mhc import (
    fused_post_bda,
    fused_sinkhorn,
)
from prime_rl.trainer.models.kernels.deepseek_v4.dsv4_mhc_pre import fused_mhc_pre


def post(x, residual, post_mix, res_mix):
    return fused_post_bda(
        res_mix.unsqueeze(0).float(), residual.unsqueeze(0), post_mix.unsqueeze(0).float(), x.unsqueeze(0)
    )[0]


def sublayer(layer, x, name):
    hc = x.shape[1]
    fn, scale, base = (getattr(layer, "hc_" + name + "_" + s).data for s in ("fn", "scale", "base"))
    scale = scale.flatten()
    v = torch.cat((scale[0].expand(hc), scale[1].expand(hc), scale[2].expand(hc * hc)))
    y, logits = fused_mhc_pre(x.unsqueeze(0), fn, v, base.flatten(), layer.rms_norm_eps, layer.hc_eps)
    gate = 2 * torch.sigmoid(logits[..., hc : 2 * hc])
    m = fused_sinkhorn(logits[..., 2 * hc :].unflatten(-1, (hc, hc)), layer.hc_sinkhorn_iters, layer.hc_eps)
    norm = getattr(layer, name + "_norm")
    return rmsnorm(y, norm.weight, eps=norm.variance_epsilon)[0], gate[0], m[0]


def block(
    self,
    x,
    positions,
    input_ids,
    post_mix=None,
    res_mix=None,
    residual=None,
    mega_gate_metadata=None,
    reuse_residual=False,
):
    assert not self.use_sequence_parallel
    if residual is None:
        if x.ndim == 2:
            x = x[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
    else:
        x = post(x, residual, post_mix, res_mix)
    h, g, m = sublayer(self, x, "attn")
    residual = post(self.attn(positions, h, None), x, g, m)
    h, g, m = sublayer(self, residual, "ffn")
    return self.ffn(h, input_ids, mega_gate_metadata), residual, g, m


def head(x, fn, scale, base, eps, hc_eps):
    return fused_mhc_pre(x.unsqueeze(0), fn, scale.flatten().expand(x.shape[-2]), base.flatten(), eps, hc_eps)[0][0]


def final_norm(self, x):
    return rmsnorm(x.unsqueeze(0), self.weight, eps=self.variance_epsilon)[0]


def install(model):
    from vllm.models.deepseek_v4.nvidia import model as v

    v.mhc_post_tilelang = post
    v.hc_head_fused_kernel_tilelang = head
    for layer in model.model.layers:
        layer.forward = MethodType(block, layer)
    model.model.norm.forward = MethodType(final_norm, model.model.norm)
