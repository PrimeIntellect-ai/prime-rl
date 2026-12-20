import torch
from torch import nn

from prime_rl.trainer.models.deepseek_v4.hyperconnections import DeepseekV4UnweightedRMSNorm
from prime_rl.trainer.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from prime_rl.trainer.models.kernels.deepseek_v4 import dsv4_mhc


class _MixesMatmul(torch.autograd.Function):
    """`x @ w.T` for bf16 `x` and fp32 `w`, accumulated and returned in fp32.

    `w` splits into a bf16 head and the bf16 rounding of its remainder, which together carry 16 of
    its 24 mantissa bits, finer than the TF32 GEMM vLLM projects with. Two bf16 GEMMs accumulating
    into fp32 then give the product without ever upcasting the (tokens, hc_mult * hidden) streams.
    The backward runs in bf16 with fp32 accumulation; `w`'s gradient is returned in fp32.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        w_head = w.to(x.dtype)
        w_tail = (w - w_head.float()).to(x.dtype)
        return torch.mm(x, w_head.t(), out_dtype=torch.float32) + torch.mm(x, w_tail.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, w = ctx.saved_tensors
        grad = grad.to(x.dtype)
        return torch.mm(grad, w.to(x.dtype)), torch.mm(grad.t(), x, out_dtype=torch.float32).to(w.dtype)


class DeepseekV41HyperConnection(nn.Module):
    """V4.1's mHC gates for one sublayer, computed from the streams entering it.

    The gates are V4's: `pre` collapses the streams, `post` in `[0, 2]` broadcasts the sublayer
    output back over them, and the Sinkhorn-projected `comb` remixes them. What changes is who uses
    `pre`: the gates computed at a sublayer's input collapse the streams for the *next* sublayer,
    so `forward` returns all three and leaves the collapse to the caller.
    """

    def __init__(self, config: DeepseekV41TextConfig):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.input_norm = DeepseekV4UnweightedRMSNorm(eps=config.rms_norm_eps, out_dtype=torch.float32)
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = nn.Parameter(torch.empty(mix, self.hc_mult * config.hidden_size))
        self.base = nn.Parameter(torch.empty(mix))
        # One scale per gate: `pre`, `post`, `comb`.
        self.scale = nn.Parameter(torch.empty(3))

    def forward(self, mhc_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc_mult
        flat = mhc_states.flatten(start_dim=2)
        # RMSNorm then projection == projection scaled by the row's rstd, so the normalized
        # streams are never built. `fn`, `base` and `scale` stay fp32, as vLLM computes the gates.
        rstd = torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + self.input_norm.eps)
        mixes = _MixesMatmul.apply(flat.reshape(-1, flat.shape[-1]), self.fn.float())
        mixes = mixes.view(*flat.shape[:-1], -1) * rstd
        pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = self.base.float().split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.scale.float().unbind(0)

        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
        comb = dsv4_mhc.fused_sinkhorn(comb_logits, self.hc_sinkhorn_iters, self.hc_eps)
        return pre, post, comb

    def gates_and_collapse(
        self, mhc_states: torch.Tensor, pre_mix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`forward`'s gates and the streams collapsed by `pre_mix` (the previous sublayer's `pre`).

        Calls `forward` rather than `self(...)`: the hyper-connections are fp32 modules (see
        `DeepseekV41PreTrainedModel.fp32_modules`), whose FSDP hooks must stay out of the compiled layer.
        """
        pre, post, comb = self.forward(mhc_states)
        return pre, post, comb, collapse_streams(mhc_states, pre_mix)

    @staticmethod
    def update_states(
        post: torch.Tensor, comb: torch.Tensor, sublayer_out: torch.Tensor, mhc_states: torch.Tensor
    ) -> torch.Tensor:
        """Broadcast the sublayer output over the streams via `post` and remix them via `comb`, both
        fp32 as vLLM applies them."""
        return dsv4_mhc.fused_post_bda(comb, mhc_states, post, sublayer_out)

    def init_weights(self, init_std: float) -> None:
        nn.init.normal_(self.fn, mean=0.0, std=init_std)
        nn.init.zeros_(self.base)
        nn.init.ones_(self.scale)


def collapse_streams(mhc_states: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """`(b, t, hc, d)` streams weighted by `(b, t, hc)` fp32 `pre` into one `(b, t, d)` sequence.

    The sum runs in fp32 and is rounded to the streams' dtype before the next RMSNorm, as vLLM's
    collapse kernels write it.
    """
    return (pre.unsqueeze(-1) * mhc_states.float()).sum(dim=2).to(mhc_states.dtype)


def identity_pre_mix(mhc_states: torch.Tensor) -> torch.Tensor:
    """The first attention's collapse: stream 0 alone (all streams are equal copies there)."""
    pre = mhc_states.new_zeros(*mhc_states.shape[:3], dtype=torch.float32)
    pre[..., 0] = 1.0
    return pre


__all__ = ["DeepseekV41HyperConnection", "collapse_streams", "identity_pre_mix"]
