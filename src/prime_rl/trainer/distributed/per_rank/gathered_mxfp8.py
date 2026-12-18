"""Inkling 2 MXFP8 experts on the per-rank NCCL / copy-engine dispatcher.

The projections run together in the replayable op. Save their BF16 outputs so that the
score gradient uses the actual rounded down output, not a transpose identity across
quantizers. The gate/up weight gradient can overlap the last reverse exchange.
"""

from importlib import import_module

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from prime_rl.trainer.distributed.per_rank import kernels
from prime_rl.trainer.distributed.per_rank.compute import ExpertWeight, GatheredCompute, PlainRows
from prime_rl.trainer.distributed.per_rank.ops import write_sum
from prime_rl.trainer.models.layers.activations import SoftcappedSwiglu
from prime_rl.trainer.models.layers.expert_compute import to_local


@triton.jit
def _softcap(pre, act, dy, dx, n, H: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    off = (idx // H) * (2 * H) + idx % H
    g = tl.load(pre + off, mask, 0.0).to(tl.float32)
    u = tl.load(pre + off + H, mask, 0.0).to(tl.float32)
    a = libdevice.tanh(g / 4.0)
    b = libdevice.tanh(u / 25.0)
    sig = tl.sigmoid(g)
    z = (4.0 * a) * sig
    tl.store(act + idx, z * (25.0 * b), mask)
    if BACKWARD:
        d = tl.load(dy + idx, mask, 0.0).to(tl.float32)
        dz = d * (25.0 * b)
        dg = (dz * sig) * (1.0 - a * a) + (dz * (4.0 * a)) * (sig * (1.0 - sig))
        du = (d * z) * (1.0 - b * b)
        tl.store(dx + off, dg, mask)
        tl.store(dx + off + H, du, mask)


def softcap(pre, dy=None):
    n, h = pre.shape[0], pre.shape[1] // 2
    act = pre.new_empty((n, h))
    dx = torch.empty_like(pre) if dy is not None else None
    if n:
        _softcap[(triton.cdiv(n * h, 1024),)](pre, act, dy, dx, n * h, h, dy is not None, 1024)
    return act, dx


class GatheredMXFP8Compute(GatheredCompute):
    needs_host_rows = True

    def __init__(self, kernel, high_precision_wgrad):
        super().__init__()
        self.mx = import_module(kernel.__name__ + ".grouped_gemm")
        self.alignment = kernel.TOKEN_GROUP_ALIGNMENT
        self.hp = high_precision_wgrad

    def validate_activation(self, activation):
        if activation is not SoftcappedSwiglu:
            raise ValueError("Gathered MXFP8 requires Inkling 2 softcapped SwiGLU.")

    def encoding(self, transfer):
        return PlainRows()

    def weights(self, experts):
        w1, w2 = to_local(experts.gate_up_proj), to_local(experts.down_proj)
        up, down = w1.bfloat16().contiguous(), w2.bfloat16().contiguous()
        return ExpertWeight.of(w1, [up, down]), ExpertWeight.of(w2, [down])

    def layout(self, routes, host_rows_per_expert):
        a = self.alignment
        # Preserve the dispatch's stable source/token order within each expert.
        # Add the padding required by the block-scaled grouped GEMMs.
        total = int((((host_rows_per_expert + a - 1) // a) * a).sum())
        torch._check_is_size(total)
        cu = routes.cu_seqlens
        sizes = cu[1:] - cu[:-1]
        aligned = ((sizes + a - 1) // a) * a
        ends = torch.cumsum(aligned, 0, dtype=torch.int32)
        slots = routes.slots
        expert = torch.searchsorted(cu[1:], slots, right=True)
        shifts = ends - aligned - cu[:-1]
        slots = torch.where(slots >= 0, slots + shifts[expert], -1)
        missing = ends[:, None] - torch.arange(1, a + 1, device=cu.device, dtype=torch.int32)
        padding = torch.where(missing >= (ends - aligned + sizes)[:, None], missing, -1)
        return [slots, padding.flatten(), ends, slots.new_empty(total, dtype=torch.uint8)]

    def _input(self, received, rows):
        slots, padding, _, shape = rows
        return kernels.scatter_slots(received[0], slots, shape.numel(), None, None, padding)[0]

    def up_fake(self, received, w_up, rows):
        return [received[0].new_empty((rows[-1].numel(), w.shape[1])) for w in w_up]

    def up(self, received, w_up, rows):
        pre = self.mx._forward(self._input(received, rows), w_up[0].mT, rows[2])
        act, _ = softcap(pre)
        return [pre, self.mx._forward(act, w_up[1].mT, rows[2])]

    def down(self, hidden, w_down, scores, rows, out, own):
        write_sum(hidden[1], rows[0], out, own, scores)

    def down_backward(self, grad_out, hidden, w_down, scores, rows):
        slots, padding, ends, shape = rows
        dproj, dscores = kernels.scatter_slots(grad_out[0], slots, shape.numel(), scores, hidden[1], padding)
        da = self.mx._dgrad(dproj, w_down[0].mT, ends)
        act, dpre = softcap(hidden[0], da)
        del da  # Release the full intermediate before the grouped weight-gradient quantization.
        dw = self.mx._wgrad(dproj, act, ends, high_precision=self.hp)
        return dpre, dw.mT, dscores

    def up_backward_input(self, grad_hidden, received, w_up, rows, out, own):
        dx = self.mx._dgrad(grad_hidden, w_up[0].mT, rows[2])
        write_sum(dx, rows[0], out, own)

    def up_backward_weight(self, grad_hidden, received, w_up, rows):
        return self.mx._wgrad(grad_hidden, self._input(received, rows), rows[2], high_precision=self.hp).mT
