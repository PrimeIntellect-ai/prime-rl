"""Routed experts that read the dispatched tokens in place (``model.moe.compute.backend = "fused_gather"``): SonicMoE's
dataflow (Guo et al., "SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations", arXiv 2512.14080) on quack's
CuTe DSL grouped GEMMs, between the fused-gather dispatch's all-to-alls.

A grouped-GEMM dispatch copies every received token once per local expert into an expert input, runs the gate_up
GEMM, the SwiGLU and the down GEMM over it and sums each token's rows with its routing weights; the backward keeps the
expert input, the gate_up output, the SwiGLU output and the down output (the last one only for the routing weights'
gradient). Here the gate_up GEMM gathers its rows from the received tokens and writes the pre-activation H and the
SwiGLU output A in its epilogue, the down GEMM runs on A, and the weighted sum per token follows; the backward keeps
H, the received tokens and the row indices. The down GEMM's dgrad gathers the output gradient dO per row, recomputes
A from H and, in its epilogue, writes dH (the SwiGLU backward of s dA', with dA' = dO W2^T), s A (the down weight
gradient's operand) and the routing weight's gradient <dA', A> = <dO, A W2>, which needs no down output. The weight
gradients gather their token operand; the input gradient sums each token's rows. The gate_up GEMM and the down GEMM
with the weighted sum are separate ops: the backward reads H only, so activation checkpointing replays the gate_up GEMM
and not the rest.

The grouped rows are packed by local expert (no alignment padding), each expert's routes in receive order, as the
fused-gather dispatch orders them. A slot map ``[S, W]`` (int32) gives the row of every token's slot, -1 for slots
without a local expert.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.per_rank import kernels
from prime_rl.trainer.models.layers.activations import Silu
from prime_rl.trainer.models.layers.expert_compute import to_local


@dataclass(frozen=True)
class _Launch:
    """A GEMM's pinned quack config and scheduler. The dynamic scheduler hands out tiles from an atomic counter, so a
    kernel that finds SMs taken (a resident NCCL send/recv) spreads its tiles over the SMs it has instead of running a
    second partial wave."""

    config: object
    dynamic: bool


def _launches() -> dict[str, _Launch]:
    """The six GEMMs' launches, pinned so that no rank tunes at run time (ranks that tuned differently would compute
    differently): fast quack SM90 configs on H100, alone and with a few SMs held by a concurrent kernel."""
    from quack.gemm_config import GemmConfig

    def launch(tile_m: int, tile_n: int, pingpong: bool, cluster_m: int, cluster_n: int, dynamic: bool) -> _Launch:
        config = GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            pingpong=pingpong,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            is_dynamic_persistent=False,
            device_capacity=9,
        )
        return _Launch(config, dynamic)

    return {
        "gate_up": launch(128, 256, False, 2, 1, True),
        "down": launch(192, 128, True, 1, 2, True),
        "down_dgrad": launch(128, 128, True, 1, 1, True),
        "down_wgrad": launch(256, 160, False, 1, 1, True),
        "gate_up_dgrad": launch(192, 128, True, 1, 2, True),
        "gate_up_wgrad": launch(128, 256, False, 2, 1, True),
    }


_LAUNCHES = None


def launches() -> dict[str, _Launch]:
    global _LAUNCHES
    if _LAUNCHES is None:
        _LAUNCHES = _launches()
    return _LAUNCHES


def _gemm(a: Tensor, b: Tensor, out: Tensor, launch: _Launch, **kwargs) -> Tensor:
    from quack.gemm_interface import gemm_tuned

    gemm_tuned.fn(a, b, out, config=launch.config, dynamic_scheduler=launch.dynamic, **kwargs)
    return out


def _grouped(rows: Tensor, weights: Tensor, cu_seqlens: Tensor, transpose: bool = True) -> Tensor:
    """Every expert's rows times its weight (transposed), in fp32 (the plain-PyTorch path off CUDA)."""
    bounds = cu_seqlens.tolist()
    blocks = []
    for e in range(weights.shape[0]):
        w = weights[e].float()
        blocks.append(rows[bounds[e] : bounds[e + 1]] @ (w.t() if transpose else w))
    return torch.cat(blocks)


def _grouped_wgrad(grad: Tensor, rows: Tensor, cu_seqlens: Tensor) -> Tensor:
    """Every expert's ``grad^T rows`` over its rows, in fp32 (off CUDA)."""
    bounds = cu_seqlens.tolist()
    return torch.stack(
        [grad[bounds[e] : bounds[e + 1]].t() @ rows[bounds[e] : bounds[e + 1]] for e in range(len(bounds) - 1)]
    )


def _gate_up_forward(x: Tensor, w1: Tensor, token_of_row: Tensor, cu_seqlens: Tensor) -> tuple[Tensor, Tensor]:
    if not x.is_cuda:
        preact = _grouped(x.float()[token_of_row.long()], w1, cu_seqlens)
        gate, up = preact.chunk(2, dim=-1)
        return preact.to(x.dtype), (torch.nn.functional.silu(gate) * up).to(x.dtype)
    from quack.gemm_interface import gemm_act

    launch = launches()["gate_up"]
    preact = x.new_empty((token_of_row.shape[0], w1.shape[1]))
    act = x.new_empty((token_of_row.shape[0], w1.shape[1] // 2))
    # w1 is [E, 2I, D] with the gate rows before the up rows: quack's concat layout.
    gemm_act(
        x,
        w1.mT,
        activation="swiglu",
        preact_out=preact,
        postact_out=act,
        cu_seqlens_m=cu_seqlens,
        A_idx=token_of_row,
        concat_layout=("B",),
        tuned=False,
        config=launch.config,
        dynamic_scheduler=launch.dynamic,
    )
    return preact, act


def _gate_up_dgrad_rows(grad_preact: Tensor, w1: Tensor, cu_seqlens: Tensor) -> Tensor:
    """The gate_up input gradient of every grouped row, ``[R, D]`` (CUDA)."""
    return _gemm(
        grad_preact,
        w1,
        grad_preact.new_empty((grad_preact.shape[0], w1.shape[2])),
        launches()["gate_up_dgrad"],
        cu_seqlens_m=cu_seqlens,
        concat_layout=("B",),
    )


def _gate_up_dgrad(
    grad_preact: Tensor, x: Tensor, w1: Tensor, slots: Tensor, token_of_row: Tensor, cu_seqlens: Tensor
) -> Tensor:
    if not x.is_cuda:
        grad_rows = _grouped(grad_preact.float(), w1, cu_seqlens, transpose=False)
        return grad_rows.new_zeros(x.shape).index_add_(0, token_of_row.long(), grad_rows).to(x.dtype)
    return kernels.sum_slots(_gate_up_dgrad_rows(grad_preact, w1, cu_seqlens), slots)


def _gate_up_wgrad(grad_preact: Tensor, x: Tensor, w1: Tensor, token_of_row: Tensor, cu_seqlens: Tensor) -> Tensor:
    if not x.is_cuda:
        return _grouped_wgrad(grad_preact.float(), x.float()[token_of_row.long()], cu_seqlens).to(w1.dtype)
    grad_w1 = torch.empty_like(w1)
    _gemm(
        x.t(),
        grad_preact,
        grad_w1.mT,
        launches()["gate_up_wgrad"],
        cu_seqlens_k=cu_seqlens,
        A_idx=token_of_row,
        concat_layout=("out",),
    )
    return grad_w1


def _gate_up_backward(
    grad_preact: Tensor,
    x: Tensor,
    w1: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    cu_seqlens: Tensor,
    need_x: bool,
    need_w1: bool,
) -> tuple[Tensor, Tensor]:
    """The gradients of ``x`` and ``w1``, each an empty tensor where not needed."""
    grad_x = _gate_up_dgrad(grad_preact, x, w1, slots, token_of_row, cu_seqlens) if need_x else x.new_empty(0)
    grad_w1 = _gate_up_wgrad(grad_preact, x, w1, token_of_row, cu_seqlens) if need_w1 else w1.new_empty(0)
    return grad_x, grad_w1


def _down_forward(
    act: Tensor,
    w2: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    if not act.is_cuda:
        y = _grouped(act.float(), w2, cu_seqlens) * scores.reshape(-1)[slot_of_row].float().unsqueeze(1)
        return y.new_zeros((slots.shape[0], y.shape[1])).index_add_(0, token_of_row.long(), y).to(act.dtype)
    y = _gemm(act, w2.mT, act.new_empty((act.shape[0], w2.shape[1])), launches()["down"], cu_seqlens_m=cu_seqlens)
    return kernels.sum_slots(y, slots, scores)


def _down_dgrad(
    grad_out: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """The gradient of the pre-activation, the scaled SwiGLU output s A (the down weight gradient's operand; fp32 off
    CUDA) and the gradient of the routing weights."""
    row_scores = scores.reshape(-1)[slot_of_row].float()
    if not preact.is_cuda:
        gate, up = preact.float().chunk(2, dim=-1)
        sigmoid = torch.sigmoid(gate)
        act = gate * sigmoid * up
        grad_rows_out = grad_out.float()[token_of_row.long()]
        grad_act_unscaled = _grouped(grad_rows_out, w2, cu_seqlens, transpose=False)
        dots = (grad_act_unscaled * act).sum(dim=-1)
        grad_act = grad_act_unscaled * row_scores.unsqueeze(1)
        grad_gate = grad_act * up * sigmoid * (1 + gate * (1 - sigmoid))
        grad_preact = torch.cat((grad_gate, grad_act * gate * sigmoid), dim=-1).to(preact.dtype)
        scaled_act = act * row_scores.unsqueeze(1)
    else:
        from quack.gemm_interface import gemm_dact

        launch = launches()["down_dgrad"]
        # dpreact = SwiGLU'(H) (s dA'); scaled_act = s A; dots = <dA', A>, all from one pass over the rows.
        grad_preact, scaled_act, dots = gemm_dact(
            grad_out,
            w2,
            PreAct=preact,
            activation="swiglu",
            colvec_scale=row_scores,
            colvec_reduce=True,
            cu_seqlens_m=cu_seqlens,
            A_idx=token_of_row,
            tuned=False,
            config=launch.config,
            dynamic_scheduler=launch.dynamic,
        )
    grad_scores = torch.zeros(scores.numel(), dtype=torch.float32, device=scores.device)
    grad_scores[slot_of_row] = dots
    return grad_preact, scaled_act, grad_scores.view(scores.shape).to(scores.dtype)


def _down_wgrad(grad_out: Tensor, scaled_act: Tensor, w2: Tensor, token_of_row: Tensor, cu_seqlens: Tensor) -> Tensor:
    if not grad_out.is_cuda:
        return _grouped_wgrad(grad_out.float()[token_of_row.long()], scaled_act, cu_seqlens).to(w2.dtype)
    return _gemm(
        grad_out.t(),
        scaled_act,
        torch.empty_like(w2),
        launches()["down_wgrad"],
        cu_seqlens_k=cu_seqlens,
        A_idx=token_of_row,
    )


def _down_backward(
    grad_out: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    need_w2: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """The gradients of ``preact``, ``w2`` (an empty tensor where not needed) and ``scores``."""
    grad_preact, scaled_act, grad_scores = _down_dgrad(
        grad_out, preact, w2, scores, token_of_row, slot_of_row, cu_seqlens
    )
    grad_w2 = _down_wgrad(grad_out, scaled_act, w2, token_of_row, cu_seqlens) if need_w2 else w2.new_empty(0)
    return grad_preact, grad_w2, grad_scores


@torch.library.custom_op("prime_rl::fused_gather_gate_up", mutates_args=())
def fused_gather_gate_up(
    x: Tensor, w1: Tensor, slots: Tensor, token_of_row: Tensor, cu_seqlens: Tensor
) -> tuple[Tensor, Tensor]:
    """The gate_up pre-activation of every grouped row, ``[R, 2I]``, and its SwiGLU (no gradient: `fused_gather_down`
    takes the gradient of the pre-activation). Grouped row r reads token ``token_of_row[r]`` of ``x``; expert e owns
    the rows ``cu_seqlens[e]:cu_seqlens[e + 1]`` and its weight ``w1[e]`` is ``[2I, D]`` (gate rows, then up rows).
    ``slots`` (``[S, W]``, each slot's row or -1) sums the rows' input gradients per token."""
    return _gate_up_forward(x, w1, token_of_row, cu_seqlens)


@fused_gather_gate_up.register_fake
def _(x, w1, slots, token_of_row, cu_seqlens):
    preact = x.new_empty((token_of_row.shape[0], w1.shape[1]))
    return preact, x.new_empty((token_of_row.shape[0], w1.shape[1] // 2))


@torch.library.custom_op("prime_rl::fused_gather_gate_up_backward", mutates_args=())
def fused_gather_gate_up_backward(
    grad_preact: Tensor,
    x: Tensor,
    w1: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    cu_seqlens: Tensor,
    need_x: bool,
    need_w1: bool,
) -> tuple[Tensor, Tensor]:
    return _gate_up_backward(grad_preact, x, w1, slots, token_of_row, cu_seqlens, need_x, need_w1)


@fused_gather_gate_up_backward.register_fake
def _(grad_preact, x, w1, slots, token_of_row, cu_seqlens, need_x, need_w1):
    return (
        torch.empty_like(x) if need_x else x.new_empty(0),
        torch.empty_like(w1) if need_w1 else w1.new_empty(0),
    )


@torch.library.custom_op("prime_rl::fused_gather_gate_up_wgrad", mutates_args=())
def fused_gather_gate_up_wgrad(
    grad_preact: Tensor, x: Tensor, w1: Tensor, token_of_row: Tensor, cu_seqlens: Tensor
) -> Tensor:
    return _gate_up_wgrad(grad_preact, x, w1, token_of_row, cu_seqlens)


@fused_gather_gate_up_wgrad.register_fake
def _(grad_preact, x, w1, token_of_row, cu_seqlens):
    return torch.empty_like(w1)


def _gate_up_setup_context(ctx, inputs, output) -> None:
    x, w1, slots, token_of_row, cu_seqlens = inputs
    ctx.mark_non_differentiable(output[1])
    # The SwiGLU output gets no gradient: without this autograd would pass zeros of its shape.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, w1, slots, token_of_row, cu_seqlens)


def _gate_up_autograd(ctx, grad_preact: Tensor, _grad_act: Tensor | None):
    x, w1, slots, token_of_row, cu_seqlens = ctx.saved_tensors
    need_x, need_w1 = ctx.needs_input_grad[:2]
    grad_x, grad_w1 = fused_gather_gate_up_backward(
        grad_preact.contiguous(), x, w1, slots, token_of_row, cu_seqlens, need_x, need_w1
    )
    return grad_x if need_x else None, grad_w1 if need_w1 else None, None, None, None


fused_gather_gate_up.register_autograd(_gate_up_autograd, setup_context=_gate_up_setup_context)


@torch.library.custom_op("prime_rl::fused_gather_down", mutates_args=())
def fused_gather_down(
    act: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    """The routed experts' weighted output per token, ``[S, D]``: ``out[s] = sum_w scores[s, w] * down(act[row])``
    over the slots w of token s with a row (``slots``), expert e's weight ``w2[e]`` ``[D, I]``. ``act`` is the SwiGLU
    of ``preact``; the backward recomputes it from ``preact`` and returns the gradient of ``preact``, so that ``act``
    is never kept. Row r is token ``token_of_row[r]``'s slot ``slot_of_row[r]`` (flat over ``[S, W]``)."""
    return _down_forward(act, w2, scores, slots, token_of_row, slot_of_row, cu_seqlens)


@fused_gather_down.register_fake
def _(act, preact, w2, scores, slots, token_of_row, slot_of_row, cu_seqlens):
    return act.new_empty((slots.shape[0], w2.shape[1]))


@torch.library.custom_op("prime_rl::fused_gather_down_backward", mutates_args=())
def fused_gather_down_backward(
    grad_out: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    need_w2: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return _down_backward(grad_out, preact, w2, scores, token_of_row, slot_of_row, cu_seqlens, need_w2)


@fused_gather_down_backward.register_fake
def _(grad_out, preact, w2, scores, token_of_row, slot_of_row, cu_seqlens, need_w2):
    grad_w2 = torch.empty_like(w2) if need_w2 else w2.new_empty(0)
    return torch.empty_like(preact), grad_w2, torch.empty_like(scores)


def _down_setup_context(ctx, inputs, output) -> None:
    act, preact, w2, scores, slots, token_of_row, slot_of_row, cu_seqlens = inputs
    ctx.save_for_backward(preact, w2, scores, token_of_row, slot_of_row, cu_seqlens)


def _down_autograd(ctx, grad_out: Tensor):
    preact, w2, scores, token_of_row, slot_of_row, cu_seqlens = ctx.saved_tensors
    need_w2 = ctx.needs_input_grad[2]
    grad_preact, grad_w2, grad_scores = fused_gather_down_backward(
        grad_out.contiguous(), preact, w2, scores, token_of_row, slot_of_row, cu_seqlens, need_w2
    )
    return None, grad_preact, grad_w2 if need_w2 else None, grad_scores, None, None, None, None


fused_gather_down.register_autograd(_down_autograd, setup_context=_down_setup_context)


def fused_gather_experts(
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    """The routed experts' weighted output per token, ``[S, D]``: ``out[s] = sum_w scores[s, w] *
    down(SwiGLU(gate_up(x[s])))`` over the slots w with a row. Two ops, so that activation checkpointing replays only
    the gate_up GEMM: the backward reads the pre-activation, not the down GEMM's output or the weighted sum."""
    preact, act = fused_gather_gate_up(x, w1, slots, token_of_row, cu_seqlens)
    return fused_gather_down(act, preact, w2, scores, slots, token_of_row, slot_of_row, cu_seqlens)


def fused_gather_weights(experts) -> tuple[Tensor, Tensor]:
    """The local experts' gate_up and down weights as contiguous bf16 tensors."""
    return (
        to_local(experts.gate_up_proj).bfloat16().contiguous(),
        to_local(experts.down_proj).bfloat16().contiguous(),
    )


class FusedGatherExpertCompute:
    """Expert compute for the fused-gather dispatchers: it gets the received tokens and their routing instead of an
    expert input, and returns every token's weighted sum over its local experts."""

    token_group_alignment = 1

    def validate(self, experts) -> None:
        if experts.gate_up_proj is None:
            raise ValueError(
                "The fused_gather expert compute needs the gate_up fusion (model.fusions.enabled with 'gate_up')."
            )
        if experts.activation is not Silu:
            raise ValueError("The fused_gather expert compute supports SwiGLU (silu) experts only.")
        if any(bias is not None for bias in (experts.gate_proj_bias, experts.up_proj_bias, experts.down_proj_bias)):
            raise ValueError("The fused_gather expert compute supports bias-free experts only.")

    def __call__(
        self,
        experts,
        x: Tensor,
        scores: Tensor,
        slots: Tensor,
        token_of_row: Tensor,
        slot_of_row: Tensor,
        cu_seqlens: Tensor,
    ) -> Tensor:
        w1, w2 = fused_gather_weights(experts)
        out = fused_gather_experts(
            x.bfloat16(), w1, w2, scores.contiguous(), slots, token_of_row, slot_of_row, cu_seqlens
        )
        return out.type_as(x)
