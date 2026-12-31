"""BF16 routed experts that read the per-rank dispatch's tokens in place (``model.moe.compute.backend = "gathered"``,
`GatheredBf16Compute`): SonicMoE's
dataflow (Guo et al., "SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations", arXiv 2512.14080) on quack's
CuTe DSL grouped GEMMs, between the per-rank dispatch's all-to-alls.

The per-rank dispatch copies every received token once per local expert into an expert input, runs the gate_up GEMM, the
SwiGLU and the down GEMM over it and sums each token's rows with its routing weights; the backward keeps the expert
input, the gate_up output, the SwiGLU output and the down output (the last one only for the routing weights'
gradient). Here the gate_up GEMM gathers its rows from the received tokens and writes the pre-activation H and the
SwiGLU output A in its epilogue, the down GEMM runs on A, and the weighted sum per token follows; the backward keeps
H, the received tokens and the row indices. The down GEMM's dgrad gathers the output gradient dO per row, recomputes
A from H and, in its epilogue, writes dH (the SwiGLU backward of s dA', with dA' = dO W2^T), s A (the down weight
gradient's operand) and the routing weight's gradient <dA', A> = <dO, A W2>, which needs no down output. The weight
gradients gather their token operand; the input gradient sums each token's rows. The gate_up GEMM and the down GEMM
with the weighted sum are separate steps (`GatheredCompute.up`, `.down`): the backward reads H only, so activation
checkpointing replays the gate_up GEMM and not the rest.

The grouped rows are packed by local expert (no alignment padding), each expert's routes in receive order, as the
per-rank dispatch orders them. A slot map ``[S, W]`` (int32) gives the row of every token's slot, -1 for slots without a
local expert.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from prime_rl.trainer.distributed.per_rank.clamped_swiglu import clamped_swiglu
from prime_rl.trainer.distributed.per_rank.compute import (
    ExpertWeight,
    GatheredCompute,
    GatheredRoutes,
    PlainRows,
    Transfer,
)
from prime_rl.trainer.distributed.per_rank.ops import OwnRows, write_rows, write_sum
from prime_rl.trainer.models.layers.expert_compute import to_local


@dataclass(frozen=True)
class _Launch:
    """A GEMM's pinned quack config and scheduler. The dynamic scheduler hands out tiles from an atomic counter, so a
    kernel that finds SMs taken (a resident NCCL send/recv) spreads its tiles over the SMs it has instead of running a
    second partial wave."""

    config: object
    dynamic: bool


def _sm90_launches() -> dict[str, _Launch]:
    """The fastest of quack's SM90 configs in a sweep at a 1,792-wide model's expert shapes on H100, alone and with 8
    SMs held."""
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


def _sm100_launches() -> dict[str, _Launch]:
    """The fastest of quack's SM100 configs in a sweep at a DeepSeek-V4.1-Flash rank's expert shapes on B200 (48 local
    experts of 5120 x 2304, 4096 rows each, gathered from 144k received tokens), each with the faster scheduler. All are
    2-CTA (cluster_m 2) 256-row tiles."""
    from quack.gemm_config import GemmConfig

    def launch(tile_n: int, persistent: bool, tma_gather: bool, dynamic: bool) -> _Launch:
        config = GemmConfig(
            tile_m=256,
            tile_n=tile_n,
            pingpong=False,
            cluster_m=2,
            cluster_n=1,
            is_dynamic_persistent=persistent,
            device_capacity=10,
            use_tma_gather=tma_gather,
        )
        return _Launch(config, dynamic)

    return {
        "gate_up": launch(256, False, False, True),
        "down": launch(224, False, False, True),
        "down_dgrad": launch(256, False, False, False),
        "down_wgrad": launch(256, True, True, False),
        "gate_up_dgrad": launch(512, True, False, False),
        "gate_up_wgrad": launch(256, False, False, True),
    }


_LAUNCH_TABLES = {9: _sm90_launches, 10: _sm100_launches}
_LAUNCHES: dict[int, dict[str, _Launch]] = {}


def launches() -> dict[str, _Launch]:
    """The six GEMMs' launches for this GPU's architecture, pinned so that no rank tunes at run time."""
    major = torch.cuda.get_device_capability()[0]
    if major not in _LAUNCHES:
        if major not in _LAUNCH_TABLES:
            raise RuntimeError(f"The gathered expert compute has GEMM configs for SM90 and SM100, not SM{major}x.")
        _LAUNCHES[major] = _LAUNCH_TABLES[major]()
    return _LAUNCHES[major]


def _activation(limit: float) -> str:
    """quack's name of the SwiGLU, clamped at ``limit`` (DeepSeek V4) unless it is infinite."""
    return "swiglu" if limit == math.inf else clamped_swiglu(limit)


def _swiglu(gate: Tensor, up: Tensor, limit: float) -> Tensor:
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


def _gemm(a: Tensor, b: Tensor, out: Tensor, launch: _Launch, **kwargs) -> Tensor:
    from quack.gemm_interface import gemm_tuned

    gemm_tuned.fn(a, b, out, config=launch.config, dynamic_scheduler=launch.dynamic, **kwargs)
    return out


def _grouped(rows: Tensor, weights: Tensor, cu_seqlens: Tensor, transpose: bool = True) -> Tensor:
    """Every expert's rows times its weight (transposed), in fp32: the plain-PyTorch path, off CUDA and for a rank that
    received no rows (the grouped GEMMs are not launched with none)."""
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


def _gate_up_forward(
    x: Tensor, w1: Tensor, token_of_row: Tensor, cu_seqlens: Tensor, limit: float
) -> tuple[Tensor, Tensor]:
    if not x.is_cuda or token_of_row.numel() == 0:
        preact = _grouped(x.float()[token_of_row.long()], w1, cu_seqlens)
        gate, up = preact.chunk(2, dim=-1)
        return preact.to(x.dtype), _swiglu(gate, up, limit).to(x.dtype)
    from quack.gemm_interface import gemm_act

    launch = launches()["gate_up"]
    preact = x.new_empty((token_of_row.shape[0], w1.shape[1]))
    act = x.new_empty((token_of_row.shape[0], w1.shape[1] // 2))
    # w1 is [E, 2I, D] with the gate rows before the up rows: quack's concat layout.
    gemm_act(
        x,
        w1.mT,
        activation=_activation(limit),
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


def _gate_up_dgrad(
    grad_preact: Tensor,
    x: Tensor,
    w1: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    cu_seqlens: Tensor,
    out: Tensor,
    own: OwnRows | None,
) -> None:
    """Every token's input gradient, summed over its slots' rows, into ``out`` (``own`` as `ops.write_sum` takes it)."""
    if not x.is_cuda or token_of_row.numel() == 0:
        grad_rows = _grouped(grad_preact.float(), w1, cu_seqlens, transpose=False)
        grad_x = grad_rows.new_zeros(x.shape).index_add_(0, token_of_row.long(), grad_rows)
        write_rows(grad_x.to(out.dtype), out, own)
        return
    grad_rows = _gemm(
        grad_preact,
        w1,
        x.new_empty((grad_preact.shape[0], w1.shape[2])),
        launches()["gate_up_dgrad"],
        cu_seqlens_m=cu_seqlens,
        concat_layout=("B",),
    )
    write_sum(grad_rows, slots, out, own)


def _gate_up_wgrad(grad_preact: Tensor, x: Tensor, w1: Tensor, token_of_row: Tensor, cu_seqlens: Tensor) -> Tensor:
    if not x.is_cuda or token_of_row.numel() == 0:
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


def _down_forward(
    act: Tensor,
    w2: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    out: Tensor,
    own: OwnRows | None,
) -> None:
    """Every token's routing-weighted sum of its slots' down rows into ``out`` (``own`` as `ops.write_sum` takes it)."""
    if not act.is_cuda or token_of_row.numel() == 0:
        y = _grouped(act.float(), w2, cu_seqlens) * scores.reshape(-1)[slot_of_row].float().unsqueeze(1)
        summed = y.new_zeros((slots.shape[0], y.shape[1])).index_add_(0, token_of_row.long(), y)
        write_rows(summed.to(out.dtype), out, own)
        return
    y = _gemm(act, w2.mT, act.new_empty((act.shape[0], w2.shape[1])), launches()["down"], cu_seqlens_m=cu_seqlens)
    write_sum(y, slots, out, own, scores)


def _down_dgrad(
    grad_out: Tensor,
    preact: Tensor,
    w2: Tensor,
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    limit: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """The gradient of the pre-activation, the scaled SwiGLU output s A (the down weight gradient's operand; fp32 off
    CUDA) and the gradient of the routing weights."""
    row_scores = scores.reshape(-1)[slot_of_row].float()
    if not preact.is_cuda or token_of_row.numel() == 0:
        raw_gate, raw_up = preact.float().chunk(2, dim=-1)
        gate, up = raw_gate.clamp(max=limit), raw_up.clamp(-limit, limit)
        sigmoid = torch.sigmoid(gate)
        act = gate * sigmoid * up
        grad_rows_out = grad_out.float()[token_of_row.long()]
        grad_act_unscaled = _grouped(grad_rows_out, w2, cu_seqlens, transpose=False)
        dots = (grad_act_unscaled * act).sum(dim=-1)
        grad_act = grad_act_unscaled * row_scores.unsqueeze(1)
        grad_gate = grad_act * up * sigmoid * (1 + gate * (1 - sigmoid))
        grad_up = grad_act * gate * sigmoid
        if limit != math.inf:
            # The clamp passes the gradient only strictly inside the limit (torch.clamp's backward).
            grad_gate = torch.where(raw_gate < limit, grad_gate, 0.0)
            grad_up = torch.where(raw_up.abs() < limit, grad_up, 0.0)
        grad_preact = torch.cat((grad_gate, grad_up), dim=-1).to(preact.dtype)
        scaled_act = act * row_scores.unsqueeze(1)
    else:
        from quack.gemm_interface import gemm_dact

        launch = launches()["down_dgrad"]
        # dpreact = SwiGLU'(H) (s dA'); scaled_act = s A; dots = <dA', A>, all from one pass over the rows.
        grad_preact, scaled_act, dots = gemm_dact(
            grad_out,
            w2,
            PreAct=preact,
            activation=_activation(limit),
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
    if not grad_out.is_cuda or token_of_row.numel() == 0:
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
    limit: float,
) -> tuple[Tensor, Tensor, Tensor]:
    grad_preact, scaled_act, grad_scores = _down_dgrad(
        grad_out, preact, w2, scores, token_of_row, slot_of_row, cu_seqlens, limit
    )
    return grad_preact, _down_wgrad(grad_out, scaled_act, w2, token_of_row, cu_seqlens), grad_scores


class GatheredBf16Compute(GatheredCompute):
    """The routed experts in BF16 on quack's grouped GEMMs (see the module docstring). ``rows`` are the packed
    `GatheredRoutes` (slots, token_of_row, slot_of_row, cu_seqlens); ``hidden`` is the pre-activation and its SwiGLU,
    of which the backward keeps the pre-activation; ``grad_hidden`` is the pre-activation's gradient. The SwiGLU may
    be DeepSeek V4's clamped one (`ClampedSilu`), with one limit for every layer."""

    def __init__(self) -> None:
        super().__init__()
        # The validated layers' SwiGLU limit, infinite for the plain SwiGLU.
        self._swiglu_limit: float | None = None

    @property
    def swiglu_limit(self) -> float:
        return math.inf if self._swiglu_limit is None else self._swiglu_limit

    def validate_activation(self, activation) -> None:
        from prime_rl.trainer.models.layers.activations import ClampedSilu

        if isinstance(activation, ClampedSilu):
            limit = activation.limit
        else:
            super().validate_activation(activation)
            limit = math.inf
        if self._swiglu_limit is not None and limit != self._swiglu_limit:
            raise ValueError(f"{type(self).__name__} needs one SwiGLU limit for every layer.")
        self._swiglu_limit = limit

    def encoding(self, transfer: Transfer) -> PlainRows:
        return PlainRows()

    def weights(self, experts) -> tuple[ExpertWeight, ExpertWeight]:
        w1, w2 = to_local(experts.gate_up_proj), to_local(experts.down_proj)
        return (
            ExpertWeight.of(w1, [w1.bfloat16().contiguous()]),
            ExpertWeight.of(w2, [w2.bfloat16().contiguous()]),
        )

    def layout(self, routes: GatheredRoutes, host_rows_per_expert: Tensor | None) -> list[Tensor]:
        return [routes.slots, routes.token_of_row, routes.slot_of_row, routes.cu_seqlens]

    def up(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        (tokens,), (w1,) = received, w_up
        _slots, token_of_row, _slot_of_row, cu_seqlens = rows
        return list(_gate_up_forward(tokens, w1, token_of_row, cu_seqlens, self.swiglu_limit))

    def up_fake(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        (tokens,), (w1,), num_rows = received, w_up, rows[1].shape[0]
        return [tokens.new_empty((num_rows, w1.shape[1])), tokens.new_empty((num_rows, w1.shape[1] // 2))]

    def saved_hidden(self, hidden: list[Tensor]) -> list[Tensor]:
        return hidden[:1]

    def down(self, hidden, w_down, scores, rows, out, own) -> None:
        _preact, act = hidden
        _down_forward(act, w_down[0], scores, *rows, out, own)

    def down_backward(self, grad_out, hidden, w_down, scores, rows):
        slots, token_of_row, slot_of_row, cu_seqlens = rows
        return _down_backward(
            grad_out[0], hidden[0], w_down[0], scores, token_of_row, slot_of_row, cu_seqlens, self.swiglu_limit
        )

    def up_backward_input(self, grad_hidden, received, w_up, rows, out, own) -> None:
        slots, token_of_row, _slot_of_row, cu_seqlens = rows
        _gate_up_dgrad(grad_hidden, received[0], w_up[0], slots, token_of_row, cu_seqlens, out, own)

    def up_backward_weight(self, grad_hidden, received, w_up, rows) -> Tensor:
        _slots, token_of_row, _slot_of_row, cu_seqlens = rows
        return _gate_up_wgrad(grad_hidden, received[0], w_up[0], token_of_row, cu_seqlens)
