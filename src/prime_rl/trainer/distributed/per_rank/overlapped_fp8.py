"""The copy-engine fused-gather dispatch (`overlapped`) with blockwise FP8 routed experts (`fused_gather_fp8`): the
same transfers, waits and overlap, with the expert GEMMs of `gate_up`, `down` and their backwards replaced by the FP8
ones on padded rows. The expert weights arrive as FSDP's FP8 all-gather (`fp8_expert_weights`, gate_up rows
interleaved); the input-gradient GEMMs take their transposed blocks, made once per all-gather.

Tensors the backward hands between ops without an autograd edge of their own go through a CPU float64 link: the
pre-activation's gradient (BF16 and FP8) from `down`'s backward to `gate_up`'s, and each weight's gradient from the op
that computes it to `_Fp8Weight`, which returns it as the weight's gradient. The backward keeps the pre-activation in
FP8 (1x128 blocks), not BF16.
"""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.fx.node import has_side_effect

from prime_rl.trainer.distributed.copy_engine import engine
from prime_rl.trainer.distributed.host_copy import host_copy_wait
from prime_rl.trainer.distributed.per_rank import fused_gather_fp8 as fp8
from prime_rl.trainer.distributed.per_rank import kernels
from prime_rl.trainer.distributed.per_rank.dispatcher import (
    FusedDispatchPlan,
    _check_scores_after_experts,
)
from prime_rl.trainer.distributed.per_rank.fused_gather import FusedGatherExpertCompute
from prime_rl.trainer.distributed.per_rank.overlapped import (
    CopyEngineFusedGatherTokenDispatcher,
    _id,
    _matrix,
    _start,
    _ticket_fake,
    _transpose,
    combine,
    dispatch,
    dispatch_routes,
)
from prime_rl.trainer.models.kernels.fp8_blocks import BLOCK, Fp8Blocks, transpose_blocks
from prime_rl.trainer.models.layers.expert_compute import to_local
from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertWeight

DGRAD_CHUNK_BYTES = 1 << 28


_handed_over: dict[int, Tensor] = {}
_next_handed_over = 0


def _hand_over(value) -> Tensor:
    """``value`` stored under a new ID, returned as a CPU float64 scalar link that a later op takes it back by."""
    global _next_handed_over
    _next_handed_over += 1
    _handed_over[_next_handed_over] = value
    return torch.tensor(float(_next_handed_over), dtype=torch.float64)


def _take_over(link: Tensor):
    return _handed_over.pop(int(link.item()))


def _link_fake() -> Tensor:
    return torch.empty((), dtype=torch.float64)


class FusedGatherFp8ExpertCompute(FusedGatherExpertCompute):
    """`FusedGatherExpertCompute` whose routed experts run in blockwise FP8 (`fused_gather_fp8`) on FP8 all-gathered
    weights. Only the copy-engine dispatcher (`CopyEngineFusedGatherFp8TokenDispatcher`) runs them."""

    def validate(self, experts) -> None:
        super().validate(experts)
        hidden, width = experts.down_proj.shape[1:]
        if hidden % BLOCK or width % BLOCK:
            raise ValueError(
                f"The FP8 fused_gather expert compute needs the hidden size ({hidden}) and the expert width ({width}) "
                f"to be multiples of {BLOCK}."
            )

    def __call__(self, experts, *args) -> Tensor:
        raise RuntimeError(
            "The FP8 fused_gather experts run inside the copy-engine dispatch only (model.moe.dispatch.type = "
            "'copy_engine' with model.ep > 1)."
        )


@torch.library.custom_op("prime_rl_ep::take_over_weight_grad", mutates_args=())
def take_over_weight_grad(link: Tensor, shape: list[int], device: torch.device) -> Tensor:
    """The BF16 weight gradient handed over as ``link``."""
    return _take_over(link)


@take_over_weight_grad.register_fake
def _(link, shape, device):
    return torch.empty(shape, dtype=torch.bfloat16, device=device)


class _Fp8Weight(torch.autograd.Function):
    """An FP8 all-gathered expert weight as its forward blocks and a link that carries its gradient back."""

    @staticmethod
    def forward(ctx, weight: Fp8ExpertWeight) -> tuple[Tensor, Tensor, Tensor]:
        ctx.shape, ctx.device = list(weight.shape), weight.device
        ctx.mark_non_differentiable(weight._data, weight._scale)
        return weight._data, weight._scale, torch.zeros((), dtype=torch.float64)

    @staticmethod
    def backward(ctx, _grad_data, _grad_scale, grad_link: Tensor) -> Tensor:
        return take_over_weight_grad(grad_link, ctx.shape, ctx.device)


def _blocks(data: Tensor, scale: Tensor, transposed: bool) -> Fp8Blocks:
    if not transposed:
        return Fp8Blocks(data, scale, data, scale)
    return Fp8Blocks(data, scale, *transpose_blocks(data, scale))


@torch.library.custom_op("prime_rl_ep::gate_up_fp8", mutates_args=())
def gate_up_fp8(
    ticket: Tensor,
    w1_data: Tensor,
    w1_scale: Tensor,
    w1_link: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    expert_of_row: Tensor,
    host: Tensor,
    group_name: str,
    num_received: int,
    num_home_rows: int,
    cols: int,
    score_cols: int,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`overlapped.gate_up` in FP8: the received tokens, their routing weights, the interleaved pre-activation of the
    padded rows in FP8 (values and row-major scales, what `down`'s backward reads), its SwiGLU in FP8 (values and
    scales) and the link through which `down`'s backward hands over the pre-activation's gradient. Only the routing
    weights and the link carry gradients."""
    *_routes_in, tokens, scores = engine(group_name).wait(_id(ticket))
    routes = fp8.PaddedRoutes(token_of_row, slot_of_row, cu_seqlens, expert_of_row)
    (preact, preact_scale), (act, act_scale) = fp8.gate_up_forward(tokens, _blocks(w1_data, w1_scale, False), routes)
    return tokens, scores, preact, preact_scale, act, act_scale, torch.zeros((), dtype=torch.float64)


@gate_up_fp8.register_fake
def _(
    ticket,
    w1_data,
    w1_scale,
    w1_link,
    slots,
    token_of_row,
    slot_of_row,
    cu_seqlens,
    expert_of_row,
    host,
    group_name,
    num_received,
    num_home_rows,
    cols,
    score_cols,
    dtype,
):
    rows, width = token_of_row.shape[0], w1_data.shape[1] // 2
    return (
        w1_scale.new_empty((num_received, cols), dtype=dtype),
        w1_scale.new_empty((slots.shape[0], score_cols), dtype=torch.float32),
        w1_scale.new_empty((rows, 2 * width), dtype=torch.float8_e4m3fn),
        w1_scale.new_empty((rows, 2 * width // BLOCK), dtype=torch.float32),
        w1_scale.new_empty((rows, width), dtype=torch.float8_e4m3fn),
        w1_scale.new_empty((width // BLOCK, rows), dtype=torch.float32).T,
        _link_fake(),
    )


def _start_input_grad(
    grad_preact: tuple[Tensor, Tensor],
    grad_scores: Tensor,
    tokens: Tensor,
    w1_data: Tensor,
    w1_scale: Tensor,
    slots: Tensor,
    expert_of_row: Tensor,
    host: Tensor,
    group_name: str,
    num_home_rows: int,
) -> Tensor:
    """The FP8 gate_up input gradient summed over every token's slots and the routing weights' gradient, started back
    to the tokens' home ranks; returns the transfer's ticket."""
    w1 = _blocks(w1_data, w1_scale, True)
    grad_rows = fp8._grouped_fp8(grad_preact, (w1.data_t, w1.scale_t), w1.data_t.shape[1], expert_of_row)
    received = [
        tokens.new_empty((num_home_rows, tokens.shape[1])),
        grad_scores.new_empty((num_home_rows, grad_scores.shape[1])),
    ]

    def write(k: int, view: Tensor, own) -> None:
        if k == 0:
            kernels.sum_slots(grad_rows, slots, out=view.view(tokens.dtype), own=own)
        else:
            dst, lo, hi, shift = own
            view.view(grad_scores.dtype).copy_(grad_scores)
            dst[shift : shift + hi - lo].copy_(grad_scores[lo:hi])

    return _start(group_name, _transpose(_matrix(host, engine(group_name).world)), [received], write)


@torch.library.custom_op("prime_rl_ep::gate_up_fp8_backward", mutates_args=())
def gate_up_fp8_backward(
    grad_link: Tensor,
    grad_scores: Tensor,
    tokens: Tensor,
    w1_data: Tensor,
    w1_scale: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    cu_seqlens: Tensor,
    expert_of_row: Tensor,
    host: Tensor,
    group_name: str,
    num_home_rows: int,
    send_input_grad: bool,
    weight_grad: bool,
) -> tuple[Tensor, Tensor]:
    """`overlapped.gate_up_dgrad` in FP8 from the pre-activation's gradient handed over by ``grad_link``, then the
    BF16 gate_up weight gradient while the input gradient travels. Returns the transfer's ticket and the weight
    gradient's link. Without ``send_input_grad`` (nothing before the dispatch needs a gradient) no transfer starts,
    and without ``weight_grad`` no weight gradient is computed; each skipped output is a placeholder."""
    grad_preact, grad_q, grad_scale = _take_over(grad_link)
    ticket, link = _ticket_fake(), _link_fake()
    if send_input_grad:
        ticket = _start_input_grad(
            (grad_q, grad_scale),
            grad_scores,
            tokens,
            w1_data,
            w1_scale,
            slots,
            expert_of_row,
            host,
            group_name,
            num_home_rows,
        )
    del grad_q, grad_scale
    if weight_grad:
        link = _hand_over(fp8.gate_up_wgrad(grad_preact, tokens, token_of_row, cu_seqlens, torch.bfloat16))
    return ticket, link


@gate_up_fp8_backward.register_fake
def _(
    grad_link,
    grad_scores,
    tokens,
    w1_data,
    w1_scale,
    slots,
    token_of_row,
    cu_seqlens,
    expert_of_row,
    host,
    group_name,
    num_home_rows,
    send_input_grad,
    weight_grad,
):
    return _ticket_fake(), _link_fake()


def _gate_up_setup_context(ctx, inputs, output) -> None:
    (ticket, w1_data, w1_scale, w1_link, slots, token_of_row, slot_of_row, cu_seqlens, expert_of_row, host,
     group_name, num_received, num_home_rows, *_) = inputs  # fmt: skip
    tokens, scores, preact, preact_scale, act, act_scale, link = output
    ctx.mark_non_differentiable(tokens, preact, preact_scale, act, act_scale)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(tokens, w1_data, w1_scale, slots, token_of_row, cu_seqlens, expert_of_row, host)
    ctx.group_name, ctx.num_home_rows = group_name, num_home_rows


def _gate_up_autograd(
    ctx, _grad_tokens, grad_scores, _grad_preact, _grad_preact_scale, _grad_act, _grad_act_scale, grad_link
):
    tokens, w1_data, w1_scale, slots, token_of_row, cu_seqlens, expert_of_row, host = ctx.saved_tensors
    if grad_scores is None:
        grad_scores = torch.zeros(slots.shape, dtype=torch.float32, device=tokens.device)
    grad_ticket, w1_link = gate_up_fp8_backward(
        grad_link,
        grad_scores.contiguous(),
        tokens,
        w1_data,
        w1_scale,
        slots,
        token_of_row,
        cu_seqlens,
        expert_of_row,
        host,
        ctx.group_name,
        ctx.num_home_rows,
        ctx.needs_input_grad[0],
        ctx.needs_input_grad[3],
    )
    grad_ticket = grad_ticket if ctx.needs_input_grad[0] else None
    return grad_ticket, None, None, w1_link if ctx.needs_input_grad[3] else None, *([None] * 12)


gate_up_fp8.register_autograd(_gate_up_autograd, setup_context=_gate_up_setup_context)


@torch.library.custom_op("prime_rl_ep::down_fp8", mutates_args=())
def down_fp8(
    act: Tensor,
    act_scale: Tensor,
    preact: Tensor,
    preact_scale: Tensor,
    preact_link: Tensor,
    w2_data: Tensor,
    w2_scale: Tensor,
    w2_link: Tensor,
    scores: Tensor,
    slots: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    expert_of_row: Tensor,
    host: Tensor,
    group_name: str,
    num_home_rows: int,
) -> Tensor:
    """`overlapped.down` in FP8 on the padded rows. The backward runs the FP8 down dgrad with the SwiGLU backward from
    the FP8 pre-activation, over ranges of whole experts whose BF16 GEMM output fits in DGRAD_CHUNK_BYTES (one range
    when all rows fit), and hands the pre-activation's gradient to `gate_up`'s backward (``preact_link``) and the
    weight gradient to ``w2_link``."""
    y = fp8._grouped_fp8((act, act_scale), (w2_data, w2_scale), w2_data.shape[1], expert_of_row)
    received = [scores.new_empty((num_home_rows, w2_data.shape[1]), dtype=torch.bfloat16)]

    def write(k: int, view: Tensor, own) -> None:
        kernels.sum_slots(y, slots, scores, out=view.view(torch.bfloat16), own=own)

    return _start(group_name, _transpose(_matrix(host, engine(group_name).world)), [received], write)


@down_fp8.register_fake
def _(
    act,
    act_scale,
    preact,
    preact_scale,
    preact_link,
    w2_data,
    w2_scale,
    w2_link,
    scores,
    slots,
    token_of_row,
    slot_of_row,
    cu_seqlens,
    expert_of_row,
    host,
    group_name,
    num_home_rows,
):
    return _ticket_fake()


@torch.library.custom_op("prime_rl_ep::down_fp8_backward", mutates_args=())
def down_fp8_backward(
    grad_out: Tensor,
    preact: Tensor,
    preact_scale: Tensor,
    w2_data: Tensor,
    w2_scale: Tensor,
    scores: Tensor,
    token_of_row: Tensor,
    slot_of_row: Tensor,
    cu_seqlens: Tensor,
    expert_of_row: Tensor,
    host: Tensor,
    group_name: str,
    weight_grad: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """The link of the pre-activation's gradient (BF16, FP8 values and scales), the link of the down weight gradient
    and the routing weights' gradient. Without ``weight_grad`` no weight gradient is computed and its link is a
    placeholder."""
    routes = fp8.PaddedRoutes(token_of_row, slot_of_row, cu_seqlens, expert_of_row)
    ranks, experts = engine(group_name).world, w2_data.shape[0]
    dgrad_bytes = token_of_row.shape[0] * w2_data.shape[2] * 2
    chunks = min(experts, max(1, -(-dgrad_bytes // DGRAD_CHUNK_BYTES)))
    bounds = fp8.row_chunks(host[2 * ranks : 2 * ranks + experts], chunks)
    grads, grad_scores = fp8.down_dgrad(
        grad_out, (preact, preact_scale), _blocks(w2_data, w2_scale, True), scores, routes, bounds
    )
    w2_link = _link_fake()
    if weight_grad:
        w2_link = _hand_over(fp8.down_wgrad(grad_out, grads.scaled_act, token_of_row, cu_seqlens, torch.bfloat16))
    link = _hand_over((grads.grad_preact, grads.grad_q, grads.grad_scale))
    return link, w2_link, grad_scores


@down_fp8_backward.register_fake
def _(
    grad_out,
    preact,
    preact_scale,
    w2_data,
    w2_scale,
    scores,
    token_of_row,
    slot_of_row,
    cu_seqlens,
    expert_of_row,
    host,
    group_name,
    weight_grad,
):
    return _link_fake(), _link_fake(), torch.empty_like(scores)


@torch.library.custom_op("prime_rl_ep::down_fp8_grad", mutates_args=())
def down_fp8_grad(grad_ticket: Tensor, preact: Tensor, group_name: str, num_received: int, cols: int) -> Tensor:
    """`overlapped.down_grad` for the FP8 pre-activation: the BF16 rows of the combine's reverse transfer;
    ``preact`` is not read (it orders the wait after the gate_up replay)."""
    (grad_out,) = engine(group_name).wait(_id(grad_ticket))
    return grad_out


@down_fp8_grad.register_fake
def _(grad_ticket, preact, group_name, num_received, cols):
    return preact.new_empty((num_received, cols), dtype=torch.bfloat16)


def _down_setup_context(ctx, inputs, output) -> None:
    (act, act_scale, preact, preact_scale, preact_link, w2_data, w2_scale, w2_link, scores, slots, token_of_row,
     slot_of_row, cu_seqlens, expert_of_row, host, group_name, num_home_rows) = inputs  # fmt: skip
    ctx.save_for_backward(
        preact, preact_scale, w2_data, w2_scale, scores, token_of_row, slot_of_row, cu_seqlens, expert_of_row, host
    )
    ctx.group_name, ctx.num_received, ctx.cols = group_name, scores.shape[0], w2_data.shape[1]


def _down_autograd(ctx, grad_ticket: Tensor):
    preact, preact_scale, w2_data, w2_scale, scores, *routes = ctx.saved_tensors
    grad_out = down_fp8_grad(grad_ticket, preact, ctx.group_name, ctx.num_received, ctx.cols)
    preact_link, w2_link, grad_scores = down_fp8_backward(
        grad_out, preact, preact_scale, w2_data, w2_scale, scores, *routes, ctx.group_name, ctx.needs_input_grad[7]
    )
    w2_link = w2_link if ctx.needs_input_grad[7] else None
    return None, None, None, None, preact_link, None, None, w2_link, grad_scores, *([None] * 8)


down_fp8.register_autograd(_down_autograd, setup_context=_down_setup_context)

for _op in (
    take_over_weight_grad,
    gate_up_fp8,
    gate_up_fp8_backward,
    down_fp8,
    down_fp8_backward,
    down_fp8_grad,
):
    has_side_effect(_op._opoverload)


class CopyEngineFusedGatherFp8TokenDispatcher(CopyEngineFusedGatherTokenDispatcher):
    """`CopyEngineFusedGatherTokenDispatcher` with the routed experts in blockwise FP8 (see the module docstring)."""

    def run(
        self,
        x: Tensor,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        experts,
        *,
        score_before_experts: bool,
        plan: FusedDispatchPlan | None = None,
        between: Callable[[], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        _check_scores_after_experts(score_before_experts)
        if x.dtype != torch.bfloat16:
            raise ValueError(f"The copy-engine dispatch sends bf16 tokens, not {x.dtype}.")
        w1, w2 = to_local(experts.gate_up_proj), to_local(experts.down_proj)
        if not (isinstance(w1, Fp8ExpertWeight) and isinstance(w2, Fp8ExpertWeight)):
            raise ValueError(
                "The FP8 fused_gather experts need FP8 all-gathered weights (model.moe.compute.fp8_all_gather)."
            )
        if plan is None:
            plan = self.plan(selected_experts_indices)
        host = host_copy_wait(plan.host)
        ranks, experts_per_rank = self.group.size(), self.num_experts // self.group.size()
        num_home_rows = int(host[:ranks].sum())
        num_received = int(host[ranks : 2 * ranks].sum())
        host_rows_per_expert = host[2 * ranks : 2 * ranks + experts_per_rank]
        num_rows = int(host_rows_per_expert.sum())
        num_padded = int(fp8.padded_rows(host_rows_per_expert).sum())
        name = self.group.group_name
        w1_data, w1_scale, w1_link = _Fp8Weight.apply(w1)
        w2_data, w2_scale, w2_link = _Fp8Weight.apply(w2)
        routes = plan.travelling_routes.to(torch.int32)
        dispatch_ticket = ticket = dispatch(
            x.contiguous(), top_scores.contiguous(), routes, plan.home_rows, host, name, num_received
        )
        received_routes = dispatch_routes(ticket, name, num_received, self.top_k)
        with torch.no_grad():
            slots = self._expert_slots(received_routes, plan.received, plan.rows_per_expert, num_rows).index
            route_args = fp8.padded_routes(slots, plan.rows_per_expert, num_padded)
        tokens, scores, preact, preact_scale, act, act_scale, preact_link = gate_up_fp8(
            ticket,
            w1_data,
            w1_scale,
            w1_link,
            *route_args,
            host,
            name,
            num_received,
            num_home_rows,
            x.shape[1],
            top_scores.shape[1],
            x.dtype,
        )
        ticket = down_fp8(
            act,
            act_scale,
            preact,
            preact_scale,
            preact_link,
            w2_data,
            w2_scale,
            w2_link,
            scores,
            *route_args,
            host,
            name,
            num_home_rows,
        )
        shared = between() if between is not None else None
        out = combine(ticket, dispatch_ticket, plan.home_rows, host, name, num_received, w2_data.shape[1], x.dtype)
        return out, shared
