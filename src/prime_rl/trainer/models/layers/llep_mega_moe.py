"""Least-loaded expert parallelism on the Mega MoE kernels.

The routes are remapped to virtual experts (`prime_rl.trainer.distributed.llep`) and run through the fused Mega
MoE dispatch/GEMM/combine kernels, which read the native experts in place and the foreign experts from
`ForeignSlots`. In the forward, a foreign expert's GEMMs wait on its ready flag, so the weight push overlaps the
native experts' work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

from prime_rl.configs.trainer import LLEPConfig
from prime_rl.trainer.distributed.llep import CountsExchange, ForeignSlots, plan_routes
from prime_rl.trainer.models.layers.expert_compute import to_local
from prime_rl.trainer.models.layers.mega_moe import (
    _activation_clamp,
    _deep_gemm_num_sms,
    _stage_inputs,
    _stage_routing,
    build_mega_moe_buffers,
    check_mega_moe_dims,
    mega_moe_available,
)

if TYPE_CHECKING:
    from prime_rl.trainer.models.layers.moe import GroupedExperts


class _LLEPMegaState:
    def __init__(
        self,
        group: ProcessGroup,
        num_experts: int,
        top_k: int,
        hidden: int,
        intermediate_hidden: int,
        max_tokens_per_rank: int,
        num_sms: int,
        options: LLEPConfig,
    ) -> None:
        num_ranks = group.size()
        self.group = group
        self.num_experts = num_experts
        self.num_sms = num_sms
        self.options = options
        experts_per_rank = num_experts // num_ranks
        num_virtual = num_ranks * (experts_per_rank + options.max_foreign)
        # A batch runs in strided chunks of at most `chunk_tokens` tokens, one kernel call each, so the buffer holds
        # one chunk. bf16 stages both directions in the same layout, so one buffer serves forward and backward. The
        # plan bounds the routes each rank receives, so the pools are sized for that bound instead of every rank's.
        self.num_chunks = -(-max_tokens_per_rank // (options.chunk_tokens or max_tokens_per_rank))
        chunk_tokens = -(-max_tokens_per_rank // self.num_chunks)
        max_recv_routes = int(options.max_recv * chunk_tokens * top_k)
        self.buffer = build_mega_moe_buffers(
            group, num_virtual, chunk_tokens, top_k, hidden, intermediate_hidden, "bf16", max_recv_routes
        ).forward
        self.slots = ForeignSlots(
            group,
            options.max_foreign,
            [(2 * intermediate_hidden, hidden), (hidden, intermediate_hidden)],
            torch.bfloat16,
        )
        self.exchange = CountsExchange(group, num_experts)
        self.num_plans = 0
        self._chunk_rows: dict[int, list[torch.Tensor] | None] = {}

    def chunk_rows(self, num_tokens: int) -> list[torch.Tensor] | None:
        """Rows of each chunk (None: one call). Tokens are dealt round-robin in a fixed pseudo-random order: each chunk
        gets about 1 / K of every expert's routes, and no periodic pattern in the positions can pile one chunk's
        routes onto a rank past the pools' bound."""
        if num_tokens not in self._chunk_rows:
            rows = None
            if self.num_chunks > 1:
                order = torch.randperm(
                    num_tokens, generator=torch.Generator(device="cuda").manual_seed(0), device="cuda"
                )
                rows = [order[i :: self.num_chunks].sort().values for i in range(self.num_chunks)]
            self._chunk_rows[num_tokens] = rows
        return self._chunk_rows[num_tokens]


_STATES: dict[int, _LLEPMegaState] = {}


def _stage_rows(buffer, x: torch.Tensor, vids: torch.Tensor, weights: torch.Tensor, rows: torch.Tensor | slice) -> None:
    if isinstance(rows, slice):
        _stage_inputs(buffer, x, vids, weights)
        return
    num_tokens = rows.numel()
    torch.index_select(x, 0, rows, out=buffer.x[:num_tokens])
    _stage_routing(buffer, num_tokens, vids[rows], weights[rows])


@torch.library.custom_op("prime_rl::llep_plan", mutates_args=())
def llep_plan_op(topk_idx: torch.Tensor, state_key: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The virtual expert of each route, the foreign table and a (host) id of the plan. Planning is its own op so
    that a compiled backward under activation checkpointing recomputes only the plan, not the expert compute."""
    state = _STATES[state_key]
    plan = plan_routes(topk_idx, state.num_experts, state.group, state.options, state.exchange)
    state.num_plans += 1
    return plan.vids, plan.foreign, torch.tensor([state.num_plans], dtype=torch.int64)


@llep_plan_op.register_fake
def _llep_plan_fake(topk_idx, state_key):
    state = _STATES[state_key]
    return (
        torch.empty_like(topk_idx, dtype=torch.int64),
        topk_idx.new_empty((state.group.size(), state.options.max_foreign), dtype=torch.int32),
        torch.empty(1, dtype=torch.int64),
    )


@torch.library.custom_op("prime_rl::llep_mega_moe_forward", mutates_args=())
def llep_mega_moe_forward_op(
    x: torch.Tensor,
    vids: torch.Tensor,
    foreign: torch.Tensor,
    plan_id: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    state_key: int,
    activation_clamp: float | None = None,
) -> torch.Tensor:
    import deep_gemm

    state = _STATES[state_key]
    gate_up_proj, down_proj = gate_up_proj.to(torch.bfloat16).contiguous(), down_proj.to(torch.bfloat16).contiguous()
    x_bf16 = x.to(torch.bfloat16).contiguous()
    weights = topk_weights.to(torch.float32)
    y = torch.empty_like(x_bf16)
    chunks = state.chunk_rows(x.shape[0]) or [slice(None)]
    for i, rows in enumerate(chunks):
        _stage_rows(state.buffer, x_bf16, vids, weights, rows)
        y_chunk = y if len(chunks) == 1 else torch.empty_like(x_bf16[: rows.numel()])
        # The first call's dispatch warps push this rank's spilled experts once their token pulls are done, and each
        # foreign expert's GEMMs start as soon as its weights have landed
        foreign_args = (
            state.slots.kernel_push_args(foreign, [gate_up_proj, down_proj], int(plan_id))
            if i == 0
            else state.slots.wait_args()
        )
        with _deep_gemm_num_sms(state.num_sms):
            deep_gemm.bf16_mega_moe(
                y_chunk, gate_up_proj, down_proj, state.buffer, activation_clamp=activation_clamp, **foreign_args
            )
        if len(chunks) > 1:
            y[rows] = y_chunk
    state.slots.join_push()
    return y.to(x.dtype)


@llep_mega_moe_forward_op.register_fake
def _llep_mega_moe_forward_fake(
    x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj, state_key, activation_clamp=None
):
    return torch.empty_like(x)


@torch.library.custom_op("prime_rl::llep_mega_moe_backward", mutates_args=())
def llep_mega_moe_backward_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    vids: torch.Tensor,
    foreign: torch.Tensor,
    plan_id: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    state_key: int,
    activation_clamp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import deep_gemm

    state = _STATES[state_key]
    slots = state.slots
    gate_up = gate_up_proj.to(torch.bfloat16).contiguous()
    down = down_proj.to(torch.bfloat16).contiguous()
    if int(plan_id) == slots.plan_id:
        # Nothing pushed since this call's forward (the last layer, or a forward recomputed by activation checkpointing)
        foreign_weights = dict(foreign_l1_weights=slots.weights[0].buffer, foreign_l2_weights=slots.weights[1].buffer)
    else:
        foreign_weights = slots.push_async(foreign, [gate_up, down], int(plan_id))
    x_bf16 = x.to(torch.bfloat16).contiguous()
    dy_bf16 = dy.to(torch.bfloat16).contiguous()
    weights = topk_weights.to(torch.float32)
    chunks = state.chunk_rows(x.shape[0]) or [slice(None)]
    num_chunks = len(chunks)
    dw_dtype = gate_up_proj.dtype if gate_up_proj.dtype in (torch.bfloat16, torch.float32) else torch.float32
    dx = torch.empty_like(x_bf16)
    dtopk = torch.empty(topk_weights.shape, dtype=torch.float32, device=x.device)
    # Several calls sum the expert gradients in fp32 (`acc`); the last call writes bf16 gradients from the sum
    acc_dtype = torch.float32 if num_chunks > 1 else dw_dtype
    dw1 = torch.empty(gate_up.shape, dtype=acc_dtype, device=x.device)
    dw2 = torch.empty(down.shape, dtype=acc_dtype, device=x.device)
    final = num_chunks > 1 and dw_dtype == torch.bfloat16
    if final:
        dw1_final, dw2_final = torch.empty_like(gate_up), torch.empty_like(down)
    foreign_dw1, foreign_dw2 = (grad.buffer for grad in slots.grads)
    spill_slots = slots.spill_slots(foreign, gate_up.shape[0])
    spill_dw1, spill_dw2 = spills = slots.new_spills()
    for i, rows in enumerate(chunks):
        _stage_rows(state.buffer, x_bf16, vids, weights, rows)
        if num_chunks == 1:
            mode, finals, dx_chunk, dtopk_chunk = 0, {}, dx, dtopk
        else:
            mode = 1 if i == 0 else 3 if final and i == num_chunks - 1 else 2
            finals = dict(dw1_final=dw1_final, dw2_final=dw2_final) if mode == 3 else {}
            dx_chunk, dtopk_chunk = torch.empty_like(x_bf16[: rows.numel()]), torch.empty_like(dtopk[: rows.numel()])
        with _deep_gemm_num_sms(state.num_sms):
            deep_gemm.bf16_mega_moe_backward(
                dx_chunk,
                dw1,
                dw2,
                dtopk_chunk,
                dy_bf16[rows].contiguous(),
                gate_up,
                down,
                state.buffer,
                activation_clamp=activation_clamp,
                **foreign_weights,
                foreign_dw1_weights=foreign_dw1,
                foreign_dw2_weights=foreign_dw2,
                spill_dw1_weights=spill_dw1,
                spill_dw2_weights=spill_dw2,
                spill_slots=spill_slots,
                dw_chunk_mode=mode,
                **finals,
            )
        if num_chunks > 1:
            dx[rows] = dx_chunk
            dtopk[rows] = dtopk_chunk
    if final:
        dw1, dw2 = dw1_final, dw2_final
    slots.join_push()
    slots.gather_grads(foreign, spill_slots, [dw1, dw2], spills)
    return dx.to(x.dtype), dtopk, dw1.to(gate_up_proj.dtype), dw2.to(down_proj.dtype)


@llep_mega_moe_backward_op.register_fake
def _llep_mega_moe_backward_fake(
    dy, x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj, state_key, activation_clamp=None
):
    return (
        torch.empty_like(x),
        torch.empty_like(topk_weights, dtype=torch.float32),
        torch.empty_like(gate_up_proj),
        torch.empty_like(down_proj),
    )


def _setup_context(ctx, inputs, output) -> None:
    x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj, state_key, activation_clamp = inputs
    ctx.save_for_backward(x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj)
    ctx.state_key = state_key
    ctx.activation_clamp = activation_clamp


def _backward(ctx, grad_y):
    x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj = ctx.saved_tensors
    dx, dtopk, dw1, dw2 = torch.ops.prime_rl.llep_mega_moe_backward(
        grad_y, x, vids, foreign, plan_id, topk_weights, gate_up_proj, down_proj, ctx.state_key, ctx.activation_clamp
    )
    return dx, None, None, None, dtopk.to(topk_weights.dtype), dw1, dw2, None, None


llep_mega_moe_forward_op.register_autograd(_backward, setup_context=_setup_context)


class LLEPMegaMoEExpertCompute:
    """Fused-dispatch expert compute (pair it with `FusedTokenDispatcher`) running LLEP on the Mega MoE kernels."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden: int,
        intermediate_hidden: int,
        group: ProcessGroup,
        max_tokens_per_rank: int,
        num_sms: int,
        options: LLEPConfig,
    ) -> None:
        if not mega_moe_available("bf16") or torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError(
                "LLEP Mega MoE needs an SM90 GPU and the prime-mega-moe `deep_gemm` build with LLEP support."
            )
        check_mega_moe_dims(hidden, intermediate_hidden)
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.max_tokens_per_rank = max_tokens_per_rank
        state = _LLEPMegaState(
            group, num_experts, top_k, hidden, intermediate_hidden, max_tokens_per_rank, num_sms, options
        )
        self.state_key = id(state)
        _STATES[self.state_key] = state

    def validate(self, experts: "GroupedExperts") -> None:
        if experts.gate_proj is None and experts.gate_up_proj is None:
            raise ValueError("LLEP Mega MoE requires gated experts (SwiGLU gate+up).")
        if any(bias is not None for bias in (experts.gate_proj_bias, experts.up_proj_bias, experts.down_proj_bias)):
            raise ValueError("LLEP Mega MoE does not support expert biases.")
        _activation_clamp(experts.activation)
        shape = (experts.num_experts, experts.down_proj.shape[1], experts.hidden_dim)
        expected = (self.num_experts, self.hidden, self.intermediate_hidden)
        if shape != expected:
            raise ValueError(f"LLEP Mega MoE is sized for (num_experts, hidden, intermediate)={expected}; got {shape}.")

    def validate_top_k(self, top_k: int) -> None:
        if top_k != self.top_k:
            raise ValueError(
                f"LLEP Mega MoE's buffers are sized for top_k={self.top_k}; got a router with top_k={top_k}."
            )

    def destroy(self) -> None:
        _STATES.pop(self.state_key).buffer.destroy()

    def __call__(
        self,
        experts: "GroupedExperts",
        x: torch.Tensor,
        top_scores: torch.Tensor,
        selected_experts_indices: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] > self.max_tokens_per_rank:
            raise RuntimeError(f"LLEP Mega MoE buffer holds {self.max_tokens_per_rank} tokens/rank, got {x.shape[0]}.")
        if experts.gate_up_proj is not None:
            gate_up_proj = to_local(experts.gate_up_proj)
        else:
            gate_up_proj = torch.cat([to_local(experts.gate_proj), to_local(experts.up_proj)], dim=1)
        vids, foreign, plan_id = torch.ops.prime_rl.llep_plan(selected_experts_indices.to(torch.int64), self.state_key)
        return torch.ops.prime_rl.llep_mega_moe_forward(
            x,
            vids,
            foreign,
            plan_id,
            top_scores.to(torch.float32),
            gate_up_proj,
            to_local(experts.down_proj),
            self.state_key,
            _activation_clamp(experts.activation),
        )
