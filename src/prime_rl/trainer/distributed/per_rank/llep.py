"""Least-loaded expert parallelism (LLEP, https://arxiv.org/abs/2601.17111) on the gathered per-rank dispatch
(``model.moe.dispatch.llep`` with the bf16 ``gathered`` compute).

Every token keeps its expert choice; when a rank's experts receive more routes than the others', part of those routes
is computed by less loaded ranks on copies of the experts' weights. The plan comes from prime-mega-moe's GPU planner
(`deep_gemm.llep.plan_routes`): each route gets a virtual expert, rank ``r`` owning ``experts_per_rank + max_foreign``
of them (its native experts, then the foreign experts it computes for others), and the gathered dispatch runs
unchanged over the virtual experts (`LLEPTokenDispatcher`). Its grouped rows are packed by local virtual expert, so the
native rows come first and the foreign rows after: each grouped GEMM runs as one launch on the native weights and one
on the foreign weights, writing slices of the same outputs (`LLEPBf16Compute`).

The owners copy their spilled experts' weights into the helpers' slots (`deep_gemm.llep.ForeignSlots`, NVLink
symmetric memory) on the copy engines, from a side stream, as the layer starts. Ranks synchronize pairwise through
flags in symmetric memory, written and waited for by stream memory operations (no SMs, as `copy_engine`): a helper
frees each slot a plan rewrites, the owner copies into it once freed and marks it ready, and the helper waits for the
slots it computes just before its foreign GEMMs. A split expert's weight gradients are fp32 partials (the helpers' in
their gradient slots, the owner's in a spill buffer), which the owner sums once and rounds once (`gather_grads`) after
waiting for its helpers alone, so splitting an expert adds no rounding. A rank acts as a helper before it acts as an
owner, so no wait can cycle. When the plan moves nothing, every rank skips the pushes, flags and gathers.

The plan is an op of its own, which activation checkpointing always saves (`llep_plan`): a recompute routes as the
forward did, without exchanging the counts again, and pushes again only if another layer's plan took the slots.
"""

import ctypes
import threading
from dataclasses import dataclass

import torch
import torch.distributed._symmetric_memory as symm_mem
from torch import Tensor
from torch.distributed import ProcessGroup

from prime_rl.configs.components.trainer.moe import GatheredLLEPConfig
from prime_rl.trainer.distributed.copy_engine import (
    _WAIT_GEQ,
    _WAIT_VALUE_32,
    _WRITE_VALUE_32,
    _check,
    _current_context,
    _driver,
    _MemOp,
)
from prime_rl.trainer.distributed.host_copy import host_copy_start, host_copy_wait
from prime_rl.trainer.distributed.per_rank.compute import ExpertWeight, GatheredRoutes
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute, _activation, _gemm, launches
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import (
    GatheredPlan,
    GatheredTokenDispatcher,
    StartedDispatch,
)
from prime_rl.trainer.distributed.per_rank.ops import write_sum
from prime_rl.trainer.models.layers.expert_compute import to_local

# Flag kinds, each ``[ranks, max_foreign]`` int32 per rank: READY (row 0, the helper's slots), FREE (in the owner: the
# helper's row), GRAD_READY + part (in the owner: the helper's row) and GRAD_FREE + part (row 0, the helper's slots).
_READY, _FREE, _GRAD_READY, _GRAD_FREE = 0, 1, 2, 4


class LLEPState:
    """The planner state, the foreign expert slots and their flags of an expert-parallel group inside one node, shared
    by its MoE layers, whose experts all have ``dim`` inputs and ``hidden_dim`` hidden units."""

    def __init__(
        self, group: ProcessGroup, num_experts: int, dim: int, hidden_dim: int, config: GatheredLLEPConfig
    ) -> None:
        try:
            from deep_gemm.llep import CountsExchange, ForeignSlots, LLEPOptions
        except ImportError as e:
            raise ImportError(
                "model.moe.dispatch.llep needs a prime-mega-moe `deep_gemm` build with LLEP support (`deep_gemm.llep`)."
            ) from e

        self.group, self.num_experts, self.max_foreign = group, num_experts, config.max_foreign
        self.ranks, self.rank = group.size(), group.rank()
        self.experts_per_rank = num_experts // self.ranks
        self.options = LLEPOptions(
            alpha=config.alpha, min_chunk=config.min_chunk, lam=config.lam, max_foreign=config.max_foreign
        )
        # gate_up [2I, D] and down [D, I] per expert, as the grouped GEMMs hold them.
        self.slots = ForeignSlots(group, config.max_foreign, [(2 * hidden_dim, dim), (dim, hidden_dim)], torch.bfloat16)
        # An empty foreign slot still sits in the foreign launch: keep its weights finite.
        for slots in self.slots.weights:
            slots.buffer.zero_()
        self.exchange = CountsExchange(group, num_experts)
        self.flags = symm_mem.empty((6, self.ranks, config.max_foreign), dtype=torch.int32, device="cuda")
        self.flags.zero_()
        handle = symm_mem.rendezvous(self.flags, group)
        self.flag_ptrs = handle.buffer_ptrs
        handle.barrier(channel=0)
        # The stream memory operations run on the autograd thread too, which may have no current CUDA context.
        self.context, self.per_thread = _current_context(), threading.local()
        self.num_plans = 0
        self.push_epoch = 0
        self.plan_epochs: dict[int, int] = {}
        self.grad_epochs = [0, 0]
        # The gradient epoch in which this rank last wrote each of its gradient slots, per part: its owner then frees
        # it at that epoch (a slot unused in between keeps an older free flag).
        self.slot_grad_epochs = [[0] * config.max_foreign for _ in range(2)]
        self.peer_views: dict[int, list[Tensor]] = {}
        self.pushing = False

    def plan(self, topk_idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The virtual expert of every route, the ``[ranks, max_foreign]`` foreign table and a host id of the plan."""
        from deep_gemm.llep import plan_routes

        plan = plan_routes(topk_idx, self.num_experts, self.group, self.options, self.exchange)
        self.num_plans += 1
        return plan.vids.long(), plan.foreign, torch.tensor([self.num_plans], dtype=torch.int64)

    def _word(self, rank: int, kind: int, row: int, slot: int) -> int:
        """The address of flag ``[kind, row, slot]`` in ``rank``'s flags."""
        return self.flag_ptrs[rank] + 4 * ((kind * self.ranks + row) * self.max_foreign + slot)

    def _memops(self, stream: torch.cuda.Stream, ops: list[tuple[int, int, bool]]) -> None:
        """Waits (for ``value`` or more) and writes of 32-bit flags ``(address, value, wait)``, in order on ``stream``."""
        if not ops:
            return
        if not getattr(self.per_thread, "context_bound", False):
            if _current_context() != self.context:
                _check(_driver().ctx_set_current(self.context), "cuCtxSetCurrent")
            self.per_thread.context_bound = True
        array = (_MemOp * len(ops))()
        for op, (address, value, wait) in zip(array, ops):
            op.operation = _WAIT_VALUE_32 if wait else _WRITE_VALUE_32
            op.address, op.value, op.flags = address, value, _WAIT_GEQ
        _check(_driver().batch_memop(stream.cuda_stream, len(ops), ctypes.addressof(array), 0), "cuStreamBatchMemOp")

    def _owner(self, expert: int) -> int:
        return expert // self.experts_per_rank

    def _peer_slots(self, helper: int) -> list[Tensor]:
        """Views of ``helper``'s foreign weight slots, one per weight."""
        if helper not in self.peer_views:
            self.peer_views[helper] = [
                part.handle.get_buffer(helper, tuple(part.buffer.shape), part.buffer.dtype)
                for part in self.slots.weights
            ]
        return self.peer_views[helper]

    def start_push(self, foreign_host: Tensor, plan_id: int, w1: Tensor, w2: Tensor) -> None:
        """Copy this plan's spilled experts into their helpers' slots, unless the slots already hold the plan: free
        this rank's slots that the plan rewrites (after its earlier reads, in stream order), then, on the push stream,
        each owner copies into each freed slot and marks it ready."""
        if self.slots.plan_id == plan_id:
            return
        self.push_epoch += 1
        epoch, rank, table = self.push_epoch, self.rank, foreign_host.tolist()
        compute, stream = torch.cuda.current_stream(), self.slots.push_stream
        self._memops(
            compute,
            [(self._word(self._owner(e), _FREE, rank, f), epoch, False) for f, e in enumerate(table[rank]) if e >= 0],
        )
        stream.wait_stream(compute)
        with torch.cuda.stream(stream):
            for helper, row in enumerate(table):
                for slot, expert in enumerate(row):
                    if expert < 0 or self._owner(expert) != rank:
                        continue
                    self._memops(stream, [(self._word(rank, _FREE, helper, slot), epoch, True)])
                    for w, peer in zip((w1, w2), self._peer_slots(helper)):
                        peer[slot].copy_(w[expert % self.experts_per_rank])
                    self._memops(stream, [(self._word(helper, _READY, 0, slot), epoch, False)])
        self.slots.plan_id = plan_id
        self.plan_epochs = {plan_id: epoch}
        # The push stream reads w1 and w2: `join_push` orders their release after it.
        self.pushing = True

    def join_push(self) -> None:
        if self.pushing:
            torch.cuda.current_stream().wait_stream(self.slots.push_stream)
            self.pushing = False

    def foreign_weights(
        self, foreign: Tensor, foreign_host: Tensor, plan_id: int, w1: Tensor, w2: Tensor
    ) -> tuple[Tensor, Tensor]:
        """This rank's foreign experts' weights, once the slots it computes are ready: pushed now, with barriers, if
        the slots hold another plan's, as a backward without a forward recompute finds them."""
        if self.slots.plan_id != plan_id:
            self.join_push()
            self.slots.push(foreign, [w1, w2])
            self.slots.plan_id, self.plan_epochs = plan_id, {}
        elif plan_id in self.plan_epochs:
            self._memops(
                torch.cuda.current_stream(),
                [
                    (self._word(self.rank, _READY, 0, f), self.plan_epochs[plan_id], True)
                    for f, e in enumerate(foreign_host[self.rank].tolist())
                    if e >= 0
                ],
            )
        return self.slots.weights[0].buffer, self.slots.weights[1].buffer

    def write_foreign_grad(self, part: int, foreign_host: Tensor, write) -> None:
        """As a helper: ``write`` this rank's foreign experts' fp32 partials into its gradient slots once their owners
        have read the previous ones, then tell the owners they are ready."""
        self.grad_epochs[part] += 1
        epoch, rank, compute = self.grad_epochs[part], self.rank, torch.cuda.current_stream()
        held = [(f, e) for f, e in enumerate(foreign_host[rank].tolist()) if e >= 0]
        if not held:
            return
        last = self.slot_grad_epochs[part]
        self._memops(compute, [(self._word(rank, _GRAD_FREE + part, 0, f), last[f], True) for f, _ in held])
        for f, _ in held:
            last[f] = epoch
        write(self.slots.grads[part].buffer)
        self._memops(
            compute, [(self._word(self._owner(e), _GRAD_READY + part, rank, f), epoch, False) for f, e in held]
        )

    def gather_grad(
        self, part: int, foreign: Tensor, foreign_host: Tensor, spill_slots: Tensor, grad: Tensor, spill: Tensor
    ) -> None:
        """As an owner: complete ``grad`` (``[experts_per_rank, ...]`` bf16) in place for this rank's split experts,
        the fp32 sum of the owner's partial (``spill[spill_slots[e]]``) and the helpers' partials in their slots,
        rounded once, after waiting for those helpers alone; then free their slots."""
        from deep_gemm.llep import gather_grads

        epoch, rank, compute = self.grad_epochs[part], self.rank, torch.cuda.current_stream()
        copies = [
            (h, f)
            for h, row in enumerate(foreign_host.tolist())
            for f, e in enumerate(row)
            if e >= 0 and self._owner(e) == rank
        ]
        if not copies:
            return
        self._memops(compute, [(self._word(rank, _GRAD_READY + part, h, f), epoch, True) for h, f in copies])
        grads = self.slots.grads[part]
        gather_grads(
            foreign, rank, self.experts_per_rank, spill_slots, [grad], [spill], [grads.peer_table], [grads.slot_stride]
        )
        self._memops(compute, [(self._word(h, _GRAD_FREE + part, 0, f), epoch, False) for h, f in copies])


_STATES: dict[int, LLEPState] = {}


@torch.library.custom_op("prime_rl_moe::llep_plan", mutates_args=())
def llep_plan(topk_idx: Tensor, state_key: int) -> tuple[Tensor, Tensor, Tensor]:
    """`LLEPState.plan`, an op of its own, which activation checkpointing always saves."""
    return _STATES[state_key].plan(topk_idx)


@llep_plan.register_fake
def _(topk_idx, state_key):
    state = _STATES[state_key]
    return (
        torch.empty_like(topk_idx, dtype=torch.int64),
        topk_idx.new_empty((state.ranks, state.max_foreign), dtype=torch.int32),
        torch.empty(1, dtype=torch.int64),
    )


@torch.library.custom_op("prime_rl_moe::llep_start_push", mutates_args=())
def llep_start_push(
    foreign: Tensor, foreign_host: Tensor, plan_id: Tensor, w1: Tensor, w2: Tensor, state_key: int
) -> Tensor:
    """Start the owners' pushes of this plan's spilled experts, unless the plan moves none or the slots already hold
    it; returns the foreign table for the expert ops, which then run after it. ``down`` joins the push before ``w1``
    and ``w2`` are released."""
    if bool((foreign_host >= 0).any()):
        _STATES[state_key].start_push(foreign_host, int(plan_id), w1, w2)
    return foreign.clone()


@llep_start_push.register_fake
def _(foreign, foreign_host, plan_id, w1, w2, state_key):
    return torch.empty_like(foreign)


# ---------------------------------------------------------------------------------------------------------- compute


@dataclass(frozen=True)
class _Split:
    """This rank's packed rows and experts under a plan, from host values: ``cu`` the cumulative rows over the local
    virtual experts, ``spill`` the spill slot of every native expert (-1: not split), and ``moves``, whether the plan
    places any expert on a helper (the same on every rank, which then all skip the pushes, flags and gathers)."""

    cu: list[int]
    spill: list[int]
    num_native: int
    moves: bool

    @property
    def native_rows(self) -> int:
        return self.cu[self.num_native]

    @property
    def foreign_rows(self) -> int:
        return self.cu[-1] - self.native_rows

    def unsplit_runs(self) -> list[tuple[int, int]]:
        """Maximal runs ``[a, b)`` of native experts that are not split."""
        runs, start = [], None
        for e in range(self.num_native + 1):
            whole = e < self.num_native and self.spill[e] < 0
            if whole and start is None:
                start = e
            elif not whole and start is not None:
                runs.append((start, e))
                start = None
        return runs


def _aligned(t: Tensor) -> Tensor:
    """``t``, copied when a slice leaves its data off quack's 16-byte alignment."""
    return t if t.data_ptr() % 16 == 0 else t.clone()


@dataclass(frozen=True)
class _Rows:
    """`LLEPBf16Compute`'s ``rows``: the packed grouped rows (`GatheredRoutes`), their count per local virtual expert
    on the host, and the plan's foreign table on the GPU and on the host and its id."""

    slots: Tensor
    token_of_row: Tensor
    slot_of_row: Tensor
    cu_seqlens: Tensor
    host_rows: Tensor
    foreign: Tensor
    foreign_host: Tensor
    plan_id: Tensor


class LLEPBf16Compute(GatheredBf16Compute):
    """`GatheredBf16Compute` over LLEP's virtual experts (see the module docstring): every grouped GEMM runs on the
    native and on the foreign weights, and the weight gradients of split experts are summed by their owners. The up
    and down weights each carry the other as a second operand, which a push copies with them."""

    needs_host_rows = True

    def __init__(self, state: LLEPState) -> None:
        super().__init__()
        self.state = state
        self.state_key = id(state)
        _STATES[self.state_key] = state

    def validate(self, experts) -> None:
        super().validate(experts)
        state = self.state
        shapes = (tuple(experts.gate_up_proj.shape[1:]), tuple(experts.down_proj.shape[1:]))
        if shapes != tuple(tuple(slots.buffer.shape[1:]) for slots in state.slots.weights):
            raise ValueError("model.moe.dispatch.llep needs every MoE layer's experts to have one shape.")
        if experts.num_experts != state.num_experts:
            raise ValueError("model.moe.dispatch.llep needs every MoE layer to have the same number of experts.")

    def weights(self, experts) -> tuple[ExpertWeight, ExpertWeight]:
        w1, w2 = to_local(experts.gate_up_proj), to_local(experts.down_proj)
        w1b, w2b = w1.bfloat16().contiguous(), w2.bfloat16().contiguous()
        return ExpertWeight.of(w1, [w1b, w2b]), ExpertWeight.of(w2, [w2b, w1b])

    def layout(self, routes: GatheredRoutes, host_rows_per_expert: Tensor | None) -> list[Tensor]:
        # `LLEPTokenDispatcher` appends the plan's foreign table, on the GPU and on the host, and its id.
        return [*super().layout(routes, None), host_rows_per_expert]

    def up_fake(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        return super().up_fake(received, w_up[:1], rows)

    def _split(self, rows: _Rows) -> _Split:
        state, n = self.state, self.state.experts_per_rank
        cu = [0]
        for count in rows.host_rows.tolist():
            cu.append(cu[-1] + count)
        flat = rows.foreign_host.reshape(-1).tolist()
        # This rank's experts with copies on helpers, in expert order; each gets an fp32 spill slot, so that no split
        # expert's own partial is rounded before the sum.
        split = sorted({e - state.rank * n for e in flat if e >= 0 and state._owner(e) == state.rank})
        spill = [-1] * n
        for slot, e in enumerate(split):
            spill[e] = slot
        return _Split(cu, spill, n, any(e >= 0 for e in flat))

    def _foreign(self, split: _Split, rows: _Rows, w1: Tensor, w2: Tensor) -> tuple[Tensor | None, Tensor | None]:
        if not split.moves:
            return None, None
        return self.state.foreign_weights(rows.foreign, rows.foreign_host, int(rows.plan_id), w1, w2)

    @staticmethod
    def _launches(split: _Split, cu_seqlens: Tensor, native: Tensor, foreign: Tensor | None):
        """The native and the foreign launch: (rows, local cu_seqlens, weights) of each, skipping one without rows."""
        n = split.num_native
        launches_ = [(slice(0, split.native_rows), cu_seqlens[: n + 1], native, split.native_rows)]
        if split.moves:
            foreign_rows = slice(split.native_rows, split.cu[-1])
            launches_.append((foreign_rows, cu_seqlens[n:] - split.native_rows, foreign, split.foreign_rows))
        return [(rows, cu, w) for rows, cu, w, count in launches_ if count > 0]

    def up(self, received: list[Tensor], w_up: list[Tensor], rows: list[Tensor]) -> list[Tensor]:
        from quack.gemm_interface import gemm_act

        (tokens,), (w1, w2), r = received, w_up, _Rows(*rows)
        split = self._split(r)
        launch = launches()["gate_up"]
        preact = tokens.new_empty((r.token_of_row.shape[0], w1.shape[1]))
        act = tokens.new_empty((r.token_of_row.shape[0], w1.shape[1] // 2))
        # Wait for the pushes before the native GEMM: they started before the dispatch and have landed by now, and a
        # wait after it would hold every helper's foreign GEMM until the slowest rank's native GEMM ends.
        w1f = self._foreign(split, r, w1, w2)[0]
        for row_range, cu, w in self._launches(split, r.cu_seqlens, w1, w1f):
            gemm_act(
                tokens,
                w.mT,
                activation=_activation(self.swiglu_limit),
                preact_out=preact[row_range],
                postact_out=act[row_range],
                cu_seqlens_m=cu,
                A_idx=_aligned(r.token_of_row[row_range]),
                concat_layout=("B",),
                tuned=False,
                config=launch.config,
                dynamic_scheduler=launch.dynamic,
            )
        return [preact, act]

    def down(self, hidden, w_down, scores, rows, out, own) -> None:
        (_preact, act), (w2, w1), r = hidden, w_down, _Rows(*rows)
        split = self._split(r)
        w2f = self._foreign(split, r, w1, w2)[1]
        y = act.new_empty((act.shape[0], w2.shape[1]))
        for row_range, cu, w in self._launches(split, r.cu_seqlens, w2, w2f):
            _gemm(act[row_range], w.mT, y[row_range], launches()["down"], cu_seqlens_m=cu)
        write_sum(y, r.slots, out, own, scores)
        # The owners' pushes have long landed: order the release of the weights they read after them.
        self.state.join_push()

    def down_backward(self, grad_out, hidden, w_down, scores, rows):
        from quack.gemm_interface import gemm_dact

        (grad_out,), (preact,), (w2, w1), r = grad_out, hidden, w_down, _Rows(*rows)
        split = self._split(r)
        w2f = self._foreign(split, r, w1, w2)[1]
        launch = launches()["down_dgrad"]
        row_scores = scores.reshape(-1)[r.slot_of_row].float()
        grad_preact = preact.new_empty(preact.shape)
        scaled_act = preact.new_empty((preact.shape[0], preact.shape[1] // 2))
        dots = []
        for row_range, cu, w in self._launches(split, r.cu_seqlens, w2, w2f):
            _, _, row_dots = gemm_dact(
                grad_out,
                w,
                PreAct=preact[row_range],
                activation=_activation(self.swiglu_limit),
                dx_out=grad_preact[row_range],
                postact_out=scaled_act[row_range],
                colvec_scale=_aligned(row_scores[row_range]),
                colvec_reduce=True,
                cu_seqlens_m=cu,
                A_idx=_aligned(r.token_of_row[row_range]),
                tuned=False,
                config=launch.config,
                dynamic_scheduler=launch.dynamic,
            )
            dots.append(row_dots)
        grad_scores = torch.zeros(scores.numel(), dtype=torch.float32, device=scores.device)
        if dots:
            grad_scores[r.slot_of_row] = torch.cat(dots)
        grad_w2 = self._split_wgrad("down", 1, grad_out, scaled_act, w2, r, split)
        return grad_preact, grad_w2, grad_scores.view(scores.shape).to(scores.dtype)

    def up_backward_input(self, grad_hidden, received, w_up, rows, out, own) -> None:
        (w1, w2), r = w_up, _Rows(*rows)
        split = self._split(r)
        w1f = self._foreign(split, r, w1, w2)[0]
        grad_rows = grad_hidden.new_empty((grad_hidden.shape[0], w1.shape[2]))
        for row_range, cu, w in self._launches(split, r.cu_seqlens, w1, w1f):
            _gemm(
                grad_hidden[row_range],
                w,
                grad_rows[row_range],
                launches()["gate_up_dgrad"],
                cu_seqlens_m=cu,
                concat_layout=("B",),
            )
        write_sum(grad_rows, r.slots, out, own)

    def up_backward_weight(self, grad_hidden, received, w_up, rows) -> Tensor:
        r = _Rows(*rows)
        return self._split_wgrad("gate_up", 0, received[0], grad_hidden, w_up[0], r, self._split(r))

    @staticmethod
    def _wgrad(kind: str, left: Tensor, right: Tensor, token_of_row: Tensor, cu: Tensor, out: Tensor,
               first_row: int, rows: int) -> None:  # fmt: skip
        """One weight-gradient launch over the packed rows ``[first_row, first_row + rows)`` into ``out``: gate_up's
        ``grad_preact^T x`` (``left`` the received tokens, ``right`` grad_preact) or down's ``grad_out^T (s A)``
        (``left`` the combine's gradient, ``right`` s A), ``left`` gathered by row."""
        if rows == 0:
            out.zero_()
            return
        window = slice(first_row, first_row + rows)
        if kind == "gate_up":
            target, name, extra = out.mT, "gate_up_wgrad", {"concat_layout": ("out",)}
        else:
            target, name, extra = out, "down_wgrad", {}
        _gemm(
            left.t(),
            right[window],
            target,
            launches()[name],
            cu_seqlens_k=cu - first_row,
            A_idx=_aligned(token_of_row[window]),
            **extra,
        )

    def _split_wgrad(
        self, kind: str, part: int, left: Tensor, right: Tensor, w: Tensor, r: _Rows, split: _Split
    ) -> Tensor:
        """A weight gradient under LLEP: the unsplit native experts in bf16 as the plain path computes them, the split
        native experts' own partials and this rank's foreign experts' partials in fp32, then the owner's single
        rounding of each split expert's sum."""
        grad, cu, n = torch.empty_like(w), split.cu, split.num_native
        if not split.moves:
            self._wgrad(kind, left, right, r.token_of_row, r.cu_seqlens[: n + 1], grad, 0, cu[n])
            return grad
        for a, b in split.unsplit_runs():
            self._wgrad(kind, left, right, r.token_of_row, r.cu_seqlens[a : b + 1], grad[a:b], cu[a], cu[b] - cu[a])
        spill = torch.empty(
            (max(1, sum(slot >= 0 for slot in split.spill)), *w.shape[1:]), dtype=torch.float32, device=w.device
        )
        for e, slot in enumerate(split.spill):
            if slot >= 0:
                self._wgrad(
                    kind, left, right, r.token_of_row, r.cu_seqlens[e : e + 2], spill[slot : slot + 1], cu[e],
                    cu[e + 1] - cu[e],
                )  # fmt: skip
        state = self.state
        # As a helper first, then as an owner: a rank that is both never waits for a partial it has yet to write.
        state.write_foreign_grad(
            part,
            r.foreign_host,
            lambda out: self._wgrad(
                kind, left, right, r.token_of_row, r.cu_seqlens[n:], out, cu[n], split.foreign_rows
            ),
        )
        spill_slots = torch.tensor(split.spill, dtype=torch.int32, device=w.device)
        state.gather_grad(part, r.foreign, r.foreign_host, spill_slots, grad, spill)
        return grad


# ------------------------------------------------------------------------------------------------------- dispatcher


@dataclass(frozen=True)
class LLEPPlan(GatheredPlan):
    """`GatheredPlan` of the virtual experts' routes, with the virtual expert of every route, the plan's foreign
    table, its host copy on its way (`host_copy_start`) and its id."""

    vids: Tensor
    foreign: Tensor
    foreign_host: Tensor
    plan_id: Tensor


class LLEPTokenDispatcher(GatheredTokenDispatcher):
    """`GatheredTokenDispatcher` over LLEP's virtual experts (see the module docstring): it plans the routes, starts
    the owners' weight pushes and dispatches every route to the rank that computes it."""

    compute: LLEPBf16Compute

    def __init__(self, num_experts: int, top_k: int, group, transport, compute: LLEPBf16Compute) -> None:
        state = compute.state
        super().__init__(state.ranks * (state.experts_per_rank + state.max_foreign), top_k, group, transport, compute)

    def plan(self, selected_experts_indices: Tensor) -> LLEPPlan:
        vids, foreign, plan_id = llep_plan(selected_experts_indices, self.compute.state_key)
        plan = super().plan(vids)
        return LLEPPlan(
            plan.home_rows, plan.travelling_routes, plan.received, plan.rows_per_expert, plan.host,
            vids=vids, foreign=foreign, foreign_host=host_copy_start(foreign), plan_id=plan_id,
        )  # fmt: skip

    def dispatch_experts(
        self, x: Tensor, top_scores: Tensor, plan: GatheredPlan, w_up: ExpertWeight, w_down: ExpertWeight
    ) -> tuple[StartedDispatch, list[Tensor]]:
        assert isinstance(plan, LLEPPlan)
        foreign_host = host_copy_wait(plan.foreign_host)
        # Before the dispatch, so that the pushes land while it travels; the expert ops take the push's output, so
        # that they run after it.
        foreign = llep_start_push(
            plan.foreign, foreign_host, plan.plan_id, w_up.operands[0], w_down.operands[0], self.compute.state_key
        )
        started, rows = super().dispatch_experts(x, top_scores, plan, w_up, w_down)
        return started, [*rows, foreign, foreign_host, plan.plan_id]
