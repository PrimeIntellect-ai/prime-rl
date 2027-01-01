# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher, TokenDispatcher
from prime_rl.trainer.models.fusions import fuse_gate_up_projections
from prime_rl.trainer.models.kernels.router_topk import router_topk
from prime_rl.trainer.models.layers.activations import Activation, ActivationDispatch, ActivationType
from prime_rl.trainer.models.layers.expert_compute import (
    BF16ExpertCompute,
    ExpertCompute,
    FusedDispatchExpertCompute,
)
from prime_rl.trainer.models.layers.fp32_linear import FP32Linear
from prime_rl.trainer.models.layers.mlp import ExpertType, FeedForward
from prime_rl.trainer.models.layers.moe_balancing import (
    AuxLossInjection,
    bf16_order_keys,
    histogram_grid,
    load_error_injection,
    record_quantile_counts,
    record_quantile_histogram,
    record_quantile_histogram_fused,
    record_seq_balance_stats,
    sequence_balance,
)
from prime_rl.trainer.models.layers.norms import Norm
from prime_rl.utils.cp import CPContext

ScoreFuncType = Literal["softmax", "sigmoid", "topk_softmax", "sqrtsoftplus"]


@torch.library.custom_op(
    "prime_rl::record_moe_routing_statistics",
    mutates_args=("tokens_per_expert", "routing_confidence_sum"),
)
def record_moe_routing_statistics(
    tokens_per_expert: torch.Tensor,
    routing_confidence_sum: torch.Tensor,
    token_counts: torch.Tensor,
    confidence: torch.Tensor,
) -> None:
    tokens_per_expert.add_(token_counts)
    routing_confidence_sum.add_(confidence)


@record_moe_routing_statistics.register_fake
def _record_moe_routing_statistics_fake(
    tokens_per_expert: torch.Tensor,
    routing_confidence_sum: torch.Tensor,
    token_counts: torch.Tensor,
    confidence: torch.Tensor,
) -> None:
    return None


@dataclass
class MoEArgs:
    num_experts: int = 8

    # experts
    expert_type: ExpertType = "gated"
    activation: ActivationType = "silu"

    # router
    score_func: ScoreFuncType = "sigmoid"
    route_norm: bool = False
    route_scale: float = 1.0
    score_before_experts: bool = True

    # token-choice
    top_k: int = 1
    load_balance_coeff: float | None = 1e-3

    def __post_init__(self) -> None:
        ActivationDispatch[self.activation]


class ExpertOutputRMSNorm(Norm):
    """Per-expert RMSNorm scale on grouped expert outputs, in its own module so FSDP and optimizers treat it as an
    FP32 norm rather than a BF16 expert matrix."""

    def __init__(self, num_experts: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_experts, dim, dtype=torch.float32))
        self.eps = eps

    def init_weights(self) -> None:
        nn.init.ones_(self.weight)


class GroupedExperts(nn.Module):
    supported_fusions = {"gate_up": fuse_gate_up_projections}

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int,
        *,
        expert_type: ExpertType = "gated",
        activation: ActivationType | Activation = "silu",
        bias: bool = False,
        output_norm: bool = False,
        output_norm_eps: float = 1e-6,
        compute: ExpertCompute | FusedDispatchExpertCompute | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.gate_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, dim)) if expert_type == "gated" else None
        self.up_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        self.register_parameter("gate_up_proj", None)
        self.down_proj = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.gate_proj_bias = (
            nn.Parameter(torch.empty(num_experts, hidden_dim)) if bias and self.gate_proj is not None else None
        )
        self.up_proj_bias = nn.Parameter(torch.empty(num_experts, hidden_dim)) if bias else None
        self.down_proj_bias = nn.Parameter(torch.empty(num_experts, dim)) if bias else None
        self.output_norm = ExpertOutputRMSNorm(num_experts, dim, output_norm_eps) if output_norm else None

        self.activation = ActivationDispatch[activation] if isinstance(activation, str) else activation
        if expert_type == "non_gated":
            self.supported_fusions = {}
        self.set_compute(compute or BF16ExpertCompute())

    def set_compute(self, compute: ExpertCompute | FusedDispatchExpertCompute) -> None:
        compute.validate(self)
        self.compute = compute

    @property
    def token_group_alignment(self) -> int:
        return self.compute.token_group_alignment

    def forward(self, x: torch.Tensor, *routing: torch.Tensor) -> torch.Tensor:
        """``routing`` is ``num_tokens_per_expert`` for dispatched tokens grouped by expert, optionally followed by the
        same counts on the host, or ``top_scores, selected_experts_indices`` for undispatched tokens when the compute
        fuses dispatch."""
        return self.compute(self, x, *routing)

    def init_weights(self, init_std: float):
        with torch.no_grad():
            for weight in (self.gate_proj, self.up_proj, self.gate_up_proj, self.down_proj):
                if weight is not None:
                    # PyTorch's rejection-sampling trunc_normal_ evaluates mask.any(), which redistributes a 2D-sharded
                    # DTensor to Replicate and allocates the full unsharded bool mask on every rank.
                    weight.normal_(0.0, init_std).clamp_(-2.0, 2.0)
        for bias in (self.gate_proj_bias, self.up_proj_bias, self.down_proj_bias):
            if bias is not None:
                nn.init.zeros_(bias)
        if self.output_norm is not None:
            self.output_norm.init_weights()


class TokenChoiceTopKRouter(nn.Module):
    """Route each token to its top-k experts.

    Args:
        dim (int): Dimension of input tokens.
        num_experts (int): Number of experts in each moe layer.
        top_k (int): Number of experts each token will be routed to in token-choice routing.
        score_func (ScoreFuncType): Score transform. ``topk_softmax`` selects experts from the logits
            and normalizes only the selected logits. ``sqrtsoftplus`` is DeepSeek V4's ``sqrt(softplus(.))``.
        route_norm (bool): Whether to normalize the routing scores when using sigmoid.
        route_scale (float): Scaling factor applied to the routing scores.
        gate_bias (bool): Whether the gate has a trainable logit bias.
        selection_bias (bool): Whether to keep a persistent selection-only bias. The bias affects
            expert selection but not routing weights.
        topk_sorted (bool): Whether selected experts are returned in descending score order.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        score_func: ScoreFuncType,
        route_norm: bool,
        route_scale: float,
        *,
        gate_bias: bool = False,
        selection_bias: bool = False,
        topk_sorted: bool = True,
    ):
        super().__init__()
        self.gate = FP32Linear(dim, num_experts, bias=gate_bias)
        self.register_buffer(
            "selection_bias",
            torch.zeros(num_experts, dtype=torch.float32) if selection_bias else None,
        )
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.route_norm = route_norm
        self.route_scale = route_scale
        self.topk_sorted = topk_sorted
        self.force_balanced = False
        self.cp_context = CPContext()
        # Load-balancing hooks configured by `MoEBalancer` before compilation.
        self.balancing = False
        self.quantile_mode: Literal["none", "histogram", "exact"] = "none"
        self.fast_kernels = False
        self.seq_rows = 1
        self.seq_aux_coeff = 0.0
        self.lei_coeff = 0.0
        self.lei_bound = 1.0

    def forward(
        self,
        x: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x (torch.Tensor): Input tensor with shape ``(bs*slen, dim)``.
            routed_experts (torch.Tensor | None, optional): Optional tensor with shape ``(bs * slen, top_k)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - top_scores (torch.Tensor):
                    Routing scores for selected experts with shape ``(bs*slen, top_k)``.
                - selected_experts_indices (torch.Tensor):
                    Expert indices selected for each token with shape ``(bs*slen, top_k)``.
                - num_tokens_per_expert (torch.Tensor):
                    Number of tokens assigned to each expert with shape ``(num_experts,)``.
                - routing_confidence_sum (torch.Tensor):
                    Sum over tokens of the selected-expert probability mass before route normalization/scaling.
        """
        # scores shape (bs*slen, num_experts)
        assert routed_experts is None or routed_experts.shape[-1] == self.top_k, (
            f"routed_experts shape: {routed_experts.shape}, top_k: {self.top_k}"
        )
        logits = self.gate(x)

        if self.score_func == "sigmoid":
            scores = torch.sigmoid(logits)
        elif self.score_func == "softmax":
            scores = F.softmax(logits, dim=1)
        elif self.score_func == "topk_softmax":
            scores = logits
        elif self.score_func == "sqrtsoftplus":
            scores = F.softplus(logits).sqrt()
        else:
            raise NotImplementedError(f"Unknown score function {self.score_func}")

        # top scores shape (bs*slen, top_k)
        # NOTE: selection biases are only used for routing. The gating value
        #       top_scores is still derived from the original scores/logits.
        recording = self.balancing and torch.is_grad_enabled() and routed_experts is None and not self.force_balanced

        if routed_experts is not None:
            top_scores = scores.gather(dim=1, index=routed_experts)
            selected_experts_indices = routed_experts
        elif self.force_balanced:
            num_tokens = scores.shape[0]
            arange = torch.arange(num_tokens * self.top_k, device=scores.device)
            selected_experts_indices = (arange % self.num_experts).view(num_tokens, self.top_k)
            top_scores = scores.gather(dim=1, index=selected_experts_indices)
        elif recording and self.quantile_mode != "none":
            selection_scores = scores + self.selection_bias
            top_biased, top_indices = router_topk(selection_scores.detach(), self.top_k + 1, self.fast_kernels)
            selected_experts_indices = top_indices[:, : self.top_k].contiguous()
            with torch.no_grad():
                required = top_biased[:, -1:] - scores.detach()
                if self.quantile_mode == "exact":
                    record_quantile_counts(self.quantile_counts, bf16_order_keys(required))
                else:
                    record = record_quantile_histogram_fused if self.fast_kernels else record_quantile_histogram
                    record(self.quantile_hist, histogram_grid(self.selection_bias), required)
            top_scores = scores.gather(dim=1, index=selected_experts_indices)
        else:
            selection_scores = scores
            if self.selection_bias is not None:
                selection_scores = selection_scores + self.selection_bias
            if self.balancing:
                _, selected_experts_indices = router_topk(selection_scores.detach(), self.top_k, self.fast_kernels)
            else:
                _, selected_experts_indices = torch.topk(
                    selection_scores,
                    k=self.top_k,
                    dim=1,
                    sorted=self.topk_sorted,
                )
            top_scores = scores.gather(dim=1, index=selected_experts_indices)

        if self.score_func == "topk_softmax":
            top_scores = F.softmax(top_scores, dim=-1, dtype=top_scores.dtype)

        with torch.no_grad():
            if self.score_func in ("softmax", "topk_softmax"):
                routing_confidence_sum = top_scores.sum()
            else:
                selected_probability_mass = top_scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
                routing_confidence_sum = selected_probability_mass.sum()

        if self.route_norm:
            denominator = top_scores.sum(dim=-1, keepdim=True) + 1e-20
            top_scores = top_scores / denominator
        top_scores = top_scores * self.route_scale

        # group tokens together by expert indices from 0 to num_experts and pass that to experts forward
        num_tokens_per_expert = torch.histc(
            selected_experts_indices.reshape(-1).float(),
            bins=self.num_experts,
            min=0,
            max=self.num_experts,
        ).to(torch.int64)

        if recording and (self.seq_aux_coeff > 0 or self.lei_coeff > 0):
            aux_scores = F.softmax(logits, dim=1) if self.score_func == "topk_softmax" else scores
            aux_loss: torch.Tensor | None = None
            if self.seq_aux_coeff > 0:
                cp_group = self.cp_context.cp_group if self.cp_context.cp_enabled else None
                cp = self.cp_context.cp_world_size
                effective_rows = (
                    1
                    if (self.seq_rows == 1 or (cp_group is None and aux_scores.shape[0] % self.seq_rows != 0))
                    else self.seq_rows
                )
                unbiased_top = router_topk(aux_scores.detach(), self.top_k, self.fast_kernels)[1]
                balance = sequence_balance(aux_scores, unbiased_top, effective_rows, cp_group)
                # On the scale of a summed token loss: every one of a row's tokens carries the row's loss.
                aux_loss = self.seq_aux_coeff * balance.sum() * (aux_scores.shape[0] * cp / effective_rows)
                with torch.no_grad():
                    record_seq_balance_stats(
                        self.seq_balance_stats,
                        balance.detach().sum(),
                        balance.new_full((), effective_rows / cp),
                    )
            if self.lei_coeff > 0:
                lei = self.lei_coeff * load_error_injection(
                    aux_scores, num_tokens_per_expert, self.top_k, self.lei_bound
                )
                aux_loss = lei if aux_loss is None else aux_loss + lei
            if aux_loss is not None and top_scores.requires_grad:
                # The step's gradients are divided by its loss tokens, while the terms above count every token
                top_scores = AuxLossInjection.apply(top_scores, aux_loss * self.loss_token_share)

        return top_scores, selected_experts_indices, num_tokens_per_expert, routing_confidence_sum

    def init_weights(self, init_std: float):
        nn.init.trunc_normal_(self.gate.weight, mean=0.0, std=init_std)
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)


class MoE(nn.Module):
    """Token-choice MoE runtime composed from a router, grouped experts, and optional projections."""

    @classmethod
    def from_args(
        cls,
        args: MoEArgs,
        dim: int,
        hidden_dim: int,
        *,
        shared_expert: FeedForward | None,
    ) -> "MoE":
        experts = GroupedExperts(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=args.num_experts,
            expert_type=args.expert_type,
            activation=args.activation,
        )
        router = TokenChoiceTopKRouter(
            dim=dim,
            num_experts=args.num_experts,
            top_k=args.top_k,
            score_func=args.score_func,
            route_norm=args.route_norm,
            route_scale=args.route_scale,
            selection_bias=args.load_balance_coeff is not None,
        )
        return cls(
            router=router,
            experts=experts,
            shared_expert=shared_expert,
            score_before_experts=args.score_before_experts,
            load_balance_coeff=args.load_balance_coeff,
        )

    def __init__(
        self,
        *,
        router: TokenChoiceTopKRouter,
        experts: GroupedExperts,
        shared_expert: FeedForward | None,
        score_before_experts: bool,
        load_balance_coeff: float | None,
    ) -> None:
        super().__init__()
        self.router = router
        self.experts = experts
        self.shared_expert = shared_expert
        self.score_before_experts = score_before_experts

        self.token_dispatcher: TokenDispatcher = LocalTokenDispatcher(
            num_experts=experts.num_experts,
            top_k=router.top_k,
            token_group_alignment=experts.token_group_alignment,
        )
        # define fields for auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664)
        # NOTE: tokens_per_expert is accumulated in the model forward pass.
        #       router.selection_bias is updated outside the model in an optimizer step pre hook
        #       to work with gradient accumulation.
        self.load_balance_coeff = load_balance_coeff
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
        # tokens_per_expert tracks expert usage for selection-bias updates and metrics.
        self.register_buffer(
            "tokens_per_expert",
            torch.zeros(experts.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("routing_confidence_sum", torch.tensor(0.0, dtype=torch.float32), persistent=False)

    def set_token_dispatcher(self, token_dispatcher: TokenDispatcher) -> None:
        self.token_dispatcher = token_dispatcher

    def prepare_expert_input(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def prepare_expert_output(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward(
        self,
        x: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor with shape ``(bs, slen, dim)``.
            routed_experts (torch.Tensor | None, optional): Optional tensor with shape ``(bs, slen, top_k)``.

        Returns:
            out (torch.Tensor): Output tensor with shape ``(bs, slen, dim)``.
        """
        bs, slen, dim = x.shape
        x = x.view(-1, dim)

        if routed_experts is not None:
            _, _, top_k = routed_experts.shape
            routed_experts = routed_experts.reshape(
                -1, top_k
            )  # we have to reshape here because the original is non-contiguous

        # top_scores and selected_experts_indices shape (bs*slen*top_k,)
        # num_tokens_per_expert shape (num_experts,)
        (
            top_scores,
            selected_experts_indices,
            num_tokens_per_expert,
            routing_confidence_sum,
        ) = self.router(x, routed_experts=routed_experts)

        # Accumulate expert usage for selection-bias updates and metrics.
        with torch.no_grad():
            record_moe_routing_statistics(
                self.tokens_per_expert,
                self.routing_confidence_sum,
                num_tokens_per_expert,
                routing_confidence_sum,
            )

        plan = self.token_dispatcher.plan(selected_experts_indices)
        expert_input = self.prepare_expert_input(x)
        shared_output = None
        if getattr(self.token_dispatcher, "overlaps_shared_expert", False):
            # The dispatch queues the shared expert while the combine's rows travel.
            between = None if self.shared_expert is None else lambda: self.shared_expert(x)
            routed_output, shared_output = self.token_dispatcher.run(
                expert_input,
                top_scores,
                selected_experts_indices,
                self.experts,
                score_before_experts=self.score_before_experts,
                plan=plan,
                between=between,
            )
        else:
            if plan is not None and self.shared_expert is not None:
                # Queued while the dispatch's counts travel to the host: the GPU has it to run when the host resumes.
                shared_output = self.shared_expert(x)
            routed_output = self.token_dispatcher.run(
                expert_input,
                top_scores,
                selected_experts_indices,
                self.experts,
                score_before_experts=self.score_before_experts,
                plan=plan,
            )

        if self.shared_expert is not None and shared_output is None:
            shared_output = self.shared_expert(x)

        routed_output = self.prepare_expert_output(routed_output)

        if shared_output is not None:
            routed_output = routed_output + shared_output

        return routed_output.reshape(bs, slen, dim)

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device,
    ):
        self.experts.init_weights(init_std)
        self.router.init_weights(init_std)
        if self.shared_expert is not None:
            self.shared_expert.init_weights(init_std)

        with torch.device(buffer_device):
            self.tokens_per_expert = torch.zeros(self.experts.num_experts, dtype=torch.float32)
            self.routing_confidence_sum = torch.tensor(0.0, dtype=torch.float32)
            if self.router.selection_bias is not None:
                self.router.selection_bias = torch.zeros(self.experts.num_experts, dtype=torch.float32)
