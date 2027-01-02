import math

import torch
import torch.nn.functional as F
from torch import nn

from prime_rl.trainer.models.layers import fla_ops
from prime_rl.trainer.models.layers.attn import delta_rule_flops
from prime_rl.trainer.models.nemotron_h.mamba import GatedRMSNorm
from prime_rl.utils.cp import CPContext


class GatedDeltaProductDecay(nn.Module):
    """The decay parameters, which vLLM holds and computes in FP32."""

    def __init__(self, num_heads: int) -> None:
        super().__init__()
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(torch.empty(num_heads))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # Mamba-2's init: dt is log-uniform in [1e-3, 0.1] and dt_bias is its inverse softplus.
        self.A_log.uniform_(1, 16).log_()
        dt = torch.empty_like(self.dt_bias, dtype=torch.float32)
        dt.uniform_(math.log(1e-3), math.log(0.1)).exp_().clamp_(min=1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def log_decay(self, logits: torch.Tensor) -> torch.Tensor:
        return -self.A_log.float().exp() * F.softplus(logits.float() + self.dt_bias.float())


class GatedDeltaProduct(nn.Module):
    """Gated DeltaProduct linear attention: a gated delta rule that takes `num_householder` steps per token.

    The recurrence is the gated delta rule over `num_householder` rows per token: the token's first row decays the
    state, every row updates it with its own key, value and beta, and the last row reads it with the token's query.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        key_head_dim: int,
        value_head_dim: int,
        num_householder: int,
        conv_kernel_size: int,
        norm_eps: float,
        log_decay_limit: float | None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_head_dim = key_head_dim
        self.value_head_dim = value_head_dim
        self.num_householder = num_householder
        self.log_decay_limit = log_decay_limit
        self.key_dim = num_heads * key_head_dim
        self.value_dim = num_heads * value_head_dim
        self.conv_dim = num_householder * self.value_dim + (num_householder + 1) * self.key_dim

        projection_size = self.value_dim + self.conv_dim + (num_householder + 1) * num_heads
        self.in_proj = nn.Linear(hidden_size, projection_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.decay = GatedDeltaProductDecay(num_heads)
        self.norm = GatedRMSNorm(self.value_dim, group_size=value_head_dim, eps=norm_eps)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        self.cp_context = CPContext()

    def muon_head_partitions(self) -> dict[nn.Parameter, None]:
        # Linear attention is not split by head (like Qwen3.5's gated delta net)
        return {p: None for p in self.parameters()}

    def attention_flops(self, seq_len: int) -> int:
        return delta_rule_flops(
            num_heads=self.num_heads,
            key_head_dim=self.key_head_dim,
            v_head_dim=self.value_head_dim,
            seq_len=seq_len * self.num_householder,
        )

    def forward(
        self, hidden_states: torch.Tensor, fla_varlen: fla_ops.FlaVarlen, step_varlen: fla_ops.FlaVarlen
    ) -> torch.Tensor:
        """`fla_varlen` holds the documents in tokens, `step_varlen` in delta-rule steps (`num_householder` a token)."""
        batch_size, sequence_length, _ = hidden_states.shape
        steps = self.num_householder
        output_gate, mixed_vkq, beta, decay_logits = self.in_proj(hidden_states).split(
            [self.value_dim, self.conv_dim, steps * self.num_heads, self.num_heads], dim=-1
        )
        mixed_vkq = fla_ops.causal_conv1d(mixed_vkq, self.conv1d.weight.squeeze(1), "silu", fla_varlen, self.cp_context)
        value, key, query = mixed_vkq.split([steps * self.value_dim, steps * self.key_dim, self.key_dim], dim=-1)
        value = value.reshape(batch_size, sequence_length * steps, self.num_heads, self.value_head_dim)
        key = key.reshape(batch_size, sequence_length * steps, self.num_heads, self.key_head_dim)
        query = query.reshape(batch_size, sequence_length, self.num_heads, self.key_head_dim)
        query = query.repeat_interleave(steps, dim=1)
        beta = beta.float().sigmoid().reshape(batch_size, sequence_length * steps, self.num_heads)

        log_decay = self.decay.log_decay(decay_logits)
        if self.log_decay_limit is not None:
            log_decay = log_decay.clamp(min=-self.log_decay_limit)
        no_decay = torch.zeros_like(log_decay)
        log_decay = torch.stack([log_decay] + [no_decay] * (steps - 1), dim=2).flatten(1, 2)

        core_output = fla_ops.chunk_gated_delta_rule(query, key, value, log_decay, beta, step_varlen, self.cp_context)
        core_output = core_output.reshape(batch_size, sequence_length, steps, self.value_dim)[:, :, -1]
        return self.out_proj(self.norm(core_output, output_gate))


__all__ = ["GatedDeltaProduct", "GatedDeltaProductDecay"]
