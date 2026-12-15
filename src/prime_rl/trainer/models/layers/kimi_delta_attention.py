import math

import torch
from fla.modules import FusedRMSNormGated
from torch import nn

from prime_rl.trainer.models.layers import fla_ops
from prime_rl.trainer.models.layers.attn import delta_rule_flops
from prime_rl.utils.cp import CPContext


class KimiDeltaAttentionDecay(nn.Module):
    """The forget gate's decay parameters, which the checkpoint stores and vLLM computes in FP32."""

    def __init__(self, num_heads: int, projection_size: int, gate_lower_bound: float | None) -> None:
        super().__init__()
        self.gate_lower_bound = gate_lower_bound
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(torch.empty(projection_size))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # fla's KimiDeltaAttention init: A_log is zero for the lower-bounded (safe) gate and log-uniform in [1, 16]
        # otherwise. dt is log-uniform in [1e-3, 0.1] and dt_bias is its inverse softplus, computed in float32 and
        # rounded to the parameter's dtype once.
        if self.gate_lower_bound is None:
            self.A_log.copy_(torch.empty_like(self.A_log, dtype=torch.float32).uniform_(1, 16).log_())
        else:
            nn.init.zeros_(self.A_log)
        dt = torch.empty_like(self.dt_bias, dtype=torch.float32)
        dt.uniform_(math.log(1e-3), math.log(0.1)).exp_().clamp_(min=1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


class KimiDeltaAttention(nn.Module):
    """Kimi Delta Attention, with Kimi Linear's forget gate or, given `gate_lower_bound`, GLM-5.3's safe one.

    The checkpoint keeps one depthwise convolution per projection; they run as a single
    convolution over the concatenated q/k/v channels, which is the same computation.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        conv_kernel_size: int,
        gate_lower_bound: float | None,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.projection_size = num_heads * head_dim
        self.conv_kernel_size = conv_kernel_size
        self.gate_lower_bound = gate_lower_bound

        self.q_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.q_conv1d = self._depthwise_conv()
        self.k_conv1d = self._depthwise_conv()
        self.v_conv1d = self._depthwise_conv()

        self.f_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.f_b_proj = nn.Linear(head_dim, self.projection_size, bias=False)
        self.decay = KimiDeltaAttentionDecay(num_heads, self.projection_size, gate_lower_bound)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        self.g_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.g_b_proj = nn.Linear(head_dim, self.projection_size, bias=False)
        self.o_norm = FusedRMSNormGated(head_dim, eps=norm_eps, activation="sigmoid")
        self.o_proj = nn.Linear(self.projection_size, hidden_size, bias=False)

        self.cp_context = CPContext()

    def _depthwise_conv(self) -> nn.Conv1d:
        return nn.Conv1d(
            self.projection_size,
            self.projection_size,
            kernel_size=self.conv_kernel_size,
            groups=self.projection_size,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )

    def attention_flops(self, seq_len: int) -> int:
        return delta_rule_flops(
            num_heads=self.num_heads, key_head_dim=self.head_dim, v_head_dim=self.head_dim, seq_len=seq_len
        )

    def forward(self, hidden_states: torch.Tensor, fla_varlen: fla_ops.FlaVarlen) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        mixed_qkv = torch.cat(
            (self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)), dim=-1
        )
        conv_weight = torch.cat((self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight)).squeeze(1)
        mixed_qkv = fla_ops.causal_conv1d(mixed_qkv, conv_weight, "silu", fla_varlen, self.cp_context)

        head_shape = (batch_size, sequence_length, self.num_heads, self.head_dim)
        query, key, value = (part.reshape(head_shape) for part in mixed_qkv.chunk(3, dim=-1))
        forget_gate = self.f_b_proj(self.f_a_proj(hidden_states)).reshape(head_shape)
        beta = self.b_proj(hidden_states)

        core_output = fla_ops.chunk_kda(
            query,
            key,
            value,
            forget_gate,
            beta,
            self.decay.A_log,
            self.decay.dt_bias,
            self.gate_lower_bound,
            fla_varlen,
            self.cp_context,
        )

        output_gate = self.g_b_proj(self.g_a_proj(hidden_states))
        core_output = fla_ops.rms_norm_gated(
            core_output.reshape(-1, self.head_dim),
            output_gate.reshape(-1, self.head_dim),
            self.o_norm.weight,
            self.o_norm.eps,
            self.o_norm.activation,
        )
        return self.o_proj(core_output.reshape(batch_size, sequence_length, self.projection_size))


__all__ = ["KimiDeltaAttention", "KimiDeltaAttentionDecay"]
