import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from prime_rl.configs.components.trainer.loss import FIPOLossConfig

__all__ = ["FIPOInfluenceOutputs", "compute_discounted_future_kl", "compute_fipo_influence", "compute_token_kl"]


@dataclass(frozen=True)
class FIPOInfluenceOutputs:
    future_kl: Tensor
    influence_weight: Tensor
    influence_clipped: Tensor


def _without_autocast(device: torch.device):
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.autocast(device.type, enabled=False)
    return nullcontext()


def _validate_shape(values: Tensor, loss_mask: Tensor) -> None:
    if values.ndim not in (1, 2) or values.shape != loss_mask.shape:
        raise ValueError("Expected matching (seq,) or (batch, seq) tensors")


def _safe_exp_bound(dtype: torch.dtype) -> float:
    return math.log(torch.finfo(dtype).max) * 0.5


def compute_token_kl(log_ratio: Tensor, mode: Literal["k1", "k2", "k3"] = "k1") -> Tensor:
    """Estimate the policy shift from the sampled token's trainer minus sampler log probability."""
    with _without_autocast(log_ratio.device):
        lr = log_ratio.to(torch.float64 if log_ratio.dtype == torch.float64 else torch.float32)
        match mode:
            case "k1":
                return lr
            case "k2":
                # An infinite square would contaminate unrelated suffixes via inf * 0 in the decay kernel.
                limit = math.sqrt(torch.finfo(lr.dtype).max) * 0.5
                return 0.5 * lr.clamp(-limit, limit).square()
            case "k3":
                neg_lr = (-lr).clamp(max=_safe_exp_bound(lr.dtype))
                return torch.expm1(neg_lr) - neg_lr
            case _:
                raise ValueError(f"Unknown Future-KL mode: {mode}")


def compute_discounted_future_kl(token_kl: Tensor, loss_mask: Tensor, gamma: float, chunk_size: int = 256) -> Tensor:
    """Inclusive discounted suffix sums. Masked positions consume a discount step but contribute no KL."""
    _validate_shape(token_kl, loss_mask)
    if isinstance(gamma, bool) or not isinstance(gamma, (float, int)) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be a finite number in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    with _without_autocast(token_kl.device):
        dtype = torch.float64 if token_kl.dtype == torch.float64 else torch.float32
        valid = loss_mask.bool()
        values = torch.where(valid, token_kl.to(dtype), 0.0)
        if values.numel() == 0 or gamma == 0.0:
            return values
        length = values.size(-1)
        # Leave reduction headroom even if every term has the same sign and gamma is one.
        limit = torch.finfo(dtype).max / (2 * length)
        values = values.clamp(-limit, limit)
        if gamma == 1.0:
            return torch.where(valid, values.flip(-1).cumsum(-1).flip(-1), 0.0)

        block_len = min(chunk_size, length)
        padding = -length % block_len
        padded = torch.nn.functional.pad(values, (0, padding)) if padding else values
        blocks = padded.unflatten(-1, (-1, block_len))
        positions = torch.arange(block_len, device=values.device, dtype=dtype)
        dist = positions[None, :] - positions[:, None]
        log_gamma = math.log(gamma)
        kernel = (dist.clamp_min(0) * log_gamma).exp().triu()
        # The trainer can enable TF32 for the model. Keep the decay kernel at full precision.
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            local = blocks @ kernel.T
        finally:
            torch.set_float32_matmul_precision(precision)
        if length == block_len:
            return torch.where(valid, local.squeeze(-2), 0.0)

        # Only the first suffix of each block feeds the previous block. Mask after propagating this carry.
        tail_pow = ((block_len - positions) * log_gamma).exp()
        carry = torch.zeros_like(local[..., 0, 0])
        tails = [carry]
        for start in reversed(local[..., 1:, 0].unbind(-1)):
            carry = torch.addcmul(start, carry, tail_pow[0])
            tails.append(carry)
        future = local + torch.stack(tails[::-1], dim=-1).unsqueeze(-1) * tail_pow
        return torch.where(valid, future.flatten(-2)[..., :length], 0.0)


@torch.no_grad()
def compute_fipo_influence(log_ratio: Tensor, loss_mask: Tensor, config: FIPOLossConfig) -> FIPOInfluenceOutputs:
    """Compute detached influence weights independently for each sequence."""
    _validate_shape(log_ratio, loss_mask)
    valid = loss_mask.bool()
    with _without_autocast(log_ratio.device):
        token_kl = compute_token_kl(torch.where(valid, log_ratio, 0.0), config.future_kl_mode)
        future_kl = compute_discounted_future_kl(token_kl, valid, gamma=config.gamma, chunk_size=config.chunk_size)
        max_exp_input = min(config.max_future_kl, _safe_exp_bound(future_kl.dtype))
        exponent = (config.alpha * future_kl).clamp(min=-config.max_future_kl, max=max_exp_input)
        raw_weight = torch.exp(exponent)
        weight = raw_weight
        if config.influence_clip_low is not None:
            weight = weight.clamp_min(config.influence_clip_low)
        if config.influence_clip_high is not None:
            weight = weight.clamp_max(config.influence_clip_high)
        return FIPOInfluenceOutputs(
            future_kl=future_kl,
            influence_weight=torch.where(valid, weight, 1.0),
            influence_clipped=valid & (weight != raw_weight),
        )
