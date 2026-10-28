from dataclasses import dataclass, field
from math import ceil
from typing import Any, Callable, Protocol

import torch
from beartype import beartype as typechecker
from jaxtyping import Bool, Float, Int, jaxtyped
from torch import Tensor

from prime_rl.configs.trainer import (
    CustomLossConfig,
    IcePopLossConfig,
    IcePopTISLossConfig,
    IPOLossConfig,
    IPOTISLossConfig,
    LossConfig,
    ScoreCenteringLossConfig,
)
from prime_rl.trainer.models.layers.lm_head import sampling_replay_mask
from prime_rl.utils.utils import import_object


@dataclass
class LossInputs:
    """Inputs for computing loss on a single sample.

    ``loss_mask`` already selects the tokens that belong to the receiving
    component — the component loss functions never re-derive eligibility.
    ``loss_weights`` is the component's per-token weight stream (None means
    1.0 everywhere).
    """

    trainer_logprobs: Float[Tensor, " seq"]
    inference_logprobs: Float[Tensor, " seq"]
    ref_logprobs: Float[Tensor, " seq"] | None
    advantages: Float[Tensor, " seq"]
    loss_mask: Bool[Tensor, " seq"]
    loss_weights: Float[Tensor, " seq"] | None = field(default=None)
    trainer_topk_logprobs: Float[Tensor, "seq head"] | None = None
    sampler_topk_logprobs: Float[Tensor, "seq head"] | None = None
    topk_valid: Bool[Tensor, "seq head"] | None = None
    trainer_tail_logprobs: Float[Tensor, "seq tail"] | None = None
    trainer_tail_log_mass: Float[Tensor, " seq"] | None = None
    sampler_support_complete: Bool[Tensor, " seq"] | None = None


@dataclass
class LossOutputs:
    """Outputs from computing loss on a single sample."""

    loss: Float[Tensor, ""]
    metrics: dict[str, Tensor]


class Loss(Protocol):
    """Interface for the config-initialized rl loss objects built by
    ``setup_rl_loss_fn``."""

    def loss(self, inputs: LossInputs) -> LossOutputs: ...


LossFn = Callable[..., LossOutputs]
"""Type for a per-sample loss function, as opposed to a ``Loss`` object: the
fixed ce / ref_kl losses and the function imported from ``CustomLossConfig``.

Expected signature for a custom loss:
    def my_loss(inputs: LossInputs, **kwargs) -> LossOutputs:
        ...
"""


@jaxtyped(typechecker=typechecker)
@torch.compile(dynamic=True)
def selective_log_softmax(
    logits: Float[Tensor, "batch seq vocab"], index: Int[Tensor, "batch seq"]
) -> Float[Tensor, "batch seq"]:
    logprobs = logits.log_softmax(dim=-1)
    return torch.gather(logprobs, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)


def selective_topk_log_softmax(
    logits: Tensor, topk_ids: Tensor, sampling_mask: Tensor | None = None, labels: Tensor | None = None
) -> Tensor:
    """Gather head logprobs under the same normalization as the sampled token."""
    logz = logits.logsumexp(-1, keepdim=True)
    if sampling_mask is not None:
        replay = sampling_replay_mask(sampling_mask, labels).unsqueeze(-1)
        mask_logits = logits.gather(-1, sampling_mask.clamp_min(0).long()).masked_fill(sampling_mask < 0, -torch.inf)
        mask_logits = torch.where(replay, mask_logits, 0.0)
        logz = torch.where(replay, mask_logits.logsumexp(-1, keepdim=True), logz)
    head = logits.gather(-1, topk_ids.clamp_min(0).long()) - logz
    return head.masked_fill(topk_ids < 0, 0.0)


@jaxtyped(typechecker=typechecker)
def selective_log_softmax_with_sampling_mask(
    logits: Float[Tensor, "batch seq vocab"],
    index: Int[Tensor, "batch seq"],
    sampling_mask: Int[Tensor, "batch seq mask"],
) -> Float[Tensor, "batch seq"]:
    """Per-token logprobs with sampling-mask replay: positions with a usable
    mask (see ``sampling_replay_mask``) get ``logits[index] -
    logsumexp(logits[mask])``, others full-vocab. Non-replayed rows are zeroed
    before the logsumexp so the unselected ``where`` branch can't emit NaN grads.
    """
    full_logprobs = selective_log_softmax(logits, index)
    replay = sampling_replay_mask(sampling_mask, index)
    mask_logits = torch.gather(logits, -1, sampling_mask.clamp_min(0).long())
    mask_logits = torch.where(sampling_mask >= 0, mask_logits, float("-inf"))
    mask_logits = torch.where(replay.unsqueeze(-1), mask_logits, 0.0)
    logz_masked = torch.logsumexp(mask_logits, dim=-1)
    target_logits = torch.gather(logits, -1, index.unsqueeze(-1)).squeeze(-1)
    return torch.where(replay, target_logits - logz_masked, full_logprobs)


@jaxtyped(typechecker=typechecker)
@torch.compile(dynamic=True)
def compute_entropy(shifted_logits: Float[Tensor, "batch seq vocab"]) -> Float[Tensor, "batch seq"]:
    with torch.no_grad():
        pd = torch.nn.functional.softmax(shifted_logits, dim=-1)
        entropy = torch.logsumexp(shifted_logits, dim=-1) - torch.sum(pd * shifted_logits, dim=-1)
    return entropy


def shift_tensor_left(t: Tensor, pad_value: float = 0.0) -> Tensor:
    """Shifts the tensor one position to the left along dim 1.

    Used to create labels from input_ids: labels[i] = input_ids[i+1]. The last
    position is padded with ``pad_value`` (0 is a valid token index but gets
    shifted off by shift_tensor_right and never used). Works for [batch, seq]
    labels and label-aligned [batch, seq, ...] fields like sampling_mask.
    """
    return torch.cat([t[:, 1:], torch.full_like(t[:, :1], pad_value)], dim=1)


def shift_tensor_right(t: Float[Tensor, "batch seq"], pad_value: float | None = None) -> Float[Tensor, "batch seq"]:
    """Shifts the tensor one token to the right, prepending a padding value.

    Used to realign logprobs/entropy after computing with shifted labels.
    After shift: result[i] = t[i-1], result[0] = pad_value.
    This converts from "predict next token" convention to "probability of current token" convention.

    Args:
        t: Tensor to shift right
        pad_value: Value to use for position 0. If None, uses 0.0 for backward compatibility.
                   For logprobs, should be log(1/vocab_size) to represent uniform distribution.
                   For entropy, should be log(vocab_size) to represent maximum entropy.
    """
    if pad_value is None:
        pad_value = 0.0
    return torch.cat([torch.full((t.shape[0], 1), pad_value, device=t.device, dtype=t.dtype), t[:, :-1]], dim=1)


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of values over a boolean mask; returns 0 when mask is empty."""
    denom = torch.clamp_min(mask.sum(), 1)
    return (values[mask] / denom).sum()


def _mismatch_kl_from_log_ratio(log_importance_ratio: Tensor) -> Tensor:
    # Keep headroom for FP32 reductions across tokens and ranks.
    metric_limit = log_importance_ratio.new_tensor(1e30)
    bounded_log_ratio = log_importance_ratio.clamp(max=metric_limit.log())
    mismatch_kl = torch.expm1(bounded_log_ratio) - bounded_log_ratio
    return mismatch_kl.clamp(max=metric_limit)


def _capped_importance_ratio(log_importance_ratio: Tensor, max_ratio: float) -> Tensor:
    capped_log_ratio = log_importance_ratio.detach().clamp(max=log_importance_ratio.new_tensor(max_ratio).log())
    return torch.exp(capped_log_ratio + (log_importance_ratio - log_importance_ratio.detach()))


def _absolute_probability_difference(logp: Tensor, logq: Tensor) -> Tensor:
    larger = torch.maximum(logp, logq)
    smaller = torch.minimum(logp, logq)
    return larger.exp() * -torch.expm1(smaller - larger)


def _centering_head(inputs: LossInputs) -> tuple[Tensor, Tensor, Tensor]:
    if inputs.trainer_topk_logprobs is None or inputs.sampler_topk_logprobs is None or inputs.topk_valid is None:
        raise ValueError("Score centering requires sampler top logprobs on every RL token")
    mask = inputs.loss_mask
    trainer = inputs.trainer_topk_logprobs[mask]
    valid = inputs.topk_valid[mask]
    sampler = inputs.sampler_topk_logprobs[mask].detach()
    if not bool(valid.any(-1).all()):
        raise ValueError("Score centering is missing sampler heads on RL tokens")
    return trainer, sampler, valid


def _check_support_mode(inputs: LossInputs, exact: bool) -> None:
    """Exact centering needs every RL token's complete replayed support; the tail model needs untruncated sampling."""
    complete = inputs.sampler_support_complete
    complete = complete[inputs.loss_mask] if complete is not None else None
    if exact and (complete is None or not bool(complete.all())):
        raise ValueError("Exact score centering requires the complete replayed sampling support on every RL token")
    if not exact and complete is not None and bool(complete.any()):
        raise ValueError("Proportional-tail score centering requires untruncated sampling")


class ScoreCenteringLoss:
    """Top-k score centering with the sampler tail proportional to the trainer (arXiv:2609.20807)."""

    def __init__(self, config: ScoreCenteringLossConfig):
        self.config = config

    def loss(self, inputs: LossInputs) -> LossOutputs:
        if not bool(inputs.loss_mask.any()):
            return LossOutputs(loss=inputs.trainer_logprobs[:0].sum(), metrics={})
        head, sampler, valid = _centering_head(inputs)
        with torch.no_grad():
            p = head.exp().masked_fill(~valid, 0.0)
            q = sampler.exp().masked_fill(~valid, 0.0)
            rho = (1.0 - q.sum(-1)).clamp_min(0.0) / (1.0 - p.sum(-1)).clamp_min(1e-6)
            residual = q - rho.unsqueeze(-1) * p
        correction = (residual * head).sum(-1)
        mask = inputs.loss_mask
        per_token = -inputs.advantages[mask].detach() * (inputs.trainer_logprobs[mask] - correction)
        if inputs.loss_weights is not None:
            per_token = per_token * inputs.loss_weights[mask]
        return LossOutputs(
            loss=per_token.sum(),
            metrics={"score_centering/head_mass": q.sum(-1).mean(), "score_centering/rho": rho.mean()},
        )


class _MaskedISLoss:
    def __init__(self, config: IPOLossConfig | IPOTISLossConfig | IcePopTISLossConfig):
        self.config = config
        self.track_truncation = isinstance(config, (IPOTISLossConfig, IcePopTISLossConfig))
        self.ratio_cap = config.ratio_cap if self.track_truncation else config.max_importance_ratio

    def _accepted(self, logp: Tensor, logq: Tensor) -> Tensor:
        if isinstance(self.config, IcePopTISLossConfig):
            log_ratio = logp.detach() - logq.detach()
            return (log_ratio >= log_ratio.new_tensor(self.config.ratio_low).log()) & (
                log_ratio <= log_ratio.new_tensor(self.config.ratio_high).log()
            )
        return _absolute_probability_difference(logp, logq) <= self.config.eps

    def loss(self, inputs: LossInputs) -> LossOutputs:
        loss_config = self.config
        trainer_logprobs = inputs.trainer_logprobs[inputs.loss_mask]
        inference_logprobs = inputs.inference_logprobs[inputs.loss_mask]
        advantages = inputs.advantages[inputs.loss_mask]
        weights = inputs.loss_weights[inputs.loss_mask] if inputs.loss_weights is not None else None

        log_importance_ratio = trainer_logprobs - inference_logprobs
        is_masked = ~self._accepted(trainer_logprobs, inference_logprobs)
        keep_mask = ~is_masked

        importance_ratio = _capped_importance_ratio(log_importance_ratio[keep_mask], self.ratio_cap)
        pg_loss = -loss_config.adv_tau * advantages[keep_mask] * importance_ratio
        if weights is not None:
            pg_loss = pg_loss * weights[keep_mask]
        loss = pg_loss.sum()
        centering_metrics = {}
        if loss_config.score_centering and trainer_logprobs.numel():
            _check_support_mode(inputs, exact=loss_config.score_centering_topk is None)
            head, sampler, valid = _centering_head(inputs)
            with torch.no_grad():
                p = head.exp().masked_fill(~valid, 0.0)
                q = sampler.exp().masked_fill(~valid, 0.0)
                # q * min(p/q, cap) avoids division by tiny sampler probabilities.
                mass = torch.minimum(p, q * self.ratio_cap)
                head_masked = ~valid | ~self._accepted(head, sampler)
                mass = mass.masked_fill(head_masked, 0.0)
                if self.track_truncation:
                    accepted_mass = p.masked_fill(head_masked, 0.0)
                    centering_metrics["tis/head_cap_removed_mass"] = (accepted_mass - mass).sum(-1)
                    centering_metrics["tis/head_mask_removed_mass"] = (p - accepted_mass).sum(-1)
                if loss_config.score_centering_topk is not None:
                    p_tail = (1.0 - p.sum(-1)).clamp_min(0.0)
                    q_tail = (1.0 - q.sum(-1)).clamp_min(0.0)
                    rho = q_tail / p_tail.clamp_min(1e-6)
                    # Every modeled tail action obeys |p_v - q_v| <= |1-rho| P_tail.
                    tail_bound = (1.0 - rho).abs() * p_tail
                    if not isinstance(loss_config, IcePopTISLossConfig) and bool(
                        ((q_tail > 0) & (tail_bound > loss_config.eps)).any()
                    ):
                        raise ValueError(
                            "IPO score-centering tail may cross the trust region; increase score_centering_topk "
                            "or use complete sampling-support centering"
                        )
                    alpha = (rho * self.ratio_cap).clamp_max(1.0)
                    if isinstance(loss_config, IcePopTISLossConfig):
                        alpha = alpha.masked_fill(~self._accepted(p_tail.log(), q_tail.log()), 0.0)
                    mass = mass - alpha.unsqueeze(-1) * p
                    centering_metrics["score_centering/tail_change_bound"] = tail_bound
                    centering_metrics["score_centering/tail_scale"] = alpha
                centering_metrics["score_centering/head_mass"] = q.sum(-1)
                centering_metrics["score_centering/residual_l1"] = mass.abs().sum(-1)
                residual_sum = mass.sum(-1)
                centering_metrics["score_centering/logit_correction_l1"] = (
                    mass - p * residual_sum.unsqueeze(-1)
                ).abs().sum(-1) + (1.0 - p.sum(-1)).clamp_min(0.0) * residual_sum.abs()
            correction = loss_config.adv_tau * advantages.detach() * (mass * head).sum(-1)
            if weights is not None:
                correction = correction * weights
            # Every RL token is centered, including sampled actions outside IPO's trust region.
            loss = loss + correction.sum()

        mismatch_kl = _mismatch_kl_from_log_ratio(log_importance_ratio)

        metrics = {
            "masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
            "unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
            "is_masked": is_masked.sum() / max(is_masked.numel(), 1),
            **centering_metrics,
        }
        if self.track_truncation:
            kept_log_ratio = log_importance_ratio[keep_mask].detach()
            metrics["ratio_saturated"] = (kept_log_ratio > kept_log_ratio.new_tensor(self.ratio_cap).log()).sum() / max(
                kept_log_ratio.numel(), 1
            )

        return LossOutputs(loss=loss, metrics=metrics)


class _GatedMaskedISLoss(_MaskedISLoss):
    """Shared position gates and conditional centering for masked IS weights.

    On a proportional tail, rejected candidates satisfy |1-rho|*p_v > eps.
    Their total probability difference is at most one, so the largest
    ceil(1/eps) tail probabilities contain every exception. This permits
    per-action tail masking without transporting more sampler probabilities.
    Cancellation with a captured head is only as accurate as its tail model.
    IcePop's modeled tail has one ratio, so all tail words share acceptance.
    """

    def __init__(self, config: IPOLossConfig | IPOTISLossConfig | IcePopTISLossConfig):
        super().__init__(config)
        self.tail_topk = (
            ceil(1 / config.eps)
            if not isinstance(config, IcePopTISLossConfig)
            and config.score_centering_gate == "sample"
            and config.score_centering_topk is not None
            and 0 < config.eps < 1
            else 0
        )
        if config.score_centering_gate == "weighted" or config.score_centering_topk is None:
            self.tail_topk = None

    def loss(self, inputs: LossInputs) -> LossOutputs:
        config = self.config
        if config.score_centering_gate == "weighted":
            return super().loss(inputs)
        mask = inputs.loss_mask
        if not bool(mask.any()):
            return LossOutputs(loss=inputs.trainer_logprobs[:0].sum(), metrics={})

        logp = inputs.trainer_logprobs[mask]
        logq = inputs.inference_logprobs[mask]
        _check_support_mode(inputs, exact=config.score_centering_topk is None)
        head, sampler, valid = _centering_head(inputs)
        tail = head[:, :0]
        if self.tail_topk:
            if inputs.trainer_tail_logprobs is None:
                raise ValueError("Sample-gated score centering requires trainer tail candidates")
            tail = inputs.trainer_tail_logprobs[mask]
        safe_tail = tail.masked_fill(tail.isneginf(), 0.0)

        with torch.no_grad():
            p = head.exp().masked_fill(~valid, 0.0)
            q = sampler.exp().masked_fill(~valid, 0.0)
            head_keep = valid & self._accepted(head, sampler)
            sampled_keep = self._accepted(logp, logq)
            mass = torch.minimum(p, self.ratio_cap * q)
            acceptance = torch.ones_like(logp)
            tail_p = tail.exp()
            tail_mass = torch.zeros_like(tail_p)
            tail_rejected = torch.zeros_like(tail_p, dtype=torch.bool)
            alpha = torch.zeros_like(logp)
            tail_bound = torch.zeros_like(logp)
            tail_ratio_masked = torch.zeros_like(logp, dtype=torch.bool)

            if config.score_centering_gate == "sample":
                mass = mass.masked_fill(~head_keep, 0.0)
                acceptance = q.masked_fill(~head_keep, 0.0).sum(-1)
            if config.score_centering_topk is not None:
                if inputs.trainer_tail_log_mass is None:
                    raise ValueError("Gated score centering requires trainer tail log mass")
                log_p_tail = inputs.trainer_tail_log_mass[mask]
                has_tail = log_p_tail.isfinite()
                safe_log_p_tail = log_p_tail.masked_fill(~has_tail, 0.0)
                q_tail = (1 - q.sum(-1)).clamp_min(0.0)
                q_tail = q_tail.masked_fill(~has_tail, 0.0)
                log_rho = q_tail.log() - safe_log_p_tail
                alpha = (log_rho + logp.new_tensor(self.ratio_cap).log()).clamp_max(0).exp()
                tail_bound = (log_p_tail.exp() - q_tail).abs()
                if config.score_centering_gate == "sample":
                    if isinstance(config, IcePopTISLossConfig):
                        tail_keep = has_tail & self._accepted(log_p_tail, q_tail.log())
                        tail_ratio_masked = has_tail & ~tail_keep
                        acceptance = acceptance + q_tail.masked_fill(~tail_keep, 0.0)
                        alpha = alpha.masked_fill(~tail_keep, 0.0)
                    else:
                        tail_conditional = (tail - safe_log_p_tail.unsqueeze(-1)).exp()
                        tail_rejected = (tail_p - q_tail.unsqueeze(-1) * tail_conditional).abs() > config.eps
                        tail_mass = -alpha.unsqueeze(-1) * tail_p.masked_fill(~tail_rejected, 0.0)
                        rejected_fraction = tail_conditional.masked_fill(~tail_rejected, 0.0).sum(-1)
                        acceptance = acceptance + q_tail * (1 - rejected_fraction).clamp_min(0.0)
                mass = mass - alpha.unsqueeze(-1) * p

            low_acceptance = acceptance < config.score_centering_min_acceptance
            if config.score_centering_gate == "sample":
                keep = sampled_keep & ~low_acceptance
                # Skipped positions use a harmless denominator; admitted positions use Z exactly.
                denominator = torch.where(low_acceptance, 1.0, acceptance)
                mass = mass / denominator.unsqueeze(-1)
                tail_mass = tail_mass / denominator.unsqueeze(-1)
            else:
                keep = (head_keep | ~valid).all(-1)
            residual = torch.cat([mass, tail_mass], dim=-1)
            captured_p = torch.cat([p, tail_p], dim=-1)
            residual_sum = residual.sum(-1)
            correction_l1 = (residual - captured_p * residual_sum.unsqueeze(-1)).abs().sum(-1)
            correction_l1 = correction_l1 + (1 - captured_p.sum(-1)).clamp_min(0.0) * residual_sum.abs()

        log_ratio = logp - logq
        importance_ratio = _capped_importance_ratio(log_ratio[keep], self.ratio_cap)
        advantage = config.adv_tau * inputs.advantages[mask][keep].detach()
        correction = (mass[keep] * head[keep]).sum(-1) + (tail_mass[keep] * safe_tail[keep]).sum(-1)
        per_token = advantage * (-importance_ratio + correction)
        if inputs.loss_weights is not None:
            per_token = per_token * inputs.loss_weights[mask][keep]
        mismatch = _mismatch_kl_from_log_ratio(log_ratio)
        return LossOutputs(
            loss=per_token.sum(),
            metrics={
                "is_masked": (~keep).float().mean(),
                "masked_mismatch_kl": _safe_mean(mismatch, ~keep),
                "unmasked_mismatch_kl": _safe_mean(mismatch, keep),
                "ratio_saturated": _safe_mean(
                    (log_ratio.detach() > log_ratio.new_tensor(self.ratio_cap).log()).float(), keep
                ),
                "score_centering/head_mass": q.sum(-1),
                "score_centering/acceptance_mass": acceptance,
                "score_centering/low_acceptance": low_acceptance.float(),
                "score_centering/position_masked": (~keep).float(),
                "score_centering/sampled_icepop_masked"
                if isinstance(config, IcePopTISLossConfig)
                else "score_centering/sampled_ipo_masked": (~sampled_keep).float(),
                **(
                    {"score_centering/tail_ratio_masked": tail_ratio_masked.float()}
                    if isinstance(config, IcePopTISLossConfig)
                    else {}
                ),
                "score_centering/tail_masked_count": tail_rejected.sum(-1).float(),
                "score_centering/tail_change_bound": tail_bound,
                "score_centering/tail_scale": alpha,
                "score_centering/logit_correction_l1": correction_l1.masked_fill(~keep, 0.0),
                "score_centering/residual_l1": residual.abs().sum(-1).masked_fill(~keep, 0.0),
            },
        )


class IPOLoss(_GatedMaskedISLoss):
    """Probability-difference masking with optional conditional score centering.

    Without SC, a rejected sampled word removes the entire position's loss.
    Sample-gated SC preserves this behavior: g=A*m_y*(r_y*s_y-B/Z), where
    m_v=1[|p_v-q_v|<=eps], Z=sum(q_v*m_v), and B=sum(p_v*m_v*s_v).
    Although unmasked importance-weighted scores have zero mean, selecting
    accepted words generally makes B nonzero. Conditional centering cancels
    constant-advantage drift without introducing algorithmic ratio truncation.
    If every word passes the mask, B=0 and SC adds nothing to exact IS.

    The numerical max_importance_ratio guard applies to both the sampled
    coefficient and baseline. Below score_centering_min_acceptance, both
    terms skip the position; admitted positions divide by Z without clamping.
    All centering coefficients are detached. With a captured head, cancellation
    under the real sampler is limited by the proportional-tail approximation.
    """


class IPOTISLoss(_GatedMaskedISLoss):
    """IPO acceptance with truncated importance coefficients and optional SC.

    IPO can accept large p/q when both probabilities are small. TIS limits
    their contribution with w_v=m_v*min(p_v/q_v, ratio_cap). The default cap
    of 2 is algorithmic truncation, not a numerical guard. Above it the score
    coefficient saturates; its gradient is not zeroed. There is no lower floor.

    Weighted SC subtracts b=sum(q_v*w_v*s_v) from every draw, including
    rejected draws. The optional sample gate instead uses
    A*m_y*(t_y*s_y-B/Z), with t=min(p/q, cap), B=E_q[m*t*s], Z=E_q[m].
    The head gate uses A*M*(t_y*s_y-E_q[t*s]), with M independent of the draw.
    Both position gates skip the whole contribution when rejected.

    Centering cancels constant-advantage drift with exact sampler probabilities;
    it does not restore signal removed by masking/truncation or guarantee
    stability. Captured-head centering uses a proportional-tail approximation.
    All centering coefficients are detached and use the same ratio cap.
    """


class IcePopTISLoss(_GatedMaskedISLoss):
    """Ratio-band acceptance with the same TIS and SC gates as IPO+TIS+SC.

    Only acceptance changes: m_v=1[ratio_low <= p_v/q_v <= ratio_high].
    Accepted words retain coefficient t_v=min(p_v/q_v, ratio_cap); the cap
    saturates the score coefficient rather than zeroing its gradient.
    Conditional SC uses A*m_y*(t_y*s_y-B/Z), B=E_q[m*t*s], Z=E_q[m].
    Head gating uses A*M*(t_y*s_y-E_q[t*s]), where M is independent of the
    sampled word and requires every captured candidate to pass the band.
    Rejected positions skip both terms. Small Z skips the entire position.

    Coefficients and gates are detached. Both variants cancel constant-
    advantage drift under the modeled sampler. On a proportional tail,
    every omitted word has ratio P_tail/Q_tail, so the conditional baseline
    accepts or rejects the entire modeled tail without extra candidates.
    Cancellation under the actual sampler remains limited by that model.
    For conditional or weighted centering, ratio_cap >= ratio_high leaves
    every accepted ratio unchanged and is equivalent to disabling TIS.
    """


class IcePopLoss:
    """IcePop loss type: policy gradient with a fixed importance-ratio
    acceptance band."""

    def __init__(self, config: IcePopLossConfig):
        self.config = config

    def loss(self, inputs: LossInputs) -> LossOutputs:
        loss_config = self.config
        log_importance_ratio = inputs.trainer_logprobs[inputs.loss_mask] - inputs.inference_logprobs[inputs.loss_mask]
        advantages = inputs.advantages[inputs.loss_mask]
        weights = inputs.loss_weights[inputs.loss_mask] if inputs.loss_weights is not None else None

        log_ratio_low = log_importance_ratio.new_tensor(loss_config.ratio_low).log()
        log_ratio_high = log_importance_ratio.new_tensor(loss_config.ratio_high).log()
        detached_log_ratio = log_importance_ratio.detach()
        is_masked = (detached_log_ratio < log_ratio_low) | (detached_log_ratio > log_ratio_high)
        keep_mask = ~is_masked

        importance_ratio = torch.exp(log_importance_ratio[keep_mask])
        per_token_loss = -loss_config.adv_tau * advantages[keep_mask] * importance_ratio
        if weights is not None:
            per_token_loss = per_token_loss * weights[keep_mask]

        loss = per_token_loss.sum()
        centering_metrics = {}
        if loss_config.score_centering and log_importance_ratio.numel():
            head, sampler, valid = _centering_head(inputs)
            with torch.no_grad():
                p = head.exp().masked_fill(~valid, 0.0)
                q = sampler.exp().masked_fill(~valid, 0.0)
                head_log_ratio = head - sampler
                accepted = valid & (head_log_ratio >= log_ratio_low) & (head_log_ratio <= log_ratio_high)
                # q * (p/q) * mask = p * mask, without unstable exponentiation.
                mass = p.masked_fill(~accepted, 0.0)
                p_tail = (1.0 - p.sum(-1)).clamp_min(1e-6)
                q_tail = (1.0 - q.sum(-1)).clamp_min(1e-6)
                rho = q_tail / p_tail
                tail_log_ratio = -rho.log()
                # The proportional tail has one ratio; MIS accepts all or none.
                alpha = ((tail_log_ratio >= log_ratio_low) & (tail_log_ratio <= log_ratio_high)).to(p.dtype)
                if inputs.sampler_support_complete is not None:
                    # Replay covers the entire distribution, so there is no modeled tail.
                    alpha = alpha.masked_fill(inputs.sampler_support_complete[inputs.loss_mask], 0.0)
                mass = mass - alpha.unsqueeze(-1) * p
                centering_metrics["score_centering/tail_scale"] = alpha
                centering_metrics["score_centering/head_mass"] = q.sum(-1)
                centering_metrics["score_centering/logit_correction_l1"] = (
                    mass - p * mass.sum(-1, keepdim=True)
                ).abs().sum(-1) + (1.0 - p.sum(-1)).clamp_min(0.0) * mass.sum(-1).abs()
            correction = loss_config.adv_tau * advantages.detach() * (mass * head).sum(-1)
            if weights is not None:
                correction = correction * weights
            # Rejected sampled actions still contribute the centering correction.
            loss = loss + correction.sum()

        mismatch_kl = _mismatch_kl_from_log_ratio(log_importance_ratio)

        metrics = {
            "masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
            "unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
            "is_masked": is_masked.sum() / max(is_masked.numel(), 1),
            **centering_metrics,
        }
        return LossOutputs(loss=loss, metrics=metrics)


def ref_kl_loss_fn(inputs: LossInputs) -> LossOutputs:
    """
    Ref-KL loss type (on-policy distillation): the reverse KL to the reference
    model is the per-token policy-gradient signal, with the importance ratio
    correcting trainer/inference mismatch and staleness. A one-sided trust
    region drops tokens whose trainer probability fell more than 0.2 below the
    inference probability. Scalar
    advantages are not read — ref_kl algorithms ship none.
    """
    if inputs.ref_logprobs is None:
        raise ValueError("ref_kl loss type requires ref_logprobs — use the 'opd' or 'opsd' algorithm.")

    trainer_logprobs = inputs.trainer_logprobs[inputs.loss_mask]
    inference_logprobs = inputs.inference_logprobs[inputs.loss_mask]
    ref_logprobs = inputs.ref_logprobs[inputs.loss_mask]
    weights = inputs.loss_weights[inputs.loss_mask] if inputs.loss_weights is not None else None
    log_importance_ratio = trainer_logprobs - inference_logprobs

    probs_diff = torch.exp(trainer_logprobs) - torch.exp(inference_logprobs)
    is_masked = probs_diff < -0.2
    keep_mask = ~is_masked

    ref_kl = ref_logprobs - trainer_logprobs

    importance_ratio = _capped_importance_ratio(log_importance_ratio[keep_mask], 1e4)
    pg_loss = -ref_kl[keep_mask].detach() * importance_ratio
    if weights is not None:
        pg_loss = pg_loss * weights[keep_mask]
    loss = pg_loss.sum()
    mismatch_kl = _mismatch_kl_from_log_ratio(log_importance_ratio)

    # Namespaced: the rl loss fn emits same-named trust-region metrics with a
    # different definition, and mixed batches run both fns in one step.
    metrics = {
        "ref_kl/masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
        "ref_kl/unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
        "ref_kl/is_masked": is_masked.sum() / max(is_masked.numel(), 1),
        "ref_kl": ref_kl.sum() / max(ref_kl.numel(), 1),
    }

    return LossOutputs(loss=loss, metrics=metrics)


def ce_loss_fn(inputs: LossInputs) -> LossOutputs:
    """Cross-entropy loss type: masked negative log-likelihood (SFT / ECHO
    observation prediction)."""
    trainer_logprobs = inputs.trainer_logprobs
    loss_mask = inputs.loss_mask

    nll = -trainer_logprobs
    if inputs.loss_weights is not None:
        nll = nll * inputs.loss_weights
    loss = nll[loss_mask].sum()
    metrics = {
        "nll": _safe_mean(-trainer_logprobs, loss_mask),
    }
    return LossOutputs(loss=loss, metrics=metrics)


class CustomLoss:
    """Custom loss type: the loss function imported from ``import_path``,
    called with ``kwargs``."""

    def __init__(self, config: CustomLossConfig):
        self.config = config
        self.fn: LossFn = import_object(config.import_path)

    def loss(self, inputs: LossInputs) -> LossOutputs:
        return self.fn(inputs, **self.config.kwargs)


def setup_rl_loss_fn(loss_config: LossConfig) -> Loss:
    """Build the loss object for the rl component from ``trainer.loss``.
    The ce / ref_kl loss types are fixed and unaffected by ``trainer.loss``."""
    match loss_config:
        case CustomLossConfig():
            return CustomLoss(loss_config)
        case IPOLossConfig():
            return IPOLoss(loss_config)
        case IPOTISLossConfig():
            return IPOTISLoss(loss_config)
        case IcePopTISLossConfig():
            return IcePopTISLoss(loss_config)
        case IcePopLossConfig():
            return IcePopLoss(loss_config)
        case ScoreCenteringLossConfig():
            return ScoreCenteringLoss(loss_config)
        case _:
            raise TypeError(f"Unsupported RL loss config: {type(loss_config).__name__}")


def compute_loss(
    trainer_logprobs: list[Float[Tensor, " seq_i"]],
    inference_logprobs: list[Float[Tensor, " seq_i"]],
    ref_logprobs: list[Float[Tensor, " seq_i"]] | None,
    advantages: list[Float[Tensor, " seq_i"]],
    loss_mask: list[Bool[Tensor, " seq_i"]],
    rl_weights: list[Float[Tensor, " seq_i"]] | None,
    ce_weights: list[Float[Tensor, " seq_i"]] | None,
    ref_kl_weights: list[Float[Tensor, " seq_i"]] | None,
    rl_loss_fn: Loss,
    rl_scale: float,
    ce_scale: float,
    ref_kl_scale: float,
    trainer_topk_logprobs: list[Tensor] | None = None,
    sampler_topk_logprobs: list[Tensor] | None = None,
    topk_valid: list[Tensor] | None = None,
    trainer_tail_logprobs: list[Tensor] | None = None,
    trainer_tail_log_mass: list[Tensor] | None = None,
    sampler_support_complete: list[Tensor] | None = None,
) -> tuple[Float[Tensor, ""], dict[str, Any]]:
    """
    Compute loss for packed sequences (batch size = 1, multiple sequences packed along sequence dimension).

    The loss is a sum of three components, each running over its own per-token
    weight stream and normalized by its own global denominator (rl: sum of its
    weights; ce / ref_kl: token count):

    - rl → ``rl_loss_fn`` (built by ``setup_rl_loss_fn``) on
      ``loss_mask & (rl_weights != 0)``; an absent stream means weight 1.0 on
      the full loss mask (the hot path — no extra device syncs).
    - ce → ``ce_loss_fn`` (masked NLL) on ``ce_weights != 0``.
    - ref_kl → ``ref_kl_loss_fn`` on ``ref_kl_weights != 0``.

    A weight scales its component's per-token loss; 0.0 removes the token from
    the component's mask and denominator. Per-component normalization keeps the
    components from diluting each other: a token only enters the denominator of
    the components it belongs to.

    Args:
        trainer_logprobs: Log probabilities for each sequence
        inference_logprobs: Sampling-policy log probabilities for each sequence
        ref_logprobs: Reference-model log probabilities for each sequence, or None
        advantages: Advantages for each sequence
        loss_mask: Loss mask for each sequence
        rl_weights: Per-token rl weights for each sequence, or None (1.0 on the loss mask)
        ce_weights: Per-token ce weights for each sequence, or None (no ce component)
        ref_kl_weights: Per-token ref_kl weights for each sequence, or None (no ref_kl component)
        rl_loss_fn: RL loss object built by setup_rl_loss_fn()
        rl_scale: Global sum of rl weights normalizing the rl component
        ce_scale: Global ce-token count normalizing the ce component
        ref_kl_scale: Global ref_kl-token count normalizing the ref_kl component

    Returns:
        Tuple of (scaled_loss, aggregated_metrics)
    """
    all_metrics: dict[str, list[Tensor]] = {}

    n = len(trainer_logprobs)
    if ref_logprobs is None:
        ref_logprobs = [None] * n
    if rl_weights is None:
        rl_weights = [None] * n
    if ce_weights is None:
        ce_weights = [None] * n
    if ref_kl_weights is None:
        ref_kl_weights = [None] * n

    trainer_topk_logprobs = trainer_topk_logprobs if trainer_topk_logprobs is not None else [None] * n
    sampler_topk_logprobs = sampler_topk_logprobs if sampler_topk_logprobs is not None else [None] * n
    topk_valid = topk_valid if topk_valid is not None else [None] * n
    trainer_tail_logprobs = trainer_tail_logprobs if trainer_tail_logprobs is not None else [None] * n
    trainer_tail_log_mass = trainer_tail_log_mass if trainer_tail_log_mass is not None else [None] * n
    sampler_support_complete = sampler_support_complete if sampler_support_complete is not None else [None] * n

    def run_loss_fn(loss_fn: LossFn, inputs: LossInputs) -> Tensor:
        result = loss_fn(inputs)
        for k, v in result.metrics.items():
            all_metrics.setdefault(k, []).append(v)
        return result.loss

    # Graph anchor: a micro batch whose components are all empty (e.g. a fully
    # truncated distillation sample, whose stamped streams survive as all-zero
    # prefixes) must still return a backward-able loss so every rank runs
    # backward and FSDP collectives stay in sync.
    rl_loss = trainer_logprobs[0][:0].sum()
    ce_loss = 0.0
    ref_kl_loss = 0.0
    for (
        t_logp,
        i_logp,
        ref_logp,
        adv,
        mask,
        rl_w,
        ce_w,
        ref_kl_w,
        t_head,
        q_head,
        valid,
        t_tail,
        t_tail_mass,
        complete,
    ) in zip(
        trainer_logprobs,
        inference_logprobs,
        ref_logprobs,
        advantages,
        loss_mask,
        rl_weights,
        ce_weights,
        ref_kl_weights,
        trainer_topk_logprobs,
        sampler_topk_logprobs,
        topk_valid,
        trainer_tail_logprobs,
        trainer_tail_log_mass,
        sampler_support_complete,
        strict=True,
    ):

        def make_inputs(component_mask: Bool[Tensor, " seq"], weights: Float[Tensor, " seq"] | None) -> LossInputs:
            return LossInputs(
                trainer_logprobs=t_logp,
                inference_logprobs=i_logp,
                ref_logprobs=ref_logp,
                advantages=adv,
                loss_mask=component_mask,
                loss_weights=weights,
                trainer_topk_logprobs=t_head,
                sampler_topk_logprobs=q_head,
                topk_valid=valid,
                trainer_tail_logprobs=t_tail,
                trainer_tail_log_mass=t_tail_mass,
                sampler_support_complete=complete,
            )

        if rl_w is None:
            rl_loss = rl_loss + run_loss_fn(rl_loss_fn.loss, make_inputs(mask, None))
        else:
            rl_mask = mask & (rl_w != 0)
            if bool(rl_mask.any()):
                rl_loss = rl_loss + run_loss_fn(rl_loss_fn.loss, make_inputs(rl_mask, rl_w))
        if ce_w is not None:
            ce_mask = ce_w != 0
            if bool(ce_mask.any()):
                ce_loss = ce_loss + run_loss_fn(ce_loss_fn, make_inputs(ce_mask, ce_w))
        if ref_kl_w is not None:
            ref_kl_mask = ref_kl_w != 0
            if bool(ref_kl_mask.any()):
                ref_kl_loss = ref_kl_loss + run_loss_fn(ref_kl_loss_fn, make_inputs(ref_kl_mask, ref_kl_w))

    scaled_loss = rl_loss / rl_scale + ce_loss / ce_scale + ref_kl_loss / ref_kl_scale

    aggregated: dict[str, Any] = {}
    for k, v in all_metrics.items():
        if v[0].dim() == 0:
            aggregated[k] = torch.stack(v)
        else:
            aggregated[k] = torch.cat(v)

    return scaled_loss, aggregated
