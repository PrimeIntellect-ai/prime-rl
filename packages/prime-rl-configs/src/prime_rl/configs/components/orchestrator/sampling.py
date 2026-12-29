from typing import Annotated, Any

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.utils.diff import Live


class TrainSamplingConfig(BaseConfig):
    """Sampling parameters of train rollouts."""

    temperature: Annotated[float, Live()] = Field(1.0, ge=0, le=2.0)
    """Sampling temperature."""

    top_p: float = Field(1.0, gt=0, le=1.0)
    """Nucleus (top-p) sampling for train rollouts. Values below 1.0 truncate the sampling
    distribution; the ``rl`` entrypoint auto-enables sampling replay so trainer and
    rollout distributions stay consistent — see docs/inference.md (Sampling Replay)."""

    top_k: int | None = Field(None, ge=1)
    """Top-k sampling for train rollouts. Truncation triggers sampling replay, and a default top-k
    is set when only top-p truncates so every replayed support is bounded — see docs/inference.md
    (Sampling Replay)."""

    max_completion_tokens: Annotated[int | None, Live()] = None
    """Maximum output tokens per turn. If None, generates until max context length or EOS."""

    logprobs: int | None = Field(None, ge=1)
    """Record this many top sampler probabilities per token, in addition to its sampled logprob."""

    # Strictly speaking, extra_body is not a sampling parameter, but it is the
    # easiest way to pass arbitrary extra parameters to the server via verifiers
    extra_body: Annotated[dict[str, Any], Live()] = {}
    """Extra body forwarded with each request to the inference server."""

    def truncates_distribution(self) -> bool:
        return self.top_p < 1.0 or self.top_k is not None

    @model_validator(mode="after")
    def validate_no_extra_body_truncation(self):
        """Truncating values must come from the typed fields — the replay policy reads
        them. Only disabled values pass (``top_p = 1.0`` / ``top_k = -1`` /
        ``min_p = 0.0``, or null to clear an inherited parameter), so configs saved
        with these sentinels re-validate cleanly. Comparing instead would let NaN
        through (every comparison is false) and crash on null."""
        disabled = {"top_p": (None, 1.0), "top_k": (None, -1, 0), "min_p": (None, 0.0)}
        smuggled = [
            key
            for key, values in disabled.items()
            if key in self.extra_body and (isinstance(self.extra_body[key], bool) or self.extra_body[key] not in values)
        ]
        if smuggled:
            raise ValueError(
                f"extra_body carries truncating {smuggled}; set them as fields on the train "
                "sampling config instead (they drive sampling replay)."
            )
        return self
