from typing import Annotated, TypeAlias

from pydantic import AfterValidator, Field, model_validator

from prime_rl.configs.base import BaseConfig


class GroupShareCap(BaseConfig):
    """A cap on the share of a batch's rl weight held by the groups whose pass rate, the share of their rollouts
    with a positive reward, is in a band."""

    min_pass_rate: float = Field(ge=0, le=1)
    """Lowest pass rate in the band, inclusive."""

    max_pass_rate: float = Field(ge=0, le=1)
    """Highest pass rate in the band, inclusive."""

    max_share: float = Field(gt=0, le=1)
    """Largest share of the batch's rl weight that the band's groups train with."""

    name: str | None = None
    """Name of the band in its metric keys. If None, ``<min_pass_rate>-<max_pass_rate>``."""

    @property
    def label(self) -> str:
        return self.name or f"{self.min_pass_rate:g}-{self.max_pass_rate:g}"

    @model_validator(mode="after")
    def validate_band(self):
        if self.min_pass_rate > self.max_pass_rate:
            raise ValueError(f"min_pass_rate {self.min_pass_rate} exceeds max_pass_rate {self.max_pass_rate}")
        return self


def validate_bands(caps: list[GroupShareCap]) -> list[GroupShareCap]:
    bands = sorted(caps, key=lambda cap: cap.min_pass_rate)
    for low, high in zip(bands, bands[1:]):
        if high.min_pass_rate <= low.max_pass_rate:
            raise ValueError(f"group share cap bands {low.label} and {high.label} overlap")
    labels = [cap.label for cap in caps]
    if len(set(labels)) < len(labels):
        raise ValueError(f"group share caps need distinct names, got {labels}")
    return caps


GroupShareCaps: TypeAlias = Annotated[list[GroupShareCap], AfterValidator(validate_bands)]
"""Group share caps whose bands do not overlap."""
