from pydantic import Field

from prime_rl.utils.config import BaseConfig


class SystemOneColumnsConfig(BaseConfig):
    """Dataset columns of a System One record. Set a field to read a column under another name."""

    id: str = "id"
    """Column with the record id for warnings and errors. Absent or null: ``<source name>/<split>/<row index>``."""

    state: str = "state"
    """Column with the state to decide on, as JSON text (a text state as a JSON string)."""

    questions: str = "questions"
    """Column with the System One questions as JSON text: question id -> ``{type, instructions, criteria}``."""

    label: str = "label"
    """Column with hard labels as JSON text: question id -> option. Any question may go without one."""

    soft_label: str = "soft_label"
    """Column with soft labels as JSON text: question id -> option id -> probability. Used over the hard label."""


class SystemOneConfig(BaseConfig):
    """System One records, rendered by the model's System One strategy and trained with the decision loss."""

    columns: SystemOneColumnsConfig = SystemOneColumnsConfig()
    """Dataset columns of every source's records."""

    brier_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Weight of the Brier score added to the soft cross-entropy of each labelled question."""
