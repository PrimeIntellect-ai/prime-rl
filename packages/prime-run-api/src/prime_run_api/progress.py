import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .state import RunState

MAX_TOPICS = 64


class Progress(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    component: Literal["trainer", "orchestrator", "uploader", "downloader"]
    stage: str = Field(pattern=r"^[a-z][a-z_]{0,47}$")
    timestamp: float
    current: int | None = Field(None, ge=0, le=2**63 - 1)
    total: int | None = Field(None, ge=0, le=2**63 - 1)
    rate: int | None = Field(None, ge=0, le=2**63 - 1)
    step: int | None = Field(None, ge=0, le=2**53 - 1)
    name: str | None = Field(None, max_length=128)

    def apply(self, state: RunState) -> bool:
        if self.timestamp > time.time() + 60:
            return False
        topic = f"{self.component}:{self.stage}:{self.name or ''}"
        activity = state.data.get("activity", {})
        if self.timestamp <= activity.get(topic, {}).get("timestamp", 0):
            return False
        activity = activity.copy()
        activity.pop(topic, None)
        activity[topic] = self.model_dump(exclude_none=True)
        if len(activity) > MAX_TOPICS:
            del activity[next(iter(activity))]
        changes = {"activity": activity}
        if self.component == "uploader" and self.step is not None and not state.data.get("trainer_done"):
            changes["checkpoints"] = self._upload(state.data["checkpoints"])
        state.update(**changes)
        return True

    def _upload(self, checkpoints: list[dict]) -> list[dict]:
        steps = {c["step"]: c for c in checkpoints}
        if steps.get(self.step, {}).get("complete"):
            return checkpoints
        if self.stage == "upload_failed":
            steps[self.step] = {"step": self.step, "phase": "failed", "complete": False}
        if self.stage == "uploading" and self.current is not None and self.total:
            transfer = {
                "direction": "upload",
                "bytes_total": self.total,
                "bytes_transferred": min(self.current, self.total),
                "rate_bytes_per_sec": self.rate or 0,
            }
            if self.rate:
                transfer["eta_seconds"] = max(0, self.total - self.current) // self.rate
            steps[self.step] = {
                "step": self.step,
                "phase": "uploading",
                "complete": False,
                "size_bytes": self.total,
                "transfer": transfer,
            }
        return [steps[k] for k in sorted(steps)[-20:]]
