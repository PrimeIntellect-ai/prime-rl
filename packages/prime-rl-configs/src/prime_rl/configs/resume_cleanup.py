from pathlib import Path

from pydantic import ConfigDict, Field

from prime_rl.configs.shared import BaseCheckpointConfig, ResumeConfig, RunConfig
from prime_rl.utils.config import BaseConfig, default_output_dir


class ResumeCleanupConfig(BaseConfig):
    model_config = ConfigDict(extra="ignore")

    output_dir: Path = Field(default_factory=default_output_dir)
    run: RunConfig | None = None
    ckpt: BaseCheckpointConfig | None = None
    resume: ResumeConfig | None = None
    eval_resume_file: Path | None = None

    @property
    def run_dir(self) -> Path:
        if self.run is not None and self.run.dir:
            return self.output_dir / self.run.dir
        return self.output_dir

    @property
    def checkpoint_root(self) -> Path:
        return (self.ckpt.output_dir if self.ckpt else None) or self.run_dir
