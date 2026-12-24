import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from prime_rl.configs.entrypoints.pretrain import PretrainConfig
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.monitors.prime import launch_run


def main() -> None:
    """``python -m prime_rl.entrypoints.run_owner {rl,sft,pretrain} <config> <command...>``: run a
    SLURM job's node agents (the node agent of a single-node job, or the job step on several nodes)
    as the owner of its Prime run (``launch_run``). The command's clean exit finishes the run; its
    non-zero exit, or SLURM's SIGTERM on cancel or time limit, fails it."""
    kind, path, *command = sys.argv[1:]
    config_cls = {"rl": RLConfig, "sft": SFTConfig, "pretrain": PretrainConfig}[kind]
    config = config_cls.model_validate_json(Path(path).read_text())
    prime = config.monitors.prime
    step: subprocess.Popen | None = None

    def forward(signum: int, frame: Any) -> None:
        if step is not None:
            step.send_signal(signum)

    def terminate(signum: int, frame: Any) -> None:
        # srun relays the signal to the step's tasks, which tear down on their own
        # (e.g. finish an in-flight checkpoint); a later SIGTERM only reaches srun.
        forward(signum, frame)
        signal.signal(signal.SIGTERM, forward)
        raise SystemExit(128 + signum) from RuntimeError("SLURM terminated the job")

    signal.signal(signal.SIGTERM, terminate)
    try:
        with launch_run(config, prime):
            # Started inside launch_run, so the step inherits the run's $PRL_RUN_ID.
            step = subprocess.Popen(command)
            code = step.wait()
            if code != 0:
                raise SystemExit(code) from RuntimeError(f"The SLURM job step exited with code {code}")
    finally:
        # The batch script must outlive the step: SLURM ends the job's steps with it.
        if step is not None:
            step.wait()


if __name__ == "__main__":
    main()
