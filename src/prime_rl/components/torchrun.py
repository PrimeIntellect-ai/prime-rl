"""Start the trainer's ranks on this node: ``python -m prime_rl.components.torchrun <module> @ <trainer JSON>``.

It runs ``torchrun`` with one rank per visible GPU and finds its peers in the wiring (``prime_rl.utils.wiring``):
a single-node trainer meets on localhost, a multi-node one at port 29500 of its first node.
"""

import json
import os
import sys
import uuid
from pathlib import Path

from prime_rl.utils.process import get_physical_gpu_ids
from prime_rl.utils.utils import get_free_port
from prime_rl.utils.wiring import Wiring

RENDEZVOUS_PORT = 29500


def torchrun_command(module: str, config_args: list[str], wiring: Wiring, gpus: int, log_dir: Path) -> list[str]:
    config_path = Path(config_args[config_args.index("@") + 1])
    ranks_filter = json.loads(config_path.read_text())["log"]["ranks_filter"]
    nodes = len(wiring.nodes("trainer"))
    if nodes == 1:
        endpoint, run_id = f"localhost:{get_free_port()}", uuid.uuid4().hex
    else:
        endpoint, run_id = f"{wiring.host('trainer', 0)}:{RENDEZVOUS_PORT}", os.environ["PRL_RUN_ID"]
    return [
        "torchrun",
        "--role=trainer",
        f"--nnodes={nodes}",
        f"--node-rank={wiring.node_rank}",
        f"--nproc-per-node={gpus}",
        f"--rdzv-endpoint={endpoint}",
        f"--rdzv-id={run_id}",
        # Every rank logs to a file; only the ranks in the filter also log to stdout.
        f"--log-dir={log_dir / 'trainer' / 'torchrun'}",
        f"--local-ranks-filter={','.join(map(str, ranks_filter))}",
        "--redirects=3",
        "--tee=3",
        "-m",
        module,
        *config_args,
    ]


def main() -> None:
    module, config_args = sys.argv[1], sys.argv[2:]
    log_dir = Path(os.environ.get("PRL_ATTEMPT_LOG_DIR", "logs"))
    command = torchrun_command(module, config_args, Wiring.from_env(), len(get_physical_gpu_ids()), log_dir)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
