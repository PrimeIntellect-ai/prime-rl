"""Start the trainer's ranks on this node: ``python -m prime_rl.components.torchrun <module> @ <trainer JSON>``.

It does the trainer's startup (``prime_rl.utils.startup``), then runs ``torchrun`` with one rank per visible GPU and
finds its peers in the wiring (``prime_rl.utils.wiring``): a single-node trainer meets on localhost, a multi-node one
at port 29500 of its first node.
"""

import os
import sys
import uuid

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.base import RENDEZVOUS_PORT
from prime_rl.configs.components.trainer.pretrain import PretrainTrainerConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.utils.config import cli
from prime_rl.utils.pathing import pinned_attempt_dirs
from prime_rl.utils.process import get_physical_gpu_ids
from prime_rl.utils.rdma import rdma_net_devices
from prime_rl.utils.startup import start_component, trainer_env
from prime_rl.utils.utils import get_free_port
from prime_rl.utils.wiring import Wiring

SHUTDOWN_MARGIN_S = 15
"""torchrun kills the ranks this long before the launcher kills torchrun, so no rank outlives it: the ranks run in
sessions of their own, out of reach of the launcher's signal to torchrun's process group."""
TRAINERS = (TrainerConfig, SFTTrainerConfig, PretrainTrainerConfig)


def torchrun_command(
    module: str,
    config_args: list[str],
    ranks_filter: list[int],
    wiring: Wiring,
    gpus: int,
    stop_grace_s: int,
) -> list[str]:
    attempt = pinned_attempt_dirs()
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
        # On SIGTERM torchrun forwards it to the ranks, and kills them once this time passes.
        f"--shutdown-timeout={max(stop_grace_s - SHUTDOWN_MARGIN_S, 0)}",
        # Every rank logs to a file; only the ranks in the filter also log to stdout. Without an attempt, torchrun
        # keeps the files in a temporary dir.
        *([f"--log-dir={attempt[1] / 'trainer' / 'torchrun'}"] if attempt is not None else []),
        f"--local-ranks-filter={','.join(map(str, ranks_filter))}",
        "--redirects=3",
        "--tee=3",
        "-m",
        module,
        *config_args,
    ]


def trainer_defaults(config: TrainerConfig | SFTTrainerConfig | PretrainTrainerConfig) -> dict[str, str]:
    """Env defaults of a trainer node, with the network devices ModelExpress may use."""
    env = trainer_env()
    if config.weight_broadcast is not None and config.weight_broadcast.type == "modelexpress":
        env["UCX_NET_DEVICES"] = rdma_net_devices()
        if config.weight_broadcast.elastic and config.weight_broadcast.staging_mode == "IN_PLACE":
            # MX registers each shard against one CUDA allocation. Expandable segments can split a shard.
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    return env


def main() -> None:
    module, config_args = sys.argv[1], sys.argv[2:]
    config_class = next(cls for cls in TRAINERS if cls.command[-1] == module)
    config = cli(config_class, args=config_args)
    start_component("TrainerLauncher", config, trainer_defaults(config))
    command = torchrun_command(
        module,
        config_args,
        config.log.ranks_filter,
        Wiring.from_env(),
        len(get_physical_gpu_ids()),
        config.stop_grace_s(),
    )
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
