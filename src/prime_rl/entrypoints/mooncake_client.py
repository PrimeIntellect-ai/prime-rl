"""One node's Mooncake store client, for launchers that run several engine processes per node.

The SLURM templates run one ``inference`` per DP rank, so the client can't start inside
``inference_local`` there: every rank would start one on the same port. The template runs this
once per node instead, from the node's resolved engine config, in the background. It waits for the
master, starts ``mooncake_client`` when the role contributes DRAM, writes the standalone-store JSON
to ``MOONCAKE_CONFIG_PATH`` (the template waits for that file before it starts the ranks), and
stays in the foreground for as long as the client runs, so a client that dies fails the job.
"""

import signal
import sys

from prime_rl.configs.inference import MooncakeKVCacheOffloadConfig
from prime_rl.configs.mooncake import MooncakeClientEntrypointConfig
from prime_rl.entrypoints.mooncake import setup_mooncake_client
from prime_rl.utils.config import cli
from prime_rl.utils.process import cleanup_processes


def main() -> None:
    config = cli(MooncakeClientEntrypointConfig)
    offload = config.kv_cache_offload
    if not isinstance(offload, MooncakeKVCacheOffloadConfig):
        raise ValueError("mooncake_client needs a config whose kv_cache_offload is of type mooncake.")
    client = setup_mooncake_client(offload, master_host=config.master_host)
    if client is None:
        # A role with cpu.num_bytes = 0 only reads the pool: the config is written, nothing runs.
        return

    def stop(signum, _frame):
        cleanup_processes([client])
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sys.exit(client.wait())


if __name__ == "__main__":
    main()
