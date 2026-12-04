"""The Mooncake store master of ``mooncake-master.json``: one master and HTTP metadata server, which every engine
node of the run joins its store client to."""

import os

from prime_rl.configs.components.mooncake_master import MASTER_PORT, METADATA_PORT, MooncakeMasterConfig
from prime_rl.utils.config import cli
from prime_rl.utils.startup import start_component


def master_command(config: MooncakeMasterConfig) -> list[str]:
    command = [
        "mooncake_master",
        f"-rpc_port={MASTER_PORT}",
        "-enable_http_metadata_server",
        "-http_metadata_server_host=0.0.0.0",
        f"-http_metadata_server_port={METADATA_PORT}",
        f"-default_kv_lease_ttl={int(config.lease_ttl_s * 1000)}",
    ]
    if config.disk_path is not None:
        command += ["-enable_offload=true", f"-root_fs_dir={config.disk_path}"]
    return command


def main() -> None:
    config = cli(MooncakeMasterConfig)
    start_component("MooncakeMaster", config)
    if config.disk_path is not None:
        config.disk_path.mkdir(parents=True, exist_ok=True)
    command = master_command(config)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
