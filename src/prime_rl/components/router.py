import os
import shutil
import sys
from pathlib import Path

from prime_rl.configs.components.router import RouterConfig
from prime_rl.utils.config import cli
from prime_rl.utils.startup import start_component
from prime_rl.utils.wiring import Wiring

ROUTER_BIN_VAR = "PRL_ROUTER_BIN"


def router_binary() -> str:
    """``$PRL_ROUTER_BIN``, else the ``prl-router`` the environment's wheel installed, else ``prl-router`` on the PATH."""
    if binary := os.environ.get(ROUTER_BIN_VAR):
        return binary
    installed = Path(sys.executable).parent / "prl-router"
    if installed.is_file():
        return str(installed)
    if binary := shutil.which("prl-router"):
        return binary
    raise FileNotFoundError(
        f"prl-router not found: `uv sync` installs it on Linux, or point {ROUTER_BIN_VAR} at a build of "
        "packages/prl-router."
    )


def router_command(config: RouterConfig, wiring: Wiring) -> list[str]:
    """The prl-router command line for ``config``, with the URL of every API server of its ``engines``. A router of a
    run on several machines binds every interface, because its clients dial its host from ``PRL_HOSTS``."""
    cmd = [
        router_binary(),
        "--host",
        config.host if wiring.is_local else "0.0.0.0",
        "--port",
        str(config.port),
        "--intra-node-data-parallel-size",
        str(config.intra_node_data_parallel_size),
    ]
    if config.elastic:
        cmd.append("--elastic")
    if config.prometheus_port is not None:
        cmd += ["--prometheus-port", str(config.prometheus_port)]
    if config.pd_bidirectional_ttl_s is not None:
        cmd += ["--pd-bidirectional-ttl-secs", str(config.pd_bidirectional_ttl_s)]
    for flag, role in (("--worker-urls", None), ("--prefill-urls", "prefill"), ("--decode-urls", "decode")):
        engines = [engine for engine in config.engines if engine.role == role]
        if engines:
            cmd += [flag, *(url for engine in engines for url in engine.urls(wiring.nodes(engine.component)))]
    return cmd


def main() -> None:
    config = cli(RouterConfig)
    start_component("Router", config)
    cmd = router_command(config, Wiring.from_env())
    sys.stdout.flush()
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
