import os
import shutil
import sys
from pathlib import Path

from prime_rl.configs.base import copy_validated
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


def router_command(config: RouterConfig) -> list[str]:
    """The prl-router command line for ``config``."""
    if bool(config.prefill_urls) != bool(config.decode_urls):
        raise ValueError("Disaggregated routing requires both prefill_urls and decode_urls.")
    if config.worker_urls and config.prefill_urls:
        raise ValueError("Specify either worker_urls or prefill_urls/decode_urls, not both.")
    if not (config.worker_urls or config.prefill_urls):
        raise ValueError("The router needs engine URLs: worker_urls, or prefill_urls and decode_urls.")
    cmd = [
        router_binary(),
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--intra-node-data-parallel-size",
        str(config.intra_node_data_parallel_size),
        "--session-ttl-secs",
        str(config.router.session_ttl_s),
        "--pd-turn-retries",
        str(config.router.pd_turn_retries),
        "--threads",
        str(config.router.threads),
    ]
    if config.prometheus_port is not None:
        cmd += ["--prometheus-port", str(config.prometheus_port)]
    if config.pd_bidirectional_ttl_s is not None:
        cmd += ["--pd-bidirectional-ttl-secs", str(config.pd_bidirectional_ttl_s)]
    if config.worker_urls:
        cmd += ["--worker-urls", *config.worker_urls]
    else:
        cmd += ["--prefill-urls", *config.prefill_urls, "--decode-urls", *config.decode_urls]
    return cmd


def wire_router(config: RouterConfig, wiring: Wiring) -> RouterConfig:
    """``config`` with the URL of every API server of its ``engines``, unless it lists URLs itself. A router of a
    run on several machines binds every interface, because its clients dial its host from ``PRL_HOSTS``."""
    update = {} if wiring.is_local else {"host": "0.0.0.0"}
    if not (config.worker_urls or config.prefill_urls or config.decode_urls):
        urls: dict[str | None, list[str]] = {None: [], "prefill": [], "decode": []}
        for engine in config.engines:
            urls[engine.role] += engine.urls(wiring.nodes(engine.component))
        update |= {"worker_urls": urls[None], "prefill_urls": urls["prefill"], "decode_urls": urls["decode"]}
    return copy_validated(config, **update) if update else config


def main() -> None:
    config = cli(RouterConfig)
    start_component("Router", config)
    config = wire_router(config, Wiring.from_env())
    cmd = router_command(config)
    sys.stdout.flush()
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
