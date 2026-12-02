import os
import resource

from prime_rl.configs.components.router import RouterConfig
from prime_rl.utils.config import cli


def router_command(config: RouterConfig) -> list[str]:
    """The vllm-router command line for ``config``."""
    is_pd = bool(config.prefill_urls or config.decode_urls)
    if is_pd:
        if config.worker_urls:
            raise ValueError("Specify either worker_urls or prefill_urls/decode_urls, not both.")
        if not config.prefill_urls or not config.decode_urls:
            raise ValueError("Disaggregated routing requires both prefill_urls and decode_urls.")
    elif not config.worker_urls:
        raise ValueError("Colocated routing requires at least one entry in worker_urls.")

    cmd = [
        "vllm-router",
        "--policy",
        config.router.policy,
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--request-id-headers",
        "x-session-id",
        "--request-timeout-secs",
        str(config.router.request_timeout_secs),
        "--worker-startup-timeout-secs",
        "4200",
        # Default 30s check interval delays initial engine admission.
        "--worker-startup-check-interval",
        "1",
    ]
    if config.prometheus_port is not None:
        cmd.extend(["--prometheus-port", str(config.prometheus_port)])

    if is_pd:
        cmd.append("--vllm-pd-disaggregation")
        for url in config.prefill_urls:
            cmd.extend(["--prefill", url])
        for url in config.decode_urls:
            cmd.extend(["--decode", url])
        if config.intra_node_data_parallel_size > 1:
            cmd.extend(["--intra-node-data-parallel-size", str(config.intra_node_data_parallel_size)])
        cmd.extend(["--pd-turn-retries", str(config.router.pd_turn_retries)])
        if config.pd_bidirectional_ttl_s is not None:
            cmd.extend(["--pd-bidirectional-kv", "--pd-bidirectional-ttl-secs", str(config.pd_bidirectional_ttl_s)])
    else:
        cmd.extend(
            ["--intra-node-data-parallel-size", str(config.intra_node_data_parallel_size), "--worker-urls"]
            + config.worker_urls
        )

    return cmd


def main() -> None:
    cmd = router_command(cli(RouterConfig))
    # The router holds a socket per in-flight request; a 1024 soft limit runs out at ~500.
    _, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard_nofile, hard_nofile))
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
