import os

from prime_rl.configs.inference import (
    DisaggregatedInferenceDeploymentConfig,
    InferenceDeploymentConfig,
    RouterConfig,
    VllmRouterConfig,
)
from prime_rl.configs.router import RouterEntrypointConfig
from prime_rl.utils.config import cli


def build_vllm_router_cmd(
    *,
    router: RouterConfig | None,
    host: str,
    port: int,
    intra_node_dp: int,
    worker_urls: list[str] | None = None,
    prefill_urls: list[str] | None = None,
    decode_urls: list[str] | None = None,
    deployment: InferenceDeploymentConfig | None = None,
    prometheus_port: int | None = None,
) -> list[str]:
    resolved_router = router if router is not None else VllmRouterConfig()
    if not isinstance(resolved_router, VllmRouterConfig):
        raise ValueError(
            f"Unsupported router type {resolved_router.type!r}; the router entrypoint supports 'vllm-router' only."
        )

    workers = list(worker_urls or [])
    prefills = list(prefill_urls or [])
    decodes = list(decode_urls or [])
    is_pd = bool(prefills or decodes)
    if is_pd:
        if workers:
            raise ValueError("Specify either worker_urls or prefill_urls/decode_urls, not both.")
        if not prefills or not decodes:
            raise ValueError("Disaggregated routing requires both prefill_urls and decode_urls.")
    elif not workers:
        raise ValueError("Colocated routing requires at least one entry in worker_urls.")

    cmd = [
        "vllm-router",
        "--policy",
        resolved_router.policy,
        "--host",
        host,
        "--port",
        str(port),
        "--request-id-headers",
        "x-session-id",
        "--request-timeout-secs",
        str(resolved_router.request_timeout_secs),
        "--worker-startup-timeout-secs",
        "4200",
        # Default 30s check interval delays initial engine admission.
        "--worker-startup-check-interval",
        "1",
    ]
    if prometheus_port is not None:
        cmd.extend(["--prometheus-port", str(prometheus_port)])

    if is_pd:
        cmd.append("--vllm-pd-disaggregation")
        for url in prefills:
            cmd.extend(["--prefill", url])
        for url in decodes:
            cmd.extend(["--decode", url])
        if intra_node_dp > 1:
            cmd.extend(["--intra-node-data-parallel-size", str(intra_node_dp)])
        cmd.extend(["--pd-turn-retries", str(resolved_router.pd_turn_retries)])
        if isinstance(deployment, DisaggregatedInferenceDeploymentConfig) and deployment.bidirectional_kv_transfer:
            cmd.extend(
                [
                    "--pd-bidirectional-kv",
                    "--pd-bidirectional-ttl-secs",
                    str(deployment.bidirectional_kv_transfer.effective_router_ttl_s),
                ]
            )
    else:
        cmd.extend(["--intra-node-data-parallel-size", str(intra_node_dp), "--worker-urls", *workers])

    return cmd


def router_command(config: RouterEntrypointConfig) -> list[str]:
    intra_node_dp = (
        config.intra_node_data_parallel_size or config.vllm.data_parallel_size_local or config.vllm.data_parallel_size
    )
    return build_vllm_router_cmd(
        router=config.router,
        host=config.server.host or "0.0.0.0",
        port=config.server.port,
        intra_node_dp=intra_node_dp,
        worker_urls=config.worker_urls,
        prefill_urls=config.prefill_urls,
        decode_urls=config.decode_urls,
        deployment=config.deployment,
        prometheus_port=config.prometheus_port,
    )


def main() -> None:
    cmd = router_command(cli(RouterEntrypointConfig))
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
