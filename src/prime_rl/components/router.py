import hashlib
import itertools
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from prime_rl.configs.base import copy_validated
from prime_rl.configs.components.router import EPP_METRICS_PORT, LlmdRouterConfig, RouterConfig, VllmRouterConfig
from prime_rl.utils.config import cli
from prime_rl.utils.llmd import LLMD_POOL, llmd_env
from prime_rl.utils.logger import get_logger
from prime_rl.utils.startup import start_component
from prime_rl.utils.wiring import Wiring

EPP_GRPC_PORT = 9002
# Not 9003: mooncake_master serves its metrics there and can share the router's node.
EPP_GRPC_HEALTH_PORT = 9013
ENVOY_ADMIN_PORT = 9901
RESOLVE_TIMEOUT_S = 600.0
"""How long the router waits for an engine host's name to resolve: the pods of a run start at once, so a peer's
DNS record can appear after the router starts."""
RESOLVE_INTERVAL_S = 2.0
# Envoy's default circuit breakers (~1024) reset requests at high inflight concurrency.
UNLIMITED_CIRCUIT_BREAKERS = {
    "thresholds": [
        {
            "priority": priority,
            "max_connections": 100000,
            "max_pending_requests": 100000,
            "max_requests": 100000,
            "max_retries": 1000,
        }
        for priority in ("DEFAULT", "HIGH")
    ]
}


def is_disaggregated(config: RouterConfig) -> bool:
    """Whether ``config`` routes to prefill and decode engines. Raises for an incomplete set of engine URLs."""
    if config.prefill_urls or config.decode_urls:
        if config.worker_urls:
            raise ValueError("Specify either worker_urls or prefill_urls/decode_urls, not both.")
        if not config.prefill_urls or not config.decode_urls:
            raise ValueError("Disaggregated routing requires both prefill_urls and decode_urls.")
        return True
    if not config.worker_urls:
        raise ValueError("Colocated routing requires at least one entry in worker_urls.")
    return False


def router_command(config: RouterConfig) -> list[str]:
    """The vllm-router command line for ``config``."""
    assert isinstance(config.router, VllmRouterConfig)
    is_pd = is_disaggregated(config)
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
            if config.pd_bidirectional_image_token_id is not None:
                cmd.extend(["--pd-bidirectional-image-token-id", str(config.pd_bidirectional_image_token_id)])
    else:
        cmd.extend(
            ["--intra-node-data-parallel-size", str(config.intra_node_data_parallel_size), "--worker-urls"]
            + config.worker_urls
        )

    return cmd


def _resolve_ipv4(host: str, url: str) -> str:
    deadline = time.monotonic() + RESOLVE_TIMEOUT_S
    for attempt in itertools.count():
        try:
            # llm-d's file discovery takes IPv4 addresses only.
            return socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
        except socket.gaierror as e:
            if time.monotonic() >= deadline:
                raise ValueError(f"Cannot resolve the host of engine URL {url!r} to an IPv4 address: {e}") from e
            if attempt == 0:
                get_logger().warning(f"Cannot resolve {host!r} yet ({e}), retrying for {RESOLVE_TIMEOUT_S:.0f} s")
            time.sleep(RESOLVE_INTERVAL_S)


def _endpoint(name: str, url: str, role: str | None = None, port_offset: int = 0) -> dict[str, Any]:
    parts = urlsplit(url)
    if parts.hostname is None or parts.port is None:
        raise ValueError(f"Engine URL {url!r} needs a host and a port.")
    address = _resolve_ipv4(parts.hostname, url)
    labels = {"llm-d.ai/pool": LLMD_POOL}
    if role is not None:
        labels["llm-d.ai/role"] = role
    return {
        "name": name,
        "address": address,
        "port": str(parts.port + port_offset),
        "namespace": "default",
        "labels": labels,
    }


def llmd_endpoints(config: RouterConfig) -> list[dict[str, Any]]:
    """One llm-d endpoint per engine URL. Under P/D, a decode endpoint is the pd-sidecar in front of the engine."""
    llmd = config.router
    assert isinstance(llmd, LlmdRouterConfig)
    if not is_disaggregated(config):
        return [_endpoint(f"backend-{i}", url) for i, url in enumerate(config.worker_urls)]
    if config.decode_port is None:
        raise ValueError("Disaggregated llm-d routing needs decode_port to find the pd-sidecar of each decode engine.")
    sidecar_offset = llmd.decode_sidecar_port - config.decode_port
    return [_endpoint(f"prefill-{i}", url, "prefill") for i, url in enumerate(config.prefill_urls)] + [
        _endpoint(f"decode-{i}", url, "decode", sidecar_offset) for i, url in enumerate(config.decode_urls)
    ]


def _profile(name: str, scorers: dict[str, float], filter_ref: str | None = None) -> dict[str, Any]:
    plugins = [{"pluginRef": filter_ref}] if filter_ref else []
    plugins += [{"pluginRef": scorer, "weight": weight} for scorer, weight in scorers.items()]
    return {"name": name, "plugins": [*plugins, {"pluginRef": "max-score-picker"}]}


def epp_config(config: RouterConfig, endpoints_path: Path) -> dict[str, Any]:
    """The llm-d Endpoint Picker config. The vllmhttp parser also parses ``/inference/v1/generate`` (token ids),
    so prefix-cache scoring covers the OpenAI and the token-in routes."""
    llmd = config.router
    assert isinstance(llmd, LlmdRouterConfig)
    plugins: list[dict[str, Any]] = [
        {"name": "file-disc", "type": "file-discovery", "parameters": {"path": str(endpoints_path), "watchFile": True}},
        {"name": "vllmhttp-parser", "type": "vllmhttp-parser"},
    ]
    if is_disaggregated(config):
        # A request with at least non_cached_tokens uncached prompt tokens runs the prefill profile first.
        plugins += [
            {
                "name": "pd-decider",
                "type": "prefix-based-pd-decider",
                "parameters": {"nonCachedTokens": llmd.non_cached_tokens},
            },
            {
                "name": "profile-handler",
                "type": "disagg-profile-handler",
                "parameters": {"deciders": {"prefill": "pd-decider"}},
            },
            {"type": "prefill-filter"},
            {"type": "decode-filter"},
        ]
        scorers = [*dict.fromkeys([*llmd.prefill_scorers, *llmd.decode_scorers])]
        profiles = [
            _profile("prefill", llmd.prefill_scorers, "prefill-filter"),
            _profile("decode", llmd.decode_scorers, "decode-filter"),
        ]
        handler = []
    else:
        scorers = [*llmd.scorers]
        profiles = [_profile("default", llmd.scorers)]
        handler = [{"type": "single-profile-handler"}]
    plugins += [{"type": scorer} for scorer in scorers] + [{"type": "max-score-picker"}] + handler
    return {
        "apiVersion": "inference.networking.x-k8s.io/v1alpha1",
        "kind": "EndpointPickerConfig",
        "plugins": plugins,
        "schedulingProfiles": profiles,
        "requestHandler": {"parser": {"pluginRef": "vllmhttp-parser"}},
        "dataLayer": {"discovery": {"pluginRef": "file-disc"}},
    }


def envoy_config(config: RouterConfig) -> dict[str, Any]:
    """The Envoy data plane. The EPP picks an endpoint per request (ext_proc) and names it in the
    ``x-gateway-destination-endpoint`` header, which the ORIGINAL_DST cluster routes to."""
    route = {"cluster": "backend_cluster", "timeout": "0s", "idle_timeout": "86400s"}
    ext_proc = {
        "@type": "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor",
        "grpc_service": {"envoy_grpc": {"cluster_name": "epp_cluster"}, "timeout": "10s"},
        "processing_mode": {
            "request_header_mode": "SEND",
            "response_header_mode": "SEND",
            "request_body_mode": "FULL_DUPLEX_STREAMED",
            "response_body_mode": "FULL_DUPLEX_STREAMED",
            "request_trailer_mode": "SEND",
            "response_trailer_mode": "SEND",
        },
        "message_timeout": "1000s",
    }
    connection_manager = {
        "@type": "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
        "stat_prefix": "prime_rl",
        "codec_type": "AUTO",
        "stream_idle_timeout": "0s",
        "request_timeout": "0s",
        "route_config": {
            "virtual_hosts": [
                {
                    "name": "prime_rl",
                    "domains": ["*"],
                    "routes": [
                        {"match": {"prefix": "/v1/"}, "route": route},
                        {"match": {"prefix": "/inference/v1/"}, "route": route},
                    ],
                }
            ]
        },
        "http_filters": [
            {"name": "envoy.filters.http.ext_proc", "typed_config": ext_proc},
            {
                "name": "envoy.filters.http.router",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.filters.http.router.v3.Router",
                    "suppress_envoy_headers": True,
                },
            },
        ],
    }
    epp_endpoint = {"endpoint": {"address": {"socket_address": {"address": "127.0.0.1", "port_value": EPP_GRPC_PORT}}}}
    return {
        "admin": {"address": {"socket_address": {"address": "127.0.0.1", "port_value": ENVOY_ADMIN_PORT}}},
        "static_resources": {
            "listeners": [
                {
                    "name": "prime_rl",
                    "address": {"socket_address": {"address": config.host, "port_value": config.port}},
                    "filter_chains": [
                        {
                            "filters": [
                                {
                                    "name": "envoy.filters.network.http_connection_manager",
                                    "typed_config": connection_manager,
                                }
                            ]
                        }
                    ],
                }
            ],
            "clusters": [
                {
                    "name": "backend_cluster",
                    "type": "ORIGINAL_DST",
                    "lb_policy": "CLUSTER_PROVIDED",
                    "original_dst_lb_config": {
                        "use_http_header": True,
                        "http_header_name": "x-gateway-destination-endpoint",
                    },
                    "connect_timeout": "5s",
                    "circuit_breakers": UNLIMITED_CIRCUIT_BREAKERS,
                },
                {
                    "name": "epp_cluster",
                    "type": "STRICT_DNS",
                    "typed_extension_protocol_options": {
                        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                            "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions",
                            "explicit_http_config": {"http2_protocol_options": {}},
                        }
                    },
                    "load_assignment": {"cluster_name": "epp_cluster", "endpoints": [{"lb_endpoints": [epp_endpoint]}]},
                    "connect_timeout": "5s",
                    # ext_proc calls are 1:1 with inflight requests.
                    "circuit_breakers": UNLIMITED_CIRCUIT_BREAKERS,
                },
            ],
        },
    }


def llmd_commands(config: RouterConfig, config_dir: Path) -> list[list[str]]:
    """Write the llm-d configs to ``config_dir`` and return the EPP and Envoy command lines."""
    endpoints_path = config_dir / "endpoints.yaml"
    endpoints_path.write_text(yaml.safe_dump({"endpoints": llmd_endpoints(config)}, sort_keys=False))
    (config_dir / "epp.yaml").write_text(yaml.safe_dump(epp_config(config, endpoints_path), sort_keys=False))
    (config_dir / "envoy.yaml").write_text(yaml.safe_dump(envoy_config(config), sort_keys=False))
    epp = [
        "epp",
        "--pool-name",
        LLMD_POOL,
        "--pool-namespace",
        "slurm",
        "--config-file",
        str(config_dir / "epp.yaml"),
        "--grpc-port",
        str(EPP_GRPC_PORT),
        "--grpc-health-port",
        str(EPP_GRPC_HEALTH_PORT),
        "--metrics-port",
        str(config.prometheus_port or EPP_METRICS_PORT),
        "--secure-serving=false",
        "--metrics-endpoint-auth=false",
        "--tracing=false",
    ]
    return [epp, ["envoy", "-c", str(config_dir / "envoy.yaml")]]


def run_llmd(config: RouterConfig) -> int:
    """Run the llm-d EPP and Envoy until one of them exits, and return a non-zero exit code: the router is a
    service, so any exit is a failure."""
    env = llmd_env()
    with tempfile.TemporaryDirectory(prefix="prime-rl-llmd-") as config_dir:
        processes = [subprocess.Popen(cmd, env=env) for cmd in llmd_commands(config, Path(config_dir))]

        def stop(signum, _frame):
            for process in processes:
                process.terminate()
            for process in processes:
                process.wait()
            sys.exit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        while (exited := next((p for p in processes if p.poll() is not None), None)) is None:
            time.sleep(1)
        for process in processes:
            process.terminate()
            process.wait()
        return exited.returncode or 1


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


INLINE_ROUTER_SHA256 = "63cfd8c4392cc9b31d2257cce384fedb7c14993ae4e99b8394911b1bb81a54c1"


def stage_inline_router(root: Path) -> str:
    """Stage a verified executable locally even if the shared volume is mounted noexec."""
    source = root / INLINE_ROUTER_SHA256 / "vllm-router"
    binary = source.read_bytes()
    if hashlib.sha256(binary).hexdigest() != INLINE_ROUTER_SHA256:
        raise RuntimeError("Inline image router failed its SHA-256 integrity check")
    executable = Path(tempfile.mkdtemp(prefix="pd-inline-")) / "vllm-router"
    executable.write_bytes(binary)
    executable.chmod(0o700)
    get_logger().info(f"Verified inline image router {INLINE_ROUTER_SHA256} for bidirectional P/D")
    return str(executable)


def main() -> None:
    config = cli(RouterConfig)
    start_component("Router", config)
    config = wire_router(config, Wiring.from_env())
    if isinstance(config.router, LlmdRouterConfig):
        sys.exit(run_llmd(config))
    cmd = router_command(config)
    if "--pd-bidirectional-image-token-id" in cmd:
        cmd[0] = stage_inline_router(Path("/volume/router-builds"))
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
