from dataclasses import dataclass

from prime_rl.configs.components.engine.vllm import VllmConfig

NIXL_SIDE_CHANNEL_BASE_PORT = 5600
"""NIXL side channel port of the first API server on a node of a disaggregated engine. Server ``k`` uses this plus
``k``."""
MODELEXPRESS_BASE_PORTS = {"MX_METADATA_PORT": 5855, "MX_WORKER_GRPC_PORT": 6855}
"""Where ModelExpress' loader listens for engines that copy the weights: on these ports, plus the index of the GPU. Its
own defaults, 5555 and 6555, are those of the rollout transport and of the trainer's manifests."""


@dataclass(frozen=True)
class EngineLayout:
    """The data parallelism of one engine: its ranks in total and per node, and its API servers."""

    data_parallel_size: int
    data_parallel_size_local: int | None
    api_server_count: int


def engine_layout(
    vllm: VllmConfig, gpus_per_node: int | None = None, nodes: int = 1, pin_local: bool = True
) -> EngineLayout:
    """The data parallelism of an engine on ``nodes`` nodes with ``gpus_per_node`` GPUs each: one rank per
    ``tensor_parallel_size`` GPUs. An explicit size must match it. ``pin_local`` sets ``data_parallel_size_local``
    for an engine whose launcher starts it per node. Without ``gpus_per_node``, the engine runs the sizes of its
    config, and ``auto`` is one rank.

    The API servers default to one per local rank. In-memory weight transfer waits for all
    ``data_parallel_size * tensor_parallel_size`` workers, and vLLM starts only ``api_server_count *
    tensor_parallel_size`` per node, so fewer servers deadlock the transfer. LoRA runs one API server, a vLLM limit.
    """
    tp = vllm.tensor_parallel_size
    if gpus_per_node is None:
        dp = 1 if vllm.data_parallel_size == "auto" else vllm.data_parallel_size
        dp_local = vllm.data_parallel_size_local
    else:
        if gpus_per_node % tp != 0:
            raise ValueError(
                f"The engine's {gpus_per_node} GPUs per node must be divisible by "
                f"inference.vllm.tensor_parallel_size ({tp})."
            )
        fit_local = gpus_per_node // tp
        dp = nodes * fit_local
        for name, value, fit, scope in (
            ("data_parallel_size", vllm.data_parallel_size, dp, "ranks"),
            ("data_parallel_size_local", vllm.data_parallel_size_local, fit_local, "ranks per node"),
        ):
            if value not in ("auto", None, fit):
                raise ValueError(
                    f"inference.vllm.{name} ({value}) does not fill the engine's GPUs: {gpus_per_node} GPUs on "
                    f"each of {nodes} node(s) at tensor_parallel_size {tp} give {fit} {scope}. Remove it to fill the GPUs."
                )
        dp_local = fit_local if pin_local else vllm.data_parallel_size_local
    if vllm.api_server_count != "auto":
        api = vllm.api_server_count
    elif vllm.enable_lora:
        api = 1
    else:
        api = dp_local or dp
    return EngineLayout(dp, dp_local, api)


def set_engine_layout(vllm: VllmConfig, layout: EngineLayout) -> None:
    """Write ``layout`` into ``vllm``."""
    vllm.data_parallel_size = layout.data_parallel_size
    vllm.data_parallel_size_local = layout.data_parallel_size_local
    vllm.api_server_count = layout.api_server_count
