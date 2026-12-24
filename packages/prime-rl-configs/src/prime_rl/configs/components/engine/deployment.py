from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.configs.blocks.run import EnvVars
from prime_rl.configs.components.engine.kv_cache import KVCacheOffloadConfig, SpillToStoreConfig


class BidirectionalKVTransferConfig(BaseConfig):
    """Bidirectional NIXL KV transfer for multi-turn P/D (vLLM ``bidirectional_kv_xfer``).

    After a turn, decode keeps the turn's KV blocks (prompt and completion) for ``decode_blocks_ttl_s``. The router
    remembers them per session (``x-session-id``) and hands them to the next turn's prefill, which reads them from
    decode over NIXL and computes only the new tokens, instead of recomputing the conversation. Each handle is used at
    most once: decode frees the blocks after the first read, so a retried turn falls back to a plain prefill."""

    decode_blocks_ttl_s: int = Field(480, ge=1)
    """How long decode keeps a finished turn's blocks for the next turn (``decoder_kv_blocks_ttl``). Retained blocks
    occupy decode's KV cache until read or expired, so a long TTL with many idle sessions costs decode capacity."""

    image_token_id: int | None = Field(None, ge=0, le=2**32 - 1)
    """Opt into reverse KV reuse for inline images. Set to the model's single unexpanded image pad token ID.
    Requires a router with --pd-bidirectional-image-token-id and identical image processing on every engine."""

    router_ttl_s: int | None = Field(None, ge=1)
    """How long the router keeps a session's decode handle. Must be shorter than ``decode_blocks_ttl_s`` so the router
    never hands out blocks decode has already released. Defaults to ``decode_blocks_ttl_s`` minus 30 s, or to
    ``spill_to_store.fetchable_for_s`` with a spill."""

    spill_to_store: SpillToStoreConfig | None = None
    """Spill expiring turns to the Mooncake store. The router then keeps handles for
    ``spill_to_store.fetchable_for_s``, past the lease: prefill finds such a handle expired and reads the store."""

    @property
    def effective_router_ttl_s(self) -> int:
        if self.router_ttl_s is not None:
            return self.router_ttl_s
        if self.spill_to_store is not None:
            return self.spill_to_store.fetchable_for_s
        return max(1, self.decode_blocks_ttl_s - 30)

    @model_validator(mode="after")
    def router_ttl_below_decode_ttl(self):
        if self.spill_to_store is not None:
            if self.decode_blocks_ttl_s <= self.spill_to_store.start_before_expiry_s:
                raise ValueError(
                    "bidirectional_kv_transfer.decode_blocks_ttl_s must be longer than "
                    "spill_to_store.start_before_expiry_s: the spill would otherwise start as the turn finishes."
                )
            return self
        if self.effective_router_ttl_s >= self.decode_blocks_ttl_s:
            raise ValueError(
                "bidirectional_kv_transfer.router_ttl_s must be shorter than decode_blocks_ttl_s: the router would "
                "otherwise hand out decode blocks that are already released."
            )
        return self


class PDKVTransferConfig(BaseConfig):
    """NIXL KV transfer between the prefill and decode engines of a disaggregated deployment."""

    bidirectional: BidirectionalKVTransferConfig | None = None
    """Bidirectional transfer: ``deployment.bidirectional_kv_transfer``. None transfers from prefill to decode
    only."""

    nic_affinity: bool = True
    """Pin each single-GPU server's NIXL traffic to the RDMA port nearest its GPU: ``deployment.nixl_nic_affinity``."""


class PDSidecarConfig(BaseConfig):
    """The llm-d pd-sidecar in front of a decode engine. llm-d routes decode requests to the sidecar, which runs
    the remote prefill and then forwards the request to its engine."""

    port_offset: int
    """The sidecar listens on ``server.port + port_offset``."""


class BaseInferenceDeploymentConfig(BaseConfig):
    """Layout of the inference engines over nodes."""

    gpus_per_node: int = 8
    """GPUs per node."""


class SingleNodeInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    """Inference on one node."""

    type: Literal["single_node"] = "single_node"


class MultiNodeInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    """Inference on several nodes, in replicas of ``num_nodes`` nodes. An expert-parallel engine spans the nodes of
    its replica; otherwise each node runs an engine of its own."""

    type: Literal["multi_node"] = "multi_node"

    num_nodes: int = Field(2, ge=1)
    """Inference nodes of one replica. ``rl``, ``sft`` and ``pretrain`` run ``deployment.num_infer_nodes / num_nodes``
    replicas."""

    num_replicas: int = Field(1, ge=1)
    """Replicas of the standalone ``inference`` entrypoint, which runs on ``num_nodes * num_replicas`` nodes. ``rl``,
    ``sft`` and ``pretrain`` take their replicas from ``deployment.num_infer_nodes`` instead."""


# Disaggregated prefill/decode inference. Each replica is split into separate
# prefill and decode node groups. Requires NIXL for KV transfer and a router for
# request routing.
class DisaggregatedInferenceDeploymentConfig(BaseInferenceDeploymentConfig):
    """Disaggregated prefill/decode (P/D) inference. Each replica splits into separate prefill and decode node
    groups, with NIXL for KV transfer and a router in front."""

    type: Literal["disaggregated"] = "disaggregated"

    prefill_nodes_per_replica: int = Field(1, ge=1)
    """Nodes in each prefill vLLM instance."""

    decode_nodes_per_replica: int = Field(1, ge=1)
    """Nodes in each decode vLLM instance."""

    num_prefill_replicas: int = Field(1, ge=1)
    """Independent prefill vLLM instances."""

    num_decode_replicas: int = Field(1, ge=1)
    """Independent decode vLLM instances."""

    prefill_port: int = 8100
    """Port for prefill vLLM instances."""

    decode_port: int = 8200
    """Port for decode vLLM instances."""

    prefill_env_vars: EnvVars = {}
    """Extra environment variables exported only on prefill nodes."""

    decode_env_vars: EnvVars = {}
    """Extra environment variables exported only on decode nodes."""

    prefill_vllm_overrides: dict[str, Any] = {}
    """Extra vLLM config options for prefill engines only."""

    decode_vllm_overrides: dict[str, Any] = {}
    """Extra vLLM config options for decode engines only."""

    prefill_kv_cache_offload: KVCacheOffloadConfig | Literal["inherit"] | None = "inherit"
    """KV cache offload on prefill instances. ``inherit`` uses ``inference.kv_cache_offload``; None disables it."""

    decode_kv_cache_offload: KVCacheOffloadConfig | Literal["inherit"] | None = "inherit"
    """KV cache offload on decode instances. ``inherit`` uses ``inference.kv_cache_offload``; None disables it."""

    bidirectional_kv_transfer: BidirectionalKVTransferConfig | None = None
    """Bidirectional KV transfer: the next turn's prefill reads the previous turn's KV back from decode. Requires the
    ``vllm-router`` router. None keeps one-way prefill-to-decode transfer."""

    nixl_nic_affinity: bool = True
    """Pin each single-GPU engine's NIXL/UCX traffic to the RDMA port nearest its GPU, on one rail
    (``UCX_NET_DEVICES``, ``UCX_MAX_RMA_RAILS=1``). Spreading GPUDirect RDMA over every NIC sends traffic across
    CPU sockets, which can stall the GPU under sustained P/D transfer load. Engines spanning several GPUs keep all
    ports. Applies to ``server_per_rank`` engines."""

    @property
    def num_prefill_nodes(self) -> int:
        return self.prefill_nodes_per_replica * self.num_prefill_replicas

    @property
    def num_decode_nodes(self) -> int:
        return self.decode_nodes_per_replica * self.num_decode_replicas

    @property
    def num_nodes(self) -> int:
        return self.num_prefill_nodes + self.num_decode_nodes


InferenceDeploymentConfig: TypeAlias = Annotated[
    SingleNodeInferenceDeploymentConfig | MultiNodeInferenceDeploymentConfig | DisaggregatedInferenceDeploymentConfig,
    Field(discriminator="type"),
]


def prefill_uses_deepep_high_throughput(overrides: dict[str, Any]) -> bool:
    """vLLM cannot capture DeepEP high-throughput dispatch in a breakable CUDA graph."""
    return overrides.get("all2all_backend", "deepep_high_throughput") == "deepep_high_throughput"
