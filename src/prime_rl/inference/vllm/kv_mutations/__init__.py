"""Live GPU KV-cache mutation primitives for resumable multi-turn vLLM rollouts."""

from .anatomy import CacheGroupInfo, LayerCacheInfo, ModelKVAnatomy, inspect_kv_anatomy, inspect_kv_anatomy_via_rpc
from .editor import KVSession, KVSessionEditor, MutationRecord, TurnResult
from .mutation_program import MutationOp, MutationProgram, TurnSegment
from .rpc_handler import EngineCoreKVAdapter, handle_engine_core_rpc

__all__ = [
    "CacheGroupInfo",
    "EngineCoreKVAdapter",
    "KVSession",
    "KVSessionEditor",
    "LayerCacheInfo",
    "ModelKVAnatomy",
    "MutationOp",
    "MutationProgram",
    "MutationRecord",
    "TurnResult",
    "TurnSegment",
    "handle_engine_core_rpc",
    "inspect_kv_anatomy",
    "inspect_kv_anatomy_via_rpc",
]
