import json
import re
import warnings
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, model_validator

from prime_rl.configs.base import BaseConfig
from prime_rl.utils.parsers import resolve_reasoning_parser, resolve_tool_call_parser


class ServerConfig(BaseConfig):
    """API server of an inference engine."""

    host: str | None = None
    """Host to bind to (None = vLLM's default)."""

    port: int = 8000
    """Port to bind to."""

    liveness_timeout_seconds: float = Field(30.0, gt=0)
    """Timeout in seconds for the ``/liveness`` endpoint's internal vLLM worker RPC. Health checks polling this endpoint should use a timeout at least this high."""

    admin_token_var: str = "PRIME_RL_ADMIN_TOKEN"
    """Name of the environment variable holding the admin token. The admin routes (weight updates, pause/resume, broadcaster setup, LoRA loading) reject requests whose ``X-Prime-Admin-Token`` header does not match it, or ``<name>_SHA256`` holding the token's SHA-256 digest. When neither is set, they reject every request."""

    require_admin_token: bool = False
    """Refuse to start when neither ``admin_token_var`` nor its ``_SHA256`` digest variable is set, instead of serving with the admin routes off."""

    allow_unauthenticated_admin: bool = False
    """Accept every admin request when neither ``admin_token_var`` nor its ``_SHA256`` digest variable is set. Anyone who can reach the port can then replace the served weights."""


# Valid vLLM max_lora_rank values (`vllm.config.lora.MaxLoRARanks`), excluding 1 so
# tiny adapters round up to 8. Hardcoded rather than imported: prime-rl-configs does
# not depend on vLLM, and importing it costs seconds in every config-parsing process.
VALID_VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)

QuantizationType = Literal["fp8_per_block", "mxfp8", "online"]


class VllmConfig(BaseConfig):
    """Arguments forwarded to the vLLM server, under vLLM's own argument names
    (https://docs.vllm.ai/en/latest/configuration/engine_args.html).

    The fields below are the arguments prime-rl types, defaults, or reads back;
    any other vLLM argument can be set as well (``[inference.vllm] max_num_seqs = 256``
    or ``--vllm.max-num-seqs 256``) and passes through to the server verbatim.

    Parser fields (``tool_call_parser``, ``reasoning_parser``) default to ``"auto"``,
    which resolves to a concrete parser name at validation time from the tokenizer name, then the model name.
    Set to ``None`` to disable.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "Qwen/Qwen3-0.6B"
    """HF model name or local path."""

    max_model_len: int | None = None
    """Maximum model context length. If None, uses the model config's value."""

    chat_template: str | None = None
    """Chat template — a Jinja2 template string or path to a template file. If None, uses the model's default."""

    tool_call_parser: str | None = "auto"
    """Tool-call parser. Set to ``"auto"`` to detect from the tokenizer name, then the model name, or ``None`` to disable."""

    reasoning_parser: str | None = "auto"
    """Parser for extracting reasoning content from model outputs. Set to ``"auto"`` to detect from the tokenizer name, then the model name, or ``None`` to disable."""

    rope_scaling: dict[str, Any] | str | None = None
    """RoPE scaling configuration as a dict (e.g. ``{rope_type="yarn", factor=4.0, original_max_position_embeddings=32768}``)."""

    tensor_parallel_size: int = 1
    """Tensor parallel size."""

    data_parallel_size: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    """Data parallel ranks of the engine. ``auto`` fills the GPUs the launcher gives the engine, or runs one rank."""

    data_parallel_size_local: int | None = Field(None, ge=1)
    """Data parallel replicas to run on this node (None = all ``data_parallel_size`` replicas)."""

    data_parallel_rpc_port: int = Field(13345, ge=1, le=65535)
    """RPC port for data parallel communication."""

    data_parallel_coordinator_startup_timeout_seconds: int = Field(300, gt=0)
    """Seconds the API server waits for the DP coordinator to start. vLLM's default (120 s) is too short when every
    engine rank on the node imports and loads weights at the same time."""

    api_server_count: Annotated[int, Field(ge=0)] | Literal["auto"] = "auto"
    """API servers to run. Set to 0 for headless mode. ``auto`` runs one per local data parallel rank, or one with
    LoRA."""

    gpu_memory_utilization: float = 0.9
    """GPU memory utilization."""

    enable_prefix_caching: bool | None = None
    """Enable prefix caching (None = vLLM's default). KV cache offload turns it on when unset."""

    quantization: QuantizationType | None = None
    """Online inference quantization method. If None, vLLM infers it from the checkpoint. ``"online"`` takes the
    per-layer-kind schemes from ``quantization_config``, e.g. ``{linear = "mxfp8", moe = "nvfp4_per_token"}``."""

    enable_lora: bool = False
    """Enable LoRA."""

    max_lora_rank: int | None = None
    """Maximum LoRA rank. Rounded up to the nearest value vLLM accepts. If None, the ``rl`` and ``sft``
    entrypoints set the trainer's LoRA rank."""

    lora_target_modules: list[str] | None = None
    """LoRA target modules (None = vLLM's default)."""

    enable_expert_parallel: bool = False
    """Enable expert parallelism for MoE models. On multi-node and disaggregated deployments, it also puts each
    engine's per-rank servers in one external-LB data parallel group; without it they run as independent engines."""

    enable_eplb: bool = False
    """Enable expert parallel load balancer (EPLB)."""

    enable_ep_weight_filter: bool = True
    """Skip non-local expert weights at load time under expert parallelism, so each
    rank reads only its own expert shard from disk. No-op for non-MoE models, when
    expert parallelism is disabled, or under EPLB (redundant expert slots need all
    logical expert weights)."""

    enable_return_routed_experts: bool = False
    """Return routed experts in responses."""

    tokenizer: str | None = None
    """Tokenizer name or path (None = ``model``). It also picks the ``auto`` parsers."""

    load_format: str | None = None
    """Weight load format (None = vLLM's default). The ``rl`` and ``sft`` entrypoints load placeholder weights
    (``dummy``) when the trainer's first broadcast replaces them."""

    speculative_config: dict[str, Any] | None = None
    """Speculative decoding config, e.g. ``{method = "eagle3", model = "...", num_speculative_tokens = 3}``."""

    quantization_config: dict[str, Any] | None = None
    """Per-layer-kind schemes for ``quantization = "online"``, e.g. ``{moe = "nvfp4_per_token"}``."""

    moe_backend: str | None = None
    """MoE kernel backend (None = vLLM's default, or ``$PRL_DEFAULT_MOE_BACKEND``)."""

    pipeline_parallel_size: int = Field(1, ge=1)
    """Pipeline parallel size."""

    headless: bool = False
    """Run the engine's workers without an API server."""

    data_parallel_rank: int | None = None
    """Data parallel rank of this API server in its group. A ``server_per_rank`` engine sets it on each server of a
    group that spans servers."""

    data_parallel_address: str | None = None
    """Address of the data parallel group's head node. A ``server_per_rank`` engine sets it on each server of a
    group that spans servers."""

    @model_validator(mode="before")
    @classmethod
    def parse_extra_values(cls, data: dict) -> dict:
        """Normalize pass-through (untyped) entries: kebab-case keys become snake_case,
        and string values — which is how CLI overrides arrive — are JSON-parsed so
        ``--vllm.max-num-seqs 256`` lands as an int and ``--vllm.compilation-config
        '{"cudagraph_mode": "NONE"}'`` as a dict. Non-JSON strings stay strings."""
        if not isinstance(data, dict):
            return data
        for key in [k for k in data if k not in cls.model_fields]:
            value = data.pop(key)
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            data[key.replace("-", "_")] = value
        return data

    @model_validator(mode="after")
    def auto_resolve_parsers(self):
        """Resolve ``"auto"`` parser values to concrete parser names from the tokenizer name, then the model name.

        Runs after ``RLConfig.auto_setup_shared_configs`` (mode=before) has
        propagated the shared ``[model] name`` and ``[tokenizer] name`` into ``inference.vllm``, so the
        names are set even when only the shared blocks specify them.
        """
        tokenizer = self.tokenizer
        names = [name for name in (tokenizer, self.model) if name]
        unresolved = []
        for field, resolve in (
            ("tool_call_parser", resolve_tool_call_parser),
            ("reasoning_parser", resolve_reasoning_parser),
        ):
            if getattr(self, field) == "auto":
                parser = next((parser for name in names if (parser := resolve(name))), None)
                setattr(self, field, parser)
                if parser is None:
                    unresolved.append(field)
        if unresolved and tokenizer is None and not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model):
            warnings.warn(
                f"No {' or '.join(unresolved)} matches the local model {self.model}: set tokenizer.name to the HF "
                "model name to pick them",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def auto_setup_max_lora_rank(self):
        """Auto-setup max_lora_rank by rounding up to the nearest valid vLLM value.

        vLLM only accepts specific values for max_lora_rank: (1, 8, 16, 32, 64, 128, 256, 320, 512).
        This validator ensures that any configured rank is rounded up to the minimum valid value
        that can serve adapters of the requested rank.
        """
        if self.max_lora_rank is not None:
            original_rank = self.max_lora_rank
            for valid_rank in VALID_VLLM_LORA_RANKS:
                if valid_rank >= self.max_lora_rank:
                    self.max_lora_rank = valid_rank
                    break
            else:
                raise ValueError(f"max_lora_rank={original_rank} exceeds vLLM maximum of {VALID_VLLM_LORA_RANKS[-1]}")
        return self

    @model_validator(mode="after")
    def headless_and_lora_api_servers(self):
        """A headless engine runs no API server, and vLLM serves LoRA from one."""
        if self.headless:
            self.api_server_count = 0
        elif self.enable_lora:
            self.api_server_count = 1
        return self
