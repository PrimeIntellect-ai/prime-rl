"""Algorithm abstraction: the rollout model and the per-token training signal.

An algorithm is a named, self-contained config — a discriminated union keyed
on ``type`` (``grpo``, ``max_rl``, ``rae``, ``hierarchical_grpo``, ``opd``,
``opsd``, ``sft``, ``echo``, ``debug``).
The bundle *is* the algorithm: each variant carries
its credit-assignment / loss-routing parameters and any model it references,
and its class defaults are the vetted setting — ``type = "opd"`` with a
teacher IS on-policy distillation; any key you set is visibly your own
assembly. There is no separate ``advantage`` sub-component and no preset layer.

Each algorithm fixes two things:

1. **The rollout model** — which model generates train rollouts
   (``rollout_model``): the live policy, except for ``sft``, which samples from
   its frozen ``teacher``.
2. **The per-token training signal** — credit assignment and loss routing,
   fused: one mapping from a finalized rollout to per-token ``(loss component,
   weight)``. Group-relative algorithms compute scalars on the orchestrator and
   ship numbers; reference-KL algorithms ship reference prefill logprobs and the
   trainer evaluates the per-token signal against the live policy. The algorithm
   determines which loss component consumes the action tokens (``rl`` / ``ce`` /
   ``ref_kl``, via the ``action_loss_type`` class declaration) and what happens
   to env-provided observation tokens (masked out by default; ``echo`` trains on
   them with weighted CE).

prime-rl only ever hosts the trainable policy. Every other model an algorithm
uses is an external OpenAI-compatible endpoint, declared inline on the
algorithm that uses it (a :class:`FrozenModelConfig`). Model roles like
"teacher" are algorithm-local vocabulary over these references; the pipeline
branches on liveness alone. The trainer is algorithm-blind: the loss is a sum
of three components (rl, ce, ref_kl), each normalized by its own global token
count; per-token component weights ship on the wire and the trainer just
executes them.
"""

import math
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

import verifiers.v1 as vf
from pydantic import Field, field_validator, model_validator

from prime_rl.configs.diff import Live
from prime_rl.configs.shared import VLLMClientConfig
from prime_rl.utils.config import BaseConfig


class FrozenModelConfig(VLLMClientConfig):
    """An externally hosted model behind an OpenAI-compatible endpoint: the
    client config plus the served model's ``name``.

    prime-rl never launches or updates these — only the trainable policy is
    ever hosted by prime-rl itself. Frozen models are reachable-but-unmanaged:
    ``base_url`` is required, their weights never change, and rollouts or
    scores from them never go stale (stable prefix cache, no staleness)."""

    name: str
    """Served model name, sent as the ``model`` field of every request."""

    base_url: str


ModelReference: TypeAlias = Literal["policy"] | FrozenModelConfig
"""``"policy"`` (the live policy — weight-updated: prefix caches salted per
version, sampling logprobs carried, rollouts go stale as weights update) or an inline
externally-hosted frozen model."""

ActionLossType: TypeAlias = Literal["rl", "ce", "ref_kl"]


# ---------------------------------------------------------------------------
# Shared sub-configs (length penalty, echo roles)
# ---------------------------------------------------------------------------


class CosineLengthPenaltyScheduleConfig(BaseConfig):
    """Cyclic schedule on the length penalty's strength: alternating compression (strong penalty) and expansion
    (weak or no penalty) phases, as in interleaved-compression RL. The whole penalty is multiplied by
    ``scale(step) = min_scale + (max_scale - min_scale) * (1 - cos(2*pi*((step - warmup_steps) / period + phase))) / 2``,
    and by 0 before ``warmup_steps``. With the defaults each period starts at no penalty, peaks at the full
    configured weights halfway through, and returns to none. ``step`` is the step that dispatched the group's
    rollouts, so a group is scored at the strength of the policy that generated it."""

    type: Literal["cosine"] = "cosine"

    period: int = Field(..., ge=2)
    """Steps per full compression-expansion cycle."""

    warmup_steps: int = Field(0, ge=0)
    """Steps before the first cycle, with no penalty."""

    min_scale: float = Field(0.0, ge=0, allow_inf_nan=False)
    """Scale at the bottom of a cycle (expansion). 0 turns the penalty fully off there."""

    max_scale: float = Field(1.0, ge=0, allow_inf_nan=False)
    """Scale at the top of a cycle (compression), applied to the configured term weights."""

    phase: float = Field(0.0, ge=0, lt=1, allow_inf_nan=False)
    """Where in the cycle step ``warmup_steps`` falls, as a fraction of a period: 0 starts at ``min_scale``,
    0.5 at ``max_scale``."""

    @model_validator(mode="after")
    def check_scales(self):
        if self.min_scale > self.max_scale:
            raise ValueError("length_penalty.schedule: min_scale must not exceed max_scale")
        return self

    def scale(self, step: int) -> float:
        """The multiplier on the penalty for rollouts dispatched at ``step``."""
        if step < self.warmup_steps:
            return 0.0
        cycle = (step - self.warmup_steps) / self.period + self.phase
        return self.min_scale + (self.max_scale - self.min_scale) * (1 - math.cos(2 * math.pi * cycle)) / 2


class LinearLengthPenaltyConfig(BaseConfig):
    """Linear ``pass_rate``-scaled penalty subtracted from each reward before the GRPO baseline — the sum of three terms (completion tokens, input tokens, turns), each normalized by the group's own max for that quantity and disabled by setting its coefficient to 0."""

    type: Literal["linear"] = "linear"

    schedule: CosineLengthPenaltyScheduleConfig | None = None
    """Optional schedule on the penalty's strength over training, e.g. ``{type = "cosine", period = 20}`` for
    alternating compression and expansion phases. None applies the configured weights at every step."""

    num_output_tokens_weight: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Scale on the output-token term. Each reward is reduced by ``num_output_tokens_weight * pass_rate * (rollout num_output_tokens / group's max num_output_tokens)`` — where ``pass_rate`` is the group's mean reward — before the GRPO baseline subtraction. Finite and non-negative; 0 disables the term."""

    num_input_tokens_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the input-token term — tokens the model conditioned on but did not generate (``num_total_tokens - num_output_tokens``: prompts, tool responses), as a fraction of the group's max input tokens. 0 disables the term."""

    num_turns_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the turns term (``pass_rate * (rollout num_turns / group's max num_turns)``). 0 disables the term."""


class LinearSubagentLengthPenaltyConfig(LinearLengthPenaltyConfig):
    """Linear penalty using per-call output and new input tokens, weighted by semantic subagent membership before group normalization. Assumes branches do not share physical prefixes."""

    type: Literal["linear-subagent"] = "linear-subagent"  # type: ignore[assignment]

    subagent_token_weight: float = Field(0.0, ge=0, le=1, allow_inf_nan=False)
    """Multiplier on subagent input and output tokens before group normalization. Uses harness-declared ``subagent_call`` edges and their continuations, compaction attempts, and compacted contexts; unlabelled calls count at full weight. Nested subagents use the same multiplier. 0 excludes subagent tokens, 1 counts them fully. Does not change the turns term or training-token weights."""


LengthPenaltyConfig: TypeAlias = Annotated[
    LinearLengthPenaltyConfig | LinearSubagentLengthPenaltyConfig,
    Field(discriminator="type"),
]


class FallbackRewardConfig(BaseConfig):
    """Per-group fallback reward used when no rollout in the group reaches ``threshold`` on the primary reward.

    Keeps all-fail groups from producing zero advantage without distorting groups that already have a solve.
    """

    metric: str
    """Scalar key in ``trace.metrics`` to fall back to (e.g. ``"criteria_score"``). Missing or ``None`` values score ``0.0``."""

    weight: float = Field(0.5, gt=0, allow_inf_nan=False)
    """Base multiplier on the fallback score. Keeping this below 1 bounds all-fail updates relative to binary-pass groups."""

    threshold: float = Field(1.0, allow_inf_nan=False)
    """Primary reward threshold that counts as a solve: if any trainable trace in the group reaches it, the group uses primary reward only."""

    floor: float = Field(0.0, ge=0.0, lt=1.0, allow_inf_nan=False)
    """Zero out low-score boilerplate below this threshold before rescaling ``(c - floor) / (1 - floor)``."""

    exponent: float = Field(1.0, ge=1.0, allow_inf_nan=False)
    """Convexity exponent on the rescaled fallback score (e.g. ``2.0`` concentrates positive credit on near-misses)."""

    min_max_score: float = Field(0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    """SNR gate: skip the fallback group (zero advantage) if no rollout reaches this raw metric value."""

    min_spread: float = Field(0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    """SNR gate: skip the fallback group (zero advantage) if ``max(c) - min(c)`` is below this spread."""

    disable_length_penalty: bool = False
    """Skip relative length penalty on fallback groups so length shaping never fights or inverts partial credit."""

    anneal_power: float = Field(0.0, ge=0.0, allow_inf_nan=False)
    """Self-annealing exponent on ``(1 - p_bin_ema) ** anneal_power`` where ``p_bin_ema`` tracks the binary-active group fraction (``0.0`` disables annealing)."""

    anneal_ema_decay: float = Field(0.95, ge=0.0, lt=1.0, allow_inf_nan=False)
    """EMA decay for the binary-active group fraction used when ``anneal_power > 0``."""


class ConditionalPrefixConfig(BaseConfig):
    """Optionally prepend a per-trace system message from ``trace.info`` before
    compiling training samples, rescoring sampling logprobs under the prefixed
    sequence so importance ratios track policy staleness rather than the prefix
    shift."""

    info_key: str
    """Key in ``trace.info`` holding an optional prefix string. Missing, ``None``,
    or blank values leave the trace unchanged."""

    positive_only: bool = True
    """When True, apply the prefix only to traces with positive scalar advantage."""

    max_positive_fraction: float | None = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    """Optional cap on the fraction of positive-advantage traces in a group that
    may be prefixed. Excess candidates stay un-prefixed."""

    max_total_tokens: int | None = Field(None, gt=0)
    """Optional upper bound on ``len(prefix_ids) + len(branch.token_ids)``. Traces
    with any trainable branch exceeding this limit stay un-prefixed."""

    zero_group_advantage: float | None = Field(None, gt=0.0, allow_inf_nan=False)
    """When set, if a group has all-zero advantages and no trace reached
    ``zero_group_reward_threshold``, promote up to ``zero_group_max_traces``
    non-timed-out traces carrying ``info_key`` to this positive advantage."""

    zero_group_reward_threshold: float = Field(1.0, allow_inf_nan=False)
    """Primary reward threshold below which a zero-advantage group is treated as
    all-fail (prevents promoting all-pass groups)."""

    zero_group_max_traces: int = Field(2, ge=1)
    """Maximum number of prefixed traces to promote per zero-advantage group."""

    zero_group_rank_metric: str | None = None
    """Optional scalar key in ``trace.metrics`` used to rank candidates in a
    zero-advantage group (higher is preferred)."""

    max_global_prefixed_positive_fraction: float | None = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    """Optional EMA ceiling on the fraction of positive-advantage traces that are
    prefixed across groups. Zero-group promotions pause while the EMA exceeds this cap."""

    ema_decay: float = Field(0.95, ge=0.0, lt=1.0, allow_inf_nan=False)
    """EMA decay for tracking the global prefixed-positive fraction."""

    reminder_interval_tokens: int | None = Field(None, gt=0)
    """Optional token interval at which the prefix is re-inserted at non-sampled
    turn boundaries (with mask=False) to counter long-context prefix decay."""

    zero_group_bare_advantage: float | None = Field(None, le=0.0, allow_inf_nan=False)
    """When set alongside ``zero_group_advantage``, keep the un-prefixed branch at
    this non-positive advantage and append a rescored prefixed twin branch at
    ``zero_group_advantage`` (paired contrastive update)."""

    negative_twin_advantage_scale: float | None = Field(None, gt=0.0, allow_inf_nan=False)
    """When set, keep negative-advantage traces carrying ``info_key`` on their
    bare prompt at ``adv < 0`` and append a rescored prefixed twin branch at
    ``+negative_twin_advantage_scale * abs(adv)`` (paired contrastive update)."""

    negative_twin_max_traces: int = Field(2, ge=1)
    """Maximum number of negative-advantage traces per group to pair with a
    prefixed twin branch."""

    negative_twin_rank_metric: str | None = None
    """Optional scalar key in ``trace.metrics`` used to rank negative-advantage
    twin candidates (higher is preferred)."""

    positive_twin_bare_advantage: float | None = Field(None, gt=0.0, allow_inf_nan=False)
    """When set, prefixed positive-advantage traces keep their bare branch at
    ``-positive_twin_bare_advantage`` and train a rescored prefixed twin branch
    at ``adv + positive_twin_bare_advantage``."""


class EchoRoleConfig(BaseConfig):
    """Echo CE supervision for one message role."""

    alpha: float = Field(0.1, gt=0)
    """Per-token ce weight for this role's env-provided tokens (ECHO's lambda)."""


class EchoRolesConfig(BaseConfig):
    """Which env-provided message roles train, each at its own weight.
    Setting any role replaces the whole table — unset roles stay disabled."""

    system: EchoRoleConfig | None = None
    user: EchoRoleConfig | None = None
    assistant: EchoRoleConfig | None = None
    tool: EchoRoleConfig | None = None

    @model_validator(mode="after")
    def require_a_role(self):
        if self.system is None and self.user is None and self.assistant is None and self.tool is None:
            raise ValueError("echo needs at least one role enabled (system, user, assistant, or tool)")
        return self


class EchoFilterConfig(BaseConfig):
    """User-supplied per-token filter narrowing the role-selected echo tokens.

    The callable is imported at startup and invoked once per rollout as
    ``filter_fn(rollout, **kwargs) -> list[list[bool]]`` — one keep-mask per
    trainable branch, each spanning that branch's ``token_ids``. Tokens with
    ``False`` never receive echo weight; the
    filter can only narrow the role selection, not widen it. The raw rollout
    exposes message text and sampling logprobs, so content filters (e.g.
    dropping tool-output warnings) and sampling-probability filters need no
    extra framework surface."""

    import_path: str
    """Import path to the filter callable (e.g. ``my_module.drop_warnings``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the filter."""


# ---------------------------------------------------------------------------
# The algorithms (a discriminated union keyed on ``type``)
# ---------------------------------------------------------------------------


class BaseAlgoConfig(BaseConfig):
    """Base for every algorithm. Each subclass sets ``type`` (the discriminator),
    declares its loss routing (``action_loss_type``), and adds its own
    parameters — including any reference model it needs, named where that model
    is actually used (opd scores against a frozen ``teacher``; sft samples from
    its frozen ``teacher``; opsd self-distills against the live policy and names
    no model).

    The bundle IS the algorithm — there is no separate ``advantage``
    sub-component. ``algo.type`` names it, and the class defaults are the
    vetted setting."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    @property
    def rollout_model(self) -> ModelReference:
        """The model that generates train rollouts. The on-policy loss types
        (rl, ref_kl) need the live policy's own sampling logprobs, so only sft
        samples from a frozen model."""
        return "policy"

    def validate_env(self, env_config: vf.EnvConfig) -> None:
        """Raise if this algorithm cannot run on the env it is configured for,
        given that env's resolved config. Most algorithms read only the rollouts
        and their rewards, so they run on any env and the base does nothing;
        override where the credit assignment encodes an env's episode structure.
        Called once per train env after algorithm inheritance resolves."""


class GRPOAlgoConfig(BaseAlgoConfig):
    type: Literal["grpo"] = "grpo"
    """GRPO: scalar advantage = reward minus the per-group mean baseline,
    consumed by the ``rl`` loss component on the rollout's action tokens."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    length_penalty: Annotated[LengthPenaltyConfig | None, Live()] = None
    """Length penalty subtracted from each reward before the GRPO baseline: a ``pass_rate``-scaled sum of output-token, input-token, and turns terms, each normalized by the group's own max. ``linear`` uses trace token counts; opt-in ``linear-subagent`` discounts semantic subagent tokens. None disables it. The only live field of an algorithm: a config update may change it, or turn it on or off, while the run is going."""

    @field_validator("length_penalty", mode="before")
    @classmethod
    def default_length_penalty_type(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {"type": "linear", **value}
        return value

    fallback_reward: Annotated[FallbackRewardConfig | None, Live()] = None
    """Optional per-group fallback reward from ``trace.metrics`` when no rollout in the group reaches ``fallback_reward.threshold`` on the primary reward. None disables fallback."""

    conditional_prefix: Annotated[ConditionalPrefixConfig | None, Live()] = None
    """Optional per-trace leading system-message prefix applied in ``score_group`` after advantages are assigned. None disables it."""

    zero_on_timeout: bool = False
    """Keep timed-out train rollouts in the batch with reward ``0.0`` instead of dropping them as timeout errors."""

    length_weighted_baseline: bool = False
    """Use the token-length-weighted group mean reward ``sum_i(L_i * r_i) / sum_i(L_i)`` as the baseline instead of the plain mean, where ``L_i`` is the number of trainable (mask-True, policy-sampled) tokens of rollout ``i`` summed across all its turns."""

    loss_aggregation: Literal["token", "prompt"] = "token"
    """How the rl loss weights tokens across prompt groups. ``token``: every loss token in the batch weighs the same, so groups with more total tokens dominate the gradient. ``prompt``: prompt-mean (MiMo-V2.6 Eq. 1) — each trainable token of group ``q`` gets rl weight ``1 / T_q`` (``T_q`` = the group's trainable tokens), and the trainer divides the rl loss by the summed weights, i.e. the number of groups. All rl envs of a run must use the same value."""


class EchoAlgoConfig(GRPOAlgoConfig):
    type: Literal["echo"] = "echo"  # type: ignore[assignment]
    """ECHO: group-relative advantage on action tokens (GRPO), plus weighted
    CE on env-provided tokens of later turns (tool output, user feedback),
    selected by message role via the renderer's per-token ``is_content``
    attribution (renderers that don't attribute content fall back to weighting
    the whole non-sampled span). Selected tokens feed the ``ce`` loss component
    at their role's ``alpha`` and stay outside the rl mask and its denominator."""

    roles: EchoRolesConfig = EchoRolesConfig(tool=EchoRoleConfig())
    """The role table. The default — tool-response bodies at ``alpha = 0.1``
    — is the vetted ECHO setting."""

    filter: EchoFilterConfig | None = None
    """Optional user-supplied filter narrowing the role-selected tokens."""


class MaxRLAlgoConfig(BaseAlgoConfig):
    type: Literal["max_rl"] = "max_rl"
    """MaxRL (arXiv:2602.02710): scalar advantage = (reward − group mean) /
    group mean, consumed by the ``rl`` loss component. Normalizing by the
    mean instead of GRPO's standard deviation makes the policy gradient
    unbiased for the order-``group_size`` truncation of the maximum-likelihood
    objective: low-pass-rate examples get ~1/p weight, and ``group_size`` is
    the truncation order interpolating REINFORCE (1) → exact maximum
    likelihood (∞). Designed for non-negative (canonically binary) rewards;
    a group with mean reward 0 carries zero advantages everywhere."""

    action_loss_type: ClassVar[ActionLossType] = "rl"


class RAEAlgoConfig(BaseAlgoConfig):
    type: Literal["rae"] = "rae"
    """RAE — role-conditioned advantage estimation (SPIRAL,
    https://arxiv.org/abs/2506.24119): scalar advantage = reward minus a
    per-agent EMA baseline of that agent's own rewards, consumed by the ``rl``
    loss component. The advantage estimator for multi-agent self-play envs
    (``kuhn-poker`` and friends): in a zero-sum game the group mean is ~0
    whatever the policy does, so a group-relative baseline mixes the agents'
    opposite reward scales — a structural first-mover edge would read as
    permanent credit. Per-agent baselines measure each agent against its own
    expected reward instead. Works with any ``group_size`` (including 1)."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    decay: float = Field(0.95, ge=0.0, lt=1.0)
    """EMA decay of the per-agent baselines (SPIRAL's α): after a trace is
    scored, its agent's baseline moves as ``baseline ← decay · baseline +
    (1 − decay) · reward``. Baselines start at 0 and live in orchestrator
    memory — a restart re-warms them over ~1/(1 − decay) traces per agent."""


class HierarchicalGRPOAlgoConfig(BaseAlgoConfig):
    type: Literal["hierarchical_grpo"] = "hierarchical_grpo"
    """GRPO for proposer-solver envs.

    Agents in ``episode_agents`` are compared with same-role attempts on the
    same proposed problem. Other agents are compared with the same role across
    proposals generated from one source task. This keeps rewards from different
    problems and different roles out of the same average."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    episode_agents: list[str] = Field(min_length=1)
    """Roles compared within one proposed problem. Use ``["solver"]`` for
    ``proposer-solver``."""

    def validate_env(self, env_config: vf.EnvConfig) -> None:
        """Require the proposer-solver structure used by the comparisons."""
        try:
            from proposer_solver import ProposerSolverEnvConfig
        except ImportError as e:
            raise ValueError(
                "algorithm 'hierarchical_grpo' requires a proposer-solver env, but the "
                "proposer-solver package is not installed (`uv sync --all-packages`)."
            ) from e
        if not isinstance(env_config, ProposerSolverEnvConfig):
            raise ValueError(
                f"algorithm 'hierarchical_grpo' needs a proposer-solver env, but this env resolved to "
                f"{type(env_config).__name__}. It compares solver attempts on the same proposed "
                "problem and proposers across proposals. Use 'grpo' for a flat env or 'rae' for "
                "multi-agent self-play."
            )


class OPDAlgoConfig(BaseAlgoConfig):
    type: Literal["opd"] = "opd"
    """On-policy distillation: the per-token signal is the reverse KL to
    a reference model, evaluated in the trainer from reference prefill
    logprobs scored over each sample's own context (``ref_logprobs`` on the
    wire, ``ref_kl`` loss component). No scalar advantage is assigned —
    rollouts keep ``advantages=None`` and samples ship no advantage stream.
    ``group_size`` only fans out sampling."""

    action_loss_type: ClassVar[ActionLossType] = "ref_kl"

    teacher: FrozenModelConfig
    """The teacher — an inline frozen hosted model (``name`` + ``base_url``)
    whose reverse KL the policy distills toward. Required, and necessarily a
    frozen endpoint: scoring the policy under itself yields zero KL signal, so
    ``"policy"`` is not even representable here (use ``opsd`` for
    demo-conditioned self-teaching)."""


class OPSDAlgoConfig(BaseAlgoConfig):
    type: Literal["opsd"] = "opsd"
    """On-policy self-distillation (SDFT, https://arxiv.org/abs/2601.19897):
    the per-token signal is the reverse KL against the live policy conditioned
    on an expert demonstration. The teacher *is* the policy — self-distillation
    names no separate model — scoring each sample with the demonstration
    prepended as a leading system message. The sample is scored verbatim (no
    re-rendering), so it's robust to tool/multimodal prompts and works for any
    number of turns. No scalar advantage is assigned — rollouts keep
    ``advantages=None`` and samples ship no advantage stream."""

    action_loss_type: ClassVar[ActionLossType] = "ref_kl"

    demo_key: str = "demonstration"
    """Key holding the expert demonstration text — looked up in the example's
    ``info`` dict first, then as a top-level rollout field (e.g. ``answer``)."""

    template: str = "Here is an example of an expert response:\n<demonstration>\n{demonstration}\n</demonstration>"
    """Content of the leading system message carrying the demonstration.
    Receives ``{demonstration}``; the original question stays in the (verbatim)
    user turn, so it isn't templated here. The hint block is rendered with the
    policy's renderer and tokenizer."""


class SFTAlgoConfig(BaseAlgoConfig):
    type: Literal["sft"] = "sft"
    """SFT distillation: cross-entropy on the sampled tokens. The ``ce`` loss
    ignores advantages and SFT assigns none — it trains on every sampled token.
    A curriculum can reject results using reward or any other finalized
    rollout data."""

    action_loss_type: ClassVar[ActionLossType] = "ce"

    teacher: FrozenModelConfig
    """The teacher — an inline frozen hosted model (``name`` + ``base_url``) that
    generates the train rollouts the policy imitates. Required, and necessarily a
    frozen endpoint: CE on the policy's own tokens is not a distillation target."""

    @property
    def rollout_model(self) -> ModelReference:
        return self.teacher


class DebugAlgoConfig(BaseAlgoConfig):
    type: Literal["debug"] = "debug"
    """Debugging algorithm for infra work: every sampled token of every clean
    trainable trace gets the same constant ``advantage`` (default 1.0),
    ignoring rewards entirely. Every admitted rollout is trainable and every
    action token carries gradient signal, so the full RL path (advantage
    transport, importance ratios, trust region, optimizer, weight update)
    can be exercised regardless of the reward function. Not a real training
    signal — a policy pushed by it drifts monotonically."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    advantage: float = Field(1.0, allow_inf_nan=False)
    """The constant per-token advantage. Must be nonzero: a zero advantage
    makes nothing trainable, the exact failure this debug tool exists to
    rule out."""

    @model_validator(mode="after")
    def require_nonzero_advantage(self):
        if self.advantage == 0.0:
            raise ValueError(
                "the 'debug' algorithm needs a nonzero advantage — a zero advantage leaves nothing trainable."
            )
        return self


AlgoConfig: TypeAlias = Annotated[
    GRPOAlgoConfig
    | EchoAlgoConfig
    | MaxRLAlgoConfig
    | RAEAlgoConfig
    | HierarchicalGRPOAlgoConfig
    | OPDAlgoConfig
    | OPSDAlgoConfig
    | SFTAlgoConfig
    | DebugAlgoConfig,
    Field(discriminator="type"),
]
"""The training algorithm: sampling plus the per-token training signal (credit
assignment and loss routing, fused). The ``type`` selects the algorithm, and
its class defaults are the vetted setting.

- ``grpo`` — policy group sampling, group-relative advantage, RL loss (the default).
- ``max_rl`` — GRPO with mean-normalized advantages (maximum-likelihood RL).
- ``rae`` — reward minus a per-agent EMA baseline (SPIRAL), for multi-agent self-play envs.
- ``hierarchical_grpo`` — GRPO for proposer-solver envs: solvers are compared within one proposed problem and proposers across proposals. Needs ``episode_agents``.
- ``opd`` — on-policy distillation: policy samples, per-token reverse KL against a reference model. Needs ``teacher``.
- ``opsd`` — SDFT: policy samples, demo-conditioned reverse KL against the live policy (the teacher is the policy itself).
- ``sft`` — a frozen ``teacher`` samples, the policy trains with CE on its tokens. Needs ``teacher``.
- ``echo`` — GRPO on action tokens + weighted CE on tool-response observation tokens.
- ``debug`` — the same constant advantage on every sampled token, ignoring
  rewards. Debugging only: for infra work that needs every token trainable.

A new credit-assignment scheme is a new named algorithm in code (subclass
``Algorithm``, register it), not a config that points at an import path.
"""
