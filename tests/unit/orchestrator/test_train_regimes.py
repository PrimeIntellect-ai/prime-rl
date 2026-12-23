import asyncio
import pickle
import uuid
from collections import Counter
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import Usage

from prime_rl.configs.blocks.length_penalty import CostLengthPenaltyConfig, LinearLengthPenaltyConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.control.controller import validate_update
from prime_rl.control.types import ConfigUpdate, InvalidConfigError
from prime_rl.orchestrator.credit import trace_advantage
from prime_rl.orchestrator.dispatcher import Dispatcher
from prime_rl.orchestrator.envs import TrainEnv, TrainEnvs
from prime_rl.orchestrator.metrics import TrainEpisodes
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import GroupState, Policy, Progress
from tests.unit.orchestrator.test_train_sink import received, trace


def _orch_config(sources, *, regimes=None, algo=None, batch_size=8, group_size=2, sampling=None):
    train = {
        "group_size": group_size,
        "source": sources,
    }
    if regimes is not None:
        train["regimes"] = regimes
    if algo is not None:
        train["algo"] = algo
    if sampling is not None:
        train["sampling"] = sampling
    return OrchestratorConfig.model_validate(
        {
            "batch_size": batch_size,
            "train": train,
            "concurrency": {"max_inflight": max(batch_size, 8)},
        }
    )


def _dummy_tasks(n: int = 8) -> list[vf.Task]:
    return [vf.Task(data=vf.TaskData(idx=i, prompt=f"p{i}")) for i in range(n)]


def _make_train_envs(config: OrchestratorConfig, tasks_by_env: dict[str, list[vf.Task]] | None = None) -> TrainEnvs:
    envs = TrainEnvs(
        config.train.source,
        addresses={("train", s.resolved_name): ["http://127.0.0.1:1"] for s in config.train.source},
        clients=None,
    )
    for env in envs:
        tasks = (tasks_by_env or {}).get(env.name, _dummy_tasks())
        env.tasks = iter(tasks)
        env.num_tasks = len(tasks)
    return envs


# ── Config inheritance, per-source overrides & validation ───────────────────


def test_regimes_inherit_key_by_key_with_per_source_overrides_and_opt_out():
    cfg = _orch_config(
        regimes={
            "low": {"weight": 0.3, "reasoning_effort": "low", "length_penalty": {"weight": 8e-6}},
            "med": {"weight": 0.4, "reasoning_effort": "medium", "length_penalty": {"weight": 3e-6}},
            "high": {"weight": 0.3, "reasoning_effort": "high", "disable_length_penalty": True},
        },
        algo={
            "type": "grpo",
            "length_penalty": {
                "type": "cost",
                "weight": 4e-6,
                "num_output_tokens_weight": 1.0,
                "num_input_tokens_weight": 0.25,
            },
        },
        sources=[
            {
                "name": "swe",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                # Surgical override of one field on one regime + flipping high back to penalized.
                "regimes": {
                    "low": {"length_penalty": {"weight": 2e-6}},
                    "high": {"length_penalty": {"weight": 1e-6}},
                },
            },
            {
                "name": "math",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "regimes": {"med": {"weight": 0.0}},
            },
            {
                "name": "anchor",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "regimes": {},
            },
        ],
    )
    swe, math, anchor = cfg.train.source
    assert list(swe.regimes) == ["low", "med", "high"]
    assert list(math.regimes) == ["low", "med", "high"]
    assert anchor.regimes == {}

    # SWE inherited low's weight & reasoning_effort + group input-token weight, overriding only weight=2e-6.
    assert swe.regimes["low"].weight == pytest.approx(0.3)
    assert swe.regimes["low"].reasoning_effort == "low"
    assert isinstance(swe.regimes["low"].length_penalty, CostLengthPenaltyConfig)
    assert swe.regimes["low"].length_penalty.weight == pytest.approx(2e-6)
    assert swe.regimes["low"].length_penalty.num_input_tokens_weight == pytest.approx(0.25)
    # SWE flipped high from disable_length_penalty to penalized cleanly.
    assert swe.regimes["high"].disable_length_penalty is False
    assert swe.regimes["high"].length_penalty.weight == pytest.approx(1e-6)
    assert swe.regimes["high"].length_penalty.num_input_tokens_weight == pytest.approx(0.25)

    # Math disabled med via weight=0 while keeping group defaults for low and high.
    assert math.regimes["med"].weight == 0.0
    assert math.regimes["low"].length_penalty.weight == pytest.approx(8e-6)
    assert math.regimes["high"].disable_length_penalty is True
    assert math.regimes["high"].length_penalty is None

    # Full JSON round-trip is idempotent.
    reloaded = OrchestratorConfig.model_validate(cfg.model_dump(mode="json"))
    assert reloaded.model_dump(mode="json") == cfg.model_dump(mode="json")


def test_regime_length_penalty_default_type_and_source_algo_inheritance():
    # 1) When algo.length_penalty omits `type` (GRPO defaults it to "linear"), both
    #    omitted-type and explicit type="linear" regime penalties inherit unset fields.
    cfg = _orch_config(
        algo={"type": "grpo", "length_penalty": {"num_output_tokens_weight": 0.4, "num_turns_weight": 0.05}},
        regimes={
            "implicit": {"weight": 0.5, "length_penalty": {"num_input_tokens_weight": 0.2}},
            "explicit": {"weight": 0.5, "length_penalty": {"type": "linear", "num_input_tokens_weight": 0.01}},
        },
        sources=[
            {"name": "default_env", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}},
            # 2) A source overriding algo.length_penalty propagates its overrides into
            #    inherited group regimes' partial length_penalty dicts.
            {
                "name": "custom_env",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "algo": {"length_penalty": {"num_output_tokens_weight": 0.8}},
            },
        ],
    )
    default_env, custom_env = cfg.train.source
    for r_name, expected_in in [("implicit", 0.2), ("explicit", 0.01)]:
        lp = default_env.regimes[r_name].length_penalty
        assert isinstance(lp, LinearLengthPenaltyConfig)
        assert lp.num_output_tokens_weight == pytest.approx(0.4)
        assert lp.num_input_tokens_weight == pytest.approx(expected_in)
        assert lp.num_turns_weight == pytest.approx(0.05)

        clp = custom_env.regimes[r_name].length_penalty
        assert isinstance(clp, LinearLengthPenaltyConfig)
        assert clp.num_output_tokens_weight == pytest.approx(0.8)
        assert clp.num_input_tokens_weight == pytest.approx(expected_in)
        assert clp.num_turns_weight == pytest.approx(0.05)

    # 3) Standalone regime length_penalty without `type` also defaults to "linear"
    #    when algo.length_penalty is unset, and source overrides can switch type or
    #    flip between reasoning_effort shorthand and sampling.reasoning_effort cleanly.
    cfg2 = _orch_config(
        algo={"type": "grpo", "length_penalty": {"type": "cost", "weight": 4e-6, "num_input_tokens_weight": 0.25}},
        regimes={
            "low": {
                "weight": 0.5,
                "sampling": {"reasoning_effort": "low", "max_tokens": 1024},
                "length_penalty": {"weight": 8e-6},
            },
            "high": {"weight": 0.5, "reasoning_effort": "high"},
        },
        sources=[
            {
                "name": "flipped",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "regimes": {
                    "low": {
                        "reasoning_effort": "medium",
                        "length_penalty": {"type": "linear", "num_output_tokens_weight": 0.3},
                    },
                    "high": {"sampling": {"reasoning_effort": "xhigh"}},
                },
            },
            {
                "name": "standalone_linear",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "algo": {"type": "grpo", "length_penalty": None},
                "regimes": {"only": {"length_penalty": {"num_output_tokens_weight": 0.15}}},
            },
            {
                "name": "partial_cost",
                "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                "algo": {"length_penalty": {"num_input_tokens_weight": 0.6}},
            },
        ],
    )
    flipped, standalone, partial_cost = cfg2.train.source
    assert flipped.regimes["low"].sampling_overrides() == {"reasoning_effort": "medium", "max_tokens": 1024}
    assert isinstance(flipped.regimes["low"].length_penalty, LinearLengthPenaltyConfig)
    assert flipped.regimes["low"].length_penalty.num_output_tokens_weight == pytest.approx(0.3)
    assert flipped.regimes["high"].sampling_overrides() == {"reasoning_effort": "xhigh"}
    assert isinstance(standalone.regimes["only"].length_penalty, LinearLengthPenaltyConfig)
    assert standalone.regimes["only"].length_penalty.num_output_tokens_weight == pytest.approx(0.15)
    assert isinstance(partial_cost.algo.length_penalty, CostLengthPenaltyConfig)
    assert partial_cost.algo.length_penalty.num_input_tokens_weight == pytest.approx(0.6)
    assert isinstance(partial_cost.regimes["low"].length_penalty, CostLengthPenaltyConfig)
    assert partial_cost.regimes["low"].length_penalty.weight == pytest.approx(8e-6)
    assert partial_cost.regimes["low"].length_penalty.num_input_tokens_weight == pytest.approx(0.6)

    # 4) When every regime overrides group_size, resolve_batching checks the reachable
    #    regime group sizes rather than an unused source.group_size.
    cfg3 = _orch_config(
        batch_size=12,
        group_size=8,
        regimes={"low": {"group_size": 4}, "high": {"group_size": 6}},
        sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    assert cfg3.batch_size == 12


def test_regime_length_penalty_inheritance_without_type_discriminator(monkeypatch):
    from prime_rl.configs.components.orchestrator import regimes as regimes_mod

    monkeypatch.setattr(regimes_mod, "_LENGTH_PENALTY_HAS_TYPE", False)
    raw = {
        "algo": {
            "type": "grpo",
            "length_penalty": {
                "max_penalty": 1.0,
                "model": {"input_cost_per_million": 1.0, "output_cost_per_million": 4.0},
            },
        },
        "regimes": {
            "low": {
                "weight": 0.3,
                "length_penalty": {"lambda_cost": 0.08, "model": {"output_cost_per_million": 6.0}},
            },
            "high": {"weight": 0.7, "disable_length_penalty": True},
        },
    }
    resolved = regimes_mod.inherit_regime_length_penalties(raw)
    low_lp = resolved["regimes"]["low"]["length_penalty"]
    assert "type" not in low_lp
    assert low_lp == {
        "max_penalty": 1.0,
        "lambda_cost": 0.08,
        "model": {"input_cost_per_million": 1.0, "output_cost_per_million": 6.0},
    }
    # default_length_penalty_type is a no-op when LengthPenaltyConfig has no `type` discriminator.
    assert regimes_mod.TrainRegimeConfig.default_length_penalty_type({"lambda_cost": 0.05}) == {"lambda_cost": 0.05}


def test_regime_validation_errors():
    # Empty regime name.
    with pytest.raises(ValueError, match="empty"):
        _orch_config(
            regimes={"": {"weight": 1.0}},
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # All regime weights set to zero.
    with pytest.raises(ValueError, match="weight > 0"):
        _orch_config(
            regimes={"low": {"weight": 0.0}, "high": {"weight": 0.0}},
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # Conflicting reasoning_effort shorthand vs sampling.reasoning_effort.
    with pytest.raises(ValueError, match="Conflicting reasoning_effort"):
        _orch_config(
            regimes={"bad": {"reasoning_effort": "low", "sampling": {"reasoning_effort": "high"}}},
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # Conflicting length_penalty + disable_length_penalty.
    with pytest.raises(ValueError, match="cannot set both"):
        _orch_config(
            regimes={
                "bad": {
                    "length_penalty": {"type": "cost", "weight": 1e-6},
                    "disable_length_penalty": True,
                }
            },
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # Policy sources reject distribution-altering sampling params on regimes.
    with pytest.raises(ValueError, match="regime sampling only supports"):
        _orch_config(
            regimes={"hot": {"sampling": {"temperature": 1.5}}},
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # Non-GRPO sources reject regime length penalties.
    with pytest.raises(ValueError, match="only supported for GRPO"):
        _orch_config(
            sources=[
                {
                    "env": {"taskset": {"id": "harbor", "dataset": "demo"}},
                    "algo": {"type": "max_rl"},
                    "regimes": {"low": {"length_penalty": {"type": "cost", "weight": 1e-6}}},
                }
            ],
        )

    # Per-regime group_size must divide batch_size.
    with pytest.raises(ValueError, match="must be divisible"):
        _orch_config(
            batch_size=8,
            group_size=2,
            regimes={"wide": {"group_size": 3}},
            sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
        )

    # Reserved env name "regime" is rejected.
    with pytest.raises(ValueError, match="reserved"):
        _orch_config(sources=[{"name": "regime", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}])


def test_regime_live_config_diff():
    old = _orch_config(
        regimes={
            "low": {"weight": 0.3, "reasoning_effort": "low", "length_penalty": {"type": "cost", "weight": 8e-6}},
            "high": {"weight": 0.7, "reasoning_effort": "high"},
        },
        sources=[{"env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    dumped = old.model_dump(mode="json")
    dumped["train"]["source"][0]["regimes"]["low"]["weight"] = 0.0  # live pause
    dumped["train"]["source"][0]["regimes"]["low"]["length_penalty"]["weight"] = 5e-6
    dumped["train"]["source"][0]["regimes"]["low"]["reasoning_effort"] = "medium"
    dumped["train"]["source"][0]["regimes"]["low"]["sampling"] = {"max_tokens": 4096}
    dumped["train"]["source"][0]["regimes"]["high"]["disable_length_penalty"] = True
    dumped["train"]["source"][0]["regimes"]["high"]["group_size"] = 4

    # validate_update checks frozen_raw_changes on the raw dict before model_validate mutates it.
    updated, changes = validate_update(old, dumped)
    changed_paths = {c.path for c in changes}
    assert "train.source[0].regimes.low.weight" in changed_paths
    assert "train.source[0].regimes.low.length_penalty.weight" in changed_paths
    assert "train.source[0].regimes.low.reasoning_effort" in changed_paths
    assert "train.source[0].regimes.low.sampling" in changed_paths
    assert "train.source[0].regimes.high.disable_length_penalty" in changed_paths
    assert "train.source[0].regimes.high.group_size" in changed_paths
    assert updated.train.source[0].regimes["low"].weight == 0.0

    # Adding or removing a regime key is frozen.
    added = old.model_dump(mode="json")
    added["train"]["source"][0]["regimes"]["extra"] = {"weight": 0.1, "reasoning_effort": "xhigh"}
    with pytest.raises(InvalidConfigError) as err:
        validate_update(old, added)
    assert "train.source[0].regimes" in err.value.detail["frozen"]

    # Group-level train.regimes defaults are Frozen().
    group_edited = old.model_dump(mode="json")
    group_edited["train"]["regimes"]["low"]["weight"] = 0.5
    with pytest.raises(InvalidConfigError) as err:
        validate_update(old, group_edited)
    assert "train.regimes.low.weight" in err.value.detail["frozen"]


# ── TrainSource regime sampling & checkpoints ───────────────────────────────


def test_train_source_samples_regimes_by_weight_and_roundtrips_checkpoints():
    cfg = _orch_config(
        batch_size=8,
        group_size=2,
        regimes={
            "low": {"weight": 0.25, "group_size": 4},
            "high": {"weight": 0.75},
            "paused": {"weight": 0.0},
        },
        sources=[{"name": "env_a", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    envs = _make_train_envs(cfg)
    source = TrainSource(envs)

    counts = Counter()
    seen_sizes: dict[str, set[int]] = {"low": set(), "high": set()}
    drawn = []
    for _ in range(200):
        req = source.next_task(step=1)
        assert req.regime in {"low", "high"}  # paused (weight=0) is never drawn
        assert source.group_regime(req.group_id) == req.regime
        assert source.group_size(req.group_id) == req.rollouts
        counts[req.regime] += 1
        seen_sizes[req.regime].add(req.rollouts)
        drawn.append(req)

    assert seen_sizes["low"] == {4}
    assert seen_sizes["high"] == {2}
    assert counts["high"] > counts["low"]

    # Closing groups clears group_regime and group_size.
    first_gid = drawn[0].group_id
    source.close_groups([first_gid])
    assert source.group_regime(first_gid) is None
    assert source.group_size(first_gid) is None

    # Save & restore via state_dict preserves open groups with their regimes.
    second = drawn[1]
    ckpt_state = source.state_dict()
    envs2 = _make_train_envs(cfg)
    restored = TrainSource(envs2)
    restored.load_state_dict(ckpt_state)
    replayed = restored.next_task(step=2)
    assert replayed.task.key == second.task.key
    assert replayed.rollouts == second.rollouts
    assert replayed.regime == second.regime

    # Backwards compatibility: legacy 3-tuple checkpoints load cleanly with regime=None.
    first_task = _dummy_tasks()[0]
    legacy_state = {
        "rng": ckpt_state["rng"],
        "envs": ckpt_state["envs"],
        "open_groups": [("env_a", first_task.key, 2)],
    }
    restored_legacy = TrainSource(_make_train_envs(cfg))
    restored_legacy.load_state_dict(legacy_state)
    legacy_req = restored_legacy.next_task(step=2)
    assert legacy_req.task.key == first_task.key
    assert legacy_req.rollouts == 2
    assert legacy_req.regime is None

    # Live reconfigure can pause high (weight=0) and unpause paused (weight=1).
    new_dump = cfg.model_dump(mode="json")
    new_dump["train"]["source"][0]["regimes"]["low"]["weight"] = 0.0
    new_dump["train"]["source"][0]["regimes"]["high"]["weight"] = 0.0
    new_dump["train"]["source"][0]["regimes"]["paused"]["weight"] = 1.0
    new_cfg = OrchestratorConfig.model_validate(new_dump)
    update = ConfigUpdate(revision=1, step=5, config=new_cfg, changes=())
    envs.reconfigure(update)
    source.reconfigure(update)
    assert all(source.next_task(step=5).regime == "paused" for _ in range(20))


# ── TrainEnv per-regime sampling merge & live updates ───────────────────────


def test_train_env_merges_regime_sampling_and_preserves_replay():
    cfg = _orch_config(
        sampling={"temperature": 0.8, "top_p": 0.9, "max_completion_tokens": 1024},
        regimes={
            "low": {"reasoning_effort": "low", "sampling": {"max_tokens": 512}},
            "chat": {"sampling": {"chat_template_kwargs": {"enable_thinking": False}}},
            "default": {},
        },
        sources=[{"name": "env_a", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    env: TrainEnv = _make_train_envs(cfg).get("env_a")

    low_s = env.sampling_at(1, regime="low")
    assert low_s.temperature == 0.8
    assert low_s.top_p == 0.9
    assert low_s.reasoning_effort == "low"
    assert low_s.max_tokens == 512
    assert low_s.logprobs is True
    assert low_s.extra_args == {"prl_replay": True}

    chat_s = env.sampling_at(1, regime="chat")
    assert chat_s.chat_template_kwargs == {"enable_thinking": False}
    assert chat_s.max_tokens == 1024
    assert chat_s.temperature == 0.8

    default_s = env.sampling_at(1, regime="default")
    assert default_s.reasoning_effort is None
    assert default_s.max_tokens == 1024

    # Live reasoning_effort update applies from step 10 onward without altering step 1 groups.
    updated_dump = cfg.model_dump(mode="json")
    updated_dump["train"]["source"][0]["regimes"]["low"]["reasoning_effort"] = "medium"
    updated_cfg = OrchestratorConfig.model_validate(updated_dump)
    env.reconfigure(updated_cfg.train.source[0], step=10)
    assert env.sampling_at(1, regime="low").reasoning_effort == "low"
    assert env.sampling_at(10, regime="low").reasoning_effort == "medium"


# ── TrainSink + GRPO per-regime length penalty & metrics ────────────────────


def _episode_with_tokens(
    *, env_name: str, group_id: str, reward: float, completion_tokens: int, prompt_tokens: int = 10
):
    t = trace(reward=reward)
    t.calls = [
        ModelCall(
            node=2,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
            finish_reason="stop",
        )
    ]
    ep = vf.Episode(
        env=vf.EnvInfo(id=env_name, name=env_name),
        task=t.task,
        group=vf.GroupInfo(id=group_id),
        traces=[t],
        ok=True,
        run=vf.TrainRunInfo(id="run", work=vf.TrainWorkInfo(step=1, policy=vf.PolicySpan(start=0, end=0))),
    )
    return received(ep)


def test_train_sink_applies_per_regime_length_penalty_and_emits_regime_metrics():
    cfg = _orch_config(
        batch_size=8,
        group_size=2,
        algo={
            "type": "grpo",
            "length_penalty": {
                "type": "cost",
                "weight": 1e-4,
                "num_output_tokens_weight": 1.0,
                "num_input_tokens_weight": 0.0,
            },
        },
        regimes={
            "low": {"length_penalty": {"weight": 1e-3}},
            "inherit": {},
            "unpenalized": {"disable_length_penalty": True},
        },
        sources=[{"name": "env_a", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    envs = _make_train_envs(cfg)
    regimes_by_gid = {"g_low": "low", "g_inherit": "inherit", "g_none": "unpenalized"}
    sink = TrainSink(
        cfg,
        train_envs=envs,
        progress=Progress(step=1),
        batch_size=8,
        group_size=lambda gid: 2,
        group_regime=regimes_by_gid.get,
    )

    async def run():
        eps = {}
        for gid in ("g_low", "g_inherit", "g_none"):
            e0 = _episode_with_tokens(env_name="env_a", group_id=gid, reward=1.0, completion_tokens=500)
            e1 = _episode_with_tokens(env_name="env_a", group_id=gid, reward=0.0, completion_tokens=100)
            eps[gid] = (e0, e1)
            await sink.add(e0)
            await sink.add(e1)
        return eps

    eps = asyncio.run(run())
    assert trace_advantage(eps["g_low"][0].traces[0]) == pytest.approx(0.3, abs=1e-5)
    assert trace_advantage(eps["g_low"][1].traces[0]) == pytest.approx(-0.3, abs=1e-5)

    assert trace_advantage(eps["g_inherit"][0].traces[0]) == pytest.approx(0.48, abs=1e-5)
    assert trace_advantage(eps["g_inherit"][1].traces[0]) == pytest.approx(-0.48, abs=1e-5)

    assert trace_advantage(eps["g_none"][0].traces[0]) == pytest.approx(0.5, abs=1e-5)
    assert trace_advantage(eps["g_none"][1].traces[0]) == pytest.approx(-0.5, abs=1e-5)

    # RolloutWindow carries per-regime metrics and regime_share.
    window = sink.take_rollout_window(force=True)
    assert window is not None
    flat = window.metrics.to_dict()
    expected_shaped = {"low": 0.2, "inherit": 0.47, "unpenalized": 0.5}
    for name, shaped_mean in expected_shaped.items():
        assert flat[f"train/regime/{name}/all/agent/reward/mean"] == pytest.approx(0.5)
        assert flat[f"train/regime/{name}/all/agent/shaped_reward/mean"] == pytest.approx(shaped_mean, abs=1e-5)
        assert flat[f"rollout/regime_share/{name}"] == pytest.approx(1 / 3)

    # TrainEpisodes.by_regime partitions effective episodes cleanly.
    all_eps = [ep for pair in eps.values() for ep in pair]
    cohort = TrainEpisodes(all_eps, sampled_trace_ids={t.id for ep in all_eps for t in ep.traces})
    by_regime = cohort.effective.by_regime(regimes_by_gid)
    assert set(by_regime) == {"low", "inherit", "unpenalized"}
    assert all(len(pool) == 2 for pool in by_regime.values())


def test_dispatcher_sends_same_regime_sampling_to_every_rollout_in_group():
    cfg = _orch_config(
        batch_size=8,
        group_size=4,
        regimes={
            "low": {"weight": 0.5, "reasoning_effort": "low", "sampling": {"max_tokens": 256}},
            "high": {"weight": 0.5, "reasoning_effort": "high", "sampling": {"max_tokens": 2048}},
        },
        sources=[{"name": "env_a", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    envs = _make_train_envs(cfg)
    env = envs.get("env_a")
    source = TrainSource(envs)

    dispatched: dict[str, list[vf.SamplingConfig]] = {}

    async def fake_run(
        client,
        model_name,
        sampling,
        cache_salt,
        task_data,
        on_delta=None,
        run=None,
        record=None,
        live=True,
        group_id=None,
        restore=None,
        request_id=None,
    ):
        dispatched.setdefault(group_id, []).append(sampling)
        return _episode_with_tokens(env_name="env_a", group_id=group_id, reward=1.0, completion_tokens=10)

    env.run = fake_run
    dummy_clients = SimpleNamespace(
        train_client=vf.TrainClientConfig(base_url="http://127.0.0.1:8000/v1"),
        eval_client=vf.EvalClientConfig(base_url="http://127.0.0.1:8000/v1"),
        finish_sessions=lambda sids: asyncio.sleep(0),
    )
    env.clients = dummy_clients
    dispatcher = Dispatcher(
        train_envs=envs,
        eval_envs=None,
        train_source=source,
        eval_source=None,
        policy_clients=dummy_clients,
        policy=Policy(version=0, model_name="test-model"),
        progress=Progress(step=1),
        initial_max_inflight=16,
        max_inflight_ceiling=16,
        dispatch_per_minute=None,
        run_id="run",
        run_name="test",
    )

    async def run():
        # Schedule 3 full groups (12 rollouts total).
        for _ in range(12):
            assert await dispatcher.try_schedule("train")
        await asyncio.gather(*list(dispatcher.inflight))

    asyncio.run(run())
    assert len(dispatched) == 3
    for gid, samplings in dispatched.items():
        assert len(samplings) == 4
        efforts = {s.reasoning_effort for s in samplings}
        max_tokens = {s.max_tokens for s in samplings}
        assert len(efforts) == 1
        assert len(max_tokens) == 1
        expected_regime = source.group_regime(gid)
        assert expected_regime in {"low", "high"}
        assert efforts == {expected_regime}
        assert max_tokens == ({256} if expected_regime == "low" else {2048})


def test_legacy_pickled_group_state_without_regime_resumes_cleanly():
    # Simulate a rollout checkpoint pickled before GroupState.regime existed.
    legacy = GroupState(
        kind="train",
        env_name="env_a",
        task=vf.Task(data=vf.TaskData(idx=0, prompt="p0")),
        step=3,
        episodes_to_schedule=1,
        target_episodes=2,
        group_id=uuid.uuid4(),
    )
    del legacy.__dict__["regime"]
    restored = pickle.loads(pickle.dumps(legacy))
    assert "regime" in restored.__dict__
    assert restored.regime is None


def test_adopt_open_groups_drops_missing_regimes_consistently_with_reopen():
    cfg = _orch_config(
        batch_size=8,
        group_size=2,
        regimes={"low": {"weight": 1.0, "reasoning_effort": "low"}},
        sources=[{"name": "env_a", "env": {"taskset": {"id": "harbor", "dataset": "demo"}}}],
    )
    envs = _make_train_envs(cfg)
    source = TrainSource(envs)
    tasks = _dummy_tasks()

    source.adopt_open_groups(
        open_groups={
            "g_kept": ("env_a", tasks[0].key, 2, "low"),
            "g_removed": ("env_a", tasks[1].key, 2, "deleted_regime"),
            "g_none": ("env_a", tasks[2].key, 2, None),
            "g_other_env": ("removed_env", tasks[3].key, 2, "low"),
        },
        reopened=[
            ("env_a", tasks[4].key, 2, "low"),
            ("env_a", tasks[5].key, 2, "deleted_regime"),
        ],
    )

    assert source.open_groups == {
        "g_kept": ("env_a", tasks[0].key, 2, "low"),
        "g_removed": ("env_a", tasks[1].key, 2),
        "g_none": ("env_a", tasks[2].key, 2),
    }
    assert source.group_regime("g_kept") == "low"
    assert source.group_regime("g_removed") is None
    assert source.group_regime("g_none") is None

    replayed_kept = source.next_task(step=2)
    replayed_removed = source.next_task(step=2)
    assert replayed_kept.regime == "low"
    assert replayed_removed.regime is None

    # Dispatcher.resume_open_work also clears missing regimes on restored GroupState objects.
    dummy_clients = SimpleNamespace(
        train_client=vf.TrainClientConfig(base_url="http://127.0.0.1:8000/v1"),
        eval_client=vf.EvalClientConfig(base_url="http://127.0.0.1:8000/v1"),
        finish_sessions=lambda sids: asyncio.sleep(0),
    )
    dispatcher = Dispatcher(
        train_envs=envs,
        eval_envs=None,
        train_source=source,
        eval_source=None,
        policy_clients=dummy_clients,
        policy=Policy(version=0, model_name="test-model"),
        progress=Progress(step=2),
        initial_max_inflight=8,
        max_inflight_ceiling=8,
        dispatch_per_minute=None,
        run_id="run",
        run_name="test",
    )
    kept_group = GroupState(
        kind="train",
        env_name="env_a",
        task=tasks[0],
        step=1,
        episodes_to_schedule=1,
        target_episodes=2,
        group_id=uuid.uuid4(),
        regime="low",
    )
    removed_group = GroupState(
        kind="train",
        env_name="env_a",
        task=tasks[1],
        step=1,
        episodes_to_schedule=1,
        target_episodes=2,
        group_id=uuid.uuid4(),
        regime="deleted_regime",
    )
    dispatcher.resume_open_work([kept_group, removed_group], [])
    assert dispatcher.groups[kept_group.group_id].regime == "low"
    assert dispatcher.groups[removed_group.group_id].regime is None
