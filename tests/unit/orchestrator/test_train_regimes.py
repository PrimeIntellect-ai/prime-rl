import asyncio
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import Usage

from prime_rl.configs.blocks.length_penalty import CostLengthPenaltyConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.control.types import ConfigUpdate
from prime_rl.orchestrator.credit import trace_advantage
from prime_rl.orchestrator.dispatcher import Dispatcher
from prime_rl.orchestrator.envs import TrainEnv, TrainEnvs
from prime_rl.orchestrator.metrics import TrainEpisodes
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import Policy, Progress
from prime_rl.utils.diff import diff_config
from tests.unit.orchestrator.test_train_sink import received, trace


def _orch_config(sources, *, regimes=None, algo=None, batch_size=8, group_size=2, sampling=None):
    train = {
        "group_size": group_size,
        "source": sources,
    }
    if regimes is not None:
        train["regime"] = regimes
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
        addresses={("train", s.resolved_name): "http://127.0.0.1:1" for s in config.train.source},
        config_dir=Path("/tmp"),
        clients=None,
    )
    for env in envs:
        tasks = (tasks_by_env or {}).get(env.name, _dummy_tasks())
        env.tasks = iter(tasks)
        env.num_tasks = len(tasks)
    return envs


# ── Config inheritance & validation ─────────────────────────────────────────


def test_regimes_inherit_from_train_group_and_filter_per_source():
    cfg = _orch_config(
        regimes=[
            {"name": "low", "weight": 0.3, "sampling": {"reasoning_effort": "low"}, "length_penalty": {"weight": 8e-6}},
            {
                "name": "med",
                "weight": 0.4,
                "sampling": {"reasoning_effort": "medium"},
                "length_penalty": {"weight": 3e-6},
            },
            {"name": "high", "weight": 0.3, "sampling": {"reasoning_effort": "high"}, "disable_length_penalty": True},
        ],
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
            {"name": "swe", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}},
            {"name": "math", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}, "regimes": ["low", "high"]},
            {"name": "anchor", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}, "regimes": []},
        ],
    )
    swe, math, anchor = cfg.train.source
    assert [r.name for r in swe.regime] == ["low", "med", "high"]
    assert [r.name for r in math.regime] == ["low", "high"]
    assert anchor.regime == []

    # Partial length_penalty dicts inherited type and input-token weight from group algo.length_penalty.
    assert isinstance(swe.regime[0].length_penalty, CostLengthPenaltyConfig)
    assert swe.regime[0].length_penalty.weight == pytest.approx(8e-6)
    assert swe.regime[0].length_penalty.num_input_tokens_weight == pytest.approx(0.25)
    assert swe.regime[2].disable_length_penalty is True
    assert swe.regime[2].length_penalty is None

    # Full JSON round-trip stays idempotent and keeps sampling overrides sparse.
    reloaded = OrchestratorConfig.model_validate(cfg.model_dump(mode="json"))
    assert reloaded.model_dump(mode="json") == cfg.model_dump(mode="json")
    assert reloaded.train.source[0].regime[0].sampling.model_dump(exclude_unset=True) == {"reasoning_effort": "low"}


def test_regime_validation_errors():
    # Duplicate regime names.
    with pytest.raises(ValueError, match="(?i)duplicate.*regime names"):
        _orch_config(
            regimes=[{"name": "low"}, {"name": "low"}],
            sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
        )

    # Unknown regime name in source filter.
    with pytest.raises(ValueError, match="unknown regimes"):
        _orch_config(
            regimes=[{"name": "low"}],
            sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}, "regimes": ["low", "typo"]}],
        )

    # Conflicting length_penalty + disable_length_penalty.
    with pytest.raises(ValueError, match="cannot set both"):
        _orch_config(
            regimes=[
                {
                    "name": "bad",
                    "length_penalty": {"type": "cost", "weight": 1e-6},
                    "disable_length_penalty": True,
                }
            ],
            sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
        )

    # Policy sources reject distribution-altering sampling params on regimes.
    with pytest.raises(ValueError, match="regime sampling only supports"):
        _orch_config(
            regimes=[{"name": "hot", "sampling": {"temperature": 1.5}}],
            sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
        )

    # Non-GRPO sources reject regime length penalties.
    with pytest.raises(ValueError, match="only supported for GRPO"):
        _orch_config(
            sources=[
                {
                    "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}},
                    "algo": {"type": "max_rl"},
                    "regime": [{"name": "low", "length_penalty": {"type": "cost", "weight": 1e-6}}],
                }
            ],
        )

    # Per-regime group_size must divide batch_size.
    with pytest.raises(ValueError, match="must be divisible"):
        _orch_config(
            batch_size=8,
            group_size=2,
            regimes=[{"name": "wide", "group_size": 3}],
            sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
        )

    # Reserved env name "regime" is rejected.
    with pytest.raises(ValueError, match="reserved"):
        _orch_config(sources=[{"name": "regime", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}])


def test_regime_live_config_diff():
    old = _orch_config(
        regimes=[
            {
                "name": "low",
                "weight": 0.3,
                "sampling": {"reasoning_effort": "low"},
                "length_penalty": {"type": "cost", "weight": 8e-6},
            },
            {"name": "high", "weight": 0.7, "sampling": {"reasoning_effort": "high"}},
        ],
        sources=[{"env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
    )
    dumped = old.model_dump(mode="json")
    dumped["train"]["source"][0]["regime"][0]["weight"] = 0.6
    dumped["train"]["source"][0]["regime"][0]["length_penalty"]["weight"] = 5e-6
    dumped["train"]["source"][0]["regime"][0]["sampling"] = {"reasoning_effort": "medium", "max_tokens": 4096}
    dumped["train"]["source"][0]["regime"][1]["disable_length_penalty"] = True
    dumped["train"]["source"][0]["regime"][1]["group_size"] = 4
    updated = OrchestratorConfig.model_validate(dumped)

    diff = diff_config(old, updated)
    assert diff.frozen == []
    changed_paths = {c.path for c in diff.changes}
    assert "train.source[0].regime[0].weight" in changed_paths
    assert "train.source[0].regime[0].length_penalty.weight" in changed_paths
    assert "train.source[0].regime[0].sampling.reasoning_effort" in changed_paths
    assert "train.source[0].regime[0].sampling.max_tokens" in changed_paths
    assert "train.source[0].regime[1].disable_length_penalty" in changed_paths
    assert "train.source[0].regime[1].group_size" in changed_paths

    # Renaming a regime is frozen.
    renamed = old.model_dump(mode="json")
    renamed["train"]["source"][0]["regime"][0]["name"] = "renamed"
    diff_renamed = diff_config(old, OrchestratorConfig.model_validate(renamed))
    assert "train.source[0].regime[0].name" in diff_renamed.frozen


# ── TrainSource regime sampling & checkpoints ───────────────────────────────


def test_train_source_samples_regimes_by_weight_and_roundtrips_checkpoints():
    cfg = _orch_config(
        batch_size=8,
        group_size=2,
        regimes=[
            {"name": "low", "weight": 0.25, "group_size": 4},
            {"name": "high", "weight": 0.75},
        ],
        sources=[{"name": "env_a", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
    )
    envs = _make_train_envs(cfg)
    source = TrainSource(envs)

    counts = Counter()
    seen_sizes: dict[str, set[int]] = {"low": set(), "high": set()}
    drawn = []
    for _ in range(200):
        req = source.next_task(step=1)
        assert req.regime in {"low", "high"}
        assert source.group_regime(req.group_id) == req.regime
        assert source.group_size(req.group_id) == req.rollouts
        counts[req.regime] += 1
        seen_sizes[req.regime].add(req.rollouts)
        drawn.append(req)

    assert seen_sizes["low"] == {4}
    assert seen_sizes["high"] == {2}
    # 0.75 vs 0.25 over 200 draws should strongly favor "high".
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

    # Live reconfigure updates regime weights for subsequent draws.
    new_dump = cfg.model_dump(mode="json")
    new_dump["train"]["source"][0]["regime"][0]["weight"] = 1000.0
    new_dump["train"]["source"][0]["regime"][1]["weight"] = 1e-6
    new_cfg = OrchestratorConfig.model_validate(new_dump)
    update = ConfigUpdate(revision=1, step=5, config=new_cfg, changes=())
    envs.reconfigure(update)
    source.reconfigure(update)
    new_draws = [source.next_task(step=5).regime for _ in range(30)]
    assert all(r == "low" for r in new_draws)


# ── TrainEnv per-regime sampling merge & live updates ───────────────────────


def test_train_env_merges_regime_sampling_and_preserves_replay():
    cfg = _orch_config(
        sampling={"temperature": 0.8, "top_p": 0.9, "max_completion_tokens": 1024},
        regimes=[
            {"name": "low", "sampling": {"reasoning_effort": "low", "max_tokens": 512}},
            {"name": "chat", "sampling": {"chat_template_kwargs": {"enable_thinking": False}}},
            {"name": "default"},
        ],
        sources=[{"name": "env_a", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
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

    # Live sampling update applies from step 10 onward without altering step 1 groups.
    updated_dump = cfg.model_dump(mode="json")
    updated_dump["train"]["source"][0]["regime"][0]["sampling"] = {"reasoning_effort": "medium"}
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
        regimes=[
            {"name": "low", "length_penalty": {"weight": 1e-3}},
            {"name": "inherit"},
            {"name": "unpenalized", "disable_length_penalty": True},
        ],
        sources=[{"name": "env_a", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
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
        # Identical (reward, tokens) across all 3 groups:
        # Rollout 0: reward=1.0, output_tokens=500
        # Rollout 1: reward=0.0, output_tokens=100
        #
        # - "low" (weight=1e-3): shaped = [1.0 - 0.5, 0.0 - 0.1] = [0.5, -0.1], baseline = 0.2 -> adv = [+0.3, -0.3]
        # - "inherit" (weight=1e-4): shaped = [0.95, -0.01], baseline = 0.47 -> adv = [+0.48, -0.48]
        # - "unpenalized" (disabled): shaped = [1.0, 0.0], baseline = 0.5 -> adv = [+0.5, -0.5]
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
        regimes=[
            {"name": "low", "weight": 0.5, "sampling": {"reasoning_effort": "low", "max_tokens": 256}},
            {"name": "high", "weight": 0.5, "sampling": {"reasoning_effort": "high", "max_tokens": 2048}},
        ],
        sources=[{"name": "env_a", "env": {"taskset": {"id": "textarena", "game": "Wordle-v0"}}}],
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
        # Every rollout in the same group shares the exact same regime sampling.
        assert len(efforts) == 1
        assert len(max_tokens) == 1
        expected_regime = source.group_regime(gid)
        assert expected_regime in {"low", "high"}
        assert efforts == {expected_regime}
        assert max_tokens == ({256} if expected_regime == "low" else {2048})
