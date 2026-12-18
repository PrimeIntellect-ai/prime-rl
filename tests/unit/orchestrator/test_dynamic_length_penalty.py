"""Unit and closed-loop async-stability tests for DynamicBudgetController."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from pydantic import ValidationError

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import (
    DynamicLengthPenaltyConfig,
    LengthPenaltyConfig,
    ModelPricingConfig,
    ToolPricingConfig,
)
from prime_rl.configs.components.orchestrator.sources import TrainConfig
from prime_rl.env.heads import AgentHead, EpisodeHead, TaskHead, TraceHead
from prime_rl.orchestrator.algo.budget import CallNode, DynamicBudgetController, ExecutionGraph
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.credit import BUDGET_COST_KEY, BUDGET_REVISION_KEY, BUDGET_TIME_KEY, trace_advantage
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.transports.batch.types import UNLABELED
from prime_rl.utils.diff import diff_config


def _make_episode(
    *,
    cost_units: float,
    time_s: float,
    reward: float = 0.5,
    version: int | None = 0,
    policy_start: int | None = None,
    ep_id: str = "ep",
    env_name: str = "env_a",
    stop_condition: str | None = None,
) -> EpisodeHead:
    """Build a synthetic EpisodeHead whose ExecutionGraph evaluates to exact (cost_units, time_s)
    under unit pricing (output_cost_per_million = 1e6, output_tokens_per_second = 1.0)."""
    out_tokens = int(round(cost_units))
    # Use output_tokens for cost (at $1e6/1M = $1/tok) and overhead_seconds for exact time via trace_tools/model.
    # Better: cost = out_tokens (output_cost_per_million = 1_000_000), time = uncached_in (input_tps = 1.0).
    in_tokens = int(round(time_s))
    graph = ExecutionGraph(
        calls=[
            CallNode(
                node=0,
                uncached_input_tokens=in_tokens,
                output_tokens=out_tokens,
            )
        ]
    )
    versions = {version: max(1, out_tokens)} if version is not None else {UNLABELED: max(1, out_tokens)}
    run = None
    if policy_start is not None:
        run = vf.TrainRunInfo(
            work=vf.TrainWorkInfo(
                step=policy_start,
                policy=vf.PolicySpan(start=policy_start, end=policy_start),
            )
        )
    trace = TraceHead(
        id=f"tr-{ep_id}",
        task=TaskHead(type="t", key="k0", idx=0),
        agent=AgentHead(name="agent", trainable=True),
        ok=True,
        is_completed=True,
        reward=reward,
        num_turns=1,
        has_sampled_tokens=True,
        trainable_tokens=max(1, out_tokens),
        trainable_turns=1,
        stop_condition=stop_condition,
        execution_graph=graph,
        versions=versions,
    )
    return EpisodeHead(
        id=ep_id,
        env=vf.EnvInfo(name=env_name),
        task=TaskHead(type="t", key="k0", idx=0),
        run=run,
        ok=True,
        traces=[trace],
    )


def _unit_pricing() -> ModelPricingConfig:
    """1 output token = 1.0 cost unit; 1 uncached input token = 1.0 second."""
    return ModelPricingConfig(
        output_cost_per_million=1_000_000.0,
        input_tokens_per_second=1.0,
    )


def test_dynamic_config_validation_and_live_diff():
    with pytest.raises(ValidationError, match="at least one of target_cost or target_time"):
        DynamicLengthPenaltyConfig()

    with pytest.raises(ValidationError, match="min_weight"):
        DynamicLengthPenaltyConfig(target_cost=10.0, min_weight=0.6, max_weight=0.5)

    with pytest.raises(ValidationError, match="init_weight"):
        DynamicLengthPenaltyConfig(target_cost=10.0, min_weight=0.1, max_weight=0.5, init_weight=0.05)

    with pytest.raises(ValidationError, match="deadband"):
        DynamicLengthPenaltyConfig(target_cost=10.0, deadband=1.0, max_log_error=1.0)

    # LengthPenaltyConfig.dynamic is Live()-updatable with zero frozen diffs.
    env = {"taskset": {"id": "harbor"}}
    cfg1 = TrainConfig.model_validate(
        {
            "source": [
                {
                    "name": "s1",
                    "env": env,
                    "algo": {
                        "type": "grpo",
                        "length_penalty": {
                            "dynamic": {"target_cost": 100.0, "target_time": 30.0},
                        },
                    },
                }
            ]
        }
    )
    cfg2 = TrainConfig.model_validate(
        {
            "source": [
                {
                    "name": "s1",
                    "env": env,
                    "algo": {
                        "type": "grpo",
                        "length_penalty": {
                            "dynamic": {"target_cost": 50.0, "target_time": 20.0, "step_size": 0.4},
                        },
                    },
                }
            ]
        }
    )
    diff = diff_config(cfg1, cfg2)
    assert diff.frozen == []
    assert [c.path for c in diff.changes] == [
        "source[0].algo.length_penalty.dynamic.target_cost",
        "source[0].algo.length_penalty.dynamic.target_time",
        "source[0].algo.length_penalty.dynamic.step_size",
    ]


def test_1d_cost_only_and_time_only_updates_deadband_and_zero_floor():
    # 1. Cost-only: leaves static lambda_time untouched, adapts lambda_cost up & down to zero floor and back.
    lp_cost = LengthPenaltyConfig(
        lambda_cost=0.0,
        lambda_time=0.007,
        model=_unit_pricing(),
        dynamic=DynamicLengthPenaltyConfig(
            target_cost=100.0,
            init_weight=0.1,
            min_weight=0.0,
            max_weight=0.5,
            step_size=0.5,
            deadband=0.05,
            min_samples=2,
            settle_steps=1,
        ),
    )
    ctrl = DynamicBudgetController(lp_cost)
    assert ctrl.cost_share == 1.0
    assert ctrl.effective_lambda_time == pytest.approx(0.007)
    assert ctrl.effective_lambda_cost == pytest.approx(0.1 / 100.0)

    # Inside deadband (+/- 5% around 100): no update, gate remains open at version 0.
    eps_ok = [_make_episode(cost_units=102.0, time_s=10.0, version=0, ep_id=f"ok-{i}") for i in range(2)]
    assert ctrl.observe_group(eps_ok) is False
    assert ctrl.revision == 0
    assert ctrl.gate_version == 0
    assert ctrl.updates == 0

    # Over target (2x target = 200): lambda_cost increases, revision bumps, gate closes.
    eps_hi = [_make_episode(cost_units=200.0, time_s=10.0, version=0, ep_id=f"hi-{i}") for i in range(2)]
    assert ctrl.observe_group(eps_hi) is True
    assert ctrl.revision == 1
    assert ctrl.updates == 1
    assert ctrl.gate_version is None
    assert ctrl.effective_lambda_cost > 0.1 / 100.0
    assert ctrl.effective_lambda_time == pytest.approx(0.007)

    # Repeatedly push well below target (10 vs 100) to hit exact zero floor, then recover cleanly.
    step = 1
    for _ in range(20):
        if ctrl.gate_version is None:
            scored = [_make_episode(cost_units=10.0, time_s=10.0, version=step - 1, ep_id=f"s-{step}")]
            scored[0].traces[0].info[BUDGET_REVISION_KEY] = ctrl.revision
            ctrl.on_batch_shipped(step, scored)
            step += 1
        fresh = [_make_episode(cost_units=10.0, time_s=10.0, version=step, ep_id=f"lo-{step}-{i}") for i in range(2)]
        ctrl.observe_group(fresh)
    assert ctrl.magnitude == 0.0
    assert ctrl.effective_lambda_cost == 0.0

    # Recovery from zero floor when cost spikes back above target.
    if ctrl.gate_version is None:
        scored = [_make_episode(cost_units=250.0, time_s=10.0, version=step - 1, ep_id=f"rec-s-{step}")]
        scored[0].traces[0].info[BUDGET_REVISION_KEY] = ctrl.revision
        ctrl.on_batch_shipped(step, scored)
        step += 1
    spike = [_make_episode(cost_units=250.0, time_s=10.0, version=step, ep_id=f"sp-{i}") for i in range(2)]
    assert ctrl.observe_group(spike) is True
    assert ctrl.magnitude > 0.0
    assert ctrl.effective_lambda_cost > 0.0

    # 2. Time-only: cost_share == 0.0, static lambda_cost untouched.
    lp_time = LengthPenaltyConfig(
        lambda_cost=0.03,
        model=_unit_pricing(),
        dynamic=DynamicLengthPenaltyConfig(
            target_time=20.0,
            init_weight=0.1,
            min_samples=2,
        ),
    )
    tctrl = DynamicBudgetController(lp_time)
    assert tctrl.cost_share == 0.0
    assert tctrl.effective_lambda_cost == pytest.approx(0.03)
    assert tctrl.effective_lambda_time == pytest.approx(0.1 / 20.0)


def test_2d_rho_ray_shifts_toward_violating_axis_and_respects_locked_ray():
    lp_2d = LengthPenaltyConfig(
        model=_unit_pricing(),
        dynamic=DynamicLengthPenaltyConfig(
            target_cost=100.0,
            target_time=50.0,
            init_weight=0.1,
            init_cost_share=0.5,
            min_cost_share=0.05,
            step_size=0.3,
            rho_step_size=0.6,
            deadband=0.05,
            min_samples=2,
            settle_steps=1,
        ),
    )
    ctrl = DynamicBudgetController(lp_2d)
    assert ctrl.cost_share == pytest.approx(0.5)

    # Cost is 2.5x over target while time is 0.4x under target -> ray tilts strongly toward cost,
    # increasing lambda_cost and relaxing lambda_time, while keeping cost_share <= 1 - min_cost_share.
    init_lc = ctrl.effective_lambda_cost
    init_lt = ctrl.effective_lambda_time
    step = 1
    for _ in range(10):
        if ctrl.gate_version is None:
            s_ep = _make_episode(cost_units=250.0, time_s=20.0, version=step - 1, ep_id=f"s-{step}")
            s_ep.traces[0].info[BUDGET_REVISION_KEY] = ctrl.revision
            ctrl.on_batch_shipped(step, [s_ep])
            step += 1
        fresh = [_make_episode(cost_units=250.0, time_s=20.0, version=step, ep_id=f"f-{step}-{i}") for i in range(2)]
        ctrl.observe_group(fresh)

    assert ctrl.cost_share > 0.85
    assert ctrl.cost_share <= 0.95 + 1e-9
    assert ctrl.effective_lambda_cost > init_lc * 2.0
    assert ctrl.effective_lambda_time <= init_lt * 0.5 + 1e-9
    assert (ctrl.effective_lambda_cost / ctrl.effective_lambda_time) > (init_lc / init_lt) * 15.0

    # Locked ray (rho_step_size = 0.0) keeps cost_share invariant while magnitude adapts.
    lp_locked = LengthPenaltyConfig(
        model=_unit_pricing(),
        dynamic=DynamicLengthPenaltyConfig(
            target_cost=100.0,
            target_time=50.0,
            init_weight=0.1,
            init_cost_share=0.3,
            rho_step_size=0.0,
            min_samples=2,
        ),
    )
    locked = DynamicBudgetController(lp_locked)
    fresh = [_make_episode(cost_units=300.0, time_s=20.0, version=0, ep_id=f"lk-{i}") for i in range(2)]
    locked.observe_group(fresh)
    assert locked.cost_share == pytest.approx(0.3)


def test_version_gate_prevents_windup_at_128_async_and_converges_cleanly():
    """Closed-loop simulation at max_async_level=128:
    Policy v's expected (cost, time) responds to the lambdas that trained step v (exponentially
    smoothed elasticity). Verify that:
      1. Stale in-flight rollouts (v < gate_version) NEVER wind up lambda during the 128-step lag.
      2. Queued batches scored under an older revision do NOT open the version gate early.
      3. The closed-loop system converges smoothly to within the deadband of (target_cost, target_time)
         without limit-cycle oscillation.
    """
    async_lag = 128
    target_cost = 100.0
    target_time = 40.0
    lp = LengthPenaltyConfig(
        model=_unit_pricing(),
        dynamic=DynamicLengthPenaltyConfig(
            target_cost=target_cost,
            target_time=target_time,
            init_weight=0.05,
            min_weight=0.0,
            max_weight=1.0,
            step_size=0.3,
            rho_step_size=0.3,
            deadband=0.05,
            min_samples=8,
            settle_steps=2,
        ),
    )
    ctrl = DynamicBudgetController(lp)

    # Policy table: maps policy version v -> (mean_cost, mean_time).
    # Initial policy v=0 is expensive (cost=240, time=90); higher lambda pulls cost & time down
    # monotonically toward equilibrium C*(lc), T*(lt) with finite per-step adaptation rate.
    policy_state: dict[int, tuple[float, float]] = {0: (240.0, 90.0)}

    def equilibrium(lc: float, lt: float) -> tuple[float, float]:
        # Coupled realistic response: cost and time both shrink with pressure, with distinct
        # sensitivities so 2D rho-ray adaptation is genuinely exercised.
        c_eq = 240.0 / (1.0 + 400.0 * lc + 80.0 * lt)
        t_eq = 90.0 / (1.0 + 80.0 * lc + 200.0 * lt)
        return c_eq, t_eq

    # First trigger update at v=0 -> revision=1, gate closes.
    init_batch = [_make_episode(cost_units=240.0, time_s=90.0, version=0, ep_id=f"init-{i}") for i in range(8)]
    assert ctrl.observe_group(init_batch) is True
    assert ctrl.revision == 1
    assert ctrl.gate_version is None

    # A stale queued batch stamped with revision 0 must NOT open the gate for revision 1.
    stale_ship = [_make_episode(cost_units=240.0, time_s=90.0, version=0, ep_id="old-q")]
    stale_ship[0].traces[0].info[BUDGET_REVISION_KEY] = 0
    ctrl.on_batch_shipped(1, stale_ship)
    assert ctrl.gate_version is None
    assert ctrl.settled_batches == 0

    # First revision-1 batch at step 2 increments settled_batches to 1 (< settle_steps=2), still closed!
    ship1 = [_make_episode(cost_units=240.0, time_s=90.0, version=0, ep_id="r1-s2")]
    ship1[0].traces[0].info[BUDGET_REVISION_KEY] = 1
    ctrl.on_batch_shipped(2, ship1)
    assert ctrl.gate_version is None
    assert ctrl.settled_batches == 1

    # Second revision-1 batch at step 3 reaches settle_steps=2 -> opens gate_version = 3!
    ship2 = [_make_episode(cost_units=240.0, time_s=90.0, version=0, ep_id="r1-s3")]
    ship2[0].traces[0].info[BUDGET_REVISION_KEY] = 1
    ctrl.on_batch_shipped(3, ship2)
    assert ctrl.gate_version == 3

    # Flood 128 steps of stale rollouts (v = 0, 1, 2 < gate_version=3): ZERO windup!
    rev_before_flood = ctrl.revision
    lc_before_flood = ctrl.effective_lambda_cost
    for k in range(128):
        v_stale = k % 3
        stale_eps = [
            _make_episode(cost_units=240.0, time_s=90.0, version=v_stale, ep_id=f"fl-{k}-{i}") for i in range(4)
        ]
        assert ctrl.observe_group(stale_eps) is False
    assert ctrl.revision == rev_before_flood
    assert ctrl.effective_lambda_cost == lc_before_flood
    assert ctrl.fresh_count == 0

    # Now run a full 2500-step async closed-loop simulation with async_lag=128.
    ctrl = DynamicBudgetController(lp)
    policy_state = {0: (240.0, 90.0)}
    for step in range(1, 2501):
        # Rollouts arriving at `step` were generated by policy `max(0, step - 1 - async_lag)`.
        v_gen = max(0, (step - 1) - async_lag)
        c_gen, t_gen = policy_state[v_gen]
        # Score batch under current controller revision and ship step `step`.
        eps = [_make_episode(cost_units=c_gen, time_s=t_gen, version=v_gen, ep_id=f"st-{step}-{i}") for i in range(4)]
        for ep in eps:
            ep.traces[0].info[BUDGET_REVISION_KEY] = ctrl.revision
        ctrl.observe_group(eps)
        ctrl.on_batch_shipped(step, eps)

        # Trainer updates policy from step-1 -> step using current lambdas.
        c_prev, t_prev = policy_state[step - 1]
        c_eq, t_eq = equilibrium(ctrl.effective_lambda_cost, ctrl.effective_lambda_time)
        policy_state[step] = (
            0.85 * c_prev + 0.15 * c_eq,
            0.85 * t_prev + 0.15 * t_eq,
        )

    final_cost, final_time = policy_state[2500]
    assert abs(math.log(final_cost / target_cost)) < 0.12
    assert abs(math.log(final_time / target_time)) < 0.12
    # Bounded number of updates (no 2500-step windup!).
    assert 3 <= ctrl.updates <= 25


def test_grpo_scoring_unbiased_observe_reconfigure_metrics_and_ckpt_roundtrip():
    cfg = GRPOAlgoConfig(
        length_penalty=LengthPenaltyConfig(
            model=_unit_pricing(),
            dynamic=DynamicLengthPenaltyConfig(
                target_cost=100.0,
                target_time=50.0,
                init_weight=0.2,
                init_cost_share=0.5,
                min_samples=4,
                settle_steps=1,
            ),
        )
    )
    algo = GRPOAlgorithm(cfg, clients=SimpleNamespace())  # type: ignore[arg-type]
    assert algo.budget_controller is not None

    # Score a solved-some group: stamps BUDGET_COST_KEY, BUDGET_TIME_KEY, BUDGET_REVISION_KEY
    # and uses dynamic lambdas (0.1/100 = 0.001 cost, 0.1/50 = 0.002 time).
    ep1 = _make_episode(cost_units=100.0, time_s=50.0, reward=1.0, version=0, ep_id="g1-a")
    ep2 = _make_episode(cost_units=300.0, time_s=50.0, reward=0.0, version=0, ep_id="g1-b")
    asyncio.run(algo.score_group([ep1, ep2]))
    assert ep1.traces[0].info[BUDGET_COST_KEY] == pytest.approx(100.0)
    assert ep1.traces[0].info[BUDGET_TIME_KEY] == pytest.approx(50.0)
    assert ep1.traces[0].info[BUDGET_REVISION_KEY] == 0
    # ep1 shaped = 1.0 - (0.1 + 0.1) = 0.8; ep2 shaped = 0.0 - (0.3 + 0.1) = -0.4; mean = 0.2 -> adv = +0.6, -0.6
    assert trace_advantage(ep1.traces[0]) == pytest.approx(0.6)
    assert trace_advantage(ep2.traces[0]) == pytest.approx(-0.6)

    # Observe both solved-some AND a solved-all group (which was not passed to score_group!)
    # -> total 4 samples reaches min_samples=4 and triggers an unbiased update.
    algo.observe_group([ep1, ep2])
    assert algo.budget_controller.fresh_count == 2
    solved_all = [
        _make_episode(cost_units=200.0, time_s=100.0, reward=1.0, version=0, ep_id="sa-1"),
        _make_episode(cost_units=200.0, time_s=100.0, reward=1.0, version=0, ep_id="sa-2"),
    ]
    algo.observe_group(solved_all)
    assert algo.budget_controller.revision == 1
    assert algo.budget_controller.updates == 1
    assert algo.budget_controller.last_mean_cost == pytest.approx(200.0)
    assert algo.budget_controller.last_mean_time == pytest.approx(75.0)
    # Solved-all traces were not mutated with BUDGET_COST_KEY by observe_group.
    assert BUDGET_COST_KEY not in solved_all[0].traces[0].info

    # Metrics surface all expected controller gauges.
    m = algo.metrics()
    assert m["length_penalty/updates"] == 1.0
    assert m["length_penalty/gate_open"] == 0.0
    assert m["length_penalty/last_mean_cost"] == pytest.approx(200.0)
    assert m["length_penalty/last_mean_time"] == pytest.approx(75.0)

    # State dict round-trip via TrainSource (and backward compatibility when "algorithms" absent).
    saved_state = algo.state_dict()
    algo_restored = GRPOAlgorithm(cfg, clients=SimpleNamespace())  # type: ignore[arg-type]
    algo_restored.load_state_dict(saved_state)
    assert algo_restored.budget_controller is not None
    assert algo_restored.budget_controller.state_dict() == algo.budget_controller.state_dict()

    # Live reconfigure: changing target_cost preserves current effective lambda continuity!
    prev_lc = algo.budget_controller.effective_lambda_cost
    prev_lt = algo.budget_controller.effective_lambda_time
    new_cfg = GRPOAlgoConfig(
        length_penalty=LengthPenaltyConfig(
            model=_unit_pricing(),
            dynamic=DynamicLengthPenaltyConfig(
                target_cost=80.0,
                target_time=50.0,
                max_weight=1.0,
                min_samples=4,
            ),
        )
    )
    algo.reconfigure(new_cfg)
    assert algo.budget_controller.effective_lambda_cost == pytest.approx(prev_lc)
    assert algo.budget_controller.effective_lambda_time == pytest.approx(prev_lt)

    # Live reconfigure disabling dynamic drops controller cleanly.
    algo.reconfigure(GRPOAlgoConfig(length_penalty=LengthPenaltyConfig(lambda_cost=0.1, model=_unit_pricing())))
    assert algo.budget_controller is None
    assert algo.metrics() == {}
    assert algo.state_dict() == {}


def test_train_source_persists_algorithm_state_and_emits_algo_metrics():
    """TrainSource checkpoints non-empty algorithm state_dict and exposes algo/<env>/* metrics."""
    cfg = GRPOAlgoConfig(
        length_penalty=LengthPenaltyConfig(
            model=_unit_pricing(),
            dynamic=DynamicLengthPenaltyConfig(target_cost=100.0, min_samples=1),
        )
    )
    algo1 = GRPOAlgorithm(cfg, clients=SimpleNamespace())  # type: ignore[arg-type]
    algo1.observe_group([_make_episode(cost_units=200.0, time_s=10.0, version=0, ep_id="m1")])
    assert algo1.budget_controller is not None
    assert algo1.budget_controller.updates == 1

    class _DummyCurriculum:
        def state_dict(self):
            return {"cursor": 0}

        def load_state_dict(self, state):
            return None

        def metrics(self):
            return {}

    def _make_source(algo):
        src = TrainSource.__new__(TrainSource)
        src.rng = __import__("random").Random(0)
        env = SimpleNamespace(name="math", algorithm=algo)
        src.envs = [env]
        src.envs_by_name = {"math": env}
        src.curricula = {"math": _DummyCurriculum()}
        src._admitted = {"math": 0}
        src._rejected = {"math": 0}
        src.open_groups = {}
        src.reopened = []
        src.streaming = set()
        return src

    src1 = _make_source(algo1)
    src_metrics = src1.metrics()
    assert src_metrics["algo/math/length_penalty/updates"] == 1.0
    assert src_metrics["algo/math/length_penalty/lambda_cost"] == pytest.approx(
        algo1.budget_controller.effective_lambda_cost
    )

    ckpt = src1.state_dict()
    assert "algorithms" in ckpt
    assert "math" in ckpt["algorithms"]

    algo2 = GRPOAlgorithm(cfg, clients=SimpleNamespace())  # type: ignore[arg-type]
    src2 = _make_source(algo2)
    src2.load_state_dict(ckpt, reopen=False)
    assert algo2.budget_controller is not None
    assert algo2.budget_controller.updates == 1
    assert algo2.budget_controller.effective_lambda_cost == pytest.approx(algo1.budget_controller.effective_lambda_cost)

    # Backward compatibility: checkpoints without "algorithms" load cleanly.
    legacy_ckpt = {k: v for k, v in ckpt.items() if k != "algorithms"}
    algo3 = GRPOAlgorithm(cfg, clients=SimpleNamespace())  # type: ignore[arg-type]
    src3 = _make_source(algo3)
    src3.load_state_dict(legacy_ckpt, reopen=False)
    assert algo3.budget_controller is not None
    assert algo3.budget_controller.updates == 0


def test_live_reconfigure_unchanged_targets_and_pricing_changes():
    """Live reconfigure without changing targets preserves fresh samples for controller tweaks
    and resets fresh samples when model, model_overrides, or tools pricing changes."""
    base_dyn = DynamicLengthPenaltyConfig(target_cost=100.0, target_time=50.0, min_samples=10)
    ctrl = DynamicBudgetController(LengthPenaltyConfig(model=_unit_pricing(), dynamic=base_dyn))
    ctrl.observe_group([_make_episode(cost_units=120.0, time_s=40.0, version=0, ep_id="r1")])
    assert ctrl.fresh_count == 1
    prev_lc = ctrl.effective_lambda_cost
    prev_lt = ctrl.effective_lambda_time

    # Tweaking step_size / max_weight with identical targets and pricing keeps accumulated samples.
    ctrl.reconfigure(
        LengthPenaltyConfig(
            model=_unit_pricing(),
            dynamic=DynamicLengthPenaltyConfig(
                target_cost=100.0, target_time=50.0, min_samples=10, step_size=0.25, max_weight=2.0
            ),
        )
    )
    assert ctrl.fresh_count == 1
    assert ctrl.revision == 0
    assert ctrl.effective_lambda_cost == pytest.approx(prev_lc)
    assert ctrl.effective_lambda_time == pytest.approx(prev_lt)

    # Updating model pricing resets accumulated fresh samples.
    ctrl.reconfigure(
        LengthPenaltyConfig(
            model=ModelPricingConfig(output_cost_per_million=2_000_000.0, output_tokens_per_second=1.0),
            dynamic=base_dyn,
        )
    )
    assert ctrl.fresh_count == 0
    assert ctrl.fresh_cost_sum == 0.0
    assert ctrl.fresh_time_sum == 0.0

    # Updating model_overrides resets accumulated fresh samples.
    ctrl.observe_group([_make_episode(cost_units=120.0, time_s=40.0, version=0, ep_id="r2")])
    assert ctrl.fresh_count == 1
    ctrl.reconfigure(
        LengthPenaltyConfig(
            model=ModelPricingConfig(output_cost_per_million=2_000_000.0, output_tokens_per_second=1.0),
            model_overrides={"fast": ModelPricingConfig(output_cost_per_million=500_000.0)},
            dynamic=base_dyn,
        )
    )
    assert ctrl.fresh_count == 0

    # Updating tools pricing resets accumulated fresh samples.
    ctrl.observe_group([_make_episode(cost_units=120.0, time_s=40.0, version=0, ep_id="r3")])
    assert ctrl.fresh_count == 1
    ctrl.reconfigure(
        LengthPenaltyConfig(
            model=ModelPricingConfig(output_cost_per_million=2_000_000.0, output_tokens_per_second=1.0),
            model_overrides={"fast": ModelPricingConfig(output_cost_per_million=500_000.0)},
            tools=ToolPricingConfig(costs={"web_search": 0.01}),
            dynamic=base_dyn,
        )
    )
    assert ctrl.fresh_count == 0
