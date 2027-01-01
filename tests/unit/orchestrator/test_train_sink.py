import asyncio
import gc
import weakref
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import AssistantMessage, Tool, ToolMessage, Usage, UserMessage, WeightVersionSpan

from prime_rl.configs.blocks.algorithm import (
    DebugAlgoConfig,
    EchoAlgoConfig,
    FrozenModelConfig,
    GRPOAlgoConfig,
    OPDAlgoConfig,
    RAEAlgoConfig,
    SFTAlgoConfig,
)
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.orchestrator.curriculum import CurriculumConfig
from prime_rl.control.types import ConfigUpdate
from prime_rl.env.heads import EpisodeHead, TraceHead, episode_head
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.debug import DebugAlgorithm
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.opd import OPDAlgorithm
from prime_rl.orchestrator.algo.rae import RAEAlgorithm
from prime_rl.orchestrator.algo.routing import assign_advantages
from prime_rl.orchestrator.algo.sft import SFTDistillAlgorithm
from prime_rl.orchestrator.credit import trace_advantage
from prime_rl.orchestrator.train_sink import TrainSink, queued_samples, write_token_advantages
from prime_rl.orchestrator.types import DispatchFailure, GroupCancellation, Progress, TrainBatch
from prime_rl.orchestrator.utils import episode_group_id, min_fresh_version
from prime_rl.transports import payload
from prime_rl.transports.batch.types import PAYLOAD_INFO_KEY, MicroBatchPlan, TrainingSample
from prime_rl.transports.payload import build_sample, sample_url, wait_for_deletes
from prime_rl.transports.payload_hook import PayloadHook
from prime_rl.utils.logger import setup_logger

setup_logger("warning")

# The env worker that keeps every test episode's samples.
HOOK = PayloadHook()


def trace(*, advantage=1.0, reward=0.5, passed=None, ok=True, trainable=True, sampled=True):
    tools = [Tool(name="search", description="schema" * 100, parameters={"type": "object"})]
    nodes = [
        MessageNode(message=UserMessage(content="prompt"), tools=tools, token_ids=[1], mask=[False]),
        MessageNode(
            parent=0,
            message=ToolMessage(content="result", tool_call_id="call1", name="search"),
            token_ids=[2],
            mask=[False],
        ),
        MessageNode(
            parent=1,
            message=AssistantMessage(content="answer"),
            sampled=sampled,
            token_ids=[3, 4],
            mask=[sampled, sampled],
            is_content=[True, True],
            logprobs=[-0.1, -0.2],
            reference_logprobs=[-0.3, -0.4],
            routed_experts=np.ones((2, 2, 2), dtype=np.uint8),
        ),
    ]
    return vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=trainable),
        tools=tools,
        nodes=nodes,
        ok=ok,
        is_completed=True,
        rewards={"correct": vf.Reward(score=reward)},
        passed=reward >= 0.5 if passed is None else passed,
        calls=[ModelCall(node=2, usage=Usage(prompt_tokens=2, completion_tokens=2), finish_reason="stop")],
        errors=[] if ok else [vf.Error(type="ProviderError", message="failed")],
        info={"advantage": advantage} if sampled else {},
    )


def received(ep: vf.Episode, *, keep: bool = True) -> EpisodeHead:
    """The head of an episode as the orchestrator receives it: with ``keep``, an env worker
    kept its samples. A trace's ``advantage`` info stands for the credit its group earned."""
    if keep:
        HOOK.keep(ep, "rl")
    head = episode_head(ep)
    for trace_head, trace in zip(head.traces, ep.traces, strict=True):
        if "advantage" in trace.info:
            trace_head.info["advantage"] = trace.info["advantage"]
    return head


def whole_episode(traces, *, group="g", version=0) -> vf.Episode:
    """A train episode as the env worker that ran it holds it."""
    return vf.Episode(
        env=vf.EnvInfo(id="test", name="test"),
        task=traces[0].task,
        group=vf.GroupInfo(id=group),
        traces=traces,
        ok=True,
        run=vf.TrainRunInfo(id="run", work=vf.TrainWorkInfo(step=1, policy=vf.PolicySpan(start=version, end=version))),
    )


def episode(traces, *, group="g", version=0, keep=True) -> EpisodeHead:
    """A train episode as the orchestrator receives it."""
    return received(whole_episode(traces, group=group, version=version), keep=keep)


def train_trace(trace: TraceHead) -> list[TrainingSample]:
    """The samples a trainer rank builds from one trace an env worker kept, referenced with
    the trace's credit by the orchestrator."""
    assert not write_token_advantages([trace])
    refs = [
        sample.ref
        for sample in queued_samples(trace, env_name="test", temperature=1.0, policy_start=None, seq_len=1 << 20)
    ]
    plan = MicroBatchPlan(samples=refs, trained_version=0, min_version=0)
    return [build_sample(payload._fetch(sample_url(ref)), ref, plan) for ref in refs]


def trained(batch: TrainBatch, step: int, max_staleness: int = 1) -> list[TrainingSample]:
    """The samples a trainer rank builds from a batch the sink cut at ``step``."""
    plan = MicroBatchPlan(
        samples=batch.samples, trained_version=step - 1, min_version=min_fresh_version(step, max_staleness)
    )
    return [build_sample(payload._fetch(sample_url(ref)), ref, plan) for ref in batch.samples]


def sink(
    *,
    constant=True,
    admitted=True,
    batch_size=100,
    closed=None,
    group_size=None,
    strict=False,
    algorithm=None,
    on_result=None,
    pass_rate_window=(0.0, 1.0),
):
    config = OrchestratorConfig(
        batch_size=batch_size, constant_trainer_batch_size=constant, max_staleness=1, strict_staleness=strict
    )
    env = SimpleNamespace(
        config=SimpleNamespace(
            group_size=1,
            curriculum=CurriculumConfig(min_pass_rate=pass_rate_window[0], max_pass_rate=pass_rate_window[1]),
        ),
        sampling_at=lambda step: vf.SamplingConfig(temperature=1.0),
        requires_sampling_masks=False,
        requires_sampler_logprobs=False,
        algorithm=algorithm or Algorithm(GRPOAlgoConfig(), None),
    )
    return TrainSink(
        config,
        train_envs=SimpleNamespace(get=lambda name: env),
        progress=Progress(),
        batch_size=batch_size,
        on_result=on_result if on_result is not None else (lambda group: admitted),
        on_groups_closed=closed.extend if closed is not None else None,
        group_size=group_size,
    )


@pytest.mark.parametrize("constant,admitted", [(True, True), (False, True), (True, False)])
def test_zero_output_finalization_releases_objects_without_reporting(constant, admitted):
    async def run():
        s = sink(constant=constant, admitted=admitted, batch_size=4)
        refs = []
        for i in range(40):
            t = trace(advantage=0)
            ep = episode([t], group=str(i))
            refs.extend([weakref.ref(t), weakref.ref(ep)])
            batch = await s.add(ep)
            assert batch is None or not batch.samples
            assert s.take_rollout_window() is None
            assert s.rollout_window.attempts == i + 1
            del t, ep, batch
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert not s.pending_groups and not s.pending_group_failures and not s.episode_by_trace
        assert not s.pending_batch
        window = s.take_rollout_window(force=True)
        assert window.attempts == 40
        assert window.traces == 40
        assert s.take_rollout_window(force=True) is None
        assert s.progress.step == 1
        if constant:
            assert window.discarded == 40
        else:
            assert window.metrics.to_dict()["rollout/queued/pruned"] == 40

    asyncio.run(run())


def test_queued_trace_does_not_own_discarded_siblings():
    async def run():
        kept = trace()
        discarded = [trace(advantage=0), trace(ok=False), trace(trainable=False), trace(sampled=False)]
        ep = episode([kept, *discarded])
        refs = [weakref.ref(t) for t in discarded] + [weakref.ref(ep)]
        s = sink()
        assert await s.add(ep) is None
        assert all(t.nodes[2].token_ids.tolist() == [3, 4] for t in discarded)
        del discarded, ep
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert [trace.id for trace in s.episode_by_trace[kept.id].traces] == [kept.id]
        window = s.take_rollout_window(force=True)
        assert window.traces == 5 and window.attempts == 1
        assert window.metrics.to_dict()["rollout/traces/discarded"] == 4

    asyncio.run(run())


def test_stale_queue_releases_trace_without_recounting_arrivals():
    async def run():
        s = sink(batch_size=4)
        old = trace()
        ref = weakref.ref(old)
        await s.add(episode([old]))
        assert s.take_rollout_window(force=True).attempts == 1
        del old
        s.progress.step = 4
        assert await s.take_batch() is None
        gc.collect()
        assert ref() is None
        window = s.take_rollout_window(force=True)
        assert window.attempts == 0 and window.traces == 0
        assert window.metrics.to_dict()["staleness/rollout/dropped"] == 1
        assert s.take_rollout_window(force=True) is None

    asyncio.run(run())


def test_partially_stale_trace_ships_fresh_tokens():
    async def run():
        s = sink(batch_size=1)
        s.progress.step = 4
        t = trace()
        # Unlabelled tokens take the episode's dispatch version.
        t.nodes[2].weight_versions = [
            WeightVersionSpan(version="default", start=0, end=1),
            WeightVersionSpan(version="3", start=1, end=2),
        ]
        t.nodes[2].loss_weights = {"ref_kl": np.ones(2, dtype=np.float32)}
        batch = await s.add(episode([t], version=1))
        [sample] = trained(batch, step=4)
        assert sample.mask.tolist() == [False, False, False, True]
        assert sample.ref_kl_weights.tolist() == [0.0, 0.0, 0.0, 1.0]
        # Batch 4 trains on v3: the unlabelled token took dispatch version v1.
        assert sample.staleness.tolist() == [-1, -1, 2, 0]
        assert s.take_rollout_window(force=True).metrics.to_dict()["staleness/token/masked"] == 0.5

    asyncio.run(run())


def test_strict_staleness_drops_trace_dispatched_past_bound():
    async def run():
        closed = []
        s = sink(batch_size=1, strict=True, closed=closed)
        s.progress.step = 4
        t = trace()
        t.nodes[2].weight_versions = [WeightVersionSpan(version="3", start=0, end=2)]
        # Every token is fresh, but the prompt KVs come from dispatch version v1.
        assert await s.add(episode([t], version=1)) is None
        assert not s.pending_batch and closed == ["g"]
        assert s.take_rollout_window(force=True).metrics.to_dict()["staleness/rollout/dropped"] == 1
        assert await s.add(episode([trace()], group="fresh", version=2)) is not None

    asyncio.run(run())


def test_deferred_pruning_and_multiple_batches_preserve_episode_boundaries():
    async def run():
        s = sink(constant=False, batch_size=2)
        zero, kept, sibling, another = trace(advantage=0), trace(), trace(), trace()
        ep = episode([zero, kept, sibling, another])
        ep_id = ep.id
        batch = await s.add(ep)
        assert len(batch.samples) == 1 and batch.samples[0].trace_id == kept.id
        assert len(batch.cohort) == 1 and batch.cohort.episodes[0].id == ep_id
        assert sibling.id in s.pending_batch
        assert list(zero.nodes[2].token_ids) == [3, 4]
        batch = await s.take_batch()
        assert len(batch.samples) == 2
        assert len(batch.cohort) == 1 and batch.cohort.num_traces == 2
        assert batch.cohort.episodes[0].id == ep_id
        assert not s.pending_batch and not s.episode_by_trace

    asyncio.run(run())


def test_failures_and_cancellations_accumulate_until_reporting():
    async def run():
        s = sink(batch_size=4)
        for i in range(8):
            failure = DispatchFailure(
                kind="train",
                env_name="test",
                group_id=str(i),
                step=1,
                policy_version=0,
                task_type="Task",
                task_key="key",
                task_hash="hash",
                error=vf.Error(type="TransportError", message="large" * 1000),
            )
            assert await s.fail(failure) is None
            assert s.take_rollout_window() is None
            assert not s.pending_group_failures
        for i in range(4):
            await s.cancel(GroupCancellation("train", "test", f"cancel{i}", 1, 1, "overload"))
        assert s.take_rollout_window() is None
        window = s.take_rollout_window(force=True)
        assert window.attempts == window.discarded == 12
        assert window.cancelled == 4
        assert window.errored == 8
        assert window.metrics.to_dict()["train/agg/all/dispatch_failure/mean"] == 1
        assert not s.pending_group_cancellations

    asyncio.run(run())


def test_partial_window_and_shutdown_release():
    async def run():
        s = sink(batch_size=4)
        t = trace()
        ref = weakref.ref(t)
        await s.add(episode([t]))
        assert s.take_rollout_window() is None
        del t
        s.discard_queued()
        gc.collect()
        assert ref() is None
        window = s.take_rollout_window(force=True)
        assert window.attempts == 1
        assert window.metrics.to_dict()["rollout/queued/cancelled"] == 1
        assert s.take_rollout_window(force=True) is None

    asyncio.run(run())


def test_reconfigure_applies_new_batch_size_and_staleness():
    async def run():
        s = sink(batch_size=4)
        await s.add(episode([trace()], group="a"))
        await s.add(episode([trace()], group="b"))
        config = OrchestratorConfig(batch_size=2, max_staleness=1)
        s.reconfigure(ConfigUpdate(revision=1, step=1, config=config, changes=()))
        assert len((await s.take_batch()).samples) == 2

        s.progress.step = 2
        await s.add(episode([trace()], group="c"))
        config = OrchestratorConfig(batch_size=2, max_staleness=0)
        s.reconfigure(ConfigUpdate(revision=2, step=2, config=config, changes=()))
        await s.take_batch()
        assert not s.pending_batch

    asyncio.run(run())


def test_groups_close_when_they_finalize_without_shipping():
    async def run():
        closed = []
        rejected = sink(admitted=False, closed=closed)
        await rejected.add(episode([trace()], group="rejected"))
        assert closed == ["rejected"]

        s = sink(batch_size=2, closed=closed)
        await s.add(episode([trace(ok=False)], group="failed"))
        await s.cancel(GroupCancellation("train", "test", "overload", 1, 1, "overload"))
        assert closed == ["rejected", "failed", "overload"]

        # A shutdown drop re-runs on resume, so the group stays open.
        await s.cancel(GroupCancellation("train", "test", "shutdown", 1, 1, "shutdown"))
        assert closed == ["rejected", "failed", "overload"]

        s.progress.step = 4
        await s.add(episode([trace()], group="stale"))
        assert closed[-1] == "stale" and not s.pending_batch

        closed.clear()
        pruned = sink(constant=False, batch_size=1, closed=closed)
        batch = await pruned.add(episode([trace(advantage=0)], group="pruned"))
        assert not batch.samples and closed == ["pruned"]

    asyncio.run(run())


def test_shipped_groups_close_when_the_consumer_ships_them():
    async def run():
        closed = []
        s = sink(constant=False, batch_size=2, closed=closed)
        batch = await s.add(episode([trace(), trace(advantage=0), trace()], group="partial"))
        assert len(batch.samples) == 1 and len(s.pending_batch) == 1
        assert {episode_group_id(episode) for episode in batch.cohort.episodes} == {"partial"}
        # Taking the batch does not close it: a batch that never ships re-runs on resume.
        assert closed == []
        s.shipped(batch)
        assert closed == ["partial"]

    asyncio.run(run())


def test_unshipped_groups_stay_open_at_shutdown():
    async def run():
        closed = []
        s = sink(constant=False, batch_size=2, closed=closed)
        await s.add(episode([trace(), trace(advantage=0), trace()], group="partial"))
        s.discard_queued()
        assert closed == []

    asyncio.run(run())


@pytest.mark.parametrize(
    ("make_trace", "admitted", "algorithm", "reason"),
    [
        (lambda: trace(advantage=0), True, None, "zero advantage"),
        (lambda: trace(reward=1.0), True, GRPOAlgorithm(GRPOAlgoConfig(), None), "uniform reward"),
        (lambda: trace(), False, None, "rejected by curriculum"),
        (lambda: trace(trainable=False), True, None, "no trainable survivors"),
    ],
)
def test_zero_output_warning_names_the_drop_reason(monkeypatch, make_trace, admitted, algorithm, reason):
    warnings = []
    monkeypatch.setattr(
        "prime_rl.orchestrator.train_sink.get_logger",
        lambda: SimpleNamespace(debug=lambda message: None, warning=warnings.append),
    )
    s = sink(admitted=admitted, batch_size=4, algorithm=algorithm)

    async def run():
        for i in range(4):
            await s.add(episode([make_trace()], group=str(i)))

    asyncio.run(run())

    assert warnings == [
        f"No admitted train payload after 4 finalized units (1 zero-output batch equivalents), by drop reason: {reason}=4"
    ]


def test_open_group_closes_at_the_size_it_was_drawn_with():
    async def run():
        closed = []
        sizes = {"old": 2, "new": 3}
        s = sink(batch_size=100, closed=closed, group_size=sizes.get)
        # A live update raises the env's group size while group "old" is open.
        s.train_envs.get("test").config.group_size = 3
        for _ in range(2):
            await s.add(episode([trace()], group="old"))
        assert "old" not in s.pending_groups
        for _ in range(2):
            await s.add(episode([trace()], group="new"))
        assert len(s.pending_groups["new"]) == 2
        await s.add(episode([trace()], group="new"))
        assert "new" not in s.pending_groups
        # A group the source does not know takes the env's current size.
        for _ in range(2):
            await s.add(episode([trace()], group="unknown"))
        assert len(s.pending_groups["unknown"]) == 2

    asyncio.run(run())


@pytest.mark.parametrize("support", ["missing", "head", "replayed"])
def test_truncated_sampling_requires_replayed_support(support):
    async def run():
        t = trace()
        if support != "missing":
            t.nodes[-1].sampler_support = vf.SamplerSupport(
                ids=np.array([3, 4], dtype=np.int32),
                counts=np.array([1, 1], dtype=np.int32),
                replayed=np.full(2, support == "replayed", dtype=np.bool_),
                logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            )
        ep = episode([t])
        s = sink()
        s.train_envs.get("test").requires_sampling_masks = True
        try:
            if support == "replayed":
                await s.add(ep)
                assert s.pending_batch
            else:
                with pytest.raises(RuntimeError, match="carry no sampling masks"):
                    await s.add(ep)
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def rae_off_baseline() -> RAEAlgorithm:
    """RAE with a running baseline of 0.5, so each test reward earns a nonzero advantage."""
    algorithm = RAEAlgorithm(RAEAlgoConfig(), None)
    algorithm.baselines = defaultdict(lambda: 0.5)
    return algorithm


def echo_trace(reward: float) -> vf.Trace:
    """A trace whose second tool result follows a sampled turn, so ECHO weights it for ce."""
    base = trace(reward=reward)
    nodes = [
        *base.nodes,
        MessageNode(
            parent=2,
            message=ToolMessage(content="more", tool_call_id="call2", name="search"),
            token_ids=[5],
            mask=[False],
        ),
        MessageNode(
            parent=3,
            message=AssistantMessage(content="done"),
            sampled=True,
            token_ids=[6, 7],
            mask=[True, True],
            is_content=[True, True],
            logprobs=[-0.1, -0.2],
            reference_logprobs=[-0.3, -0.4],
            routed_experts=np.ones((2, 2, 2), dtype=np.uint8),
        ),
    ]
    return base.model_copy(update={"nodes": nodes})


@pytest.mark.parametrize(("algorithm_type", "queued"), [(EchoAlgorithm, True), (GRPOAlgorithm, False)])
def test_echo_trains_its_ce_term_on_a_uniform_reward_group(algorithm_type, queued):
    async def run():
        config = EchoAlgoConfig() if algorithm_type is EchoAlgorithm else GRPOAlgoConfig()
        algorithm = algorithm_type(config, None)
        s = sink(algorithm=algorithm)
        whole = whole_episode([echo_trace(0.5), echo_trace(0.5)], group="g1")
        await algorithm.score_episode(whole)
        ep = received(whole)
        try:
            await s.add(ep)
            assert bool(s.pending_batch) is queued
            if queued:
                # Only the ce term trains: the group's rl advantage is zero.
                assert [trace_advantage(t) for t in ep.traces] == [0.0, 0.0]
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


@pytest.mark.parametrize("reward", [1.0, 0.0, -1.0])
@pytest.mark.parametrize(
    ("make_algorithm", "expected_queued"),
    [
        (lambda: GRPOAlgorithm(GRPOAlgoConfig(), None), False),
        (lambda: EchoAlgorithm(EchoAlgoConfig(), None), False),
        (rae_off_baseline, True),
        (lambda: DebugAlgorithm(DebugAlgoConfig(), None), True),
        (
            lambda: OPDAlgorithm(
                OPDAlgoConfig(teacher=FrozenModelConfig(name="t", base_url="http://localhost:8001/v1")), None
            ),
            True,
        ),
        (
            lambda: SFTDistillAlgorithm(
                SFTAlgoConfig(teacher=FrozenModelConfig(name="t", base_url="http://localhost:8001/v1")), None
            ),
            True,
        ),
    ],
)
def test_sink_skips_uniform_reward_for_group_relative_algorithms(make_algorithm, expected_queued, reward):
    algorithm = make_algorithm()
    observed = []
    closed = []

    def observe(group):
        observed.append(group)
        return True

    async def run():
        s = sink(algorithm=algorithm, on_result=observe, closed=closed)
        ep = episode([trace(reward=reward, advantage=1.0)], group="g1")
        try:
            await s.add(ep)
            assert len(observed) == 1
            assert bool(s.pending_batch) is expected_queued
            assert ("g1" in closed) is (not expected_queued)
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("rewards", "expected_queued"),
    [
        ([-0.2, -0.02], True),  # unequal negative rewards still carry a signal
        ([1.0, 1.2], True),  # so do unequal rewards above 1
        ([-0.5, -0.5], False),
        ([0.5, 0.5], False),
    ],
)
def test_sink_trains_groups_with_unequal_rewards(rewards, expected_queued):
    async def run():
        s = sink(algorithm=GRPOAlgorithm(GRPOAlgoConfig(), None))
        ep = episode([trace(reward=reward) for reward in rewards], group="g1")
        try:
            await s.add(ep)
            assert bool(s.pending_batch) is expected_queued
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def _group(passed: int, failed: int, *, errored: int = 0, partial: int = 0) -> list[vf.Trace]:
    return (
        [trace(reward=1.0) for _ in range(passed)]
        + [trace(reward=0.0) for _ in range(failed)]
        + [trace(reward=0.5) for _ in range(partial)]
        + [trace(reward=1.0, ok=False) for _ in range(errored)]
    )


class RecordingAlgorithm(Algorithm):
    skip_uniform_reward = True

    def __init__(self):
        super().__init__(GRPOAlgoConfig(), None)
        self.scored: list[list[EpisodeHead]] = []

    async def score_group(self, episodes):
        self.scored.append(episodes)


def _skipped_groups(window, env="test") -> dict[str, float]:
    metrics = window.metrics.to_dict()
    prefix = f"train/{env}/all/skipped_groups/"
    return {key.removeprefix(prefix): value for key, value in metrics.items() if key.startswith(prefix)}


@pytest.mark.parametrize(
    ("passed", "failed", "errored", "window", "reason"),
    [
        (8, 8, 0, (0.2, 0.8), None),
        (4, 12, 0, (0.2, 0.8), None),  # 0.25, inside
        (3, 13, 0, (0.2, 0.8), "below_min_pass_rate"),
        (12, 4, 0, (0.2, 0.8), None),  # 0.75, inside
        (13, 3, 0, (0.2, 0.8), "above_max_pass_rate"),
        (15, 1, 0, (0.2, 0.8), "above_max_pass_rate"),
        (16, 0, 0, (0.2, 0.8), "uniform_reward"),
        (0, 16, 0, (0.2, 0.8), "uniform_reward"),
        (1, 3, 0, (0.25, 0.75), None),  # both bounds are inclusive
        (3, 1, 0, (0.25, 0.75), None),
        # Errored rollouts are not trainable: 2 of 4 survivors pass, not 2 of 8.
        (2, 2, 4, (0.5, 0.5), None),
        (2, 3, 0, (0.5, 0.5), "below_min_pass_rate"),
    ],
)
def test_pass_rate_window_skips_groups_outside_it(passed, failed, errored, window, reason):
    observed = []
    closed = []
    algorithm = RecordingAlgorithm()

    def observe(group):
        observed.append(group)
        return True

    async def run():
        s = sink(algorithm=algorithm, on_result=observe, closed=closed, pass_rate_window=window)
        ep = episode(_group(passed, failed, errored=errored), group="g1")
        try:
            await s.add(ep)
            # The curriculum observes every group; a skipped group is never scored (so no
            # length penalty), queues nothing toward the batch, and closes.
            assert len(observed) == 1
            assert bool(algorithm.scored) is (reason is None)
            assert bool(s.pending_batch) is (reason is None)
            assert ("g1" in closed) is (reason is not None)
            window_metrics = s.take_rollout_window(force=True)
            expected = dict.fromkeys(("uniform_reward", "below_min_pass_rate", "above_max_pass_rate"), 0.0)
            if reason is not None:
                expected[reason] = 1.0
            assert _skipped_groups(window_metrics) == expected
            assert _skipped_groups(window_metrics, env="agg") == expected
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def test_window_filtered_groups_count_like_uniform_groups_toward_the_batch():
    """Only trained groups fill the batch; the effective cohort holds only their traces."""

    async def run():
        s = sink(algorithm=RecordingAlgorithm(), batch_size=4, pass_rate_window=(0.25, 0.75))
        groups = {
            "solved": _group(4, 0),
            "easy": _group(7, 1),
            "hard": _group(1, 7),
            "kept": _group(2, 2),
        }
        batch = None
        for name, traces in groups.items():
            batch = await s.add(episode(traces, group=name))
            assert (batch is None) is (name != "kept")
        assert {episode_group_id(ep) for ep in batch.cohort.effective} == {"kept"}
        assert batch.cohort.effective.num_traces == 4
        window = s.take_rollout_window(force=True)
        assert window.groups == 4
        assert _skipped_groups(window) == {
            "uniform_reward": 1.0,
            "below_min_pass_rate": 1.0,
            "above_max_pass_rate": 1.0,
        }

    asyncio.run(run())


@pytest.mark.parametrize(
    ("algorithm", "window", "queued"),
    [
        (DebugAlgorithm(DebugAlgoConfig(), None), (0.0, 1.0), True),
        (DebugAlgorithm(DebugAlgoConfig(), None), (0.5, 1.0), False),
    ],
)
def test_pass_rate_window_applies_without_the_uniform_reward_skip(algorithm, window, queued):
    """An algorithm without the uniform-reward skip trains 0/n groups unless its window drops them."""

    async def run():
        s = sink(algorithm=algorithm, pass_rate_window=window)
        ep = episode(_group(0, 4), group="g1")
        try:
            await s.add(ep)
            assert bool(s.pending_batch) is queued
            skipped = _skipped_groups(s.take_rollout_window(force=True))
            assert skipped["uniform_reward"] == 0.0
            assert skipped["below_min_pass_rate"] == float(not queued)
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("passed", "window", "reason"),
    [
        # Signed rewards: the window counts the verdicts, not rewards of 1.
        ([True, True, False, False], (0.25, 0.75), None),
        ([True, True, True, False], (0.25, 0.5), "above_max_pass_rate"),
        ([True, False, False, False], (0.5, 1.0), "below_min_pass_rate"),
    ],
)
def test_pass_rate_window_counts_verdicts(passed, window, reason):
    async def run():
        s = sink(algorithm=RecordingAlgorithm(), pass_rate_window=window)
        rewards = [-0.1, -0.2, -0.3, -0.4]
        ep = episode([trace(reward=r, passed=p) for r, p in zip(rewards, passed)], group="g1")
        try:
            await s.add(ep)
            assert bool(s.pending_batch) is (reason is None)
            skipped = _skipped_groups(s.take_rollout_window(force=True))
            assert {key for key, value in skipped.items() if value} == ({reason} if reason else set())
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def test_a_group_without_a_verdict_falls_back_to_reward_at_least_one():
    async def run():
        s = sink(algorithm=RecordingAlgorithm(), pass_rate_window=(0.5, 1.0))
        traces = [trace(reward=0.3), trace(reward=0.7)]
        for t in traces:
            t.passed = None
        ep = episode(traces, group="g1")
        try:
            await s.add(ep)
            # No reward reaches 1, so the pass rate is 0: below the window, not an error.
            assert not s.pending_batch
            window = s.take_rollout_window(force=True)
            assert _skipped_groups(window)["below_min_pass_rate"] == 1.0
            assert window.metrics.to_dict()["train/test/all/groups_without_verdict"] == 1.0
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def test_truncated_context_only_grpo_rollouts_do_not_fill_constant_batch():
    async def run():
        closed = []
        s = sink(
            batch_size=2,
            strict=True,
            closed=closed,
            algorithm=GRPOAlgorithm(GRPOAlgoConfig(), clients=None),
        )
        s.config.seq_len = 2
        s.train_envs.get("test").config.group_size = 2
        s.progress.step = 4
        episodes = [
            episode([trace(reward=1.0)], version=3),
            episode([trace(reward=0.0)], version=3),
        ]
        ids = [t.info[PAYLOAD_INFO_KEY]["branches"]["0"]["id"] for ep in episodes for t in ep.traces]
        try:
            assert await s.add(episodes[0]) is None
            assert await s.add(episodes[1]) is None
            assert not s.pending_batch and closed == ["g"]
            assert s.zero_output_units == {"no retained loss tokens": 2}
            wait_for_deletes()
            assert not any(key in HOOK.server.blobs for key in ids)
        finally:
            for ep in episodes:
                HOOK.discard(ep)
            wait_for_deletes()

        # Partial truncation keeps rollouts with retained trainable tokens.
        s_partial = sink(batch_size=2, strict=True, algorithm=GRPOAlgorithm(GRPOAlgoConfig(), clients=None))
        s_partial.config.seq_len = 3
        s_partial.train_envs.get("test").config.group_size = 2
        s_partial.progress.step = 4
        partial_eps = [
            episode([trace(reward=1.0)], version=3),
            episode([trace(reward=0.0)], version=3),
        ]
        try:
            assert await s_partial.add(partial_eps[0]) is None
            batch = await s_partial.add(partial_eps[1])
            assert batch is not None and len(batch.samples) == 2
            samples = trained(batch, step=4)
            assert [sample.mask.tolist() for sample in samples] == [[False, False, True], [False, False, True]]
        finally:
            for ep in partial_eps:
                HOOK.discard(ep)
            wait_for_deletes()

        # Deferred pruning (constant=False) prunes context-only rollouts at batch assembly.
        deferred_closed = []
        s_deferred = sink(
            constant=False,
            batch_size=2,
            strict=True,
            closed=deferred_closed,
            algorithm=GRPOAlgorithm(GRPOAlgoConfig(), clients=None),
        )
        s_deferred.config.seq_len = 2
        s_deferred.train_envs.get("test").config.group_size = 2
        s_deferred.progress.step = 4
        deferred_eps = [
            episode([trace(reward=1.0)], version=3),
            episode([trace(reward=0.0)], version=3),
        ]
        try:
            assert await s_deferred.add(deferred_eps[0]) is None
            batch = await s_deferred.add(deferred_eps[1])
            assert batch is not None and batch.samples == []
            assert deferred_closed == ["g"]
            assert s_deferred.take_rollout_window(force=True).metrics.to_dict()["rollout/queued/pruned"] == 2
        finally:
            for ep in deferred_eps:
                HOOK.discard(ep)
            wait_for_deletes()

    asyncio.run(run())


def test_truncated_staleness_ignores_discarded_fresh_suffix():
    async def run():
        closed = []
        s = sink(batch_size=1, strict=False, closed=closed)
        s.config.seq_len = 3
        s.progress.step = 4
        t = trace()
        t.nodes[2].weight_versions = [
            WeightVersionSpan(version="1", start=0, end=1),
            WeightVersionSpan(version="3", start=1, end=2),
        ]
        ep = episode([t], version=1)
        try:
            assert await s.add(ep) is None
            assert not s.pending_batch and closed == ["g"]
            assert s.take_rollout_window(force=True).metrics.to_dict()["staleness/rollout/dropped"] == 1
        finally:
            HOOK.discard(ep)
            wait_for_deletes()

        # When 1 stale and 1 fresh token remain after truncation (out of 1 stale + 2 fresh),
        # staleness/token/masked reflects only the retained prefix (1/2, not 1/3).
        s_partial = sink(batch_size=1, strict=False)
        s_partial.config.seq_len = 4
        s_partial.progress.step = 4
        t_partial = trace()
        t_partial.nodes[2] = t_partial.nodes[2].model_copy(
            update={
                "token_ids": [3, 4, 5],
                "mask": [True, True, True],
                "is_content": [True, True, True],
                "logprobs": [-0.1, -0.2, -0.3],
                "reference_logprobs": [-0.3, -0.4, -0.5],
                "routed_experts": np.ones((3, 2, 2), dtype=np.uint8),
                "weight_versions": [
                    WeightVersionSpan(version="1", start=0, end=1),
                    WeightVersionSpan(version="3", start=1, end=3),
                ],
            }
        )
        ep_partial = episode([t_partial], version=1)
        try:
            batch = await s_partial.add(ep_partial)
            assert batch is not None
            [sample] = trained(batch, step=4)
            assert sample.mask.tolist() == [False, False, False, True]
            assert s_partial.take_rollout_window(force=True).metrics.to_dict()["staleness/token/masked"] == 0.5
        finally:
            HOOK.discard(ep_partial)
            wait_for_deletes()

    asyncio.run(run())


def test_truncated_loss_components_mm_cut_and_per_token_advantages():
    async def run():
        # ce only in the discarded suffix is pruned.
        s_drop = sink(batch_size=1)
        s_drop.config.seq_len = 2
        t_drop = trace(advantage=0)
        t_drop.nodes[2].loss_weights = {"ce": np.ones(2, dtype=np.float32)}
        ep_drop = episode([t_drop])
        try:
            assert await s_drop.add(ep_drop) is None
            assert not s_drop.pending_batch
        finally:
            HOOK.discard(ep_drop)
            wait_for_deletes()

        # ce in the retained context keeps the sample even when rl tokens are truncated away.
        s_keep = sink(batch_size=1)
        s_keep.config.seq_len = 2
        t_keep = trace()
        t_keep.nodes[1].loss_weights = {"ce": np.ones(1, dtype=np.float32)}
        ep_keep = episode([t_keep])
        try:
            batch = await s_keep.add(ep_keep)
            assert batch is not None
            [sample] = trained(batch, step=1)
            assert sample.mask.tolist() == [False, False]
            assert sample.ce_weights.tolist() == [0.0, 1.0]
        finally:
            HOOK.discard(ep_keep)
            wait_for_deletes()

        # mm_cut moves the cutoff before a split image run, excluding trainable tokens in that run.
        t_mm = trace()
        t_mm.nodes[2] = t_mm.nodes[2].model_copy(
            update={
                "token_ids": [3, 4, 5],
                "mask": [True, True, True],
                "is_content": [True, True, True],
                "logprobs": [-0.1, -0.2, -0.3],
                "reference_logprobs": [-0.3, -0.4, -0.5],
                "routed_experts": np.ones((3, 2, 2), dtype=np.uint8),
            }
        )
        ep_mm = episode([t_mm])
        try:
            summary = ep_mm.traces[0].info[PAYLOAD_INFO_KEY]["branches"]["0"]
            summary["images"] = [[2, 3]]
            [q_split] = queued_samples(ep_mm.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=4)
            assert q_split.ref.num_tokens == 2
            assert q_split.trainable == {} and q_split.loss == {"rl": {}}
            assert not q_split.has_loss(None)

            summary["images"] = [[0, 4]]
            [q_zero] = queued_samples(ep_mm.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=2)
            assert q_zero.ref.num_tokens == 0
            assert q_zero.trainable == {} and q_zero.loss == {"rl": {}}
            assert not q_zero.has_loss(None)
        finally:
            HOOK.discard(ep_mm)
            wait_for_deletes()

        # Per-token advantages check only the retained trainable tokens.
        s_tok = sink(batch_size=1)
        s_tok.config.seq_len = 3
        ep_tok = episode([trace()])
        assign_advantages(ep_tok.traces[0], 0, [0.0, 1.0])
        try:
            [q_tok] = queued_samples(ep_tok.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=3)
            assert q_tok.zero_advantage is True
            assert await s_tok.add(ep_tok) is None
            assert not s_tok.pending_batch
        finally:
            HOOK.discard(ep_tok)
            wait_for_deletes()

    asyncio.run(run())


def test_legacy_dict_summary_checkpoint_compatibility():
    ep = episode([trace()])
    try:
        summary = ep.traces[0].info[PAYLOAD_INFO_KEY]["branches"]["0"]
        summary["trainable"] = {"-1": 2}
        summary["loss"] = {"rl": {"-1": 2}}

        [q_kept] = queued_samples(ep.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=4)
        assert q_kept.trainable == {-1: 2}
        assert q_kept.loss == {"rl": {-1: 2}}

        # Legacy dicts lack positions, so a positive truncated length retains full-branch counts.
        [q_partial] = queued_samples(ep.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=3)
        assert q_partial.ref.num_tokens == 3
        assert q_partial.trainable == {-1: 2}
        assert q_partial.loss == {"rl": {-1: 2}}

        [q_empty] = queued_samples(ep.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=0)
        assert q_empty.trainable == {}
        assert q_empty.loss == {"rl": {}}

        summary["images"] = [[0, 4]]
        [q_mm_zero] = queued_samples(ep.traces[0], env_name="test", temperature=1.0, policy_start=0, seq_len=2)
        assert q_mm_zero.ref.num_tokens == 0
        assert q_mm_zero.trainable == {}
        assert q_mm_zero.loss == {"rl": {}}
    finally:
        HOOK.discard(ep)
        wait_for_deletes()
