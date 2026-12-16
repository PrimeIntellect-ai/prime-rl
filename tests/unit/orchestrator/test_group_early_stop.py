import asyncio
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import verifiers.v1 as vf
from pydantic import ValidationError
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import AssistantMessage, Usage, UserMessage

from prime_rl.configs.blocks.algorithm import FrozenModelConfig, GRPOAlgoConfig, SFTAlgoConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.orchestrator.sources import (
    GroupEarlyStopConfig,
    TrainConfig,
    TrainSourceConfig,
)
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_reward_advantage
from prime_rl.orchestrator.dispatcher import Dispatcher
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.types import (
    DispatchFailure,
    GroupCancellation,
    GroupState,
    InflightEpisode,
    Policy,
    Progress,
)
from prime_rl.transports.payload import PayloadHook
from prime_rl.utils.logger import setup_logger

setup_logger("warning")

HOOK = PayloadHook()


def make_task(idx: int = 0) -> vf.Task:
    return vf.Task(data=vf.TaskData(idx=idx, prompt=[UserMessage(content=f"q{idx}")]))


def make_episode(
    task: vf.Task,
    *,
    reward: float,
    ok: bool = True,
    trainable: bool = True,
    group_id: str = "g",
) -> EpisodeHead:
    nodes = [
        MessageNode(message=UserMessage(content="prompt"), token_ids=[1], mask=[False]),
        MessageNode(
            parent=0,
            message=AssistantMessage(content="answer"),
            sampled=True,
            token_ids=[2, 3],
            mask=[True, True],
            is_content=[True, True],
            logprobs=[-0.1, -0.2],
            routed_experts=np.ones((2, 2, 2), dtype=np.uint8),
        ),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, key=task.key, hash=task.hash, data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=trainable),
        nodes=nodes,
        ok=ok,
        is_completed=True,
        rewards={"correct": vf.Reward(score=reward)},
        calls=[ModelCall(node=1, usage=Usage(prompt_tokens=1, completion_tokens=2), finish_reason="stop")],
        errors=[] if ok else [vf.Error(type="EnvError", message="failed")],
    )
    ep = vf.Episode(
        env=vf.EnvInfo(id="test", name="test"),
        task=trace.task,
        group=vf.GroupInfo(id=group_id),
        traces=[trace],
        ok=ok,
        run=vf.TrainRunInfo(id="run", work=vf.TrainWorkInfo(step=1, policy=vf.PolicySpan(start=0, end=0))),
    )
    HOOK.keep(ep, "rl")
    return episode_head(ep)


class FakeTrainEnvs:
    def __init__(self, env):
        self._env = env

    def get(self, name: str):
        assert name == "test"
        return self._env

    def __iter__(self):
        yield self._env


class CenteredRewardAlgo(Algorithm):
    """Torch-free GRPO-equivalent group scoring for CPU-only orchestrator unit tests."""

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        mean = sum(trace.reward for trace in traces) / len(traces)
        for trace in traces:
            assign_reward_advantage(trace, trace.reward, mean)


def make_dispatcher_and_sink(
    *,
    group_size: int,
    early_stop: GroupEarlyStopConfig | None,
    batch_size: int = 100,
    algorithm: Algorithm | None = None,
    on_result=None,
):
    algo = algorithm or CenteredRewardAlgo(GRPOAlgoConfig(), None)
    env = SimpleNamespace(
        name="test",
        config=SimpleNamespace(group_size=group_size, early_stop=early_stop),
        uses_live_policy=True,
        sampling_at=lambda step: vf.SamplingConfig(temperature=1.0),
        requires_sampling_masks=False,
        requires_sampler_logprobs=False,
        algorithm=algo,
    )
    train_envs = FakeTrainEnvs(env)
    dispatcher = Dispatcher(
        train_envs=train_envs,
        eval_envs=None,
        train_source=None,
        eval_source=None,
        policy_clients=None,
        policy=Policy(version=0, model_name="policy"),
        progress=Progress(),
        initial_max_inflight=32,
        max_inflight_ceiling=64,
        dispatch_per_minute=None,
        run_id="run",
        run_name=None,
    )
    config = OrchestratorConfig(batch_size=batch_size, max_staleness=4, strict_staleness=False)
    sink = TrainSink(
        config,
        train_envs=train_envs,
        progress=Progress(),
        batch_size=batch_size,
        on_result=on_result,
    )
    return dispatcher, sink


def register_open_group(
    dispatcher: Dispatcher,
    *,
    task: vf.Task,
    group_size: int,
    inflight_count: int,
) -> tuple[uuid.UUID, list[tuple[asyncio.Task, asyncio.Future]]]:
    """Seed one open train group with ``inflight_count`` running tasks and the rest unscheduled."""
    gid = uuid.uuid4()
    unscheduled = group_size - inflight_count
    dispatcher.groups[gid] = GroupState(
        kind="train",
        env_name="test",
        task=task,
        step=1,
        episodes_to_schedule=unscheduled,
        target_episodes=group_size,
        policy_version_at_start=0,
        group_id=gid,
    )
    handles: list[tuple[asyncio.Task, asyncio.Future]] = []
    loop = asyncio.get_running_loop()
    for _ in range(inflight_count):
        fut: asyncio.Future = loop.create_future()

        async def wait(f=fut):
            return await f

        t = asyncio.create_task(wait())
        meta = InflightEpisode(
            kind="train",
            env_name="test",
            group_id=gid,
            task=task,
            policy_version=0,
            step=1,
            stream_live=False,
        )
        dispatcher.inflight[t] = meta
        dispatcher.current_inflight += 1
        handles.append((t, fut))
    return gid, handles


async def complete_handle(dispatcher: Dispatcher, task: asyncio.Task, fut: asyncio.Future, result) -> None:
    if isinstance(result, Exception):
        fut.set_exception(result)
    else:
        fut.set_result(result)
    await asyncio.sleep(0)
    await dispatcher.handle_completed_request(task)


async def drain_to_sink(dispatcher: Dispatcher, sink: TrainSink):
    batches = []
    while not dispatcher.out_q.empty():
        item = await dispatcher.get()
        if isinstance(item, GroupCancellation):
            batch = await sink.cancel(item)
        elif isinstance(item, DispatchFailure):
            batch = await sink.fail(item)
        else:
            batch = await sink.add(item)
        if batch is not None:
            batches.append(batch)
    return batches


def test_group_early_stop_config_validation_and_inheritance():
    with pytest.raises(ValidationError):
        GroupEarlyStopConfig(min_done_fraction=0.0)
    with pytest.raises(ValidationError):
        GroupEarlyStopConfig(min_done_fraction=1.0)
    with pytest.raises(ValidationError):
        GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.8, max_solve_rate=0.2)

    train_cfg = TrainConfig.model_validate(
        {
            "group_size": 8,
            "early_stop": {"min_done_fraction": 0.5, "min_solve_rate": 0.1, "max_solve_rate": 0.8},
            "source": [
                {"name": "inherited", "env": {"taskset": {"id": "harbor"}}},
                {
                    "name": "overridden",
                    "env": {"taskset": {"id": "harbor"}},
                    "early_stop": {"max_solve_rate": 0.6},
                },
            ],
        }
    )
    assert train_cfg.source[0].early_stop == GroupEarlyStopConfig(
        min_done_fraction=0.5, min_solve_rate=0.1, max_solve_rate=0.8
    )
    assert train_cfg.source[1].early_stop == GroupEarlyStopConfig(
        min_done_fraction=0.5, min_solve_rate=0.1, max_solve_rate=0.6
    )

    per_source = TrainSourceConfig.model_validate(
        {
            "name": "solo",
            "env": {"taskset": {"id": "harbor"}},
            "early_stop": {"min_done_fraction": 0.25, "min_solve_rate": 0.2, "max_solve_rate": 0.9},
        }
    )
    assert per_source.early_stop == GroupEarlyStopConfig(min_done_fraction=0.25, min_solve_rate=0.2, max_solve_rate=0.9)


def test_early_stop_cancels_remaining_and_trains_partial_group():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.1, max_solve_rate=0.8)
        dispatcher, sink = make_dispatcher_and_sink(group_size=8, early_stop=early_stop, batch_size=4)
        task = make_task()
        # 6 in-flight + 2 unscheduled = 8 total.
        gid, handles = register_open_group(dispatcher, task=task, group_size=8, inflight_count=6)

        # First 3 episodes finish (below ceil(0.5 * 8) = 4): group stays open.
        for i, reward in enumerate([1.0, 0.0, 0.0]):
            await complete_handle(dispatcher, *handles[i], make_episode(task, reward=reward, group_id=str(gid)))
        assert gid in dispatcher.groups
        assert dispatcher.current_inflight == 3

        # 4th episode finishes -> 2/4 = 0.50 in [0.1, 0.8] -> cancels 2 in-flight + 2 unscheduled = 4.
        await complete_handle(dispatcher, *handles[3], make_episode(task, reward=1.0, group_id=str(gid)))
        assert gid not in dispatcher.groups
        assert dispatcher.current_inflight == 0
        assert handles[4][0].cancelled() and handles[5][0].cancelled()

        batches = await drain_to_sink(dispatcher, sink)
        assert len(batches) == 1
        assert batches[0].cohort.num_traces == 4
        advantages = sorted(trace.info["advantage"] for ep in batches[0].cohort for trace in ep.traces)
        assert advantages == pytest.approx([-0.5, -0.5, 0.5, 0.5])

        window = sink.take_rollout_window(force=True)
        assert window.attempts == 8
        assert window.cancelled == 4
        assert window.early_stopped == 4
        metrics = window.metrics.to_dict()
        assert metrics["rollout/early_stop/groups"] == 1.0
        assert metrics["rollout/early_stop/cancelled"] == 4.0

    asyncio.run(run())


def test_waits_past_threshold_until_solve_rate_enters_range():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.2, max_solve_rate=0.75)
        dispatcher, sink = make_dispatcher_and_sink(group_size=8, early_stop=early_stop, batch_size=5)
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=8, inflight_count=8)

        # First 4 are all solved (1.0 > 0.75 and solved-all): must keep waiting.
        for i in range(4):
            await complete_handle(dispatcher, *handles[i], make_episode(task, reward=1.0, group_id=str(gid)))
        assert gid in dispatcher.groups
        assert dispatcher.current_inflight == 4

        # 5th fails -> 4/5 = 0.80 still > 0.75: keep waiting.
        await complete_handle(dispatcher, *handles[4], make_episode(task, reward=0.0, group_id=str(gid)))
        assert gid in dispatcher.groups
        assert dispatcher.current_inflight == 3

        # 6th fails -> 4/6 = 0.667 in [0.2, 0.75]: cancel remaining 2 and train on the 6.
        await complete_handle(dispatcher, *handles[5], make_episode(task, reward=0.0, group_id=str(gid)))
        assert gid not in dispatcher.groups
        assert dispatcher.current_inflight == 0
        assert handles[6][0].cancelled() and handles[7][0].cancelled()

        batches = await drain_to_sink(dispatcher, sink)
        assert len(batches) == 1
        assert batches[0].cohort.num_traces == 5
        assert len(sink.pending_batch) == 1  # 6th trace queued for next batch
        window = sink.take_rollout_window(force=True)
        assert window.early_stopped == 2

    asyncio.run(run())


def test_waits_when_solved_none_then_cancels_on_first_success():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.0, max_solve_rate=1.0)
        dispatcher, sink = make_dispatcher_and_sink(group_size=6, early_stop=early_stop, batch_size=4)
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=6, inflight_count=6)

        # First 3 are all 0.0 -> solved-none is excluded for RL even with min_solve_rate=0.0.
        for i in range(3):
            await complete_handle(dispatcher, *handles[i], make_episode(task, reward=0.0, group_id=str(gid)))
        assert gid in dispatcher.groups

        # 4th succeeds -> 1/4 = 0.25 -> early-stop and cancel remaining 2.
        await complete_handle(dispatcher, *handles[3], make_episode(task, reward=1.0, group_id=str(gid)))
        assert gid not in dispatcher.groups
        assert handles[4][0].cancelled() and handles[5][0].cancelled()

        batches = await drain_to_sink(dispatcher, sink)
        assert len(batches) == 1
        assert batches[0].cohort.num_traces == 4

    asyncio.run(run())


def test_full_group_outside_range_is_skipped_and_observed_by_curriculum():
    async def run():
        observed = []
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.25, max_solve_rate=0.75)
        dispatcher, sink = make_dispatcher_and_sink(
            group_size=4,
            early_stop=early_stop,
            batch_size=4,
            on_result=lambda group: (observed.append(len(group)), True)[1],
        )
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=4, inflight_count=4)

        # Rewards [1, 1, 1, 0]: at 2 done (1.0), 3 done (1.0), 4 done (0.75 -> wait: 3/4 IS 0.75!).
        # Use [1, 1, 1, 1] or max_solve_rate=0.7 with [1, 1, 1, 0] -> stays outside [0.25, 0.70] the whole time.
        dispatcher.train_envs.get("test").config.early_stop = GroupEarlyStopConfig(
            min_done_fraction=0.5, min_solve_rate=0.25, max_solve_rate=0.7
        )
        for i, reward in enumerate([1.0, 1.0, 1.0, 0.0]):
            await complete_handle(dispatcher, *handles[i], make_episode(task, reward=reward, group_id=str(gid)))
        assert gid not in dispatcher.groups  # finished all 4 naturally

        batches = await drain_to_sink(dispatcher, sink)
        assert not batches
        assert not sink.pending_batch
        assert observed == [4]
        assert sink.zero_output_units["solve rate out of range"] == 4

    asyncio.run(run())


def test_dispatch_failure_can_cross_min_done_and_trigger_early_stop():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.1, max_solve_rate=0.9)
        dispatcher, sink = make_dispatcher_and_sink(group_size=6, early_stop=early_stop, batch_size=2)
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=6, inflight_count=6)

        # 2 episodes finish (1/2 = 0.50), below min_done = 3.
        await complete_handle(dispatcher, *handles[0], make_episode(task, reward=1.0, group_id=str(gid)))
        await complete_handle(dispatcher, *handles[1], make_episode(task, reward=0.0, group_id=str(gid)))
        assert gid in dispatcher.groups

        # 3rd fails at dispatch -> emitted == 3 >= min_done, trainable solve rate is 1/2 = 0.5 -> early stop!
        await complete_handle(dispatcher, *handles[2], RuntimeError("env boom"))
        assert gid not in dispatcher.groups
        assert all(handles[i][0].cancelled() for i in (3, 4, 5))

        batches = await drain_to_sink(dispatcher, sink)
        assert len(batches) == 1
        assert batches[0].cohort.num_traces == 2

    asyncio.run(run())


def test_non_rl_algorithm_allows_zero_or_full_solve_rate_when_in_range():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.0, max_solve_rate=1.0)
        sft_algo = Algorithm(
            SFTAlgoConfig(teacher=FrozenModelConfig(name="teacher", base_url="http://localhost:8000/v1")), None
        )
        dispatcher, _ = make_dispatcher_and_sink(group_size=4, early_stop=early_stop, algorithm=sft_algo)
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=4, inflight_count=4)

        # SFT does not skip solved-all, so 2/2 solved at 50% triggers early stop.
        await complete_handle(dispatcher, *handles[0], make_episode(task, reward=1.0, group_id=str(gid)))
        await complete_handle(dispatcher, *handles[1], make_episode(task, reward=1.0, group_id=str(gid)))
        assert gid not in dispatcher.groups
        assert handles[2][0].cancelled() and handles[3][0].cancelled()

    asyncio.run(run())


def test_open_work_preserves_early_stop_counters():
    async def run():
        early_stop = GroupEarlyStopConfig(min_done_fraction=0.5, min_solve_rate=0.2, max_solve_rate=0.8)
        dispatcher, _ = make_dispatcher_and_sink(group_size=6, early_stop=early_stop)
        task = make_task()
        gid, handles = register_open_group(dispatcher, task=task, group_size=6, inflight_count=6)

        await complete_handle(dispatcher, *handles[0], make_episode(task, reward=1.0, group_id=str(gid)))
        await complete_handle(dispatcher, *handles[1], make_episode(task, reward=0.0, group_id=str(gid)))

        groups, episodes = dispatcher.open_work({})
        assert len(groups) == 1
        assert groups[0].emitted == 2
        assert groups[0].trainable_traces == 2
        assert groups[0].solved_traces == 1
        assert groups[0].positive_reward_traces == 1
        assert len(episodes) == 4

        # Clean up pending tasks so asyncio exits cleanly.
        await dispatcher.cancel_inflight_episodes()

    asyncio.run(run())
