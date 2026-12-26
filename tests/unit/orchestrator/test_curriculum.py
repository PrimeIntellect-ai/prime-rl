import itertools
import random
import uuid
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import (
    DebugAlgoConfig,
    EchoAlgoConfig,
    FrozenModelConfig,
    GRPOAlgoConfig,
    OPDAlgoConfig,
    RAEAlgoConfig,
    SFTAlgoConfig,
)
from prime_rl.configs.components.orchestrator.curriculum import (
    AdvRangeGateConfig,
    CurriculumConfig,
    DifficultyPoolConfig,
    DifficultyPoolSamplerConfig,
    StandardSamplerConfig,
)
from prime_rl.control.types import ConfigUpdate
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo import build_algorithm
from prime_rl.orchestrator.curriculum import (
    AdvRangeGate,
    Curriculum,
    DifficultyPoolSampler,
    StandardSampler,
)
from prime_rl.orchestrator.train_source import TrainSource


def make_task(idx: int) -> vf.Task:
    return vf.Task(vf.TaskData(idx=idx, prompt=f"task {idx}"))


def reload_tasks(indices: list[int]) -> list[vf.Task]:
    class Taskset(vf.Taskset[vf.Task]):
        def load(self):
            return [make_task(i) for i in indices]

    return list(Taskset(vf.TasksetConfig()))


def make_rollout(
    task: vf.Task,
    *,
    env_name: str = "test",
    reward: float = 0.0,
    advantage: float | None = None,
    sampled: bool = True,
) -> list[EpisodeHead]:
    """One rollout as the orchestrator receives it, credited with ``advantage``."""
    nodes = (
        [
            vf.MessageNode(
                message=vf.AssistantMessage(content="answer"),
                token_ids=[0],
                mask=[True],
                logprobs=[0.0],
                sampled=True,
            )
        ]
        if advantage is not None
        else [vf.MessageNode(message=vf.AssistantMessage(content="answer"), sampled=sampled)]
    )
    trace = vf.Trace(
        task=vf.TraceTask(
            type=type(task).__name__,
            data=task.data,
            key=task.key,
            hash=task.hash,
        ),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={"reward": vf.Reward(score=reward)},
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id=env_name, name=env_name),
        task=trace.task,
        group=vf.GroupInfo(id=str(uuid.uuid4())),
        traces=[trace],
        ok=True,
    )
    head = episode_head(episode)
    if advantage is not None:
        head.traces[0].info["advantage"] = advantage
    return [head]


def test_default_curriculum_resumes_finite_and_infinite_tasksets() -> None:
    tasks = [make_task(i) for i in range(5)]
    finite = StandardSampler(tasks)
    for _ in range(3):
        next(finite)
    state = finite.state_dict()
    expected = [next(finite).key for _ in range(4)]

    restored = StandardSampler(tasks)
    restored.load_state_dict(state)
    assert [next(restored).key for _ in range(4)] == expected

    def task_stream() -> Iterator[vf.Task]:
        yield from (make_task(i) for i in range(10))

    infinite = StandardSampler(task_stream())
    next(infinite)
    next(infinite)
    restored_infinite = StandardSampler(task_stream())
    restored_infinite.load_state_dict(infinite.state_dict())
    assert next(restored_infinite).key == make_task(2).key


def test_curriculum_requires_unique_finite_task_keys() -> None:
    task = make_task(0)
    with pytest.raises(ValueError, match="Task keys must be unique"):
        StandardSampler([task, task])


def test_train_source_composes_sampler_and_all_gates_with_state_and_metrics() -> None:
    tasks = [make_task(i) for i in range(3)]
    pools = {"all": DifficultyPoolConfig(threshold=1.0, weight=1.0)}
    config = SimpleNamespace(
        ratio=1.0,
        group_size=1,
        curriculum=CurriculumConfig(
            sampler=DifficultyPoolSamplerConfig(pools=pools),
            gates={
                "reject": AdvRangeGateConfig(),
                "admit": AdvRangeGateConfig(reject_min=0.5, reject_max=0.5),
            },
        ),
    )
    env = SimpleNamespace(name="test", tasks=iter(tasks), num_tasks=len(tasks), config=config)
    source = TrainSource([env])

    sampled = source.next_task(step=1).task
    empty = make_rollout(sampled, reward=1.0, sampled=False)
    group = make_rollout(sampled, reward=0.25, advantage=0.0)
    failed = make_rollout(sampled, reward=1.0, advantage=1.0)
    failed[0].ok = False
    assert source.on_result(group + failed + empty) is False
    assert source.metrics() == {
        "curriculum/test/admission_rate": 0.0,
        "curriculum/test/sampler/pool/unseen": 2.0,
        "curriculum/test/sampler/pool/all": 1.0,
    }

    state = source.state_dict()
    restored = TrainSource([SimpleNamespace(name="test", tasks=iter(tasks), num_tasks=len(tasks), config=config)])
    restored.load_state_dict(state)
    assert restored.curricula["test"].state_dict()["sampler"]["task_rewards"] == {sampled.key: 0.25}
    assert restored.curricula["test"].state_dict()["gates"] == {
        "reject": {},
        "admit": {},
    }

    assert source.on_result(empty) is False
    assert source.metrics()["curriculum/test/admission_rate"] == 0.0
    assert source.curricula["test"].sampler.task_rewards == {sampled.key: 0.25}

    # A scored rollout without token metadata still informs task difficulty.
    assert source.on_result(make_rollout(sampled, reward=0.5)) is False
    assert source.metrics()["curriculum/test/admission_rate"] == 0.0
    assert source.curricula["test"].sampler.task_rewards == {sampled.key: 0.5}

    assert source.on_result(make_rollout(sampled, reward=0.75, advantage=1.0)) is True
    assert source.metrics()["curriculum/test/admission_rate"] == 1.0
    assert source.curricula["test"].sampler.task_rewards == {sampled.key: 0.75}


@pytest.mark.parametrize("custom_pools", [False, True])
def test_difficulty_pool_filters_new_draws_by_latest_trainable_pass_rate(custom_pools: bool) -> None:
    tasks = [make_task(i) for i in range(3)]
    pools = {"all": DifficultyPoolConfig(threshold=1.0, weight=1.0)} if custom_pools else None
    config = SimpleNamespace(
        resolved_name="test",
        ratio=1.0,
        group_size=4,
        curriculum=CurriculumConfig(
            sampler=DifficultyPoolSamplerConfig(pools=pools), min_pass_rate=0.25, max_pass_rate=0.75
        ),
    )
    env = SimpleNamespace(name="test", tasks=tasks, num_tasks=len(tasks), config=config)
    source = TrainSource([env])
    for task, rewards in zip(tasks, [(0.5,) * 4, (1, 0, 0, 0), (1,) * 4]):
        group = [make_rollout(task, reward=r, advantage=0.0)[0] for r in rewards]
        dropped = make_rollout(task, reward=0, advantage=0.0)[0]
        dropped.traces[0].dropped = "excluded"
        source.on_result([*group, dropped])

    restored = TrainSource([env])
    restored.load_state_dict(source.state_dict())
    restored.on_result(make_rollout(tasks[2], reward=0.5))
    assert {restored.next_task(step=1).task.key for _ in range(20)} == {tasks[1].key}

    # An in-flight result at the upper bound makes the task eligible again.
    restored.on_result([make_rollout(tasks[2], reward=r, advantage=0.0)[0] for r in (1, 1, 1, 0)])
    assert {restored.next_task(step=2).task.key for _ in range(20)} == {tasks[1].key, tasks[2].key}

    config.curriculum = config.curriculum.model_copy(update={"min_pass_rate": 0.0, "max_pass_rate": 0.2})
    update = SimpleNamespace(train=SimpleNamespace(source=[config]))
    restored.reconfigure(ConfigUpdate(revision=1, step=3, config=update, changes=()))
    assert {restored.next_task(step=3).task.key for _ in range(20)} == {tasks[0].key}


def test_difficulty_pools_stack_with_advantage_gate_and_resume_sampling() -> None:
    tasks = [make_task(i) for i in range(3)]
    pools = {
        "hard": DifficultyPoolConfig(threshold=0.25, weight=0.0),
        "normal": DifficultyPoolConfig(threshold=0.75, weight=1.0),
        "easy": DifficultyPoolConfig(threshold=1.0, weight=0.0),
    }
    sampler_config = DifficultyPoolSamplerConfig(pools=pools, seed=7)
    gate_config = AdvRangeGateConfig()
    config = CurriculumConfig(
        sampler=sampler_config,
        gates={"zero_advantage": gate_config},
    )
    curriculum = Curriculum(config, tasks)
    rewards = {0: 0.1, 1: 0.5, 2: 0.9}
    decisions = []
    for index, task in enumerate(tasks):
        group = make_rollout(task, reward=rewards[task.data.idx], advantage=float(index > 0))
        decisions.append(curriculum.on_result(group))

    assert decisions == [False, True, True]
    assert curriculum.metrics() == {
        "sampler/pool/unseen": 0.0,
        "sampler/pool/hard": 1.0,
        "sampler/pool/normal": 1.0,
        "sampler/pool/easy": 1.0,
    }
    state = curriculum.state_dict()
    expected = [next(curriculum.sampler).key for _ in range(10)]
    assert set(expected) == {tasks[1].key}
    restored = Curriculum(config, tasks)
    restored.load_state_dict(state)
    assert [next(restored.sampler).key for _ in range(10)] == expected


def test_advantage_range_gate_generalizes_zero_advantage_rejection() -> None:
    task = make_task(0)
    zero_gate = AdvRangeGate(AdvRangeGateConfig())
    assert zero_gate.admit(make_rollout(task, advantage=0.0) + make_rollout(task, advantage=0.0)) is False
    assert zero_gate.admit(make_rollout(task, advantage=0.0) + make_rollout(task, advantage=0.2)) is True
    assert zero_gate.admit(make_rollout(task)) is True

    tolerance_gate = AdvRangeGate(AdvRangeGateConfig(reject_min=-0.1, reject_max=0.1))
    assert (
        tolerance_gate.admit(
            make_rollout(task, advantage=-0.05) + make_rollout(task, advantage=0.0) + make_rollout(task, advantage=0.05)
        )
        is False
    )

    positive_gate = AdvRangeGate(AdvRangeGateConfig(reject_min=0.5, reject_max=0.5))
    assert positive_gate.admit(make_rollout(task, advantage=0.5)) is False


def keys(tasks: list[vf.Task]) -> list[str]:
    return [task.key for task in tasks]


def sample_keys(sampler: StandardSampler, count: int) -> list[str]:
    return [next(sampler).key for _ in range(count)]


def test_standard_sampler_matches_cycle_order() -> None:
    tasks = [make_task(i) for i in range(5)]
    sampler = StandardSampler(tasks)
    assert sample_keys(sampler, 23) == keys(list(itertools.islice(itertools.cycle(tasks), 23)))
    assert sampler.state_dict() == {"counts": {task.key: 5 if i < 3 else 4 for i, task in enumerate(tasks)}}


def test_standard_sampler_new_tasks_join_the_current_pass() -> None:
    tasks = reload_tasks(list(range(5)))
    sampler = StandardSampler(tasks)
    sample_keys(sampler, 7)
    reloaded = reload_tasks([10, *range(5), 11])
    first, last = reloaded[0], reloaded[-1]
    restored = StandardSampler(reloaded)
    restored.load_state_dict(sampler.state_dict())

    current_pass = [first, *tasks[2:], last]
    assert sample_keys(restored, 12) == keys(current_pass + [first, *tasks, last])


def test_standard_sampler_drops_removed_tasks() -> None:
    tasks = reload_tasks(list(range(5)))
    sampler = StandardSampler(tasks)
    sample_keys(sampler, 7)
    kept = reload_tasks([1, 3, 4])
    restored = StandardSampler(kept)
    restored.load_state_dict(sampler.state_dict())

    assert restored.state_dict() == {"counts": {tasks[1].key: 2, tasks[3].key: 1, tasks[4].key: 1}}
    assert sample_keys(restored, 5) == keys([tasks[3], tasks[4], tasks[1], tasks[3], tasks[4]])


def test_standard_sampler_restarts_counts_when_every_task_is_new() -> None:
    sampler = StandardSampler([make_task(i) for i in range(3)])
    sample_keys(sampler, 4)
    tasks = [make_task(i) for i in range(10, 12)]
    restored = StandardSampler(tasks)
    restored.load_state_dict(sampler.state_dict())

    assert restored.state_dict() == {"counts": dict.fromkeys(keys(tasks), 0)}


def test_standard_sampler_converts_a_legacy_cursor() -> None:
    tasks = [make_task(i) for i in range(5)]
    restored = StandardSampler(tasks)
    restored.load_state_dict({"cursor": 7})

    assert restored.state_dict() == {"counts": {task.key: 2 if i < 2 else 1 for i, task in enumerate(tasks)}}
    assert sample_keys(restored, 6) == keys(list(itertools.islice(itertools.cycle(tasks), 7, 13)))


def test_curriculum_resumes_a_legacy_checkpoint() -> None:
    tasks = [make_task(i) for i in range(3)]
    standard_config = CurriculumConfig(sampler=StandardSamplerConfig())
    curriculum = Curriculum(standard_config, tasks)
    curriculum.load_state_dict({"sampler": {"cursor": 4}, "gates": {}})

    assert next(curriculum.sampler).key == tasks[1].key


def test_curriculum_starts_a_changed_sampler_type_fresh() -> None:
    tasks = [make_task(i) for i in range(3)]
    pools = {"all": DifficultyPoolConfig(threshold=1.0, weight=1.0)}
    pool_config = CurriculumConfig(sampler=DifficultyPoolSamplerConfig(pools=pools))
    standard_config = CurriculumConfig(sampler=StandardSamplerConfig())
    standard = Curriculum(standard_config, tasks)
    next(standard.sampler)

    pool = Curriculum(pool_config, tasks)
    pool.load_state_dict(standard.state_dict())
    assert pool.state_dict() == Curriculum(pool_config, tasks).state_dict()

    pool.on_result(make_rollout(tasks[0], reward=0.5))
    restored = Curriculum(standard_config, tasks)
    restored.load_state_dict(pool.state_dict())
    assert restored.state_dict() == Curriculum(standard_config, tasks).state_dict()
    # A checkpoint written before the sampler type was recorded.
    legacy = {key: value for key, value in pool.state_dict().items() if key != "sampler_type"}
    restored.load_state_dict(legacy)
    assert restored.state_dict() == Curriculum(standard_config, tasks).state_dict()


def test_curriculum_matches_gates_by_name() -> None:
    tasks = [make_task(0)]
    loaded: list[str] = []

    class RecordingGate(AdvRangeGate):
        def __init__(self, name: str) -> None:
            super().__init__(AdvRangeGateConfig())
            self.name = name

        def load_state_dict(self, state_dict: dict) -> None:
            loaded.append(self.name)

    saved = Curriculum(CurriculumConfig(gates={"kept": AdvRangeGateConfig(), "removed": AdvRangeGateConfig()}), tasks)
    curriculum = Curriculum(
        CurriculumConfig(gates={"kept": AdvRangeGateConfig(), "added": AdvRangeGateConfig()}), tasks
    )
    curriculum.gates = {name: RecordingGate(name) for name in curriculum.gates}
    curriculum.load_state_dict(saved.state_dict())

    assert loaded == ["kept"]


def test_difficulty_pool_sampler_drops_observations_of_removed_tasks() -> None:
    tasks = reload_tasks(list(range(3)))
    pools = {"all": DifficultyPoolConfig(threshold=1.0, weight=1.0)}
    config = CurriculumConfig(sampler=DifficultyPoolSamplerConfig(pools=pools))
    curriculum = Curriculum(config, tasks)
    for task in tasks:
        curriculum.on_result(make_rollout(task, reward=0.5, advantage=0.0))
    reloaded = reload_tasks([2, 0, 10])
    restored = Curriculum(config, reloaded)
    restored.load_state_dict(curriculum.state_dict())

    assert restored.sampler.task_rewards == {tasks[0].key: 0.5, tasks[2].key: 0.5}
    assert restored.sampler.task_pass_rates == {tasks[0].key: 0.0, tasks[2].key: 0.0}
    assert restored.metrics()["sampler/pool/unseen"] == 1.0


def test_difficulty_pool_sampler_draws_read_no_task_keys() -> None:
    class CountingTask(vf.Task):
        key_reads = 0

        @property
        def key(self) -> str:
            CountingTask.key_reads += 1
            return super().key

    tasks = [CountingTask(make_task(i).data) for i in range(3)]
    sampler = DifficultyPoolSampler(DifficultyPoolSamplerConfig(), tasks)
    key_reads = CountingTask.key_reads
    for _ in range(5):
        next(sampler)

    # Task.key serializes and hashes the task data on every read.
    assert CountingTask.key_reads == key_reads


def test_difficulty_pool_sampler_moves_tasks_between_pools_and_resumes_exactly() -> None:
    tasks = [make_task(i) for i in range(4)]
    pools = {
        "hard": DifficultyPoolConfig(threshold=0.25, weight=1.0),
        "normal": DifficultyPoolConfig(threshold=0.75, weight=1.0),
        "easy": DifficultyPoolConfig(threshold=1.0, weight=0.0),
    }
    sampler = DifficultyPoolSampler(DifficultyPoolSamplerConfig(seed=3, pools=pools), tasks)
    # hard (weight 1), normal (weight 1), easy (weight 0), one unseen (weight 1).
    sampler.observe(make_rollout(tasks[0], reward=0.1))
    sampler.observe(make_rollout(tasks[1], reward=0.5))
    sampler.observe(make_rollout(tasks[2], reward=0.9))
    assert sampler.metrics() == {
        "pool/unseen": 1.0,
        "pool/hard": 1.0,
        "pool/normal": 1.0,
        "pool/easy": 1.0,
    }

    sampled = {next(sampler).key for _ in range(60)}
    assert tasks[2].key not in sampled
    assert sampled <= {tasks[0].key, tasks[1].key, tasks[3].key}

    # Moving the easy task back to hard makes it drawable again, and a
    # restored sampler continues the exact same draw sequence.
    sampler.observe(make_rollout(tasks[2], reward=0.1))
    assert sampler.metrics()["pool/hard"] == 2.0
    assert sampler.metrics()["pool/easy"] == 0.0
    state = sampler.state_dict()
    expected = [next(sampler).key for _ in range(20)]
    restored = DifficultyPoolSampler(DifficultyPoolSamplerConfig(seed=99, pools=pools), tasks)
    restored.load_state_dict(state)
    assert [next(restored).key for _ in range(20)] == expected


def make_env(name: str, tasks: list[vf.Task], *, curriculum=None, algorithm=None) -> SimpleNamespace:
    if curriculum is None:
        curriculum = CurriculumConfig(sampler=StandardSamplerConfig())
    config = SimpleNamespace(ratio=1.0, group_size=1, curriculum=curriculum)
    return SimpleNamespace(name=name, tasks=iter(tasks), num_tasks=len(tasks), config=config, algorithm=algorithm)


def test_train_source_records_group_size_at_draw_time() -> None:
    env = make_env("a", reload_tasks(list(range(4))))
    env.config.group_size = 2
    source = TrainSource([env])
    old = source.next_task(step=1)
    env.config = SimpleNamespace(ratio=1.0, group_size=4, curriculum=CurriculumConfig())
    new = source.next_task(step=2)

    assert (old.rollouts, new.rollouts) == (2, 4)
    assert (source.group_size(old.group_id), source.group_size(new.group_id)) == (2, 4)
    assert source.state_dict()["open_groups"] == [("a", old.task.key, 2), ("a", new.task.key, 4)]
    source.close_groups([old.group_id])
    assert source.group_size(old.group_id) is None


def test_train_source_matches_envs_by_name() -> None:
    tasks = {name: [make_task(i) for i in range(offset, offset + 3)] for name, offset in [("a", 0), ("b", 10)]}
    source = TrainSource([make_env(name, env_tasks) for name, env_tasks in tasks.items()])
    for name in tasks:
        next(source.curricula[name].sampler)
    source.rng.random()  # the restored rng must differ from a fresh one

    added = [make_task(i) for i in range(20, 23)]
    restored = TrainSource([make_env("b", tasks["b"]), make_env("c", added)])
    restored.load_state_dict(source.state_dict())

    assert set(restored.curricula) == {"b", "c"}
    assert next(restored.curricula["b"].sampler).key == tasks["b"][1].key
    assert next(restored.curricula["c"].sampler).key == added[0].key
    assert restored.rng.getstate() == source.rng.getstate() != random.Random(42).getstate()


def test_train_source_reopens_open_groups_in_order_without_recounting() -> None:
    tasks = reload_tasks(list(range(4)))
    env = make_env("a", tasks)
    source = TrainSource([env])
    requests = []
    for size in (2, 4, 8):
        env.config.group_size = size
        requests.append(source.next_task(step=1))
    source.close_groups([requests[1].group_id])
    state = source.state_dict()
    assert state["open_groups"] == [("a", requests[0].task.key, 2), ("a", requests[2].task.key, 8)]

    resume_env = make_env("a", reload_tasks([3, 2, 0, 1]))
    resume_env.config.group_size = 16
    restored = TrainSource([resume_env])
    restored.load_state_dict(state)
    counts, rng = dict(restored.curricula["a"].sampler.counts), restored.rng.getstate()
    first = restored.next_task(step=2)
    assert first.task.key == requests[0].task.key
    assert first.rollouts == restored.group_size(first.group_id) == 2
    assert first.group_id not in {request.group_id for request in requests}
    # A checkpoint between re-runs keeps the waiting groups after the re-run ones.
    assert restored.state_dict()["open_groups"] == state["open_groups"]
    resumed_again = TrainSource([make_env("a", tasks)])
    resumed_again.load_state_dict(restored.state_dict())
    assert [resumed_again.next_task(step=3).rollouts for _ in range(2)] == [2, 8]
    second = restored.next_task(step=2)
    assert second.task.key == requests[2].task.key
    assert second.rollouts == restored.group_size(second.group_id) == 8
    assert restored.curricula["a"].sampler.counts == counts and restored.rng.getstate() == rng
    assert len(restored.open_groups) == 2 and next(iter(restored.open_groups)) == first.group_id
    fresh = restored.next_task(step=2)
    assert fresh.task.key == tasks[3].key
    assert fresh.rollouts == 16


def test_train_source_drops_open_groups_it_cannot_reopen() -> None:
    tasks = [make_task(i) for i in range(3)]
    state = {
        "rng": TrainSource([make_env("a", tasks)]).rng.getstate(),
        "envs": {},
        "open_groups": [("a", tasks[0].key), ("removed", tasks[0].key), ("a", "gone"), ("stream", tasks[1].key)],
    }
    stream = SimpleNamespace(
        name="stream",
        tasks=iter(tasks),
        num_tasks=None,
        config=SimpleNamespace(ratio=1.0, curriculum=CurriculumConfig()),
    )
    restored = TrainSource([make_env("a", tasks), stream])
    restored.load_state_dict(state)
    assert [(env_name, task.key, size) for env_name, task, size in restored.reopened] == [("a", tasks[0].key, 1)]
    assert restored.next_task(step=2).rollouts == 1


def test_train_source_loads_a_checkpoint_without_open_groups() -> None:
    tasks = [make_task(i) for i in range(3)]
    source = TrainSource([make_env("a", tasks)])
    source.next_task(step=1)
    state = source.state_dict()
    del state["open_groups"]

    restored = TrainSource([make_env("a", tasks)])
    restored.load_state_dict(state)
    assert not restored.reopened
    assert restored.next_task(step=2).task.key == tasks[1].key


def test_default_difficulty_pool_never_resamples_solved_and_errors_when_exhausted() -> None:
    tasks = [make_task(i) for i in (0, 27, 28, 32)]
    curriculum = Curriculum(CurriculumConfig(), tasks)
    assert isinstance(curriculum.sampler, DifficultyPoolSampler)
    assert curriculum.sampler.pools is None

    for task in tasks:
        passed = task.data.idx
        curriculum.on_result([make_rollout(task, reward=float(i < passed), advantage=0.0)[0] for i in range(32)])
    assert {next(curriculum.sampler).data.idx for _ in range(30)} == {0, 27, 28}
    curriculum.reconfigure(CurriculumConfig(max_pass_rate=0.85))
    assert {next(curriculum.sampler).data.idx for _ in range(30)} == {0, 27}
    assert curriculum.metrics() == {
        "sampler/pool/unseen": 0.0,
        "sampler/pool/eligible": 2.0,
        "sampler/pool/filtered": 2.0,
    }

    curriculum.reconfigure(CurriculumConfig())
    for task in tasks:
        curriculum.on_result([make_rollout(task, reward=1.0, advantage=0.0)[0] for _ in range(2)])
    with pytest.raises(RuntimeError, match="no tasks with positive weight"):
        next(curriculum.sampler)

    # Same mean reward as [1, 1], but only half the traces passed.
    curriculum.on_result([make_rollout(tasks[0], reward=r, advantage=0.0)[0] for r in (2.0, 0.0)])
    assert next(curriculum.sampler).key == tasks[0].key


def test_train_source_default_sampler_by_algorithm_and_taskset() -> None:
    tasks = [make_task(i) for i in range(3)]
    teacher = FrozenModelConfig(name="t", base_url="http://localhost:8001/v1")
    envs = [
        SimpleNamespace(
            name="grpo",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(
                ratio=1.0, group_size=2, curriculum=CurriculumConfig(gates={"zero_advantage": AdvRangeGateConfig()})
            ),
            algorithm=build_algorithm(GRPOAlgoConfig(), None),
        ),
        SimpleNamespace(
            name="grpo_stream",
            tasks=iter(tasks),
            num_tasks=None,
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(GRPOAlgoConfig(), None),
        ),
        SimpleNamespace(
            name="debug",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(DebugAlgoConfig(), None),
        ),
        SimpleNamespace(
            name="opd",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(OPDAlgoConfig(teacher=teacher), None),
        ),
        SimpleNamespace(
            name="sft",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(SFTAlgoConfig(teacher=teacher), None),
        ),
        SimpleNamespace(
            name="echo",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(EchoAlgoConfig(), None),
        ),
        SimpleNamespace(
            name="rae",
            tasks=iter(tasks),
            num_tasks=len(tasks),
            config=SimpleNamespace(ratio=1.0, group_size=2, curriculum=CurriculumConfig()),
            algorithm=build_algorithm(RAEAlgoConfig(), None),
        ),
    ]
    source = TrainSource(envs)
    assert isinstance(source.curricula["grpo"].sampler, DifficultyPoolSampler)
    assert isinstance(source.curricula["grpo_stream"].sampler, StandardSampler)
    assert isinstance(source.curricula["debug"].sampler, StandardSampler)
    assert isinstance(source.curricula["opd"].sampler, StandardSampler)
    assert isinstance(source.curricula["sft"].sampler, StandardSampler)
    # ECHO trains uniform-reward groups for its ce term but keeps GRPO's default sampler.
    assert isinstance(source.curricula["echo"].sampler, DifficultyPoolSampler)
    assert isinstance(source.curricula["rae"].sampler, StandardSampler)
