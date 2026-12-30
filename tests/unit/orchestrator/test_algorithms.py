import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pydantic
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, ToolMessage, UserMessage

from prime_rl.configs.blocks.algorithm import AlgoConfig, FrozenModelConfig
from prime_rl.orchestrator.algo import (
    EchoAlgorithm,
    OPDAlgorithm,
    OPSDAlgorithm,
    assign_advantage,
    assign_advantages,
    stamp_loss_routing,
    token_layout,
)
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.credit import trace_advantage
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.transports.batch.types import TrainingSample
from tests.unit.orchestrator.test_train_sink import received, train_trace, whole_episode

FROZEN = {"name": "org/ref-model", "base_url": "http://ref:8001/v1"}

_ALGO = pydantic.TypeAdapter(AlgoConfig)


def _build(**kwargs) -> AlgoConfig:
    """Validate an algorithm config — ``algo.type`` is the discriminator (the
    bundle IS the algorithm)."""
    return _ALGO.validate_python(kwargs)


def _ref_kind(ref):
    """Collapse a resolved reference to a comparable marker."""
    return "frozen" if isinstance(ref, FrozenModelConfig) else ref


# The vetted default of each algorithm: which model it samples from and which
# loss component its action tokens feed. opd alone names a frozen ``teacher``;
# sft samples from its frozen ``teacher``; the rest run on the policy.
@pytest.mark.parametrize(
    ("algorithm_type", "build_kwargs", "source", "action_loss_type"),
    [
        ("grpo", {}, "policy", "rl"),
        ("max_rl", {}, "policy", "rl"),
        ("opd", {"teacher": FROZEN}, "policy", "ref_kl"),
        ("sft", {"teacher": FROZEN}, "frozen", "ce"),
        ("opsd", {}, "policy", "ref_kl"),
        ("echo", {}, "policy", "rl"),
    ],
)
def test_type_defaults_are_the_vetted_algorithms(algorithm_type, build_kwargs, source, action_loss_type):
    algo = _build(type=algorithm_type, **build_kwargs)
    assert algo.type == algorithm_type
    assert _ref_kind(algo.rollout_model) == source
    assert algo.action_loss_type == action_loss_type


def test_echo_role_table():
    # Default: tool-response bodies at alpha 0.1, every other role off.
    default = _build(type="echo")
    assert default.roles.tool.alpha == 0.1
    assert default.roles.system is None
    assert default.roles.user is None
    assert default.roles.assistant is None
    # Setting any role replaces the whole table — the tool default is gone.
    replaced = _build(type="echo", roles={"user": {"alpha": 0.5}})
    assert replaced.roles.user.alpha == 0.5
    assert replaced.roles.tool is None


def test_echo_roles_require_at_least_one():
    with pytest.raises(ValueError, match="at least one role"):
        _build(type="echo", roles={})


def test_opd_teacher_must_be_a_frozen_endpoint():
    # opd needs a teacher, and it must be frozen: a missing teacher is a
    # structural error, and "policy" can't even be set — opd.teacher is typed
    # FrozenModelConfig (the KL against the policy itself would be zero).
    with pytest.raises(ValueError, match="Field required"):
        _build(type="opd")
    with pytest.raises(ValueError, match="FrozenModelConfig"):
        _build(type="opd", teacher="policy")


@pytest.mark.parametrize("algorithm_type", ["opd", "opsd"])
@pytest.mark.parametrize("logprob", [-0.5, float("nan"), float("inf"), float("-inf"), -1e100])
def test_distillation_requires_finite_sampled_logprobs(algorithm_type, logprob):
    scores = [float("nan"), logprob]
    if algorithm_type == "opd":
        algorithm = OPDAlgorithm(_build(type="opd", teacher=FROZEN), None)
    else:
        algorithm = OPSDAlgorithm(_build(type="opsd"), None)
        algorithm.renderer = MagicMock()
        algorithm.renderer.render_ids.return_value = [99]
        scores = [0.0, *scores]
    algorithm.teacher_clients = MagicMock()
    algorithm.teacher_clients.score = AsyncMock(return_value=scores)
    token_ids = np.array([1, 2], dtype=np.int32)
    sampled = np.array([False, True])

    if logprob == -0.5:
        result = asyncio.run(algorithm.score_sample(token_ids, sampled, {"demonstration": "answer"}))
        assert result.dtype == np.float32
        assert result.tolist() == [0.0, -0.5]
    else:
        with pytest.raises(ValueError, match="non-finite"), np.errstate(over="ignore"):
            asyncio.run(algorithm.score_sample(token_ids, sampled, {"demonstration": "answer"}))


def test_sft_requires_teacher():
    with pytest.raises(ValueError, match="Field required"):
        _build(type="sft")


# --------------------------------------------------------------------------
# Routing / advantage stamping over the FLAT TrainingSample data model.
#
# A sample is a single flat token sequence: ``mask`` marks the trainable
# (model-sampled) tokens; the streams (rl/ce/ref_kl/advantages) are all
# full-length-N (= len(token_ids)), 0.0 on non-trainable positions.
# --------------------------------------------------------------------------


def _make_sample(ce_weights: list[float] | None = None) -> TrainingSample:
    # 2 prompt tokens (mask False), then a 4-token completion with one
    # env-provided observation token (position 4, mask False) interleaved.
    return TrainingSample(
        token_ids=[1, 2, 3, 4, 5, 6],
        mask=[False, False, True, True, False, True],
        logprobs=[0.0, 0.0, -0.1, -0.2, 0.0, -0.3],
        temperatures=[],
        env_name="test-env",
        ce_weights=ce_weights,
    )


def test_stamp_loss_routing_uniform_rl():
    sample = _make_sample()
    stamp_loss_routing(sample, "rl")
    # Hot path: absent streams mean rl weight 1.0 on the loss mask
    assert sample.rl_weights is None
    assert sample.ce_weights is None
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_ref_kl_action():
    sample = _make_sample()
    stamp_loss_routing(sample, "ref_kl")
    # Action tokens (mask True) feed the ref_kl component; rl is off
    assert sample.rl_weights == pytest.approx([0.0] * 6)
    assert sample.ref_kl_weights == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert sample.ce_weights is None


def test_stamp_loss_routing_ce_action():
    sample = _make_sample()
    stamp_loss_routing(sample, "ce")
    assert sample.rl_weights == pytest.approx([0.0] * 6)
    assert sample.ce_weights == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_keeps_algorithm_written_ce_stream():
    # Echo writes ce_weights directly at group time (observation at position
    # 4, outside the loss mask); rl routing must not clobber it — the rl
    # component still ships no streams (hot path).
    sample = _make_sample(ce_weights=[0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    stamp_loss_routing(sample, "rl")
    assert sample.rl_weights is None
    assert sample.ce_weights == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_merges_action_weights_into_ce_stream():
    # A ce-action algorithm that also weighted observation tokens: action
    # tokens merge into the existing stream instead of replacing it.
    sample = _make_sample(ce_weights=[0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    stamp_loss_routing(sample, "ce")
    assert sample.rl_weights == pytest.approx([0.0] * 6)
    assert sample.ce_weights == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.1, 1.0])
    assert sample.ref_kl_weights is None


def _make_episode() -> vf.Episode:
    nodes = [
        MessageNode(
            parent=None,
            message=UserMessage(content="U"),
            sampled=False,
            token_ids=[1, 2],
            mask=[False, False],
        ),
        MessageNode(
            parent=0,
            message=AssistantMessage(content="A"),
            sampled=True,
            token_ids=[3, 4],
            mask=[True, True],
            logprobs=[-0.1, -0.2],
        ),
        MessageNode(
            parent=1,
            message=ToolMessage(tool_call_id="t", content="T"),
            sampled=False,
            token_ids=[5],
            mask=[False],
        ),
        MessageNode(
            parent=2,
            message=AssistantMessage(content="A2"),
            sampled=True,
            token_ids=[6],
            mask=[True],
            logprobs=[-0.3],
        ),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={},
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id="test-env", name="test-env"),
        task=trace.task,
        group=vf.GroupInfo(id="group"),
        traces=[trace],
        ok=True,
    )
    return episode


@pytest.mark.parametrize("failure", ["participant", "untrainable_participant", "environment", "dropped"])
def test_trainable_traces_exclude_failed_episodes_without_changing_verdicts(failure):
    good = _make_episode()
    good.errors = [vf.Error(type="RecoveredError", message="Previous attempt failed")]
    good.traces[0].errors = list(good.errors)
    failed = _make_episode()
    failed.ok = failure == "dropped"
    if failure == "dropped":
        failed.traces[0].drop("judge: outcome=task_defect")
    elif failure == "environment":
        failed.errors = [vf.Error(type="EnvError", message="Finalization failed")]
    else:
        sibling = failed.traces[0].model_copy(deep=True)
        sibling.id = "failed-sibling"
        sibling.ok = False
        sibling.errors = [vf.Error(type="AgentError", message="Participant failed")]
        sibling.agent.trainable = failure == "participant"
        failed.traces.append(sibling)
    before = failed.model_dump()

    assert list(iter_trainable_traces([failed, good])) == [(good, good.traces[0])]
    assert failed.model_dump() == before


def test_compaction_retries_train_only_causally_used_generations():
    nodes = [
        MessageNode(
            parent=None,
            message=UserMessage(content="work"),
            sampled=False,
            token_ids=[1],
            mask=[False],
        ),
        MessageNode(
            parent=0,
            message=AssistantMessage(content="evidence"),
            sampled=True,
            token_ids=[2],
            mask=[True],
            logprobs=[-0.1],
        ),
        MessageNode(
            parent=1,
            message=UserMessage(content="summarize"),
            sampled=False,
            token_ids=[3],
            mask=[False],
        ),
        MessageNode(
            parent=2,
            semantic_parents=[vf.ParentLink(node=1, type="compaction_attempt")],
            message=AssistantMessage(content="rejected tool call"),
            sampled=True,
            token_ids=[4],
            mask=[True],
            logprobs=[-0.2],
        ),
        MessageNode(
            parent=2,
            semantic_parents=[vf.ParentLink(node=1, type="compaction_attempt")],
            message=AssistantMessage(content="accepted summary"),
            sampled=True,
            token_ids=[5],
            mask=[True],
            logprobs=[-0.3],
        ),
        MessageNode(
            parent=None,
            message=UserMessage(content="compacted context"),
            sampled=False,
            token_ids=[6],
            mask=[False],
        ),
        MessageNode(
            parent=5,
            semantic_parents=[vf.ParentLink(node=4, type="compaction")],
            message=AssistantMessage(content="answer"),
            sampled=True,
            token_ids=[7],
            mask=[True],
            logprobs=[-0.4],
        ),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={},
        ok=True,
    )
    branches = {branch.nodes[-1].message.content: branch for branch in trace.branches}
    assert branches["rejected tool call"].trainable is False
    assert branches["accepted summary"].trainable is True
    assert branches["answer"].trainable is True

    episode = vf.Episode(env=vf.EnvInfo(id="test", name="test"), task=trace.task, traces=[trace], ok=True)
    [head] = received(episode).traces
    assign_advantage(head, 1.0)
    credited = {
        int(token_id): float(advantage)
        for sample in train_trace(head)
        for token_id, trainable, advantage in zip(sample.token_ids, sample.mask, sample.advantages, strict=True)
        if trainable
    }

    assert credited == {2: 1.0, 5: 1.0, 7: 1.0}


def test_uncredited_rl_tokens_do_not_train():
    [trace] = received(_make_episode()).traces
    with pytest.raises(ValueError, match="no advantages"):
        train_trace(trace)


def test_assign_advantage_broadcasts_over_mask():
    [trace] = received(_make_episode()).traces
    assign_advantage(trace, 1.0)
    assert train_trace(trace)[0].advantages == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])


def test_assign_advantages_credits_each_trainable_token_once():
    """A fork after a shared answer: the shared node trains in the first branch only, so each
    trainable token takes exactly one of the values assigned per branch, written into the
    samples an env worker kept and built by the trainer."""
    nodes = [
        _node(UserMessage(content="U"), parent=None, sampled=False, token_ids=[1]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[2, 3]),
        _node(AssistantMessage(content="B1"), parent=1, sampled=True, token_ids=[4, 5]),
        _node(AssistantMessage(content="B2"), parent=1, sampled=True, token_ids=[6]),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={},
        ok=True,
    )
    b1, b2 = (next(b.index for b in trace.branches if b.nodes[-1].message.content == leaf) for leaf in ("B1", "B2"))
    [head] = received(whole_episode([trace])).traces
    assert token_layout(head) == {b1: [2, 2], b2: [1]}

    assign_advantages(head, b1, [1.0, 2.0, 3.0, 4.0])
    assign_advantages(head, b2, [-1.0])
    credited = {
        (sample.branch_index, int(token_id)): float(advantage)
        for sample in train_trace(head)
        for token_id, trainable, advantage in zip(sample.token_ids, sample.mask, sample.advantages, strict=True)
        if trainable
    }

    assert credited == {(b1, 2): 1.0, (b1, 3): 2.0, (b1, 4): 3.0, (b1, 5): 4.0, (b2, 6): -1.0}
    assert is_trainable(head)
    assert trace_advantage(head) == pytest.approx(1.8)


# --------------------------------------------------------------------------
# Echo: weighted CE on env-provided observation tokens of later turns.
#
# Provenance is structural under v1 — within a branch, the non-sampled nodes
# that follow the first sampled (model) node are the env-provided observations
# (tool output, user feedback). Each such node's token span gets its message
# role's weight; the initial prompt (before the first response) is excluded.
# --------------------------------------------------------------------------


def _echo_algorithm(roles: dict | None = None, filter_fn=None) -> EchoAlgorithm:
    kwargs: dict = {"type": "echo"}
    if roles is not None:
        kwargs["roles"] = roles
    algo = EchoAlgorithm(_build(**kwargs), MagicMock())
    algo.filter_fn = filter_fn
    return algo


def _node(message, *, parent, sampled, token_ids, logprobs=None, is_content=None) -> MessageNode:
    return MessageNode(
        parent=parent,
        message=message,
        sampled=sampled,
        token_ids=token_ids,
        mask=[sampled] * len(token_ids),
        is_content=is_content if is_content is not None else [],
        logprobs=logprobs if logprobs is not None else ([0.0] * len(token_ids) if sampled else []),
    )


def _two_turn_episode(observation_role: str = "tool") -> vf.Episode:
    """A single linear branch: user prompt, an assistant response, an
    env-provided observation (tool output / user feedback), then a second
    assistant response. Tokens: prompt [1,2], action [3,4], observation
    [5,6], action [7,8]."""
    if observation_role == "tool":
        obs_message = ToolMessage(tool_call_id="t", content="T")
    else:
        obs_message = UserMessage(content="feedback")
    nodes = [
        _node(UserMessage(content="U"), parent=None, sampled=False, token_ids=[1, 2]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[3, 4], logprobs=[-0.1, -0.2]),
        _node(obs_message, parent=1, sampled=False, token_ids=[5, 6]),
        _node(AssistantMessage(content="A2"), parent=2, sampled=True, token_ids=[7, 8], logprobs=[-0.3, -0.4]),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id="test-env", name="test-env"),
        task=trace.task,
        group=vf.GroupInfo(id="group"),
        traces=[trace],
    )
    return episode


def test_echo_weights_observations_by_role():
    # The observation node [5,6] follows the first sampled node, so it is
    # weighted; the initial prompt [1,2] precedes it and is excluded.
    episode = _two_turn_episode()
    trace = episode.traces[0]
    algo = _echo_algorithm()  # the default table: tool bodies at 0.1
    asyncio.run(algo.score_episode(episode))
    sample = trace_to_samples(trace)[0]
    assert list(sample.token_ids) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert list(sample.mask) == [False, False, True, True, False, False, True, True]
    # [3,4] step-1 action, [5,6] observation (weighted), [7,8] step-2 action
    assert sample.ce_weights == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0])

    # A user-feedback observation under a role table that weights users.
    episode = _two_turn_episode(observation_role="user")
    trace = episode.traces[0]
    algo = _echo_algorithm(roles={"tool": {"alpha": 0.1}, "user": {"alpha": 0.05}})
    asyncio.run(algo.score_episode(episode))
    assert trace_to_samples(trace)[0].ce_weights == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.0])

    # A role not in the table leaves the observation unweighted: no ce stream.
    episode = _two_turn_episode(observation_role="user")
    trace = episode.traces[0]
    algo = _echo_algorithm()  # tool only
    asyncio.run(algo.score_episode(episode))
    assert trace_to_samples(trace)[0].ce_weights is None


def test_echo_weights_only_content_tokens_when_is_content_present():
    # The observation node [5,6] carries per-token is_content: the first token is
    # template scaffold (False), the second is message body (True). Only the body
    # token gets the role weight — the scaffold is excluded (content granularity).
    nodes = [
        _node(UserMessage(content="U"), parent=None, sampled=False, token_ids=[1, 2]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[3, 4], logprobs=[-0.1, -0.2]),
        _node(
            ToolMessage(tool_call_id="t", content="T"),
            parent=1,
            sampled=False,
            token_ids=[5, 6],
            is_content=[False, True],
        ),
        _node(AssistantMessage(content="A2"), parent=2, sampled=True, token_ids=[7, 8], logprobs=[-0.3, -0.4]),
    ]
    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id="test-env", name="test-env"),
        task=trace.task,
        group=vf.GroupInfo(id="group"),
        traces=[trace],
    )
    algo = _echo_algorithm()  # tool bodies at 0.1
    asyncio.run(algo.score_episode(episode))
    # Only position 5 (the body token) is weighted; the scaffold token at position 4 is not.
    assert trace_to_samples(episode.traces[0])[0].ce_weights == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0])


def test_echo_filter_narrows_selection():
    # A per-branch keep-mask drops observation position 5 (the second tool
    # token), narrowing the role selection.
    def keep_drop_one(trace):
        # One keep-mask per trainable branch, spanning that branch's tokens.
        return [[True, True, True, True, True, False, True, True]]

    episode = _two_turn_episode()
    trace = episode.traces[0]
    algo = _echo_algorithm(filter_fn=keep_drop_one)
    asyncio.run(algo.score_episode(episode))
    assert trace_to_samples(trace)[0].ce_weights == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0])

    # Shape violations fail loudly: wrong branch count, wrong per-branch length.
    episode = _two_turn_episode()
    with pytest.raises(ValueError, match="per trainable branch"):
        asyncio.run(_echo_algorithm(filter_fn=lambda trace: []).score_episode(episode))
    episode = _two_turn_episode()
    with pytest.raises(ValueError, match="span the branch's tokens"):
        asyncio.run(_echo_algorithm(filter_fn=lambda trace: [[True] * 6]).score_episode(episode))
