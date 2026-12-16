"""Episode-native algorithm hooks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import AlgoConfig, FrozenModelConfig
from prime_rl.orchestrator.clients import InferenceClient, connect_frozen_client
from prime_rl.orchestrator.utils import group_passed
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead


def has_sampled_tokens(trace: vf.Trace | TraceHead) -> bool:
    """Whether any node of the trace has trainable (model-sampled) tokens."""
    if isinstance(trace, vf.Trace):
        return any(np.any(node.mask) for node in trace.nodes)
    return trace.has_sampled_tokens


def iter_trainable_traces(episodes: list[vf.Episode] | list[EpisodeHead]):
    """Yield clean, kept, trainable traces that contain sampled tokens: of full episodes in
    the env worker, of their heads on the orchestrator."""
    for episode in episodes:
        for trace in episode.traces:
            if (
                not episode.ok
                or trace.has_error
                or trace.is_dropped
                or not trace.agent.trainable
                or trace.num_turns == 0
            ):
                continue
            if has_sampled_tokens(trace):
                yield episode, trace


def has_uniform_reward(traces: Iterable[TraceHead]) -> bool:
    """Whether every trace in the group has the same reward, so the group carries no signal."""
    return len({trace.reward for trace in traces}) == 1


_WARNED_NO_VERDICT: set[str] = set()


def _passed_from_verdicts(verdicts: list[bool | None], rewards: list[float], env_name: str) -> list[bool]:
    passed = group_passed(verdicts, rewards)
    if passed is not None:
        return passed
    if env_name not in _WARNED_NO_VERDICT:
        _WARNED_NO_VERDICT.add(env_name)
        get_logger().warning(
            f"Env {env_name!r} gives no verdict (Task.passed) and its rewards are not all 0 or 1, so the length "
            "penalty, pass-rate window and difficulty pool count reward >= 1 as passed. Define Task.passed for "
            "its tasks."
        )
    return [reward >= 1.0 if verdict is None else verdict for reward, verdict in zip(rewards, verdicts, strict=True)]


def shaping_passed(traces: Iterable[TraceHead], env_name: str) -> list[bool]:
    """Whether each trace passed, for the length penalty, the pass-rate window and the difficulty pool.

    A group without a verdict (``group_passed`` is None) counts ``reward >= 1`` as passed for the traces
    the env did not judge, the rule these used before ``Task.passed``, and warns once per env."""
    traces = list(traces)
    return _passed_from_verdicts([trace.passed for trace in traces], [trace.reward for trace in traces], env_name)


def outcomes_passed(outcomes: Sequence[tuple[float, bool | None]], env_name: str) -> list[bool]:
    """Like ``shaping_passed``, over compact ``(reward, passed)`` tuples stored in ``GroupState``."""
    return _passed_from_verdicts([verdict for _, verdict in outcomes], [reward for reward, _ in outcomes], env_name)


def pass_rate(traces: list[TraceHead], env_name: str) -> float:
    """Fraction of a nonempty group's trainable traces that passed (``shaping_passed``)."""
    passed = shaping_passed(traces, env_name)
    return sum(passed) / len(passed)


def pass_rate_skip_reason(
    rate: float, min_pass_rate: float, max_pass_rate: float, *, skip_solved_all: bool
) -> str | None:
    """Shared eligibility check for training groups and subsequent task draws."""
    if skip_solved_all and rate == 1.0:
        return "solved all"
    if rate < min_pass_rate:
        return "below min_pass_rate"
    if rate > max_pass_rate:
        return "above max_pass_rate"
    return None


def in_pass_rate_window(
    *,
    trace_outcomes: Sequence[tuple[float, bool | None]],
    min_pass_rate: float,
    max_pass_rate: float,
    skip_uniform_reward: bool,
    env_name: str,
) -> bool:
    """Whether a group's trainable traces satisfy uniform-reward skip rules and
    ``[min_pass_rate, max_pass_rate]`` (matching ``TrainSink``'s ``skip_reason``)."""
    if not trace_outcomes:
        return False
    if skip_uniform_reward and len({reward for reward, _ in trace_outcomes}) == 1:
        return False
    if min_pass_rate <= 0.0 and max_pass_rate >= 1.0:
        return True
    passed = outcomes_passed(trace_outcomes, env_name)
    rate = sum(passed) / len(passed)
    return pass_rate_skip_reason(rate, min_pass_rate, max_pass_rate, skip_solved_all=False) is None


def is_pass_rate_infeasible(
    *,
    trainable_traces: int,
    solved_traces: int,
    remaining_episodes: int,
    min_pass_rate: float,
    max_pass_rate: float,
) -> bool:
    """Whether remaining single-trace episodes can no longer bring the group's pass rate
    into ``[min_pass_rate, max_pass_rate]``."""
    if trainable_traces <= 0 or remaining_episodes <= 0:
        return False
    if min_pass_rate <= 0.0 and max_pass_rate >= 1.0:
        return False
    total = trainable_traces + remaining_episodes
    max_possible = (solved_traces + remaining_episodes) / total
    min_possible = solved_traces / total
    return max_possible < min_pass_rate or min_possible > max_pass_rate


class Algorithm:
    """An algorithm's training signal, computed where each part's data lives.

    - :meth:`score_episode`: rollout-local work on the trace graph (loss weights), in the env
      worker that ran the rollout, before it keeps the rollout's training samples.
    - :meth:`score_sample`: model-calling work on a kept sample (reference logprobs), in the
      replica's sample server, with :meth:`sample_context` gathered in the env worker.
    - :meth:`score_group`: cohort-relative credit on the orchestrator, one advantage per trace.
    """

    skip_uniform_reward = False
    """Whether groups whose traces all have the same reward are excluded from training: true for
    algorithms whose credit is relative to the group, where such a group earns no advantage."""

    pool_by_default = False
    """Whether a finite taskset defaults to the difficulty-pool sampler, which stops drawing tasks
    every rollout passed: true for the group-relative algorithms."""

    def __init__(self, config: AlgoConfig, clients: InferenceClient):
        self.action_loss_type = config.action_loss_type
        self.clients = clients
        self.connected: InferenceClient | None = None

    async def setup(self) -> None:
        """Connect resources owned by the algorithm, on the orchestrator."""

    def bind(self, client: vf.ClientConfig, model: str) -> None:
        """Connect what :meth:`score_sample` needs in an sample server, given the client and
        model the replica's rollouts sample from."""

    def sample_context(self, episode: vf.Episode, trace: vf.Trace) -> dict:
        """What :meth:`score_sample` needs of a trace beyond its samples' tokens."""
        return {}

    async def score_sample(self, token_ids: np.ndarray, sampled: np.ndarray, context: dict) -> np.ndarray | None:
        """Reference logprobs of a kept sample's tokens (0.0 on tokens the policy did not
        sample), or None for an algorithm that scores no samples."""
        return None

    @property
    def scores_samples(self) -> bool:
        return type(self).score_sample is not Algorithm.score_sample

    async def connect(self, reference: FrozenModelConfig) -> InferenceClient:
        """Connect and track the frozen model pool owned by this algorithm."""
        self.connected = await connect_frozen_client(reference)
        return self.connected

    async def score_episode(self, episode: vf.Episode) -> None:
        """Assign rollout-local, per-token annotations (loss weights) to the nodes of one
        finalized episode, in the env worker that ran it."""

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        """Credit a finalized cohort: one advantage (``assign_reward_advantage`` for a shaped reward
        minus a baseline, else ``assign_advantage``) and optionally one rl weight
        (``assign_rl_weight``) per trace."""

    def reconfigure(self, config: AlgoConfig) -> None:
        """Adopt a live config update, in which only fields marked LIVE can differ."""

    async def finalize_episode(self, episode: vf.Episode) -> None:
        """Run rollout-local scoring when the episode has trainable traces."""
        if any(True for _ in iter_trainable_traces([episode])):
            await self.score_episode(episode)
