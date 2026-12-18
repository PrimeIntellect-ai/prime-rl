"""Training source selection and curriculum lifecycle."""

from __future__ import annotations

import random
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator.curriculum import (
    CurriculumConfig,
    DifficultyPoolSamplerConfig,
    StandardSamplerConfig,
)
from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.env.fork import FORK_DEPTH_KEY
from prime_rl.orchestrator.curriculum import Curriculum
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.types import TaskRequest
from prime_rl.orchestrator.utils import episode_env_name
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.prefix_replay import PrefixReplayPool


class TrainSource(Reconfigurable):
    """Mix train envs and host one user-authored curriculum per env.

    Each draw opens a train group, which stays open until its samples first ship or
    it finalizes without training. The checkpoint saves the open groups, and a
    resume re-runs them before it draws new tasks, so a task's sampling count is
    the number of its groups that finished plus the open groups the resume re-runs.
    """

    def __init__(self, train_envs: TrainEnvs, prefix_replay: PrefixReplayPool | None = None) -> None:
        self.rng = random.Random(42)
        self.envs = list(train_envs)
        self.prefix_replay = prefix_replay
        if not self.envs:
            raise ValueError("TrainSource needs at least one train env")

        self.curricula: dict[str, Curriculum] = {}
        for env in self.envs:
            if env.tasks is None:
                raise RuntimeError(f"env {env.name} not started")
            tasks = env.tasks if env.num_tasks is None else list(env.tasks)
            curriculum_config = env.config.curriculum
            if curriculum_config is None or curriculum_config.sampler is None:
                use_pool = isinstance(tasks, Sequence) and getattr(
                    getattr(env, "algorithm", None), "skip_solved_all_and_none", True
                )
                default_sampler = DifficultyPoolSamplerConfig() if use_pool else StandardSamplerConfig()
                curriculum_config = (
                    CurriculumConfig(sampler=default_sampler)
                    if curriculum_config is None
                    else curriculum_config.model_copy(update={"sampler": default_sampler})
                )
            self.curricula[env.name] = Curriculum(curriculum_config, tasks)

        self.streaming = {env.name for env in self.envs if env.num_tasks is None}
        self.env_names = [env.name for env in self.envs]
        self.envs_by_name = {env.name: env for env in self.envs}
        self.weights = [float(env.config.ratio) for env in self.envs]
        self._admitted: dict[str, int] = defaultdict(int)
        self._rejected: dict[str, int] = defaultdict(int)
        # Group id -> (env name, task key, group size), in draw order. The size is fixed at
        # draw time, so a live group size change never resizes an open group.
        self.open_groups: dict[str, tuple[str, str, int]] = {}
        # Group id -> (env name, task, group size, is_fork) for prefix replay staging.
        self._group_meta: dict[str, tuple[str, vf.Task, int, bool]] = {}
        self.reopened: deque[tuple[str, vf.Task, int]] = deque()

    def reconfigure(self, update: ConfigUpdate) -> None:
        ratios = {source.resolved_name: source.ratio for source in update.config.train.source}
        self.weights = [float(ratios[name]) for name in self.env_names]
        if self.prefix_replay is not None:
            self.prefix_replay.reconfigure(
                {source.resolved_name: source.prefix_replay for source in update.config.train.source}
            )

    def next_task(self, *, step: int) -> TaskRequest:
        group_id = str(uuid.uuid4())
        fork_point: dict[str, Any] | None = None
        selected_fork = None
        # A reopened group was already counted by its sampler, and its env is fixed.
        if self.reopened:
            env_name, task, group_size = self.reopened.popleft()
        else:
            env_name = self.rng.choices(self.env_names, weights=self.weights, k=1)[0]
            if (
                self.prefix_replay is not None
                and (selected_fork := self.prefix_replay.sample_for_env(env_name, group_id)) is not None
            ):
                task = selected_fork.task
                group_size = selected_fork.group_size
                fork_point = selected_fork.fork_point.model_dump(mode="json", exclude_none=True)
            else:
                task = next(self.curricula[env_name].sampler)
                group_size = self.envs_by_name[env_name].config.group_size
        self.open_groups[group_id] = (env_name, task.key, group_size)
        self._group_meta[group_id] = (env_name, task, group_size, selected_fork is not None)
        return TaskRequest(
            env_name=env_name,
            task=task,
            step=step,
            rollouts=group_size,
            group_id=group_id,
            fork_point=fork_point,
        )

    def group_size(self, group_id: str) -> int | None:
        """The size an open group was drawn with; None once the group closed."""
        group = self.open_groups.get(group_id)
        return group[2] if group is not None else None

    def close_groups(self, group_ids: Iterable[str]) -> None:
        """Close groups that shipped samples or finalized without training."""
        closed = list(group_ids)
        for group_id in closed:
            self.open_groups.pop(group_id, None)
            self._group_meta.pop(group_id, None)
        if self.prefix_replay is not None and closed:
            self.prefix_replay.release_groups(closed)

    def on_result(self, group: list[EpisodeHead]) -> bool:
        """Report a finalized group and return whether it should train."""
        if not group:
            raise ValueError("Cannot report an empty rollout group")
        env_name = episode_env_name(group[0])
        group_id = group[0].group.id if group[0].group is not None else None
        meta = self._group_meta.get(group_id) if group_id is not None else None
        is_fork = (meta[3] if meta is not None else False) or any(
            int(trace.info.get(FORK_DEPTH_KEY, 0)) > 0 for ep in group for trace in ep.traces
        )
        admitted = self.curricula[env_name].on_result(group, observe_sampler=not is_fork)
        if not isinstance(admitted, bool):
            raise TypeError(f"Curriculum.on_result() must return bool, got {type(admitted).__name__}")
        if admitted:
            self._admitted[env_name] += 1
        else:
            self._rejected[env_name] += 1
        if self.prefix_replay is not None:
            if meta is not None:
                meta_env, task, group_size, _ = meta
                self.prefix_replay.record_group(meta_env, task, group_size, group, is_fork=is_fork)
            else:
                # Adopted in-flight group after rollout-checkpoint resume: recover task if possible,
                # otherwise ensure any emitted fork-point checkpoints are still cleaned up.
                task_key = group[0].task.key
                task = self.curricula[env_name].sampler.find_task(task_key) if task_key is not None else None
                if task is not None:
                    open_entry = self.open_groups.get(group_id) if group_id is not None else None
                    group_size = open_entry[2] if open_entry is not None else len(group)
                    self.prefix_replay.record_group(env_name, task, group_size, group, is_fork=is_fork)
                else:
                    self.prefix_replay.discard_group_fork_points(env_name, group)
        return admitted

    def metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for env_name, curriculum in self.curricula.items():
            admitted = self._admitted.pop(env_name, 0)
            rejected = self._rejected.pop(env_name, 0)
            total = admitted + rejected
            if total:
                metrics[f"curriculum/{env_name}/admission_rate"] = admitted / total
            metrics |= {f"curriculum/{env_name}/{name}": float(value) for name, value in curriculum.metrics().items()}
        if self.prefix_replay is not None:
            metrics |= self.prefix_replay.metrics()
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "envs": {name: curriculum.state_dict() for name, curriculum in self.curricula.items()},
            # Groups still waiting to re-run come last: no new task is drawn before they all re-run.
            # Forked open groups did not consume a sampler draw and are not reopened as fresh tasks.
            "open_groups": [
                *(
                    entry
                    for gid, entry in self.open_groups.items()
                    if not (gid in self._group_meta and self._group_meta[gid][3])
                ),
                *((env_name, task.key, group_size) for env_name, task, group_size in self.reopened),
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any], reopen: bool = True) -> None:
        """Restore each configured env's curriculum by env name. An env missing from the
        checkpoint starts fresh; state of an env that is no longer configured is dropped.
        Open groups re-run, except those of a removed env or task or a streaming taskset.
        Without ``reopen`` none re-runs: the caller continues them (``adopt_open_groups``)."""
        required_fields = {"rng", "envs"}
        if not required_fields <= set(state_dict) <= required_fields | {"open_groups"}:
            raise ValueError(f"Unexpected train-source checkpoint fields: {sorted(state_dict)}")
        env_states = state_dict["envs"]
        self.rng.setstate(state_dict["rng"])
        for name, curriculum in self.curricula.items():
            if name in env_states:
                get_logger().info(f"Resuming curriculum state for env {name}")
                curriculum.load_state_dict(env_states[name])
            else:
                get_logger().info(f"Env {name} is not in the checkpoint, so its curriculum starts fresh")
        for name in sorted(env_states.keys() - self.curricula.keys()):
            get_logger().info(f"Dropped the checkpointed curriculum state of env {name}, which is no longer configured")
        if reopen:
            self._reopen(state_dict.get("open_groups", []))

    def adopt_open_groups(
        self, open_groups: dict[str, tuple[str, str, int]], reopened: list[tuple[str, str, int]]
    ) -> None:
        """Take over a rollout checkpoint's open groups as they were: ``open_groups``
        stay open under their ids and sizes, and ``reopened`` still wait to re-run."""
        self.open_groups = {group_id: group for group_id, group in open_groups.items() if group[0] in self.curricula}
        self._reopen(reopened)

    def _reopen(self, open_groups: list[tuple[str, str] | tuple[str, str, int]]) -> None:
        removed_env: Counter[str] = Counter()
        removed_task: Counter[str] = Counter()
        for group in open_groups:
            env_name, task_key = group[:2]
            if env_name not in self.curricula:
                removed_env[env_name] += 1
            elif (task := self.curricula[env_name].sampler.find_task(task_key)) is None:
                removed_task[env_name] += 1
            else:
                group_size = group[2] if len(group) == 3 else self.envs_by_name[env_name].config.group_size
                self.reopened.append((env_name, task, group_size))
        for name, count in sorted(removed_env.items()):
            get_logger().info(f"Dropped {count} open group(s) of env {name}, which is no longer configured")
        for name, count in sorted(removed_task.items()):
            if name in self.streaming:
                get_logger().info(f"Dropped {count} open group(s) of env {name}: a streaming taskset cannot re-run")
            else:
                get_logger().info(f"Dropped {count} open group(s) of env {name} whose task is no longer in the taskset")
        if self.reopened:
            get_logger().info(f"Re-running {len(self.reopened)} open group(s) from the checkpoint")
