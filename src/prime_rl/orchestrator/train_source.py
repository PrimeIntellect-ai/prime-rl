"""Training source selection and curriculum lifecycle."""

from __future__ import annotations

import random
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.orchestrator.curriculum import Curriculum
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.types import TaskRequest
from prime_rl.orchestrator.utils import episode_env_name
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead


class TrainSource(Reconfigurable):
    """Mix train envs and host one user-authored curriculum per env.

    Each draw opens a train group, which stays open until its samples first ship or
    it finalizes without training. The checkpoint saves the open groups, and a
    resume re-runs them before it draws new tasks, so a task's sampling count is
    the number of its groups that finished plus the open groups the resume re-runs.
    """

    def __init__(self, train_envs: TrainEnvs) -> None:
        self.rng = random.Random(42)
        self.envs = list(train_envs)
        if not self.envs:
            raise ValueError("TrainSource needs at least one train env")

        self.curricula: dict[str, Curriculum] = {}
        for env in self.envs:
            if env.tasks is None:
                raise RuntimeError(f"env {env.name} not started")
            tasks = env.tasks if env.num_tasks is None else list(env.tasks)
            pool_by_default = getattr(getattr(env, "algorithm", None), "pool_by_default", True)
            self.curricula[env.name] = Curriculum(env.config.curriculum, tasks, pool_by_default=pool_by_default)

        self.streaming = {env.name for env in self.envs if env.num_tasks is None}
        self.env_names = [env.name for env in self.envs]
        self.envs_by_name = {env.name: env for env in self.envs}
        self.weights = [float(env.config.ratio) for env in self.envs]
        self.regime_weights: dict[str, dict[str, float]] = {
            env.name: {name: float(r.weight) for name, r in getattr(env.config, "regimes", {}).items()}
            for env in self.envs
        }
        self._admitted: dict[str, int] = defaultdict(int)
        self._rejected: dict[str, int] = defaultdict(int)
        # Group id -> (env name, task key, group size[, regime name]), in draw order.
        # Both size and regime are fixed at draw time, so live changes never alter open groups.
        # Regime is omitted (3-tuple) when unset to stay wire-compatible with checkpoints without regimes.
        self.open_groups: dict[str, tuple[str, str, int] | tuple[str, str, int, str]] = {}
        self.reopened: deque[tuple[str, vf.Task, int] | tuple[str, vf.Task, int, str]] = deque()

    def reconfigure(self, update: ConfigUpdate) -> None:
        sources = {source.resolved_name: source for source in update.config.train.source}
        self.weights = [float(sources[name].ratio) for name in self.env_names]
        for name, curriculum in self.curricula.items():
            curriculum.reconfigure(sources[name].curriculum)
        self.regime_weights = {
            name: {r_name: float(r.weight) for r_name, r in getattr(sources[name], "regimes", {}).items()}
            for name in self.env_names
        }

    def next_task(self, *, step: int) -> TaskRequest:
        # A reopened group was already counted by its sampler, and its env/regime are fixed.
        if self.reopened:
            entry = self.reopened.popleft()
            env_name, task, group_size = entry[:3]
            regime = entry[3] if len(entry) >= 4 else None
        else:
            env_name = self.rng.choices(self.env_names, weights=self.weights, k=1)[0]
            task = next(self.curricula[env_name].sampler)
            env_config = self.envs_by_name[env_name].config
            regimes = getattr(env_config, "regimes", {})
            if regimes:
                names = list(regimes)
                weights = [self.regime_weights[env_name][name] for name in names]
                regime = self.rng.choices(names, weights=weights, k=1)[0]
                chosen = regimes[regime]
                group_size = chosen.group_size if chosen.group_size is not None else env_config.group_size
            else:
                regime = None
                group_size = env_config.group_size
        group_id = str(uuid.uuid4())
        self.open_groups[group_id] = (
            (env_name, task.key, group_size, regime) if regime is not None else (env_name, task.key, group_size)
        )
        return TaskRequest(
            env_name=env_name, task=task, step=step, rollouts=group_size, group_id=group_id, regime=regime
        )

    def group_size(self, group_id: str) -> int | None:
        """The size an open group was drawn with; None once the group closed."""
        group = self.open_groups.get(group_id)
        return group[2] if group is not None else None

    def group_regime(self, group_id: str) -> str | None:
        """The regime an open group was drawn with; None if the group has no regime or closed."""
        group = self.open_groups.get(group_id)
        return group[3] if group is not None and len(group) >= 4 else None

    def close_groups(self, group_ids: Iterable[str]) -> None:
        """Close groups that shipped samples or finalized without training."""
        for group_id in group_ids:
            self.open_groups.pop(group_id, None)

    def on_result(self, group: list[EpisodeHead]) -> bool:
        """Report a finalized group and return whether it should train."""
        if not group:
            raise ValueError("Cannot report an empty rollout group")
        env_name = episode_env_name(group[0])
        admitted = self.curricula[env_name].on_result(group)
        if not isinstance(admitted, bool):
            raise TypeError(f"Curriculum.on_result() must return bool, got {type(admitted).__name__}")
        if admitted:
            self._admitted[env_name] += 1
        else:
            self._rejected[env_name] += 1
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
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "envs": {name: curriculum.state_dict() for name, curriculum in self.curricula.items()},
            # Groups still waiting to re-run come last: no new task is drawn before they all re-run.
            "open_groups": [
                *self.open_groups.values(),
                *(
                    (entry[0], entry[1].key, entry[2], entry[3])
                    if len(entry) >= 4
                    else (entry[0], entry[1].key, entry[2])
                    for entry in self.reopened
                ),
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any], reopen: bool = True) -> None:
        """Restore each configured env's curriculum by env name. An env missing from the
        checkpoint starts fresh; state of an env that is no longer configured is dropped.
        Open groups re-run, except those of a removed env or task or a streaming taskset.
        Without ``reopen`` none re-runs: the caller continues them (``adopt_open_groups``)."""
        # TODO(0.14.0): require "open_groups", with test_train_source_loads_a_checkpoint_without_open_groups. It
        # reads checkpoints saved before open groups.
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

    def _configured_regime(self, env_name: str, regime: str | None) -> str | None:
        if regime is None:
            return None
        env_config = self.envs_by_name[env_name].config
        return regime if regime in getattr(env_config, "regimes", {}) else None

    def adopt_open_groups(
        self,
        open_groups: dict[str, tuple[str, str, int] | tuple[str, str, int, str] | tuple[str, str, int, str | None]],
        reopened: list[tuple[str, str, int] | tuple[str, str, int, str] | tuple[str, str, int, str | None]],
    ) -> None:
        """Take over a rollout checkpoint's open groups as they were: ``open_groups``
        stay open under their ids, sizes and still-configured regimes, and ``reopened``
        still wait to re-run."""
        adopted: dict[str, tuple[str, str, int] | tuple[str, str, int, str]] = {}
        for group_id, group in open_groups.items():
            env_name, task_key, group_size = group[:3]
            if env_name not in self.curricula:
                continue
            regime = self._configured_regime(env_name, group[3] if len(group) >= 4 else None)
            adopted[group_id] = (
                (env_name, task_key, group_size, regime) if regime is not None else (env_name, task_key, group_size)
            )
        self.open_groups = adopted
        self._reopen(reopened)

    def _reopen(
        self,
        open_groups: list[
            tuple[str, str] | tuple[str, str, int] | tuple[str, str, int, str] | tuple[str, str, int, str | None]
        ],
    ) -> None:
        removed_env: Counter[str] = Counter()
        removed_task: Counter[str] = Counter()
        for group in open_groups:
            env_name, task_key = group[:2]
            if env_name not in self.curricula:
                removed_env[env_name] += 1
            elif (task := self.curricula[env_name].sampler.find_task(task_key)) is None:
                removed_task[env_name] += 1
            else:
                # TODO(0.14.0): read group[2] directly. Checkpoints saved before group sizes hold 2-tuples.
                env_config = self.envs_by_name[env_name].config
                group_size = group[2] if len(group) >= 3 else env_config.group_size
                regime = self._configured_regime(env_name, group[3] if len(group) >= 4 else None)
                self.reopened.append(
                    (env_name, task, group_size, regime) if regime is not None else (env_name, task, group_size)
                )
        for name, count in sorted(removed_env.items()):
            get_logger().info(f"Dropped {count} open group(s) of env {name}, which is no longer configured")
        for name, count in sorted(removed_task.items()):
            if name in self.streaming:
                get_logger().info(f"Dropped {count} open group(s) of env {name}: a streaming taskset cannot re-run")
            else:
                get_logger().info(f"Dropped {count} open group(s) of env {name} whose task is no longer in the taskset")
        if self.reopened:
            get_logger().info(f"Re-running {len(self.reopened)} open group(s) from the checkpoint")
