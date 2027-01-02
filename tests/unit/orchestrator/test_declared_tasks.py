"""The orchestrator only sends tasks of the taskset's declared type, since a worker rebuilds every task as that type."""

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.envs import declared_tasks


class Data(vf.TaskData):
    pass


class Plain(vf.Task[Data]):
    pass


class Special(Plain):
    pass


class MixedTaskset(vf.Taskset[Plain, vf.TasksetConfig]):
    def load(self):
        return [Plain(Data(prompt="a"), self.config.task), Special(Data(prompt="b"), self.config.task)]


def test_a_task_of_another_type_is_refused():
    tasks = declared_tasks(MixedTaskset(vf.TasksetConfig()))
    assert type(next(tasks)) is Plain
    with pytest.raises(ValueError, match="yielded a Special, but declares Plain"):
        next(tasks)
