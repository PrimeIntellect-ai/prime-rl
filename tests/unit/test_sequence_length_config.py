"""Sequence lengths count tokens and must be positive at config boundaries."""

import pytest
from pydantic import ValidationError

from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.configs.entrypoints.rl import RLConfig


@pytest.mark.parametrize("config_cls", [OrchestratorConfig, TrainerModelConfig])
@pytest.mark.parametrize("seq_len", [0, -1])
def test_component_rejects_nonpositive_seq_len(config_cls, seq_len):
    with pytest.raises(ValidationError, match="seq_len"):
        config_cls.model_validate({"seq_len": seq_len})


@pytest.mark.parametrize("seq_len", [0, -1])
@pytest.mark.parametrize("scope", ["shared", "trainer", "orchestrator"])
def test_rl_rejects_nonpositive_seq_len_at_each_boundary(scope, seq_len):
    config = {"trainer": {}, "orchestrator": {}, "inference": {}}
    if scope == "shared":
        config["seq_len"] = seq_len
    elif scope == "trainer":
        config["trainer"]["model"] = {"seq_len": seq_len}
    else:
        config["orchestrator"]["seq_len"] = seq_len

    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        RLConfig.model_validate(config)


def test_rl_positive_shared_seq_len_propagates_to_both_components():
    config = RLConfig.model_validate({"seq_len": 1, "trainer": {}, "orchestrator": {}, "inference": {}})
    assert config.trainer.model.seq_len == config.orchestrator.seq_len == 1


def test_rl_unset_shared_seq_len_keeps_component_defaults():
    config = RLConfig.model_validate({"trainer": {}, "orchestrator": {}, "inference": {}})
    assert config.seq_len is None
    assert config.trainer.model.seq_len == config.orchestrator.seq_len == 2048
