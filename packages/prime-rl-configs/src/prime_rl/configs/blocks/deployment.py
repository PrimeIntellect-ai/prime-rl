from typing import Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class BaseDeploymentConfig(BaseConfig):
    gpus_per_node: int = 8
    """GPUs per node."""


class BaseSingleNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["single_node"] = "single_node"

    num_train_gpus: int = 1
    """GPUs allocated to the trainer."""

    num_infer_gpus: int = 1
    """GPUs allocated to inference. ``sft`` uses them only for online evals with an ``[inference]`` block."""


class BaseMultiNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["multi_node"] = "multi_node"

    num_train_nodes: int = Field(ge=1)
    """Training nodes."""
