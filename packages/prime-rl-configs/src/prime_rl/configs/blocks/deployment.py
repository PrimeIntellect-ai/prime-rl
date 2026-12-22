from typing import Literal

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class BaseDeploymentConfig(BaseConfig):
    """GPU and node layout of a launch."""

    gpus_per_node: int = 8
    """GPUs per node."""


class BaseSingleNodeDeploymentConfig(BaseDeploymentConfig):
    """Run on one node, with its GPUs split between training and inference."""

    type: Literal["single_node"] = "single_node"

    num_train_gpus: int = 1
    """GPUs allocated to the trainer."""

    num_infer_gpus: int = 1
    """GPUs allocated to inference. ``sft`` uses them only for online evals with an ``[inference]`` block."""


class BaseMultiNodeDeploymentConfig(BaseDeploymentConfig):
    """Run on several nodes as one SLURM job, with whole nodes for training and inference."""

    type: Literal["multi_node"] = "multi_node"

    num_train_nodes: int = Field(ge=1)
    """Training nodes."""
