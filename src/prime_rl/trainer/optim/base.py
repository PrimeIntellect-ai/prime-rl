from abc import ABC, abstractmethod
from typing import Any, TypeAlias

from torch.optim import Optimizer


class OffloadOptimizer(ABC):
    checkpoint_weights_key: str | None = None
    """The optimizer state entry that holds a parameter's weights, which checkpoints save as the model's weights."""

    @abstractmethod
    def step(self, closure: Any = None) -> Any: ...

    @abstractmethod
    def zero_grad(self, set_to_none: bool = True) -> None: ...

    @property
    @abstractmethod
    def param_groups(self) -> list[dict[str, Any]]: ...

    @param_groups.setter
    @abstractmethod
    def param_groups(self, value: list[dict[str, Any]]) -> None: ...

    @property
    @abstractmethod
    def base_optimizer(self) -> Optimizer: ...

    @abstractmethod
    def checkpoint_optimizer(self) -> Optimizer: ...

    def prepare_checkpoint_save(self) -> None:
        pass

    def finish_checkpoint_save(self) -> None:
        pass

    @abstractmethod
    def finish_checkpoint_load(self) -> None: ...

    def finish_model_only_checkpoint_load(self) -> None:
        pass


OptimizerLike: TypeAlias = Optimizer | OffloadOptimizer
