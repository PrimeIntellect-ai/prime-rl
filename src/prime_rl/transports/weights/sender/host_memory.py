from abc import abstractmethod
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.transports.weights.sender.modelexpress import ModelExpressWeightSender


class HostMemorySender(ModelExpressWeightSender):
    """Offers versions in host memory of its own, at the same addresses every time. A version stays readable until the
    next one, so the trainer goes on while the engines read it, and waits for them only when it has the next one."""

    lockstep = False

    def __init__(self, output_dir: Path, config: WeightBroadcastConfig, *, model_name: str):
        config = config.model_copy(update={"staging_mode": "IN_PLACE"})
        super().__init__(output_dir, config, model_name=model_name)
        self._step: int | None = None
        """The version in the memory."""

    @abstractmethod
    def _write(self, model: nn.Module, step: int) -> None:
        """Bring the memory to v{step}. The first time, put it into ``_tensors``."""

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        self._retire()
        self._write(model, step)
        self._step = step
        if self._trainer is None:
            if not self._tensors:
                # Every rank takes part in a ModelExpress version, also one whose weights another rank sends
                self._tensors[f"empty.{self.world.rank}"] = torch.zeros(1, dtype=torch.uint8)
            self._initialize({})
        self._offered = self._offer(step, step_dir)
        dist.barrier()

    def finish(self) -> None:
        if self._offered is not None:
            self._wait_for_installation(self._offered, self.step_dir(self._step))

    def _retire(self) -> None:
        try:
            super()._retire()
        except TimeoutError as error:
            # An engine that still reads finds the wrong checksums, and reads again
            self.logger.warning(f"Not waiting any longer: {error}")
