import time
from abc import abstractmethod
from pathlib import Path

import grpc
import torch
import torch.distributed as dist
from modelexpress_rl import WeightVersionRef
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
        self._offered: WeightVersionRef | None = None

    @abstractmethod
    def _write(self, model: nn.Module, step: int) -> None:
        """Bring the memory to v{step}. The first time, put it into ``_tensors``."""

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self._offered is not None:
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
        """Wait for the engines that still read the last version, before its memory takes the next one. One that died
        does not renew its lease, so only engines that go on reading take long. A lease protects the memory of all
        ranks, and nobody gets a new one now, so once one rank may go on, all may."""
        assert self._offered is not None
        assert self._control is not None or not self.world.is_master
        offered = self._offered
        if self.world.is_master:
            self._control.delete_weight_version(offered.version_id)
        dist.barrier()
        self._offered = None
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._release(offered)
                break
            except grpc.RpcError as error:
                # ModelExpress itself tries for 30 seconds, every 50 ms, and its last request can run out of time
                is_leased = error.details() == "weight version has an active lease"
                if not is_leased and error.code() is not grpc.StatusCode.DEADLINE_EXCEEDED:
                    raise
                if time.monotonic() >= deadline:
                    # An engine that still reads finds the wrong checksums, and reads again
                    self.logger.warning(f"Not waiting any longer for engines that read v{self._step}")
                    break
        dist.barrier()
