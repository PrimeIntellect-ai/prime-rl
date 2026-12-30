"""Weight updates that send only what changed, through ModelExpress. The changes and a copy of all weights sit at fixed
addresses in the trainer's host memory, which engines read directly: ``docs/sparse-weight-updates.md``."""

import time
from pathlib import Path

import grpc
import torch
import torch.distributed as dist
from modelexpress_rl import WeightVersionRef
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.transports.weights.sender.modelexpress import ModelExpressWeightSender
from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder


class SparseModelExpressWeightSender(ModelExpressWeightSender):
    """Offers what changed since the last version, next to a copy of all weights. An engine that does not hold the last
    version reads the copy. So do all engines if a rank has more changes than fit. A version stays readable until the
    next one, so the trainer goes on while the engines read it, and waits for them only when it has the next one."""

    lockstep = False

    def __init__(self, output_dir: Path, config: ModelExpressWeightBroadcastConfig, *, model_name: str):
        config = config.model_copy(update={"staging_mode": "IN_PLACE"})
        super().__init__(output_dir, config, model_name=model_name)
        self._encoder: SparseEncoder | None = None
        self._step: int | None = None
        self._offered: WeightVersionRef | None = None

    def before_optimizer_step(self) -> None:
        if self._encoder is not None:
            self._encoder.snapshot()

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self._encoder is None:
            self._encoder = self._start(model)
        else:
            self._retire()
        self._encode(self._encoder, step)
        self._offered = self._offer(step, step_dir)
        dist.barrier()

    def finish(self) -> None:
        if self._offered is not None:
            self._wait_for_installation(self._offered, self.step_dir(self._step))

    def _start(self, model: nn.Module) -> SparseEncoder:
        encoder = SparseEncoder(model, self.world.is_master, self.config.sparse_buffer_fraction)
        rank = self.world.rank
        for index, part in enumerate(encoder.parts):
            self._tensors[f"sparse.{rank}.{index}"] = part.memory
            self._tensors[f"weights.{rank}.{index}"] = part.previous
        if not self._tensors:
            # Every rank takes part in a ModelExpress version, also one whose weights another rank sends
            self._tensors[f"empty.{rank}"] = torch.zeros(1, dtype=torch.uint8)
        self._initialize({})
        return encoder

    def _retire(self) -> None:
        """Wait for the engines that still read the last version, before its memory takes the next one. One that died
        does not renew its lease, so only engines that go on reading take long. A lease protects the memory of all
        ranks, and nobody gets a new one now, so once one rank may go on, all may."""
        assert self._control is not None or not self.world.is_master
        if self.world.is_master:
            self._control.delete_weight_version(self._offered.version_id)
        dist.barrier()
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                return self._release(self._offered)
            except grpc.RpcError as error:
                # ModelExpress itself tries for 30 seconds, every 50 ms, and its last request can run out of time
                is_leased = error.details() == "weight version has an active lease"
                if not is_leased and error.code() is not grpc.StatusCode.DEADLINE_EXCEEDED:
                    raise
        # An engine that still reads finds the wrong checksums, and reads again
        self.logger.warning(f"Not waiting any longer for engines that read v{self._step}")

    def _encode(self, encoder: SparseEncoder, step: int) -> None:
        start = time.perf_counter()
        encoder.count()
        num_changes = sum(part.num_changes for part in encoder.parts)
        num_bytes = sum(part.num_changes * (2 + part.itemsize) for part in encoder.parts)
        numel = sum(part.layout.numel for part in encoder.parts)
        totals = torch.tensor([num_changes, num_bytes, numel], device="cuda")
        dist.all_reduce(totals)
        num_changes, num_bytes, numel = totals.tolist()
        fill = torch.tensor(max((part.fill for part in encoder.parts), default=0.0), dtype=torch.float64, device="cuda")
        dist.all_reduce(fill, op=dist.ReduceOp.MAX)
        fits = fill.item() <= 1
        is_first = self._step is None
        encoder.write(step, self._step if fits and not is_first else step)
        self._step = step
        seconds = f"encoded in {time.perf_counter() - start:.3f}s"
        if is_first:
            self.logger.info(f"v{step} has {numel / 1e9:.3f}B weights ({seconds})")
            return
        room = self.config.sparse_buffer_fraction
        changed = f"v{step} changed {num_changes / numel:.3%} of the weights, fullest buffer {fill.item() * room:.3%}"
        seconds += f", last version from {'GPU' if encoder.has_snapshot else 'host'} memory"
        changed += f" of {100 * room:g}%, {num_bytes / 1e9:.3f} GB ({seconds})"
        if fits:
            self.logger.info(changed)
        else:
            self.logger.warning(f"{changed}. That does not fit: the engines read all weights")
