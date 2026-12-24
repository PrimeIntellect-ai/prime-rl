"""Weight updates that send only what changed, through ModelExpress. The changes sit in fixed-size buffers of the
trainer's host memory, which engines read directly: ``docs/sparse-weight-updates.md``."""

import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.transports.weights.base import INSTALLED_MARKER, SPARSE_KIND
from prime_rl.transports.weights.sender.modelexpress import ModelExpressWeightSender
from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder


class SparseModelExpressWeightSender(ModelExpressWeightSender):
    """Sends what changed since the last version. The first version says only what the weights must be: engines that
    loaded the checkpoint that the trainer started from hold them. A version goes out in full if it changed too much,
    or if an engine cannot apply it, for example because it missed the one before."""

    def __init__(self, output_dir: Path, config: ModelExpressWeightBroadcastConfig, *, model_name: str):
        super().__init__(output_dir, config, model_name=model_name)
        # After the ports of the ranks' other clients, for the full weights
        num_ports = self.world.local_world_size
        ports = {name: getattr(config, name) + num_ports for name in ("metadata_port", "manifest_port")}
        buffers_config = config.model_copy(update={"staging_mode": "IN_PLACE", **ports})
        self._buffers = ModelExpressWeightSender(output_dir, buffers_config, model_name=f"{model_name}-sparse")
        self._encoder: SparseEncoder | None = None
        self._version: int | None = None

    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self._encoder is None:
            self._encoder = self._start(model)
        base_version = step if self._version is None else self._version
        self._version = step
        if self._encode(self._encoder, step, base_version):
            version = self._buffers._offer(step, step_dir, SPARSE_KIND)
            answer = self._buffers._wait_for_receiver(version, step_dir)
            self._buffers._release(version)
            if answer == version.version_id:
                return
            self.logger.warning(f"Inference could not apply the changes of v{step}: sending all weights")
            if self.world.is_master:
                (step_dir / INSTALLED_MARKER).unlink()
            dist.barrier()
        super()._broadcast(model, step, step_dir)
        self._encoder.reset()

    def _start(self, model: nn.Module) -> SparseEncoder:
        encoder = SparseEncoder(model, self.world.is_master, self.config.sparse_max_changed)
        encoder.reset()
        rank = self.world.rank
        tensors = {f"sparse.{rank}.{index}": part.memory for index, part in enumerate(encoder.parts)}
        # Every rank takes part in a ModelExpress version, also one whose weights another rank sends
        self._buffers._tensors.update(tensors or {f"empty.{rank}": torch.zeros(1, dtype=torch.uint8)})
        self._buffers._initialize({})
        return encoder

    def _encode(self, encoder: SparseEncoder, step: int, base_version: int) -> bool:
        """Write the changes into the buffers. False on every rank if they do not fit on one of them."""
        start = time.perf_counter()
        fits = encoder.encode(step, base_version)
        num_changes = sum(part.num_changes for part in encoder.parts)
        num_bytes = sum(part.num_changes * (2 + part.itemsize) for part in encoder.parts)
        numel = sum(part.layout.numel for part in encoder.parts)
        totals = torch.tensor([num_changes, num_bytes, numel, not fits], device="cuda")
        dist.all_reduce(totals)
        num_changes, num_bytes, numel, overflows = totals.tolist()
        self.logger.info(
            f"v{step} changed {num_changes / numel:.3%} of the weights, {num_bytes / 1e9:.3f} GB "
            f"(encoded in {time.perf_counter() - start:.3f}s)"
        )
        if overflows:
            self.logger.warning(f"The changes of v{step} do not fit on {overflows} trainer ranks: sending all weights")
        return not overflows
