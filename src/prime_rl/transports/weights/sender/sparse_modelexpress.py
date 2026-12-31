"""Weight updates that send only what changed, through ModelExpress. The changes and a copy of all weights sit at fixed
addresses in the trainer's host memory, which engines read directly: ``docs/sparse-weight-updates.md``."""

import json
import time
from collections import Counter
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import WeightBroadcastConfig
from prime_rl.trainer.world import wait_for_master
from prime_rl.transports.weights.base import FORMATS_MARKER, TENSORS_MARKER
from prime_rl.transports.weights.sender.host_memory import HostMemorySender
from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder
from prime_rl.utils.distributed import broadcast_bytes


class SparseModelExpressWeightSender(HostMemorySender):
    """Offers what changed since the last version, next to a copy of all weights. An engine that does not hold the last
    version reads the copy. So do all engines if a rank has more changes than fit."""

    def __init__(self, output_dir: Path, config: WeightBroadcastConfig, *, model_name: str):
        super().__init__(output_dir, config, model_name=model_name)
        self._encoder: SparseEncoder | None = None

    def before_optimizer_step(self) -> None:
        if self._encoder is not None:
            self._encoder.snapshot()

    def _write(self, model: nn.Module, step: int) -> None:
        if self._encoder is None:
            ask_formats = partial(self._ask_formats, self.step_dir(step))
            self._encoder = SparseEncoder(model, self.world.is_master, self.config.sparse_buffer_fraction, ask_formats)
            for index, part in enumerate(self._encoder.parts):
                self._tensors[f"sparse.{self.world.rank}.{index}"] = part.memory
                self._tensors[f"weights.{self.world.rank}.{index}"] = part.previous
        self._encode(self._encoder, step)

    def _ask_formats(self, step_dir: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> dict[str, list[str]]:
        """In which formats the engines keep the checkpoint's tensors. Waits for them to start."""
        answer = None
        if self.world.is_master:
            pending = (step_dir / TENSORS_MARKER).with_suffix(".pending")
            pending.write_text(json.dumps(tensors))
            pending.replace(step_dir / TENSORS_MARKER)
            self._wait_for_receiver(step_dir / FORMATS_MARKER)
            answer = (step_dir / FORMATS_MARKER).read_bytes()
        wait_for_master(f"weight_formats/{step_dir.name}", self.timeout)
        formats = json.loads(broadcast_bytes(answer))
        counts = Counter(kept or "their own dtype" for name in tensors for kept in formats.get(name, [""]))
        self.logger.info(f"Sending {' and '.join(f'{count} tensors in {kept}' for kept, count in counts.items())}")
        return formats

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
