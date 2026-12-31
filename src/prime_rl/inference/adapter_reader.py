"""Reads LoRA adapters from the trainer's host memory (``prime_rl.utils.adapter_weights``). Knows nothing about the
engine that loads them."""

from concurrent.futures import Future, ThreadPoolExecutor

import torch

from prime_rl.inference.sparse_weights.reader import HostBuffer, TrainerMemory
from prime_rl.utils.adapter_weights import ADAPTER_BUFFER, unpack_adapter


class AdapterReader:
    def __init__(self, device: int):
        self.device = device
        self.adapter: tuple[dict[str, torch.Tensor], dict] | None = None
        """The tensors and the PEFT config of the newest adapter that was read."""
        self._memory: TrainerMemory | None = None
        self._buffer: HostBuffer | None = None
        self._thread = ThreadPoolExecutor(1)
        self._pull: Future

    def start_pull(self, server_url: str, version_uid: str) -> None:
        """Read the adapter of a version, in a thread next to the engine."""
        self._pull = self._thread.submit(self.pull, server_url, version_uid)

    def pull_done(self) -> bool:
        """Whether the read has ended. Raises what it raised."""
        if self._pull.done():
            self._pull.result()
        return self._pull.done()

    def pull(self, server_url: str, version_uid: str) -> None:
        if self._memory is not None and not self._memory.is_from_trainer_of(server_url, version_uid):
            self._memory.close()
            self._memory = self._buffer = None
        if self._memory is None:
            self._memory = TrainerMemory(server_url, self.device, version_uid)
        with self._memory.buffers(version_uid) as buffers:
            remote = buffers[ADAPTER_BUFFER]
            self._buffer = self._memory.larger(self._buffer, remote.num_bytes, headroom=False)
            memory = self._buffer.memory[: remote.num_bytes]
            self._memory.read([(remote.agent, remote.device, remote.address, memory)])
        self.adapter = unpack_adapter(memory)
