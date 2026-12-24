import asyncio
import contextlib

from prime_rl.orchestrator.clients import load_lora_adapter
from prime_rl.transports.weights.base import FINISHED_MARKER, RECEIVER_READY_MARKER, SENDER_READY_MARKER
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.utils.pathing import marker_exists


class FileSystemWeightReceiver(WeightReceiver):
    """Loads broadcasts from the shared filesystem. The acknowledgement lets
    the trainer start writing; the engines are only touched once the weights
    are fully on disk. An adapter broadcast (PEFT dir) is hot-swapped under
    live traffic — an in-place adapter reload is a vLLM-native op that needs
    no engine pause; a full checkpoint pauses the engines for the load."""

    async def receive(self, step: int) -> None:
        weights_dir = self.step_dir(step)
        # A trainer restarted mid-broadcast offers the version again: acknowledge every offer.
        while not marker_exists(weights_dir / FINISHED_MARKER):
            offered = marker_exists(weights_dir / SENDER_READY_MARKER)
            if offered and not marker_exists(weights_dir / RECEIVER_READY_MARKER):
                # The trainer resets the directory for a new offer; the next pass acknowledges it.
                with contextlib.suppress(FileNotFoundError):
                    self._ack(step)
            await asyncio.sleep(0.1)
        if (weights_dir / "adapter_config.json").exists():
            await load_lora_adapter(self.admin_plane, self.model_name, weights_dir, step)
        else:
            await self.admin_plane.update_weights(weights_dir, transport="filesystem", step=step)
