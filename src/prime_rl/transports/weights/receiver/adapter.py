import contextlib

from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    MarkerPoll,
)
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.utils.pathing import marker_exists


class AdapterReceiver(WeightReceiver):
    """Loads LoRA adapters from the run directory. The acknowledgement lets
    the trainer start writing; the engines are only touched once the adapter
    is fully on disk. It is hot-swapped under live traffic: an in-place adapter
    reload is a vLLM-native op that needs no engine pause."""

    async def receive(self, step: int) -> None:
        weights_dir = self.step_dir(step)
        poll = MarkerPoll()
        # A trainer restarted mid-broadcast offers the version again: acknowledge every offer.
        while not marker_exists(weights_dir / FINISHED_MARKER):
            offered = marker_exists(weights_dir / SENDER_READY_MARKER)
            if offered and not marker_exists(weights_dir / RECEIVER_READY_MARKER):
                # The trainer resets the directory for a new offer; the next pass acknowledges it.
                with contextlib.suppress(FileNotFoundError):
                    self._ack(step)
            await poll.sleep()
        await self.admin_plane.load_lora_adapter(self.model_name, weights_dir, step)
