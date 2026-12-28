from prime_rl.configs.blocks.weight_broadcast import NCCLWeightBroadcastConfig
from prime_rl.transports.weights.base import trainer_host
from prime_rl.transports.weights.receiver.base import WeightReceiver


class NCCLWeightReceiver(WeightReceiver):
    """Joins the trainer's NCCL collective. The receiver pauses the engines,
    acknowledges, and sends them into the receive RPC — only then does the
    trainer enter the collective, so the handshake can never race a stale
    marker."""

    config: NCCLWeightBroadcastConfig

    async def initialize(self) -> None:
        await self.admin_plane.initialize_nccl(
            host=trainer_host(),
            port=self.config.port,
            timeout=self.config.timeout,
            inference_world_size=self.config.inference_world_size,
        )

    async def receive(self, step: int) -> None:
        await self.admin_plane.update_weights(
            self.step_dir(step),
            transport="nccl",
            step=step,
            on_paused=lambda: self._ack(step),
        )
