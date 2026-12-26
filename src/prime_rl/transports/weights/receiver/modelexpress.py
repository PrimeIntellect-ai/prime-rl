"""The consumer side of weight updates through ModelExpress's public clients."""

import asyncio
import atexit
import time

from modelexpress_rl import ModelExpressControlClient, WeightVersionState

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.transports.weights.base import INSTALLED_MARKER, VERSION_MARKER, modelexpress_host
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.utils.pathing import marker_exists
from prime_rl.utils.process import wait_for_port


class ModelExpressWeightReceiver(WeightReceiver):
    config: ModelExpressWeightBroadcastConfig

    async def initialize(self) -> None:
        host = modelexpress_host(self.config)
        await asyncio.to_thread(wait_for_port, host, self.config.port)
        self._control = ModelExpressControlClient.connect(server_url=f"{host}:{self.config.port}")
        atexit.register(self._control.close)
        await self.admin_plane.initialize_modelexpress(
            host,
            self.config.port,
            self.config.timeout,
            self.config.staging_buffer_bytes,
            self.config.staging_buffers_count,
        )

    async def receive(self, step: int) -> None:
        self._ack(step)
        marker = self.step_dir(step) / VERSION_MARKER
        deadline = time.monotonic() + self.config.timeout
        while not marker_exists(marker):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Weight version marker {marker} did not appear within {self.config.timeout}s")
            await asyncio.sleep(0.01)
        uid = marker.read_text()
        deadline = time.monotonic() + self.config.timeout
        while True:
            version = await asyncio.to_thread(self._control.get_weight_version, uid)
            if version.state is WeightVersionState.READY:
                break
            if version.state is WeightVersionState.RELEASING:
                raise RuntimeError(f"Weight version {uid} was retired before installation")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Weight version {uid} was not ready within {self.config.timeout}s")
            await asyncio.sleep(0.1)
        await self.admin_plane.update_modelexpress_weights(version_uid=uid, step=step)
        await asyncio.to_thread(self._control.delete_weight_version, uid)
        installed = self.step_dir(step) / INSTALLED_MARKER
        pending = installed.with_suffix(".pending")
        pending.write_text(uid)
        pending.replace(installed)
