"""The consumer side of weight updates through ModelExpress's public clients."""

import asyncio
import atexit
import contextlib

import httpx
from modelexpress_rl import ModelExpressControlClient, WeightVersionState

from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    INSTALLED_MARKER,
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    VERSION_MARKER,
    MarkerPoll,
    modelexpress_host,
)
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.utils.pathing import marker_exists
from prime_rl.utils.process import wait_for_port


class ModelExpressWeightReceiver(WeightReceiver):
    async def initialize(self) -> None:
        host = modelexpress_host(self.config)
        await asyncio.to_thread(wait_for_port, host, self.config.port)
        self._server_url = f"{host}:{self.config.port}"
        self._control = ModelExpressControlClient.connect(server_url=self._server_url)
        atexit.register(self._control.close)
        if self.config.sparse:
            # Every update tells the engines where the server is
            return
        await self.admin_plane.initialize_modelexpress(
            host,
            self.config.port,
            self.config.timeout,
            self.config.staging_buffer_bytes,
            self.config.staging_buffers_count,
        )

    async def receive(self, step: int) -> None:
        step_dir = self.step_dir(step)
        installed = None
        poll = MarkerPoll()
        # A trainer restarted mid-broadcast offers the version again under a new id: serve every offer. Only a trainer
        # that outlived the transfer finishes it, so weights read from a dying one never count as installed. A sparse
        # version is finished once it can be read, and its checksums say whether the weights are right.
        while True:
            is_finished = marker_exists(step_dir / FINISHED_MARKER)
            uid = self._announced(step)
            if is_finished and (installed is not None or uid is None or not self.config.sparse):
                break
            if uid is not None and uid != installed and await self._is_ready(uid):
                self._version_uid = uid
                await self._install(step)
                installed = uid
                with contextlib.suppress(FileNotFoundError):
                    pending = (step_dir / INSTALLED_MARKER).with_suffix(".pending")
                    pending.write_text(uid)
                    pending.replace(step_dir / INSTALLED_MARKER)
                poll.restart()
            await poll.sleep()
        if installed is None:
            raise RuntimeError(
                f"The broadcast of v{step} finished without this receiver: {step_dir} is from another run"
            )

    async def _install(self, step: int, engines: list[int] | None = None) -> None:
        if self.config.sparse:
            try:
                await self.admin_plane.update_sparse_weights(
                    server_url=self._server_url, version_uid=self._version_uid, step=step, engines=engines
                )
            except httpx.HTTPError as error:
                if engines is None:
                    raise
                # The trainer does not wait for engines that restarted, so it may have replaced the version. They stay
                # behind until a next try or the next update, and one that has the wrong weights stays paused.
                self.logger.warning(f"Inference engines {engines} did not get policy v{step}: {error!r}")
            return
        if engines is not None and self.config.staging_mode == "IN_PLACE":
            raise RuntimeError(
                f"Inference engines {engines} restarted, and weight_broadcast.staging_mode = 'IN_PLACE' keeps no copy "
                "of the weights for them; use COPY_TO_HOST to let engines restart during a run"
            )
        await self.admin_plane.update_modelexpress_weights(version_uid=self._version_uid, step=step, engines=engines)

    def _announced(self, step: int) -> str | None:
        """The id of the version that the trainer currently offers as v{step}, acknowledging the offer first."""
        step_dir = self.step_dir(step)
        # The trainer resets the directory for a new offer; the next pass sees it.
        with contextlib.suppress(FileNotFoundError):
            if not marker_exists(step_dir / SENDER_READY_MARKER):
                return None
            if not marker_exists(step_dir / RECEIVER_READY_MARKER):
                self._ack(step)
            return (step_dir / VERSION_MARKER).read_text()
        return None

    async def _is_ready(self, uid: str) -> bool:
        """Whether every trainer rank has published its shards of the version."""
        version = await asyncio.to_thread(self._control.get_weight_version, uid)
        if version.state is WeightVersionState.RELEASING:
            raise RuntimeError(f"Weight version {uid} was retired before installation")
        return version.state is WeightVersionState.READY
