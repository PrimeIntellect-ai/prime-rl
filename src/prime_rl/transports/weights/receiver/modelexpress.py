"""The consumer side of weight updates through ModelExpress's public clients."""

import asyncio
import atexit
import contextlib
import json
from pathlib import Path

import httpx
from modelexpress_rl import ModelExpressControlClient, WeightVersionState

from prime_rl.transports.weights.base import (
    FINISHED_MARKER,
    FORMATS_MARKER,
    INSTALLED_MARKER,
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    TENSORS_MARKER,
    VERSION_MARKER,
    MarkerPoll,
    modelexpress_host,
)
from prime_rl.transports.weights.receiver.base import WeightReceiver
from prime_rl.utils.pathing import marker_exists
from prime_rl.utils.process import wait_for_port
from prime_rl.utils.wiring import LOCALHOST, local_ip


class ModelExpressWeightReceiver(WeightReceiver):
    @property
    def _stays_readable(self) -> bool:
        """Whether the trainer goes on while the engines read a version, and keeps it until it has a new one."""
        return self.config.sparse or self.config.adapter_only

    async def initialize(self) -> None:
        host = modelexpress_host(self.config)
        await asyncio.to_thread(wait_for_port, host, self.config.port)
        self._control = ModelExpressControlClient.connect(server_url=f"{host}:{self.config.port}")
        atexit.register(self._control.close)
        # The engines connect to the server too, also ones on another machine
        host = local_ip() if host == LOCALHOST else host
        self._server_url = f"{host}:{self.config.port}"
        if self._stays_readable:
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
        # that outlived the transfer finishes it, so weights read from a dying one never count as installed. A version
        # that stays readable is finished once it can be read, and its checksums say whether the weights are right.
        while True:
            is_finished = marker_exists(step_dir / FINISHED_MARKER)
            uid = self._announced(step)
            if uid is None and self.config.sparse:
                await self._tell_formats(step_dir)
            if is_finished and (installed is not None or uid is None or not self._stays_readable):
                break
            if uid is not None and uid != installed and await self._is_ready(uid):
                self._version_uid = uid
                await self._install(step)
                installed = uid
                self._reply(step_dir / INSTALLED_MARKER, uid)
                poll.restart()
            await poll.sleep()
        if installed is None:
            raise RuntimeError(
                f"The broadcast of v{step} finished without this receiver: {step_dir} is from another run"
            )

    async def rejoin(self, step: int) -> None:
        """Move the engines that do not serve v{step}, such as restarted ones, onto it."""
        if self.config.adapter_only:
            # Loading an adapter does not resume an engine, so these do not start paused, and do not restart
            return
        engines = await self.admin_plane.engines_behind(step)
        if not engines:
            return
        if self.config.staging_mode == "IN_PLACE" and not self.config.sparse:
            raise RuntimeError(
                f"Inference engines {engines} restarted, and weight_broadcast.staging_mode = 'IN_PLACE' keeps no copy "
                "of the weights for them; use COPY_TO_HOST to let engines restart during a run"
            )
        self.logger.info(f"Moving inference engines {engines} onto policy v{step}")
        try:
            await self._install(step, engines)
        except httpx.HTTPStatusError:
            # A trainer that does not wait for the engines may have taken the version back for its next one, which
            # every engine gets
            if self.next_version(step) == step:
                raise
            self.logger.warning(f"The trainer replaced v{step} before inference engines {engines} had it")

    async def _install(self, step: int, engines: list[int] | None = None) -> None:
        """Move every engine, or ``engines`` only, onto the version that the trainer offered last."""
        uid = self._version_uid
        if self.config.adapter_only:
            await self.admin_plane.load_lora_adapter(
                self.model_name, server_url=self._server_url, version_uid=uid, step=step
            )
        elif self.config.sparse:
            await self.admin_plane.update_sparse_weights(
                server_url=self._server_url, version_uid=uid, step=step, engines=engines
            )
        else:
            await self.admin_plane.update_modelexpress_weights(version_uid=uid, step=step, engines=engines)

    async def _tell_formats(self, step_dir: Path) -> None:
        """Tell a trainer that asks in which formats the engines keep the checkpoint's tensors."""
        if not marker_exists(step_dir / TENSORS_MARKER) or marker_exists(step_dir / FORMATS_MARKER):
            return
        with contextlib.suppress(FileNotFoundError):
            tensors = json.loads((step_dir / TENSORS_MARKER).read_text())
            self._reply(step_dir / FORMATS_MARKER, json.dumps(await self.admin_plane.weight_formats(tensors)))

    @staticmethod
    def _reply(marker: Path, text: str) -> None:
        """Write a marker at once, unless the trainer has just reset the directory for a new offer."""
        with contextlib.suppress(FileNotFoundError):
            pending = marker.with_suffix(".pending")
            pending.write_text(text)
            pending.replace(marker)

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
