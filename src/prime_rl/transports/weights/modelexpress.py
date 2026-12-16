"""FSDP weight updates through ModelExpress's public clients."""

import asyncio
import atexit
import contextlib
import json
import os
import time
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from modelexpress_rl import (
    FSDPTrainerContext,
    ModelExpressControlClient,
    ModelExpressTrainerClient,
    ModelExpressTrainerConfig,
    TrainerStagingMode,
    TrainerTensorsMetadata,
    WeightPayloadFormat,
    WeightVersionRef,
    WeightVersionState,
)
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.trainer.lora import policy_state_dict
from prime_rl.transports.weights.base import (
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    WeightReceiver,
    WeightSender,
    resolve_weight_broadcast_host,
)
from prime_rl.utils.distributed import all_gather_bytes, broadcast_bytes
from prime_rl.utils.pathing import marker_exists
from prime_rl.utils.process import wait_for_port
from prime_rl.utils.weights import get_chunked_conversion_ops

VERSION_MARKER = ".mx_version"
INSTALLED_MARKER = ".installed"


def transfer_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state dict to publish, with LoRA merged in. A trainable n-gram table must be split by a chunked
    conversion, since the trainer client gathers each tensor whole. Frozen tables are rejected at config validation."""
    state_dict = policy_state_dict(model)
    get_chunked_conversion_ops(model, state_dict)
    return state_dict


class ModelExpressWeightSender(WeightSender):
    def __init__(self, output_dir: Path, config: ModelExpressWeightBroadcastConfig, *, model_name: str):
        super().__init__(output_dir, config.timeout)
        self.config = config
        self.model_name = model_name
        self._trainer: ModelExpressTrainerClient | None = None
        self._control: ModelExpressControlClient | None = None
        self._mesh_id: str | None = None
        self._tensors: dict[str, torch.Tensor] = {}

    def _initialize(self, model: nn.Module) -> None:
        tensors = self._tensors
        tensors.update(transfer_state_dict(model))
        keep_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", None)
        overrides = {name: torch.float32 for name in tensors if keep_fp32 is not None and keep_fp32(name)}
        host = resolve_weight_broadcast_host(self.config.host)
        server_url = f"{host}:{self.config.port}"
        os.environ["MX_METADATA_PORT"] = str(self.config.metadata_port)
        wait_for_port(host, self.config.port)
        self._trainer = ModelExpressTrainerClient.initialize(
            ModelExpressTrainerConfig(
                engine_context=FSDPTrainerContext(wire_dtype_overrides=overrides),
                model_name=self.model_name,
                device_id=self.world.local_rank,
                server_url=server_url,
                staging_mode=TrainerStagingMode[self.config.staging_mode],
                payload_format=WeightPayloadFormat.FULL_TENSOR,
            )
        )
        atexit.register(self._trainer.close)
        metadata = self._trainer.bind_tensors(tensors)
        local_worker = json.dumps(
            [self._trainer.worker_id, metadata.logical_shard_id, metadata.metadata_endpoint],
            separators=(",", ":"),
        ).encode()
        gathered_workers = []
        for payload in all_gather_bytes(local_worker):
            worker_id, logical_shard_id, metadata_endpoint = json.loads(payload)
            gathered_workers.append(
                (
                    worker_id,
                    TrainerTensorsMetadata(
                        logical_shard_id=logical_shard_id,
                        metadata_endpoint=metadata_endpoint,
                    ),
                )
            )
        if self.world.is_master:
            workers: dict[str, TrainerTensorsMetadata] = dict(gathered_workers)
            self._control = ModelExpressControlClient.connect(server_url=server_url)
            atexit.register(self._control.close)
            mesh = self._control.create_trainer_mesh(
                model_name=self.model_name,
                idempotency_key=uuid.uuid5(uuid.NAMESPACE_URL, repr((self.model_name, sorted(workers)))).hex,
                workers=workers,
            )
            self._mesh_id = mesh.mesh_id
            atexit.register(self._control.delete_trainer_mesh, self._mesh_id)

    @torch.no_grad()
    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self._trainer is None:
            self._initialize(model)
        else:
            # The trainer client keeps the dict bound at initialization and re-reads its values on every publish.
            # A state dict entry can be a fresh copy on each call (a packed parameter split across FSDP shards, or a
            # merged LoRA weight), so refresh the values in place instead of publishing the copies from the first
            # broadcast.
            self._tensors.update(transfer_state_dict(model))
        assert self._trainer is not None
        offered = None
        if self.world.is_master:
            assert self._control is not None and self._mesh_id is not None
            version = self._control.create_weight_version(
                model_name=self.model_name,
                idempotency_key=uuid.uuid4().hex,
                payload_format=WeightPayloadFormat.FULL_TENSOR,
                trainer_mesh_id=self._mesh_id,
                version_number=step,
            )
            offered = version.version_id
            marker = step_dir / VERSION_MARKER
            pending = marker.with_suffix(".pending")
            pending.write_text(version.version_id)
            pending.replace(marker)
        offered = broadcast_bytes(offered.encode() if offered is not None else None).decode()
        version = WeightVersionRef(offered)
        self._trainer.publish_version(version=version)

        # Installation acknowledgment is a PrimeRL outcome, not MX retirement.
        installation_failed = False
        installation_error = None
        if self.world.is_master:
            try:
                installed = step_dir / INSTALLED_MARKER
                deadline = time.monotonic() + self.timeout
                while not marker_exists(installed):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Inference did not install version {version.version_id} within {self.timeout}s"
                        )
                    time.sleep(0.1)
                if installed.read_text() != version.version_id:
                    raise RuntimeError("Inference acknowledged a different weight version")
            except Exception as exc:
                installation_failed = True
                installation_error = exc
        installation_failed = broadcast_bytes(bytes([installation_failed]) if self.world.is_master else None) == b"\x01"
        if installation_failed:
            if installation_error is not None:
                raise installation_error
            raise RuntimeError("Inference weight installation failed on trainer rank zero")
        self._trainer.release_version(version=version)
        # Drop the state dict until the next broadcast refreshes it. Its copied entries (the packed parameters'
        # splits) would otherwise stay allocated through every training step.
        self._tensors.clear()
        dist.barrier()


class ModelExpressWeightReceiver(WeightReceiver):
    async def initialize(self) -> None:
        host = resolve_weight_broadcast_host(self.config.host)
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
        step_dir = self.step_dir(step)
        deadline = time.monotonic() + self.config.timeout
        while True:
            uid = await self._offered_version(step, deadline)
            try:
                await self._wait_ready(step_dir, uid, deadline)
                await self.admin_plane.update_modelexpress_weights(version_uid=uid, step=step)
                break
            except _Reoffered:
                continue
            except Exception as exc:
                if not self.retain:
                    raise
                # A trainer that died mid-broadcast took its MX source with it. Its replacement resets the step
                # directory and offers the version again; inference stays paused until that one is installed.
                self.logger.warning(
                    f"Installing policy v{step} (MX version {uid}) failed: {exc!r}. "
                    "Waiting for the restarted trainer to offer it again"
                )
                deadline = time.monotonic() + self.config.timeout
                await self._wait_for_reoffer(step_dir, uid, deadline)
        await asyncio.to_thread(self._control.delete_weight_version, uid)
        installed = step_dir / INSTALLED_MARKER
        pending = installed.with_suffix(".pending")
        pending.write_text(uid)
        pending.replace(installed)

    async def _offered_version(self, step: int, deadline: float) -> str:
        """Acknowledge every offer of the step and return the MX version of the newest one. A trainer restarted
        mid-broadcast resets the directory and offers the version again, which needs another acknowledgement."""
        step_dir = self.step_dir(step)
        marker = step_dir / VERSION_MARKER
        while True:
            if marker_exists(step_dir / SENDER_READY_MARKER) and not marker_exists(step_dir / RECEIVER_READY_MARKER):
                with contextlib.suppress(FileNotFoundError):
                    self._ack(step)
            with contextlib.suppress(FileNotFoundError):
                return marker.read_text()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No weight version was offered at {step_dir} within {self.config.timeout}s")
            await asyncio.sleep(0.01)

    async def _wait_ready(self, step_dir: Path, uid: str, deadline: float) -> None:
        while True:
            version = await asyncio.to_thread(self._control.get_weight_version, uid)
            if version.state is WeightVersionState.READY:
                return
            if self.retain and self._reoffered(step_dir, uid):
                raise _Reoffered
            if version.state is WeightVersionState.RELEASING:
                raise RuntimeError(f"Weight version {uid} was retired before installation")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Weight version {uid} was not ready within {self.config.timeout}s")
            await asyncio.sleep(0.1)

    async def _wait_for_reoffer(self, step_dir: Path, uid: str, deadline: float) -> None:
        while not self._reoffered(step_dir, uid):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"The trainer did not offer {step_dir.name} again within {self.config.timeout}s")
            await asyncio.sleep(0.1)

    @staticmethod
    def _reoffered(step_dir: Path, uid: str) -> bool:
        """Whether the step's offer was replaced: the trainer resets the directory for every offer."""
        try:
            return (step_dir / VERSION_MARKER).read_text() != uid
        except FileNotFoundError:
            return True


class _Reoffered(Exception):
    """The version being installed was offered again by a restarted trainer."""
