"""FSDP weight updates through ModelExpress's public clients."""

import atexit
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
)
from torch import nn

from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
from prime_rl.trainer.lora import policy_state_dict
from prime_rl.transports.weights.base import INSTALLED_MARKER, MARKER_POLL_INTERVAL, VERSION_MARKER, modelexpress_host
from prime_rl.transports.weights.sender.base import WeightSender
from prime_rl.transports.weights.sender.shard_layouts import remember_shard_layouts
from prime_rl.utils.distributed import all_gather_bytes, broadcast_bytes
from prime_rl.utils.nixl import allow_transfers_without_network
from prime_rl.utils.pathing import marker_exists
from prime_rl.utils.process import wait_for_port
from prime_rl.utils.weights import drop_frozen_ngram_tables, get_chunked_conversion_ops


def transfer_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state dict to publish, with LoRA merged in and without frozen n-gram tables. A trainable table must be split
    by a chunked conversion, since the trainer client gathers each tensor whole."""
    state_dict = drop_frozen_ngram_tables(model, policy_state_dict(model))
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
        self._published: WeightVersionRef | None = None

    def _initialize(self, overrides: dict[str, torch.dtype]) -> None:
        host = modelexpress_host(self.config)
        server_url = f"{host}:{self.config.port}"
        os.environ["MX_METADATA_PORT"] = str(self.config.metadata_port)
        os.environ["MX_WORKER_GRPC_PORT"] = str(self.config.manifest_port)
        wait_for_port(host, self.config.port)
        allow_transfers_without_network()
        remember_shard_layouts()
        self._trainer = ModelExpressTrainerClient.initialize(
            ModelExpressTrainerConfig(
                engine_context=FSDPTrainerContext(wire_dtype_overrides=overrides),
                model_name=self.model_name,
                device_id=self.world.local_rank,
                server_url=server_url,
                staging_mode=TrainerStagingMode[self.config.staging_mode],
                payload_format=WeightPayloadFormat.FULL_TENSOR,
                # Also bounds the wait for an engine that died while it read a version: its lease expires after 90 s.
                rpc_timeout_seconds=float(self.timeout),
            )
        )
        atexit.register(self._trainer.close)
        metadata = self._trainer.bind_tensors(self._tensors)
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
        self._retire()
        # The trainer client keeps the dict bound at initialization and re-reads its values on every publish.
        # A state dict entry can be a fresh copy on each call (a packed parameter split across FSDP shards, or a
        # merged LoRA weight), so refresh the values in place instead of publishing the copies from the first
        # broadcast.
        self._tensors.update(transfer_state_dict(model))
        if self._trainer is None:
            keep_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", None)
            overrides = {name: torch.float32 for name in self._tensors if keep_fp32 is not None and keep_fp32(name)}
            self._initialize(overrides)
        self._wait_for_installation(self._offer(step, step_dir), step_dir)
        # A copied version stays up until the next one, for engines that restart meanwhile. The trainer's own storage
        # changes with the next step.
        if self.config.staging_mode == "IN_PLACE":
            self._retire()
        # Drop the state dict until the next broadcast refreshes it. Its copied entries (the packed parameters'
        # splits) would otherwise stay allocated through every training step.
        self._tensors.clear()
        dist.barrier()

    def _offer(self, step: int, step_dir: Path) -> WeightVersionRef:
        """Publish the bound tensors as a new version and tell the receiver its id."""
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
        self._published = version
        return version

    def _wait_for_installation(self, version: WeightVersionRef, step_dir: Path) -> None:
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
                    time.sleep(MARKER_POLL_INTERVAL)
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

    def close(self) -> None:
        super().close()
        self._retire()

    def _retire(self) -> None:
        """Take back the published version. Returns once no engine reads it."""
        version, self._published = self._published, None
        if version is None:
            return
        assert self._trainer is not None
        if self.world.is_master:
            assert self._control is not None
            self._control.delete_weight_version(version.version_id)
        dist.barrier()
        self._trainer.release_version(version=version)
