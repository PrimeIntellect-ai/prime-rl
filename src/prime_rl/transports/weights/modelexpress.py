"""FSDP weight updates through ModelExpress's public clients."""

import asyncio
import atexit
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
from torch.distributed.tensor import DTensor

from prime_rl.configs.shared import ModelExpressWeightBroadcastConfig
from prime_rl.transports.weights.base import OfferSuperseded, WeightReceiver, WeightSender

VERSION_MARKER = ".mx_version"
INSTALLED_MARKER = ".installed"


class ModelExpressWeightSender(WeightSender):
    def __init__(self, output_dir: Path, config: ModelExpressWeightBroadcastConfig, *, model_name: str):
        super().__init__(output_dir, config.timeout)
        self.config = config
        self.model_name = model_name
        self._trainer: ModelExpressTrainerClient | None = None
        self._control: ModelExpressControlClient | None = None
        self._mesh_id: str | None = None
        self._bound: dict[str, torch.Tensor] = {}

    def _initialize(self, model: nn.Module) -> None:
        tensors = model.state_dict()
        keep_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", None)
        overrides = {name: torch.float32 for name in tensors if keep_fp32 is not None and keep_fp32(name)}
        # ModelExpress moves floating-point tensors only. Integer tensors (e.g. DeepSeek V4's hash
        # routing table) go as fp32 copies, exact below 2**24, and inference casts them back.
        for name, tensor in tensors.items():
            if not tensor.is_floating_point():
                local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
                if local.numel() and local.abs().max() >= 2**24:
                    raise ValueError(f"{name} holds integers that float32 cannot carry exactly")
                tensors[name] = tensor.to(torch.float32)
                overrides[name] = torch.float32
        self._trainer = ModelExpressTrainerClient.initialize(
            ModelExpressTrainerConfig(
                engine_context=FSDPTrainerContext(wire_dtype_overrides=overrides),
                model_name=self.model_name,
                device_id=self.world.local_rank,
                server_url=f"{self.config.host}:{self.config.port}",
                staging_mode=TrainerStagingMode[self.config.staging_mode],
                payload_format=WeightPayloadFormat.FULL_TENSOR,
            )
        )
        atexit.register(self._trainer.close)
        self._bound = tensors
        metadata = self._trainer.bind_tensors(tensors)
        gathered_workers = [None] * self.world.world_size
        dist.all_gather_object(gathered_workers, (self._trainer.worker_id, metadata))
        if self.world.is_master:
            workers: dict[str, TrainerTensorsMetadata] = dict(gathered_workers)
            self._control = ModelExpressControlClient.connect(server_url=f"{self.config.host}:{self.config.port}")
            atexit.register(self._control.close)
            mesh = self._control.create_trainer_mesh(
                model_name=self.model_name,
                idempotency_key=uuid.uuid5(uuid.NAMESPACE_URL, repr((self.model_name, sorted(workers)))).hex,
                workers=workers,
            )
            self._mesh_id = mesh.mesh_id
            atexit.register(self._control.delete_trainer_mesh, self._mesh_id)

    @torch.no_grad()
    def _refresh_bound_tensors(self, model: nn.Module) -> None:
        """Copy the current weights into bound tensors that are not views of them. The state dict
        splits a packed parameter (fused QKV, gate-up) that is sharded along its packing dimension
        into copies, so the tensors bound at initialization would keep their first values."""
        start, copied, copied_bytes = time.perf_counter(), 0, 0  # DEBUG (exp/mx-bitexact)
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        for name, tensor in model.state_dict().items():
            bound, current = self._bound[name], tensor
            if isinstance(bound, DTensor):
                bound, current = bound.to_local(), current.to_local()
            if bound.data_ptr() != current.data_ptr():
                bound.copy_(current)
                copied, copied_bytes = copied + 1, copied_bytes + bound.numel() * bound.element_size()
        torch.cuda.synchronize()
        print(
            f"[mx-refresh] rank={dist.get_rank()} copied={copied}/{len(self._bound)} bytes={copied_bytes / 2**30:.3f}GiB "
            f"peak_extra={(torch.cuda.max_memory_allocated() - base) / 2**30:.3f}GiB time={time.perf_counter() - start:.3f}s",
            flush=True,
        )

    @torch.no_grad()
    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self._trainer is None:
            self._initialize(model)
        else:
            self._refresh_bound_tensors(model)
        assert self._trainer is not None
        offered = [None]
        if self.world.is_master:
            assert self._control is not None and self._mesh_id is not None
            version = self._control.create_weight_version(
                model_name=self.model_name,
                idempotency_key=uuid.uuid4().hex,
                payload_format=WeightPayloadFormat.FULL_TENSOR,
                trainer_mesh_id=self._mesh_id,
                version_number=step,
            )
            offered[0] = version.version_id
            marker = step_dir / VERSION_MARKER
            pending = marker.with_suffix(".pending")
            pending.write_text(version.version_id)
            pending.replace(marker)
        dist.broadcast_object_list(offered, src=0)
        version = WeightVersionRef(offered[0])
        self._trainer.publish_version(version=version)

        # Installation acknowledgment is a PrimeRL outcome, not MX retirement.
        installation_failed = [False]
        installation_error = None
        if self.world.is_master:
            try:
                installed = step_dir / INSTALLED_MARKER
                deadline = time.monotonic() + self.timeout
                while not installed.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Inference did not install version {version.version_id} within {self.timeout}s"
                        )
                    time.sleep(0.1)
                if installed.read_text() != version.version_id:
                    raise RuntimeError("Inference acknowledged a different weight version")
            except Exception as exc:
                installation_failed[0] = True
                installation_error = exc
        dist.broadcast_object_list(installation_failed, src=0)
        if installation_failed[0]:
            if installation_error is not None:
                raise installation_error
            raise RuntimeError("Inference weight installation failed on trainer rank zero")
        self._trainer.release_version(version=version)
        dist.barrier()


class ModelExpressWeightReceiver(WeightReceiver):
    async def initialize(self) -> None:
        self._control = ModelExpressControlClient.connect(server_url=f"{self.config.host}:{self.config.port}")
        atexit.register(self._control.close)
        await self._initialize_engines()
        # A restarted engine starts a new ModelExpress client before the next weight update reaches it
        self.admin_plane.on_rejoin = self._initialize_engines

    async def _initialize_engines(self, indices: list[int] | None = None) -> None:
        await self.admin_plane.initialize_modelexpress(
            self.config.host,
            self.config.port,
            self.config.timeout,
            self.config.inference_world_size,
            self.config.staging_buffer_bytes,
            self.config.staging_buffers_count,
            indices=indices,
        )

    async def receive(self, step: int) -> None:
        self._ack(step)
        await self.wait_for_marker(step, VERSION_MARKER, timeout=self.config.timeout)
        uid = (self.step_dir(step) / VERSION_MARKER).read_text()
        deadline = time.monotonic() + self.config.timeout
        while True:
            version = await asyncio.to_thread(self._control.get_weight_version, uid)
            if version.state is WeightVersionState.READY:
                break
            if version.state is WeightVersionState.RELEASING:
                raise RuntimeError(f"Weight version {uid} was retired before installation")
            if self.offer(step) != self.receiving:
                raise OfferSuperseded(f"The trainer offered v{step} again")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Weight version {uid} was not ready within {self.config.timeout}s")
            await asyncio.sleep(0.1)
        await self.admin_plane.update_modelexpress_weights(version_uid=uid, step=step)
        await asyncio.to_thread(self._control.delete_weight_version, uid)
        installed = self.step_dir(step) / INSTALLED_MARKER
        pending = installed.with_suffix(".pending")
        pending.write_text(uid)
        pending.replace(installed)
