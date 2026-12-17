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
    FINISHED_MARKER,
    RECEIVER_READY_MARKER,
    SENDER_READY_MARKER,
    WeightReceiver,
    WeightSender,
    resolve_weight_broadcast_host,
)
from prime_rl.utils.distributed import all_gather_bytes, broadcast_bytes
from prime_rl.utils.pathing import get_all_ckpt_steps, marker_exists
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
    """Publishes each policy version to ModelExpress. Push: the orchestrator installs it on every engine, and the
    trainer waits for that before freeing it. Pull (``weight_broadcast.pull``): the engines install it on their own
    (``prime_rl.inference.vllm.weight_pull``), and the trainer waits for no engine.

    The trainer holds one version: each rank publishes from one host copy, refilled on every publish. Under pull a
    version therefore stays available until the next publish, which first retires it: no new reader can lease it,
    and the reads already in flight finish."""

    def __init__(self, output_dir: Path, config: ModelExpressWeightBroadcastConfig, *, model_name: str):
        super().__init__(output_dir, config.timeout)
        self.config = config
        self.model_name = model_name
        self.acknowledged = not config.pull
        self._trainer: ModelExpressTrainerClient | None = None
        self._control: ModelExpressControlClient | None = None
        self._mesh_id: str | None = None
        self._tensors: dict[str, torch.Tensor] = {}
        self._published: tuple[int, WeightVersionRef] | None = None
        """The step and version published last under pull, which engines may still read."""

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
            if self.config.pull:
                self._retire_other_meshes()

    def _retire_other_meshes(self) -> None:
        """A previous trainer's versions died with its memory, but stay READY: retire them, so engines that pull do
        not try to install them."""
        assert self._control is not None
        for version in self._control.list_weight_versions(model_name=self.model_name):
            if version.state is WeightVersionState.READY and version.trainer_mesh_id != self._mesh_id:
                self._control.delete_weight_version(version.version_id)
                self.logger.info(
                    f"Retired version {version.version_number} ({version.version_id}) of a previous trainer"
                )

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
        if self.config.pull:
            self._publish_for_pull(step, step_dir)
            return
        version = self._publish(step, step_dir)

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

    def before_weights_change(self) -> None:
        """With ``IN_PLACE`` staging, engines read the version straight from the live weights, so it must not be
        readable once the optimizer step starts changing them: retire it, waiting only for reads still in flight.
        Engines that have not started reading it take the next version."""
        if self.config.pull and self.config.staging_mode == "IN_PLACE" and self._published is not None:
            self._retire(self._published[1])
            self._published = None

    def _publish_for_pull(self, step: int, step_dir: Path) -> None:
        """Retire the version published last, waiting only for reads of it still in flight, then publish v{step}
        from the host copy it frees. No engine install is awaited."""
        start = time.perf_counter()
        if self._published is not None:
            self._retire(self._published[1])
        retired = time.perf_counter()
        self._published = (step, self._publish(step, step_dir))
        self._tensors.clear()
        dist.barrier()
        self.logger.debug(
            f"Published v{step} for engines to pull in {time.perf_counter() - start:.2f}s "
            f"(retiring the previous version took {retired - start:.2f}s)"
        )

    def _retire(self, version: WeightVersionRef) -> None:
        """Stop new reads of ``version`` and wait until no engine reads it, so its host copy can be refilled."""
        assert self._trainer is not None
        if self.world.is_master:
            assert self._control is not None
            # RELEASING accepts no new lease; engines holding one renew it until their read is done.
            self._control.delete_weight_version(version.version_id)
        dist.barrier()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                # Retries while a lease is held, for the client's RPC timeout, then raises
                self._trainer.release_version(version=version)
                return
            except Exception as error:
                if time.monotonic() >= deadline:
                    raise
                self.logger.warning(f"An engine may still read version {version.version_id}; waiting: {error}")

    def close(self) -> None:
        """Keep the last version available until the engines serve it (the consumer marks it installed), then
        retire it. A trainer that exited right after its last publish would leave it unreadable."""
        if not self.config.pull or self._published is None:
            return
        step, version = self._published
        installed = self.step_dir(step) / INSTALLED_MARKER
        served = True
        if self.world.is_master:
            deadline = time.monotonic() + self.timeout
            while not marker_exists(installed) and time.monotonic() < deadline:
                time.sleep(0.5)
            served = marker_exists(installed)
            if not served:
                self.logger.warning(f"The engines did not report v{step} as served within {self.timeout}s")
        broadcast_bytes(bytes([served]) if self.world.is_master else None)
        self._retire(version)
        self._published = None

    def _publish(self, step: int, step_dir: Path) -> WeightVersionRef:
        """Create v{step} on the master, write its id to the step dir, and publish every rank's shard of it."""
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
        return version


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
            **({"staging_host_bytes": self.config.staging_host_bytes} if self.config.staging_host_bytes else {}),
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


class ModelExpressPullWeightReceiver(WeightReceiver):
    """The consumer side of ``weight_broadcast.pull``: the engines watch ModelExpress and move themselves onto each
    version (``prime_rl.inference.vllm.weight_pull``), so receiving a version only waits until every engine serves
    it or a newer one, and marks it installed. Nothing is initialized, paused or pushed from here."""

    engines_pull = True
    poll_interval = 0.1
    _pullers: asyncio.Task | None = None
    """Dynamo workers run no prime-rl server: their pullers run here (``DynamoAdminPlane.run_pullers``)."""

    async def initialize(self) -> None:
        from prime_rl.inference.dynamo import DynamoAdminPlane

        if not isinstance(self.admin_plane, DynamoAdminPlane):
            return
        from prime_rl.inference.vllm.weight_pull import PullConfig

        config = PullConfig(
            host=resolve_weight_broadcast_host(self.config.host),
            port=self.config.port,
            model_name=self.config.model_name or self.model_name,
            staging_buffer_bytes=self.config.staging_buffer_bytes,
            staging_buffers_count=self.config.staging_buffers_count,
            staging_host_bytes=self.config.staging_host_bytes,
            timeout=self.config.timeout,
        )
        self._pullers = asyncio.create_task(self.admin_plane.run_pullers(config), name="dynamo-weight-pullers")

    def serves(self, version: int | None, step: int) -> bool:
        """Whether an engine serving ``version`` serves v{step} or a newer version of this trainer. A trainer that
        restarted from a checkpoint drops the broadcasts beyond it, so a newer version without its broadcast is from
        before the restart, and the engine has yet to move back."""
        if version is None or version < step:
            return False
        return version == step or marker_exists(self.step_dir(version) / FINISHED_MARKER)

    async def sync_startup(self, step: int, timeout: float) -> None:
        """Rendezvous with the trainer's startup broadcast of v{step}. The trainer does not wait for a consumer of
        it, so a consumer that starts late, such as SFT's online evals, may find a newer version published, and
        broadcast cleaning may have dropped v{step}: any version from v{step} on will do."""

        async def published() -> None:
            while not any(
                candidate >= step and self.is_published(candidate)
                for candidate in get_all_ckpt_steps(self.broadcast_dir)
            ):
                await asyncio.sleep(self.poll_interval)

        await asyncio.wait_for(published(), timeout=timeout)
        await self.receive(step)

    async def receive(self, step: int) -> None:
        start = last_log = time.monotonic()
        while True:
            if self._pullers is not None and self._pullers.done():
                # A puller that failed for good fails the run
                self._pullers.result()
            served = await self.admin_plane.served_versions()
            if served and all(self.serves(version, step) for version in served):
                break
            now = time.monotonic()
            if now - start > self.config.timeout:
                raise TimeoutError(f"The engines did not pull policy v{step} within {self.config.timeout}s: {served}")
            if now - last_log > 60:
                self.logger.warning(f"Still waiting for the engines to pull policy v{step}; they serve {served}")
                last_log = now
            await asyncio.sleep(self.poll_interval)
        self.mark_installed(step)

    def mark_installed(self, step: int) -> None:
        """The trainer keeps its last version available until it is marked installed (``close``). Broadcast cleaning
        may have dropped the step's dir, which leaves nothing to mark."""
        step_dir = self.step_dir(step)
        installed = step_dir / INSTALLED_MARKER
        version_marker = step_dir / VERSION_MARKER
        pending = installed.with_suffix(".pending")
        try:
            pending.write_text(version_marker.read_text() if version_marker.exists() else "")
            pending.replace(installed)
        except FileNotFoundError:
            # The trainer publishes without waiting, so its cleaning may remove the dir at any moment
            return

    hold_s = 120.0
    """How long a hold lasts unless renewed: engines leave a held version on their own once its holder is gone."""

    async def hold(self, step: int) -> bool:
        """Hold every engine on v{step} (online evals): True once they all serve it and none can switch until
        ``release``, False when they serve a newer version of this trainer, which superseded v{step} before it could
        be held. Waits up to ``timeout`` for the engines to install v{step}."""
        start = time.monotonic()
        while True:
            served = await self.admin_plane.hold_weights(self.hold_s)
            if {version for version, _ in served} == {step} and len({uid for _, uid in served} - {None}) == 1:
                return True
            await self.admin_plane.release_weights()
            if all(version is not None and version > step and self.serves(version, step) for version, _ in served):
                return False
            if time.monotonic() - start > self.config.timeout:
                raise TimeoutError(f"The engines did not pull policy v{step} within {self.config.timeout}s: {served}")
            await asyncio.sleep(self.poll_interval)

    async def renew(self, step: int) -> None:
        """Keep the hold on v{step} until cancelled."""
        while True:
            await asyncio.sleep(self.hold_s / 4)
            served = await self.admin_plane.hold_weights(self.hold_s)
            if {version for version, _ in served} != {step}:
                self.logger.error(f"Held engines left policy v{step}: they serve {served}")

    async def release(self) -> None:
        await self.admin_plane.release_weights()
