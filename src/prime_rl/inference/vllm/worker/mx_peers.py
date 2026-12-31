"""MX runtime tensor publications independent of trainer shard lifetimes."""

import hashlib
import logging
import os

import grpc
import torch
from modelexpress import envs
from modelexpress.client import MxClient
from modelexpress.engines.vllm.adapter import build_vllm_load_context
from modelexpress.load_strategy.base import drain_tensor_readers, register_tensors, unpublish_metadata
from modelexpress.metadata.publish import publish_metadata_and_ready
from modelexpress.types import ManifestMismatchError
from modelexpress_rl import WeightVersionRef
from modelexpress_rl.inference.methods.runtime_tensor import RuntimeTensorNixlUpdateMethod
from modelexpress_rl.inference.source.generator import GeneratorSourceResolver

logger = logging.getLogger("vllm.prime_rl.modelexpress")


class PeerWeights:
    """Expose only model weights. KV and other engine-local buffers must stay local."""

    def __init__(self, model, config, server_url: str, role: str):
        if envs.MX_P2P_METADATA != "1":
            raise ValueError("Elastic MX requires worker read leases (MX_P2P_METADATA=1)")
        ctx = self.ctx = build_vllm_load_context(config, config.model_config)
        ctx.mx_client.close()
        ctx.mx_client = MxClient(server_url=server_url)
        ctx.mx_server_url = server_url
        ctx.port_offset = int(os.environ.get("PRL_MX_PORT_OFFSET", "0"))
        ctx.tensors = dict(model.named_parameters())
        if not ctx.tensors or any(not t.is_cuda or not t.is_contiguous() for t in ctx.tensors.values()):
            raise ValueError("Peer transfer requires contiguous GPU model weights")
        layout = [(k, tuple(t.shape), str(t.dtype)) for k, t in sorted(ctx.tensors.items())]
        digest = hashlib.sha256(repr(layout).encode()).hexdigest()
        ctx.identity.model_name = f"{ctx.identity.model_name}/{role}/{digest}"
        register_tensors(model, ctx, reuse_discovered=True)
        if ctx.nixl_manager is None:
            raise RuntimeError("MX could not register inference weights")
        self.reader = RuntimeTensorNixlUpdateMethod(
            manager=ctx.nixl_manager,
            device_id=ctx.device_id,
            accelerator=ctx.accelerator_backend.name,
            runtime_tensors=ctx.tensors,
        )
        self.sources = GeneratorSourceResolver(
            p2p_client=ctx.mx_client,
            worker_id=ctx.worker_id,
            worker_rank=ctx.worker_rank,
            build_identity=self.identity,
        )
        self.published = False

    def identity(self, uid: str):
        self.ctx.identity.revision = uid
        return self.ctx.identity

    def withdraw(self):
        if self.published:
            drain_tensor_readers(self.ctx, timeout=envs.MX_TRANSFER_TIMEOUT)
            unpublish_metadata(self.ctx)
            self.published = False

    def publish(self, version: WeightVersionRef):
        ctx = self.ctx
        torch.cuda.synchronize(ctx.device_id)
        publish_metadata_and_ready(
            ctx.mx_client,
            ctx.nixl_manager,
            ctx.tensors,
            ctx.worker_rank,
            ctx.device_id,
            self.identity(version.version_id),
            ctx.worker_id,
            accelerator=ctx.accelerator_backend.name,
            accelerator_backend=ctx.accelerator_backend,
            port_offset=ctx.port_offset,
        )
        self.published = True

    def pull(self, version: WeightVersionRef):
        # The trainer version has been retired. Resolve the runtime publication by exact UID.
        for source in self.sources.candidates(version):
            try:
                prepared = self.reader.prepare(version=version, source=source)
                try:
                    with self.reader.installation_context(prepared):
                        logger.info("MX peer installed %s from %s", version.version_id, source.worker_id)
                    return
                finally:
                    self.reader.release(prepared)
            except (grpc.RpcError, RuntimeError, ManifestMismatchError, TimeoutError):
                if not self.ctx.nixl_manager.is_healthy():
                    logger.exception("Resetting worker after a failed MX peer read")
                    raise SystemExit(1)
                logger.warning("MX donor %s failed, trying another replica", source.worker_id, exc_info=True)
        raise RuntimeError(f"No compatible inference donor for {version.version_id}")

    def close(self):
        self.withdraw()
        self.reader.close()
        self.ctx.nixl_manager.shutdown()
        self.ctx.mx_client.close()
