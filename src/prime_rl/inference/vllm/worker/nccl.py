import os
from typing import TYPE_CHECKING, Generator, cast

import torch
from torch.nn import Module
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.logger import init_logger

from prime_rl.inference.vllm.worker.weight_transfer import WeightRPCMixin, load_weights_checkpoint_layerwise
from prime_rl.utils.nccl import (
    create_nccl_communicator,
    decode_tensor_metadata,
    disable_nccl_p2p_if_unavailable,
    iter_tensor_buckets,
)

# This is to get type hints for the Worker class but not actually extend it at runtime as this is required by vLLM worker extension
if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

    Worker = Worker
else:
    Worker = object

logger = init_logger("vllm.inference.vllm.worker_nccl")


def receive_integer(communicator: PyNcclCommunicator) -> int:
    """Receive an integer from the trainer master rank using NCCL communicator."""
    integer_tensor = torch.tensor([10], dtype=torch.long).to(communicator.device)
    communicator.broadcast(integer_tensor, src=0)
    return cast(int, integer_tensor.item())


def receive_state_dict(
    communicator: PyNcclCommunicator, clone_bucket_views: bool = False
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stream tensors in a state dict broadcasted over NCCL.

    With `clone_bucket_views`, each tensor of a multi-tensor bucket is yielded as its own copy rather
    than a view of the bucket. Under expert parallelism the layerwise reload holds what it loads until
    the layer is complete, and a view would pin the whole bucket: a rank's experts would keep every
    bucket of the layer alive, other ranks' experts included. Elsewhere the views are consumed as they
    arrive, and copying would only add a bucket to the peak receive memory.
    """
    size_tensor = torch.tensor([10], dtype=torch.long).to(communicator.device)
    communicator.broadcast(size_tensor, src=0)
    state_tensor = torch.empty(cast(int, size_tensor.item()), dtype=torch.uint8).to(communicator.device)
    communicator.broadcast(state_tensor, src=0)

    metadata = decode_tensor_metadata(bytes(state_tensor.cpu().numpy()))

    # Receive concatenated tensors per dtype and split them back
    for dtype, tensor_info_list in metadata.items():
        for bucket in iter_tensor_buckets(tensor_info_list, dtype):
            # Receive concatenated tensor for this dtype
            total_elements = sum(numel for _, _, numel in bucket)
            concatenated = torch.empty(total_elements, dtype=dtype, device=communicator.device)
            if total_elements:
                communicator.broadcast(concatenated, src=0)

            # Split concatenated tensor back into individual tensors
            offset = 0
            for key, shape, numel in bucket:
                tensor = concatenated[offset : offset + numel].view(shape)
                offset += numel
                if clone_bucket_views and len(bucket) > 1:
                    tensor = tensor.clone()
                try:
                    yield key, tensor
                finally:
                    del tensor

            del concatenated


class NCCLWeightBroadcastReceiver:
    def __init__(
        self,
        host: str,
        port: int,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        timeout: int,
        clone_bucket_views: bool = False,
    ):
        logger.info(f"Initializing NCCL broadcast receiver ({host}:{port}, rank={rank}, world_size={world_size})")
        disable_nccl_p2p_if_unavailable()

        self.communicator = create_nccl_communicator(host, port, rank, world_size, device, timeout)
        self.clone_bucket_views = clone_bucket_views

    @torch.no_grad()
    def receive_state_dict(self):
        """Receives the state dict of a model from the trainer master rank using NCCL communicator."""
        logger.info("Receiving weights from trainer")
        num_state_dict_to_receive = receive_integer(self.communicator)
        logger.info(f"Receiving {num_state_dict_to_receive} layer state dicts")
        for layer_id in range(num_state_dict_to_receive):
            logger.info(f"Receiving state dict {layer_id + 1}/{num_state_dict_to_receive}")
            for key, value in receive_state_dict(self.communicator, self.clone_bucket_views):
                yield key, value


class NCCLWeightUpdateWorker(WeightRPCMixin, Worker):
    """vLLM worker extension for updating weights in-place using NCCL."""

    def init_broadcaster(
        self,
        host: str,
        port: int,
        rank_offset: int,
        inference_world_size: int,
        timeout: int,
        session_id: str = "default",
    ) -> None:
        """Initialize the NCCL broadcast receiver.

        Args:
            rank_offset: Starting GPU offset for this server in the global inference group.
            inference_world_size: Total number of inference GPUs across all servers.
        """
        del session_id
        # Use the worker's device index directly as the local rank.
        # The previous dp_group-based computation broke in vLLM v1 multiprocess
        # DP mode where each worker is a separate process with a singleton
        # DP group (rank_in_group is always 0).
        local_rank = self.device.index
        if os.environ.get("FLASH_KL_SERVE") == "1":
            # Each TP1 engine has a separate endpoint. Its offset already includes the GPU.
            if self.device.index != int(os.environ["FLASH_KL_GPU"]):
                raise RuntimeError("Flash endpoint on unexpected GPU")
            local_rank = 0
        global_rank_inference = rank_offset + local_rank

        logger.info(
            f"Worker [local_rank={local_rank} rank_offset={rank_offset}] "
            f"-> [global_rank={global_rank_inference} inference_world_size={inference_world_size}]"
        )

        self.nccl_broadcast_receiver = NCCLWeightBroadcastReceiver(
            host=host,
            port=port,
            rank=global_rank_inference + 1,  # +1 as the trainer broadcaster is on rank 0
            world_size=inference_world_size + 1,  # +1 as the trainer broadcaster is on rank 0
            device=self.device,
            timeout=timeout,
            clone_bucket_views=self.vllm_config.parallel_config.enable_expert_parallel,
        )

    def liveness_probe(self) -> None:
        """No-op RPC used by the API server liveness endpoint."""
        return None

    def update_weights_from_path(self, weight_dir: str) -> None:
        """Update weights with the nccl communicator."""
        model_runner = self.model_runner
        if hasattr(model_runner.model, "runnable"):
            model = model_runner.model.runnable
        else:
            model = model_runner.model
        assert isinstance(model, Module)

        if os.environ.get("FLASH_KL_SERVE") == "1" and not (
            getattr(model, "_live_parity", False) and model.model.layers[0].ffn._capture is not None
        ):
            raise RuntimeError("Missing Flash parity hooks or route capture")
        state_iter = self.nccl_broadcast_receiver.receive_state_dict()
        load_weights_checkpoint_layerwise(
            model,
            state_iter,
            self.model_runner.model_config,
            self.vllm_config,
        )
