from collections import deque

import torch
from dion import Muon
from dion.muon import muon_update_batch_async
from dion.opt_utils import AsyncRuntime, AsyncTask, create_param_batches, pad_batch
from torch import Tensor
from torch.distributed.tensor import DTensor

from prime_rl.trainer.optim.cpu_adam import adamw_step as native_cpu_adamw_step
from prime_rl.trainer.optim.cpu_adam import muon_apply_, muon_update_input_
from prime_rl.trainer.utils import empty_pinned


class PinnedStagingRing:
    """A few pinned BF16 buffers that stream the Newton-Schulz inputs to the GPU and the updates back in chunks, so
    the step's page-locked memory does not grow with the size of a batch of matrices."""

    def __init__(self, count: int = 4, numel: int = 16 * 1024**2):
        self._buffers = [(empty_pinned((numel,), torch.bfloat16), torch.cuda.Event()) for _ in range(count)]
        self._next = 0
        self.numel = numel

    def __len__(self) -> int:
        return len(self._buffers)

    def acquire(self) -> tuple[Tensor, torch.cuda.Event]:
        """The next buffer, once the copy that used it last has finished."""
        buffer, event = self._buffers[self._next]
        self._next = (self._next + 1) % len(self._buffers)
        event.synchronize()
        return buffer, event


@torch.no_grad()
def step_offloaded_muon(
    optimizer: Muon,
    model_params: dict[int, DTensor],
    gradients: dict[int, Tensor],
    staging: PinnedStagingRing,
    *,
    gradient_scale: float,
    accumulation_scale: float,
    momentum_accumulated: bool,
) -> None:
    """One Muon step on CPU-resident FP32 masters and momenta.

    ``model_params`` maps each master's id to its FSDP2 model parameter, which supplies the global shape and
    placements; ``gradients`` maps the id of every master with a gradient to its unscaled CPU gradient sum, BF16 for
    a Muon matrix. With ``momentum_accumulated``, a Muon matrix's momentum already holds
    ``mu * momentum + accumulation_scale * sum`` (see GradientOffloadManager); when clipping changed the scale to
    ``gradient_scale``, the momentum is corrected by the difference. Otherwise the momentum takes the BF16 sum here.
    The Nesterov input is formed on the CPU, and only it goes to the GPU, in BF16, where dion's batched update gathers
    whole matrices across shards, orthogonalizes and scatters them back; the BF16 update returns to the CPU and is
    applied to the masters with the same arithmetic as dion's step.
    """
    for group in optimizer.param_groups:
        group["step"] += 1
    partitions = {model_params[id(param)]: parts for param, parts in optimizer._matrix_partitions.items()}

    def tasks():
        for group in optimizer.param_groups:
            if group["algorithm"] != "muon":
                continue
            # momentum = decay * momentum + correction * sum, then the Nesterov term takes gradient_scale * sum
            if momentum_accumulated:
                scales = (1.0, gradient_scale - accumulation_scale, gradient_scale)
            else:
                scales = (group["mu"], gradient_scale, gradient_scale)
            for task in _muon_group_tasks(optimizer, group, model_params, gradients, staging, scales, partitions):
                yield AsyncTask(task)

    AsyncRuntime(tasks(), max_concurrent_tasks=3).run()
    for group in optimizer.param_groups:
        if group["algorithm"] == "adamw":
            _step_adamw_group(optimizer, group, gradients, gradient_scale)
        elif group["algorithm"] != "muon":
            raise ValueError(f"Full offload does not support Muon's {group['algorithm']} groups")


def _muon_group_tasks(optimizer, group, model_params, gradients, staging, scales, partitions):
    mesh_info = optimizer._get_group_mesh_info(group)
    master_by_model = {model_params[id(param)]: param for param in group["params"] if id(param) in gradients}
    # Batch by the model parameters' global shapes and placements, so every rank builds the same batches.
    for model_batch in create_param_batches(
        list(master_by_model), batch_size=mesh_info[1], matrix_partitions=partitions
    ):
        masters = [master_by_model[param] for param in model_batch]
        yield _muon_batch(
            optimizer,
            group,
            masters,
            model_batch,
            gradients,
            staging,
            scales,
            partitions.get(model_batch[0]),
            mesh_info,
        )


def _muon_batch(optimizer, group, masters, model_batch, gradients, staging, scales, partitions, mesh_info):
    device_rank, world_size, process_group, _ = mesh_info
    momentum_decay, momentum_correction, gradient_scale = scales
    inputs = []
    for master in masters:
        momentum = optimizer.state[master]["momentum"].view(-1)
        gradient_sum = gradients[id(master)].view(-1)
        update = torch.empty(master.shape, dtype=torch.bfloat16, device="cuda")
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            buffer, event = staging.acquire()
            staged = buffer[: end - start]
            muon_update_input_(
                momentum[start:end],
                gradient_sum[start:end],
                staged,
                mu=group["mu"],
                momentum_decay=momentum_decay,
                momentum_correction=momentum_correction,
                gradient_scale=gradient_scale,
                nesterov=group["nesterov"],
            )
            update.view(-1)[start:end].copy_(staged, non_blocking=True)
            event.record()
        inputs.append(update)

    # With zero momentum and zero weight decay, dion's update of a zero parameter leaves exactly
    # -adjusted_lr * orthogonalize(input), in bf16.
    deltas = [torch.zeros_like(update) for update in inputs]
    X = [DTensor(delta, param._spec, requires_grad=False) for delta, param in zip(deltas, model_batch)]
    shard_dim, is_local = optimizer._get_matrix_shard_dim(model_batch[0], group["flatten"], process_group)
    G = inputs
    if not is_local:
        X, G = pad_batch(X, world_size), pad_batch(G, world_size)
    yield from muon_update_batch_async(
        X=X,
        G=G,
        M=[torch.zeros_like(gradient) for gradient in G],
        lr=torch.tensor(group["lr"]),
        momentum=torch.tensor(0.0),
        weight_decay=torch.tensor(0.0),
        epsilon=torch.tensor(group["epsilon"]),
        nesterov=False,
        flatten=group["flatten"],
        adjust_lr=group["adjust_lr"],
        device_rank=device_rank,
        world_size=world_size,
        shard_dim=shard_dim,
        is_local=is_local,
        process_group=process_group,
        newton_schulz_func=optimizer._newton_schulz_func,
        partitions=partitions,
    )

    # dion computes the decay factor in FP32.
    decay = (1 - torch.tensor(group["lr"]) * torch.tensor(group["weight_decay"])).item()
    # Keep every staging buffer busy: apply the oldest chunk only when its buffer is needed again.
    pending = deque()
    for master, delta in zip(masters, deltas):
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            if len(pending) == len(staging):
                _apply_chunk(*pending.popleft(), decay)
            buffer, event = staging.acquire()
            staged = buffer[: end - start]
            staged.copy_(delta.view(-1)[start:end], non_blocking=True)
            event.record()
            pending.append((master.view(-1)[start:end], staged, event))
    while pending:
        _apply_chunk(*pending.popleft(), decay)


def _apply_chunk(master: Tensor, delta: Tensor, copied: torch.cuda.Event, decay: float) -> None:
    copied.synchronize()
    muon_apply_(master, delta, decay=decay)


def _step_adamw_group(optimizer, group, gradients, gradient_scale):
    params = [param for param in group["params"] if id(param) in gradients]
    if not params:
        return
    states = [optimizer._get_or_initialize_state(param, "adamw") for param in params]
    # dion keeps one step count per group; the kernel increments the per-parameter counts it is given.
    native_cpu_adamw_step(
        params,
        [gradients[id(param)] for param in params],
        [state["momentum"] for state in states],
        [state["variance"] for state in states],
        [torch.full((), group["step"] - 1, dtype=torch.float32) for _ in params],
        lr=group["lr"],
        beta1=group["beta1"],
        beta2=group["beta2"],
        weight_decay=group["weight_decay"],
        eps=group["epsilon"],
        gradient_scale=gradient_scale,
    )
