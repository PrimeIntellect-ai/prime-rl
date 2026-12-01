import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from dion import Muon
from dion.muon import adjust_lr_for_shape, muon_orthogonalize_update, partition_row_learning_rates
from dion.opt_utils import create_param_batches, pad_batch
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor

from prime_rl.trainer.optim.cpu_adam import adamw_step as native_cpu_adamw_step
from prime_rl.trainer.optim.cpu_adam import muon_apply_, muon_update_input_
from prime_rl.trainer.optim.cpu_adam import set_num_threads as set_cpu_kernel_threads
from prime_rl.trainer.utils import empty_pinned

# Wall time per phase of the Muon steps since the last read, for the offload pipeline's debug log.
timings: defaultdict[str, float] = defaultdict(float)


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
        start = time.perf_counter()
        event.synchronize()
        timings["muon_staging_wait"] += time.perf_counter() - start
        return buffer, event


@dataclass
class Streams:
    """The CUDA streams of the step's host transfers."""

    h2d: torch.cuda.Stream
    d2h: torch.cuda.Stream


@dataclass(eq=False)
class MuonBatch:
    """One of dion's batches: matrices of one shape and sharding that are orthogonalized together."""

    group: dict
    masters: list[Tensor]
    model_params: list[DTensor]
    partitions: tuple[int, ...] | None
    device_rank: int
    world_size: int
    process_group: ProcessGroup | None
    shard_dim: int | None
    is_local: bool
    # The earliest position of its matrices in the model: backward completes the batch's gradients there.
    ready_at: int = 0
    param_ids: frozenset[int] = field(init=False)

    def __post_init__(self):
        self.param_ids = frozenset(id(param) for param in self.model_params)


def _duplicate_group(group: ProcessGroup | None, cache: dict) -> ProcessGroup | None:
    """A communicator of the same ranks, so that Muon's collectives run alongside FSDP's instead of queueing behind
    them on one communicator."""
    if group is None or dist.get_world_size(group) == 1:
        return group
    if group not in cache:
        # A few CTAs are enough for the step's all-to-alls and leave the GPU to the backward they overlap with.
        options = dist.ProcessGroupNCCL.Options()
        options.config.max_ctas = 8
        cache[group] = dist.new_group(
            dist.get_process_group_ranks(group),
            backend="nccl",
            pg_options=options,
            use_local_synchronization=True,
            group_desc="muon",
        )
    return cache[group]


def build_muon_plan(
    optimizer: Muon, model_params: dict[int, DTensor], group_cache: dict, include: set[int] | None = None
) -> list[MuonBatch]:
    """Every Muon matrix (or those whose master's id is in ``include``) in dion's batches, ordered by when their
    gradients complete in backward (the reverse of the model's parameter order, which ``model_params`` follows),
    and identical on every rank.

    ``model_params`` maps each master's id to its FSDP2 model parameter, which supplies the global shape and
    placements.
    """
    position = {master_id: index for index, master_id in enumerate(model_params)}
    partitions = {model_params[id(param)]: parts for param, parts in optimizer._matrix_partitions.items()}
    keyed = []
    for group_index, group in enumerate(optimizer.param_groups):
        if group["algorithm"] != "muon":
            continue
        device_rank, world_size, process_group, _ = optimizer._get_group_mesh_info(group)
        process_group = _duplicate_group(process_group, group_cache)
        masters = [master for master in group["params"] if include is None or id(master) in include]
        if not masters:
            continue
        masters.sort(key=lambda param: position[id(param)], reverse=True)
        master_by_model = {model_params[id(master)]: master for master in masters}
        model_batches = create_param_batches(list(master_by_model), batch_size=world_size, matrix_partitions=partitions)
        for batch_index, model_batch in enumerate(model_batches):
            shard_dim, is_local = optimizer._get_matrix_shard_dim(model_batch[0], group["flatten"], process_group)
            batch = MuonBatch(
                group=group,
                masters=[master_by_model[param] for param in model_batch],
                model_params=model_batch,
                partitions=partitions.get(model_batch[0]),
                device_rank=device_rank,
                world_size=world_size,
                process_group=process_group,
                shard_dim=shard_dim,
                is_local=is_local,
            )
            batch.ready_at = min(position[id(master)] for master in batch.masters)
            keyed.append((-batch.ready_at, group_index, batch_index, batch))
    keyed.sort(key=lambda item: item[:3])
    return [batch for *_, batch in keyed]


def _orthogonalized_updates(batch: MuonBatch, inputs: list[Tensor], newton_schulz):
    """``-adjusted_lr * orthogonalize(input)`` in BF16 for each local input shard of ``batch``: the update dion's
    ``muon_update_batch_async`` makes to a zero parameter with zero momentum and weight decay, through the same
    communication and arithmetic but without the parameter and momentum buffers. Consumes ``inputs``.
    """
    group, world_size, process_group = batch.group, batch.world_size, batch.process_group
    shard_dim, partitions, shape = batch.shard_dim, batch.partitions, batch.model_params[0].shape
    lr, epsilon = torch.tensor(group["lr"]), torch.tensor(group["epsilon"])
    count = len(inputs)

    def orthogonalize(matrix: Tensor) -> Tensor:
        return muon_orthogonalize_update(
            matrix, partitions=partitions, newton_schulz_func=newton_schulz, flatten=group["flatten"], epsilon=epsilon
        )

    if batch.is_local:
        updates = [u if u.numel() == 0 else orthogonalize(u) for u in inputs]
        inputs.clear()
    elif shard_dim is not None:
        # Like dion: pad the batch with dummy matrices and every shard to one size for NCCL, all-to-all so that each
        # rank orthogonalizes one whole matrix, and back.
        updates = pad_batch(inputs, world_size)
        padded_local_size = (shape[shard_dim] + world_size - 1) // world_size
        local_shard_size = updates[0].size(shard_dim)

        def pad_to_size(tensor: Tensor, size: int) -> Tensor:
            pad_amount = size - tensor.size(shard_dim)
            if pad_amount == 0:
                return tensor
            return torch.nn.functional.pad(tensor, [0, 0] * (tensor.ndim - 1 - shard_dim) + [0, pad_amount])

        padded = [pad_to_size(u, padded_local_size) for u in updates]
        shards = [torch.empty_like(padded[0]) for _ in padded]
        dist.all_to_all(shards, padded, group=process_group, async_op=True).wait()
        del padded
        inputs.clear()
        matrix = torch.cat(shards, dim=shard_dim).narrow(shard_dim, 0, shape[shard_dim])
        del shards
        matrix = pad_to_size(orthogonalize(matrix), padded_local_size * world_size)
        shards = [x.contiguous() for x in torch.tensor_split(matrix, world_size, dim=shard_dim)]
        del matrix
        received = [torch.empty_like(shards[0]) for _ in shards]
        dist.all_to_all(received, shards, group=process_group, async_op=True).wait()
        del shards
        updates = [u.narrow(shard_dim, 0, local_shard_size) for u in received[:count]]
    else:
        # Replicated matrices: each rank orthogonalizes one and all-gathers the others.
        updates = pad_batch(inputs, world_size)
        matrix = orthogonalize(updates[batch.device_rank])
        if process_group is not None and process_group.size() > 1:
            updates = [torch.empty_like(u) for u in updates]
            dist.all_gather(updates, matrix.contiguous(), group=process_group, async_op=True).wait()
        else:
            updates = [matrix]
        inputs.clear()
        updates = updates[:count]

    # Scale as dion's post-orthogonalize update of a zero parameter: X - adjusted_lr * U.
    if partitions is None:
        adjusted_lr = adjust_lr_for_shape(lr, shape, group["adjust_lr"])
        return [u.mul_(adjusted_lr).neg_() for u in updates]
    row_lr = partition_row_learning_rates(partitions, shape[-1], lr, group["adjust_lr"])
    if shard_dim == len(shape) - 2:
        padded_local_size = (shape[shard_dim] + world_size - 1) // world_size
        start = min(batch.device_rank * padded_local_size, row_lr.numel())
        row_lr = row_lr.narrow(0, start, min(padded_local_size, row_lr.numel() - start))
    row_lr = row_lr.unsqueeze(-1).to(updates[0].device)
    return [(u * row_lr).neg_().to(torch.bfloat16) for u in updates]


def _prepare(
    batch: MuonBatch,
    optimizer: Muon,
    gradients: dict[int, Tensor],
    staging: PinnedStagingRing,
    scales: tuple[float, float, float],
    streams: Streams,
    staged: dict[int, Tensor] | None = None,
) -> tuple[list[Tensor], torch.cuda.Event]:
    """Form the batch's BF16 Newton-Schulz inputs on the CPU and queue them to the GPU, except those already there
    in ``staged`` (by model parameter id). Returns the inputs and an event after their copies.

    ``gradients`` maps each master's id to its unscaled gradient sum. ``scales`` are ``(decay, correction, scale)``:
    ``momentum = decay * momentum + correction * sum``, then the input is ``mu * momentum + scale * sum`` with
    Nesterov and ``momentum`` without.
    """
    group = batch.group
    momentum_decay, momentum_correction, gradient_scale = scales
    inputs = []
    for master, param in zip(batch.masters, batch.model_params):
        if staged is not None and id(param) in staged:
            inputs.append(staged.pop(id(param)))
            continue
        momentum = optimizer.state[master]["momentum"].view(-1)
        gradient_sum = gradients[id(master)].view(-1)
        with torch.cuda.stream(streams.h2d):
            update = torch.empty(master.shape, dtype=torch.bfloat16, device="cuda")
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            buffer, event = staging.acquire()
            staged = buffer[: end - start]
            prepare_start = time.perf_counter()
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
            timings["muon_prepare"] += time.perf_counter() - prepare_start
            with torch.cuda.stream(streams.h2d):
                update.view(-1)[start:end].copy_(staged, non_blocking=True)
                event.record()
        inputs.append(update)
    copied = torch.cuda.Event()
    copied.record(streams.h2d)
    return inputs, copied


def _launch(
    batch: MuonBatch, optimizer: Muon, inputs: list[Tensor], copied: torch.cuda.Event, negate: bool = False
) -> tuple[list[Tensor], torch.cuda.Event]:
    """Queue the batch's orthogonalization, collectives included, on the current stream. Returns the BF16 updates
    and an event after them; ``negate`` flips their sign. Every rank must launch the same batches in the same order
    and at the same point of its program, as it does FSDP's collectives."""
    torch.cuda.current_stream().wait_event(copied)
    for update in inputs:
        update.record_stream(torch.cuda.current_stream())
    updates = _orthogonalized_updates(batch, inputs, optimizer._newton_schulz_func)
    if negate:
        torch._foreach_neg_(updates)
    updated = torch.cuda.Event()
    updated.record()
    return updates, updated


def _apply(
    batch: MuonBatch,
    updates: list[Tensor],
    updated: torch.cuda.Event,
    staging: PinnedStagingRing,
    streams: Streams,
    decay: float | None = None,
    upload: bool = True,
):
    """Copy the updates to the CPU, apply them to the masters with dion's arithmetic
    (``master = decay * master + update``, by default with dion's weight decay ``1 - lr * weight_decay``) and upload
    the BF16 model parameters from the staged chunk each update arrived in. Yields after each applied chunk, so
    that the caller can do more urgent work in between."""
    group = batch.group
    if decay is None:
        # dion computes the decay factor in FP32.
        decay = (1 - torch.tensor(group["lr"]) * torch.tensor(group["weight_decay"])).item()
    streams.d2h.wait_event(updated)
    # Keep every staging buffer busy: apply the oldest chunk only when its buffer is needed again.
    pending = deque()
    for master, update, param in zip(batch.masters, updates, batch.model_params):
        local = param.to_local() if upload and param.dtype == torch.bfloat16 else None
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            if len(pending) == len(staging):
                _apply_chunk(*pending.popleft(), decay, streams.h2d)
                yield
            buffer, event = staging.acquire()
            staged = buffer[: end - start]
            with torch.cuda.stream(streams.d2h):
                staged.copy_(update.view(-1)[start:end], non_blocking=True)
                event.record()
            pending.append(
                (master.view(-1)[start:end], staged, event, None if local is None else local.view(-1)[start:end])
            )
    while pending:
        _apply_chunk(*pending.popleft(), decay, streams.h2d)
        yield


def _apply_chunk(
    master: Tensor, staged: Tensor, event: torch.cuda.Event, local: Tensor | None, decay: float, h2d: torch.cuda.Stream
) -> None:
    start = time.perf_counter()
    event.synchronize()
    apply_start = time.perf_counter()
    muon_apply_(master, staged, decay=decay, compute=staged if local is not None else None)
    timings["muon_d2h_wait"] += apply_start - start
    timings["muon_apply"] += time.perf_counter() - apply_start
    if local is not None:
        with torch.cuda.stream(h2d):
            local.copy_(staged, non_blocking=True)
            event.record()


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


@dataclass(eq=False)
class _BatchState:
    batch: MuonBatch
    # Matrices whose gradient the final backward has not offloaded yet
    missing: int = field(init=False)
    # The count of offloaded gradients when the batch's last one was
    complete_at: int | None = None
    prepared: threading.Event = field(default_factory=threading.Event)
    skipped: bool = False
    inputs: list[Tensor] | None = None
    copied: torch.cuda.Event | None = None
    updates: list[Tensor] | None = None
    updated: torch.cuda.Event | None = None


@dataclass(eq=False)
class _HiddenStep:
    """The progress of a step during backward."""

    plan: list[MuonBatch]
    scale: float
    states: list[_BatchState] = field(init=False)
    # Model parameters whose gradient sum is complete
    ready: set[int] = field(default_factory=set)
    # Gradients the final backward offloaded so far
    offloaded: int = 0
    next_launch: int = 0
    applied: int = 0
    launched: deque = field(default_factory=deque)
    workers_done: int = 0
    error: BaseException | None = None

    def __post_init__(self):
        self.states = [_BatchState(batch) for batch in self.plan]
        for state in self.states:
            state.missing = len(state.batch.masters)


class OffloadedMuon:
    """Muon's step on CPU-resident FP32 masters and momenta, batch by batch: the CPU forms the BF16 Newton-Schulz
    inputs (``_prepare``), the GPU orthogonalizes them with dion's collectives and arithmetic (``_launch``), and the
    CPU applies the updates to the masters and uploads the BF16 model parameters (``_apply``).

    During the final backward (``progress`` and ``param_ready`` drive it), one worker thread prepares each batch once
    its gradients are complete and another applies it once its updates are; the backward thread launches the batches in the
    plan's order at fixed points of the backward, ``LAUNCH_LAG`` offloaded gradients after the batch's last one, so
    that their collectives keep the same order relative to FSDP's on every rank. The step assumes that clipping
    leaves the gradients unscaled; ``finish_hidden`` completes it and, when clipping does scale them, replaces every
    hidden update with the clipped one.
    """

    LAUNCH_LAG = 48
    # Launched batches whose updates wait on the GPU to be applied, at most
    MAX_IN_FLIGHT = 2

    def __init__(self, optimizer: Muon, model_params: dict[int, DTensor], num_threads: int, timeout: float):
        self.optimizer = optimizer
        self._timeout = timeout
        self._model_params = model_params
        self._groups: dict = {}
        self.plan = build_muon_plan(optimizer, model_params, self._groups)
        self._batch_index = {id(param): index for index, batch in enumerate(self.plan) for param in batch.model_params}
        # Preparing a batch can interrupt applying another, so each has its own staging buffers.
        self._prepare_staging = PinnedStagingRing()
        self._apply_staging = PinnedStagingRing()
        self._streams = Streams(h2d=torch.cuda.Stream(), d2h=torch.cuda.Stream())
        self._stream = torch.cuda.Stream()
        self._device = torch.cuda.current_device()
        self._num_threads = num_threads
        self._condition = threading.Condition()
        self._hidden: _HiddenStep | None = None
        self._warmed_up = False
        # Newton-Schulz inputs the gradient pipeline formed and copied to the GPU this step, by model parameter id
        self._staged: dict[int, Tensor] = {}
        self._nesterov = {id(param): batch.group["nesterov"] for batch in self.plan for param in batch.model_params}
        _warm_up(self._groups.values())

    def _gradients(self, batch: MuonBatch, gradients: dict[int, Tensor]) -> dict[int, Tensor] | None:
        """The batch's gradient sums, or None if a matrix has none, as dion skips those."""
        if any(id(master) not in gradients for master in batch.masters):
            return None
        return gradients

    def _run(
        self,
        batches: list[MuonBatch],
        gradients: dict[int, Tensor],
        scales_of,
        *,
        negate: bool = False,
        decay: float | None = None,
        upload: bool = True,
    ) -> list[MuonBatch]:
        """Update ``batches`` in order on the current thread, the CPU work of one batch overlapping the GPU work of
        the next. Returns the batches skipped for a matrix without a gradient."""
        skipped, launched = [], deque()
        for batch in batches:
            if self._gradients(batch, gradients) is None:
                skipped.append(batch)
                continue
            inputs, copied = _prepare(
                batch, self.optimizer, gradients, self._prepare_staging, scales_of(batch.group), self._streams
            )
            launched.append((batch, *_launch(batch, self.optimizer, inputs, copied, negate)))
            if len(launched) > 1:
                deque(_apply(*launched.popleft(), self._apply_staging, self._streams, decay, upload), maxlen=0)
        while launched:
            deque(_apply(*launched.popleft(), self._apply_staging, self._streams, decay, upload), maxlen=0)
        return skipped

    def _run_leftovers(self, skipped: list[MuonBatch], gradients: dict[int, Tensor], scales_of) -> None:
        """Batch anew the matrices with a gradient whose batch had a matrix without one."""
        include = {id(master) for batch in skipped for master in batch.masters if id(master) in gradients}
        if include:
            self._run(build_muon_plan(self.optimizer, self._model_params, self._groups, include), gradients, scales_of)

    def step(
        self,
        gradients: dict[int, Tensor],
        *,
        gradient_scale: float,
        accumulation_scale: float,
        momentum_accumulated: bool,
    ) -> None:
        """The whole step after backward. ``gradients`` maps each master's id to its unscaled gradient sum."""
        for group in self.optimizer.param_groups:
            group["step"] += 1

        def scales_of(group):
            if momentum_accumulated:
                return 1.0, gradient_scale - accumulation_scale, gradient_scale
            # The momenta still need this step's decay and gradients.
            return group["mu"], gradient_scale, gradient_scale

        # On the stream of the hidden steps, whose memory pool this warms.
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            skipped = self._run(self.plan, gradients, scales_of)
            self._run_leftovers(skipped, gradients, scales_of)
        torch.cuda.current_stream().wait_stream(self._stream)
        torch.cuda.current_stream().wait_stream(self._streams.h2d)
        self._step_adamw(gradients, gradient_scale)
        # Every kernel of the step is compiled and loaded now: loading one while the backward's collectives are in
        # flight can wait for them, NCCL's included, which never finish if another rank waits for this one.
        self._warmed_up = True

    def active(self) -> bool:
        """Whether the gradient pipeline forms the Newton-Schulz inputs this step (``GradientOffloadManager``)."""
        return self._warmed_up

    def nesterov(self, param_id: int) -> bool:
        return self._nesterov.get(param_id, False)

    def stage(self, param_id: int, update: Tensor) -> torch.cuda.Event:
        """Copy the Newton-Schulz input the gradient pipeline formed in pinned memory to the GPU, for the batch's
        preparation. Returns an event after the copy."""
        with torch.cuda.stream(self._streams.h2d):
            staged = torch.empty(update.shape, dtype=torch.bfloat16, device="cuda")
            staged.copy_(update, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        with self._condition:
            self._staged[param_id] = staged
        return copied

    @property
    def hidden(self) -> bool:
        """Whether this step's updates run during backward."""
        return self._hidden is not None

    def _hidden_step(self, manager) -> "_HiddenStep":
        if self._hidden is None:
            self._hidden = _HiddenStep(self.plan, manager.accumulation_scale)
            for target, name in ((self._prepare_loop, "muon-prepare"), (self._apply_loop, "muon-apply")):
                threading.Thread(
                    target=self._worker, args=(target, self._hidden, manager), name=name, daemon=True
                ).start()
        return self._hidden

    def param_ready(self, param_id: int, manager) -> None:
        """The gradient sum of the model parameter ``param_id`` is complete (called by the gradient pipeline)."""
        if not self._warmed_up:
            return
        with self._condition:
            self._hidden_step(manager).ready.add(param_id)
            self._condition.notify_all()

    def progress(self, param_id: int | None, manager) -> None:
        """The final backward produced the gradient of the model parameter ``param_id``, or ended (None). Called on
        the backward thread in the backward's order, which is the same on every rank: launches the batches whose
        launch point the backward passed."""
        if not self._warmed_up:
            return
        with self._condition:
            hidden = self._hidden_step(manager)
        if param_id is not None:
            hidden.offloaded += 1
            index = self._batch_index.get(param_id)
            if index is not None:
                state = hidden.states[index]
                state.missing -= 1
                if state.missing == 0:
                    state.complete_at = hidden.offloaded
        while hidden.next_launch < len(hidden.states):
            state = hidden.states[hidden.next_launch]
            if param_id is not None and (
                state.complete_at is None or hidden.offloaded < state.complete_at + self.LAUNCH_LAG
            ):
                break
            wait_start = time.perf_counter()
            if not state.prepared.wait(timeout=self._timeout):
                raise TimeoutError(f"A Muon batch was not prepared within {self._timeout:.0f} s")
            prepared = time.perf_counter()
            timings["muon_launch_wait_prepare"] += prepared - wait_start
            with self._condition:
                if not self._condition.wait_for(
                    lambda: hidden.next_launch - hidden.applied < self.MAX_IN_FLIGHT or hidden.error is not None,
                    timeout=self._timeout,
                ):
                    raise TimeoutError(f"No Muon batch was applied within {self._timeout:.0f} s")
            timings["muon_launch_wait_apply"] += time.perf_counter() - prepared
            if hidden.error is not None:
                raise RuntimeError("The Muon step during backward failed") from hidden.error
            if not state.skipped:
                with torch.no_grad(), torch.cuda.stream(self._stream):
                    state.updates, state.updated = _launch(state.batch, self.optimizer, state.inputs, state.copied)
                state.inputs = None
            hidden.next_launch += 1
            with self._condition:
                hidden.launched.append(state)
                self._condition.notify_all()

    def _worker(self, loop, hidden: "_HiddenStep", manager) -> None:
        try:
            torch.cuda.set_device(self._device)
            # The gradient pipeline forms most inputs, so preparing has little to compute.
            threads = self._num_threads if loop == self._apply_loop else max(1, self._num_threads // 2)
            set_cpu_kernel_threads(threads)
            with torch.no_grad():
                loop(hidden, manager)
        except BaseException as error:
            hidden.error = error
            for state in hidden.states:
                state.prepared.set()
        with self._condition:
            hidden.workers_done += 1
            self._condition.notify_all()

    def _prepare_loop(self, hidden: "_HiddenStep", manager) -> None:
        """Prepare the batches in the plan's order as their gradients complete, ahead of their launch."""
        scales = (1.0, 0.0, hidden.scale)
        for state in hidden.states:
            with self._condition:
                while not state.batch.param_ids <= hidden.ready:
                    if hidden.error is not None:
                        return
                    self._condition.wait(timeout=1.0)
            gradients = {}
            for master, param in zip(state.batch.masters, state.batch.model_params):
                gradient = manager.gradient(id(param))
                if gradient is not None:
                    gradients[id(master)] = gradient
            if self._gradients(state.batch, gradients) is None:
                state.skipped = True
            else:
                with self._condition:
                    staged = {
                        id(param): self._staged.pop(id(param))
                        for param in state.batch.model_params
                        if id(param) in self._staged
                    }
                state.inputs, state.copied = _prepare(
                    state.batch, self.optimizer, gradients, self._prepare_staging, scales, self._streams, staged
                )
            state.prepared.set()

    def _apply_loop(self, hidden: "_HiddenStep", manager) -> None:
        """Apply the launched batches in order as their updates complete on the GPU."""
        started = time.perf_counter()
        while hidden.applied < len(hidden.states):
            with self._condition:
                if hidden.error is not None:
                    return
                state = hidden.launched[0] if hidden.launched else None
                if state is None or not (state.skipped or state.updated.query()):
                    self._condition.wait(timeout=0.002)
                    continue
                hidden.launched.popleft()
            if not state.skipped:
                deque(_apply(state.batch, state.updates, state.updated, self._apply_staging, self._streams), maxlen=0)
                state.updates = None
            with self._condition:
                hidden.applied += 1
                self._condition.notify_all()
        timings["muon_hidden"] += time.perf_counter() - started

    def finish_hidden(self, gradients: dict[int, Tensor], *, gradient_scale: float, accumulation_scale: float) -> None:
        """Complete a step whose updates ran during backward. ``gradients`` maps each master's id to its gradient sum."""
        hidden = self._hidden
        wait_start = time.perf_counter()
        with self._condition:
            if not self._condition.wait_for(lambda: hidden.workers_done == 2, timeout=self._timeout):
                raise TimeoutError(f"The Muon step during backward did not finish in {self._timeout:.0f} s")
            self._hidden = None
            self._staged.clear()
        timings["muon_wait"] += time.perf_counter() - wait_start
        torch.cuda.current_stream().wait_stream(self._stream)
        torch.cuda.current_stream().wait_stream(self._streams.h2d)
        if hidden.error is not None:
            raise RuntimeError("The Muon step during backward failed") from hidden.error
        for group in self.optimizer.param_groups:
            group["step"] += 1
        scales = (1.0, gradient_scale - accumulation_scale, gradient_scale)
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            self._run_leftovers([state.batch for state in hidden.states if state.skipped], gradients, lambda g: scales)
            if gradient_scale != accumulation_scale:
                # Clipping scaled the gradients: take back each hidden update, recomputed exactly, and apply the
                # clipped one. The momentum takes the clipped gradients through their BF16 sum.
                batches = [state.batch for state in hidden.states if not state.skipped]
                unclipped = (1.0, 0.0, accumulation_scale)
                self._run(batches, gradients, lambda g: unclipped, decay=1.0, negate=True, upload=False)
                self._run(batches, gradients, lambda g: scales, decay=1.0)
        torch.cuda.current_stream().wait_stream(self._stream)
        torch.cuda.current_stream().wait_stream(self._streams.h2d)
        self._step_adamw(gradients, gradient_scale)

    def _step_adamw(self, gradients: dict[int, Tensor], gradient_scale: float) -> None:
        start = time.perf_counter()
        for group in self.optimizer.param_groups:
            if group["algorithm"] == "adamw":
                _step_adamw_group(self.optimizer, group, gradients, gradient_scale)
            elif group["algorithm"] != "muon":
                raise ValueError(f"Full offload does not support Muon's {group['algorithm']} groups")
        timings["muon_adamw"] += time.perf_counter() - start


def _warm_up(groups) -> None:
    """Connect each communicator before Muon's first bulk all-to-all on it (see ``_warmup_muon_mesh``)."""
    device = torch.device("cuda", torch.cuda.current_device())
    for group in groups:
        inputs = [
            torch.zeros(3 * 1024 * 1024, dtype=torch.bfloat16, device=device) for _ in range(dist.get_world_size(group))
        ]
        outputs = [torch.empty_like(tensor) for tensor in inputs]
        dist.all_to_all(outputs, inputs, group=group, async_op=True).wait()
    torch.cuda.synchronize()
