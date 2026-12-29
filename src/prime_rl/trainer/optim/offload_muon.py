import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor

from prime_rl.trainer.optim import fp8_momentum
from prime_rl.trainer.optim.cpu_adam import adamw_step as native_cpu_adamw_step
from prime_rl.trainer.optim.cpu_adam import muon_apply_, muon_update_input_, muon_update_input_fp8_
from prime_rl.trainer.optim.cpu_adam import set_num_threads as set_cpu_kernel_threads
from prime_rl.trainer.optim.muon import Muon, _Bucket, _local, _Matrix, _offsets, _shape_class, orthogonalize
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


class CPUMasterMuon(Muon):
    """Muon's param groups, hyperparameters and state over the CPU masters of a full offload. The masters are local
    shards, so they get no matrices: ``OffloadedMuon`` plans and orthogonalizes the model parameters instead. With
    ``fp8_momentum``, the masters in ``fp32_momentum`` (by id: those whose model parameter is sharded along its last
    dim, which the CPU kernels do not block along) keep an FP32 momentum."""

    fp32_momentum: frozenset[int] = frozenset()

    def _matrix(self, param: Tensor, partitions: tuple[int, ...]) -> None:
        return None

    def _fp8(self, param: Tensor, h: dict) -> bool:
        return h["fp8_momentum"] and id(param) not in self.fp32_momentum


@dataclass(eq=False)
class MuonUnit:
    """A unit of the native Muon's plan: a bucket of matrices sharded along a matrix dim, which their owners
    orthogonalize between two all-to-alls, or a chunk of matrices that every rank holds whole."""

    bucket: _Bucket | None
    # The bucket's matrices, or the chunk's
    matrices: list[_Matrix]
    # The earliest position of its matrices in the model: backward completes the unit's gradients there.
    ready_at: int = 0
    param_ids: frozenset[int] = field(init=False)

    def __post_init__(self):
        self.param_ids = frozenset(id(matrix.param) for matrix in self.matrices)

    @property
    def inputs(self) -> list[_Matrix]:
        """The matrices whose shards the unit's input buffer holds, in its order (``Muon._gather`` and
        ``Muon._update_local``)."""
        if self.bucket is not None:
            return self.bucket.sent
        return sorted((matrix for matrix in self.matrices if _local(matrix.param).numel()), key=_shape_class)


def _lr_ratios(matrix: _Matrix, update_rms: float) -> list[tuple[int, int, float]]:
    """The update's scale relative to the lr over element ranges of this rank's shard: ``update_rms · √max(m, n)``
    of each m x n matrix packed along dim -2, as ``Muon._matrix`` scales them."""
    param, local = matrix.param, _local(matrix.param)
    ratios = [update_rms * math.sqrt(max(rows, param.size(-1))) for rows in matrix.partitions]
    if len(set(ratios)) == 1:
        return [(0, local.numel(), ratios[0])]
    if local.ndim != 2:
        raise NotImplementedError(f"Full offload scales packed matrices of 2-D parameters, got {tuple(param.shape)}")
    sharding = matrix.sharding
    first = sharding.offsets[sharding.rank] if sharding is not None and sharding.dim == param.ndim - 2 else 0
    rows, columns = local.shape
    ranges = []
    for start, count, ratio in zip(_offsets(matrix.partitions), matrix.partitions, ratios):
        low, high = max(start, first) - first, min(start + count, first + rows) - first
        if low < high:
            ranges.append((low * columns, high * columns, ratio))
    return ranges


def _unit_buffer(unit: MuonUnit, stream: torch.cuda.Stream) -> Tensor:
    """The unit's BF16 input buffer, the shards of ``unit.inputs`` back to back, allocated on ``stream``."""
    with torch.cuda.stream(stream):
        return torch.empty(sum(_local(m.param).numel() for m in unit.inputs), dtype=torch.bfloat16, device="cuda")


def _prepare(
    unit: MuonUnit,
    optimizer: Muon,
    masters: dict[int, Tensor],
    groups: dict[int, dict],
    gradients: dict[int, Tensor],
    staging: PinnedStagingRing,
    scales_of,
    streams: Streams,
    buffer: Tensor | None = None,
    staged: set[int] = frozenset(),
    store_fp8: bool = True,
) -> tuple[Tensor, torch.cuda.Event]:
    """Form the unit's BF16 Newton-Schulz inputs on the CPU and queue them to the GPU, into its input buffer
    (``buffer``, where the gradient pipeline already staged those of ``staged``, by model parameter id). Returns the
    buffer and an event after its copies.

    ``masters`` and ``groups`` map each model parameter's id to its master and param group, and ``gradients`` each
    master's id to its unscaled gradient sum. ``scales_of(group)`` are ``(decay, correction, scale)``:
    ``momentum = decay * momentum + correction * sum``, then the input is ``mu * momentum + scale * sum`` with
    Nesterov and ``momentum`` without. An FP8 momentum never holds the step's gradients before this: it takes
    ``momentum = mu * momentum + scale * sum``, stored only with ``store_fp8``.
    """
    matrices = unit.inputs
    if buffer is None:
        buffer = _unit_buffer(unit, streams.h2d)
    for matrix, view in zip(matrices, Muon._shard_views(buffer, matrices)):
        param_id = id(matrix.param)
        if param_id in staged or not view.numel():
            continue
        master, group = masters[param_id], groups[param_id]
        momentum_decay, momentum_correction, gradient_scale = scales_of(group)
        gradient_sum = gradients[id(master)].view(-1)
        state = optimizer.state[master]
        if "momentum_fp8" in state:
            _prepare_fp8(state, master, gradient_sum, view, group, gradient_scale, store_fp8, staging, streams)
            continue
        momentum = state["momentum"].view(-1)
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            chunk, event = staging.acquire()
            chunk = chunk[: end - start]
            prepare_start = time.perf_counter()
            muon_update_input_(
                momentum[start:end],
                gradient_sum[start:end],
                chunk,
                mu=group["mu"],
                momentum_decay=momentum_decay,
                momentum_correction=momentum_correction,
                gradient_scale=gradient_scale,
                nesterov=group["nesterov"],
            )
            timings["muon_prepare"] += time.perf_counter() - prepare_start
            with torch.cuda.stream(streams.h2d):
                view.view(-1)[start:end].copy_(chunk, non_blocking=True)
                event.record()
    copied = torch.cuda.Event()
    copied.record(streams.h2d)
    return buffer, copied


def _prepare_fp8(state, master, gradient_sum, view, group, gradient_scale, store, staging, streams) -> None:
    """`_prepare`'s inputs of a master with an FP8 momentum, in chunks of whole rows (its blocks run along them)."""
    cols = master.shape[-1]
    values, scales_flat = state["momentum_fp8"].view(-1), state["momentum_scale"].view(-1)
    blocks = math.ceil(cols / fp8_momentum.BLOCK)
    rows_per_chunk = max(1, staging.numel // cols)
    for row in range(0, master.numel() // cols, rows_per_chunk):
        start, end = row * cols, min(master.numel(), (row + rows_per_chunk) * cols)
        chunk, event = staging.acquire()
        chunk = chunk[: end - start]
        prepare_start = time.perf_counter()
        muon_update_input_fp8_(
            values[start:end],
            scales_flat[row * blocks : end // cols * blocks],
            gradient_sum[start:end],
            chunk,
            cols=cols,
            mu=group["mu"],
            gradient_scale=gradient_scale,
            nesterov=group["nesterov"],
            store=store,
        )
        timings["muon_prepare"] += time.perf_counter() - prepare_start
        with torch.cuda.stream(streams.h2d):
            view.view(-1)[start:end].copy_(chunk, non_blocking=True)
            event.record()


def _launch(
    unit: MuonUnit,
    planner: Muon,
    buffer: Tensor,
    copied: torch.cuda.Event,
    negate: bool = False,
) -> tuple[list[Tensor], torch.cuda.Event]:
    """Queue the unit's orthogonalization, its all-to-alls included, on the current stream, as the native Muon's
    step does it. Returns the BF16 orthogonalized shards of ``unit.inputs`` and an event after them; ``negate``
    flips their sign. Every rank must launch the same units in the same order and at the same point of its program,
    as it does FSDP's collectives."""
    torch.cuda.current_stream().wait_event(copied)
    buffer.record_stream(torch.cuda.current_stream())
    if unit.bucket is not None:
        bucket = unit.bucket
        received = buffer.new_empty(sum(bucket.recv_splits))
        work = dist.all_to_all_single(
            received, buffer, bucket.recv_splits, bucket.send_splits, group=bucket.group, async_op=True
        )
        work, received, _ = planner._orthogonalize_and_scatter(bucket, work, received, buffer)
        work.wait()
        outputs = Muon._shard_views(received, bucket.sent)
    else:
        matrices = unit.inputs
        outputs = orthogonalize(
            Muon._shard_views(buffer, matrices),
            [m.partitions for m in matrices],
            planner.schedule,
        )
    if negate and outputs:
        torch._foreach_neg_(outputs)
    updated = torch.cuda.Event()
    updated.record()
    return outputs, updated


def _apply(
    unit: MuonUnit,
    outputs: list[Tensor],
    updated: torch.cuda.Event,
    masters: dict[int, Tensor],
    scales_of,
    staging: PinnedStagingRing,
    streams: Streams,
    upload: bool = True,
):
    """Copy the orthogonalized shards to the CPU, apply them to the masters with the native Muon's arithmetic
    (``master = decay * master - adjusted_lr * U``) and upload the BF16 model parameters from the staged chunk each
    shard arrived in. ``scales_of(matrix)`` gives the matrix's decay and its ``(start, end, -adjusted_lr)`` element
    ranges. Yields after each applied chunk, so that the caller can do more urgent work in between."""
    streams.d2h.wait_event(updated)
    # Keep every staging buffer busy: apply the oldest chunk only when its buffer is needed again.
    pending = deque()
    for matrix, output in zip(unit.inputs, outputs):
        master = masters[id(matrix.param)]
        if not master.numel():
            continue
        decay, ranges = scales_of(matrix)
        local = _local(matrix.param) if upload and matrix.param.dtype == torch.bfloat16 else None
        for start in range(0, master.numel(), staging.numel):
            end = min(start + staging.numel, master.numel())
            if len(pending) == len(staging):
                _apply_chunk(*pending.popleft(), streams.h2d)
                yield
            buffer, event = staging.acquire()
            staged = buffer[: end - start]
            with torch.cuda.stream(streams.d2h):
                staged.copy_(output.view(-1)[start:end], non_blocking=True)
                event.record()
            chunk_ranges = [
                (max(a, start) - start, min(b, end) - start, s) for a, b, s in ranges if a < end and b > start
            ]
            pending.append(
                (
                    master.view(-1)[start:end],
                    staged,
                    event,
                    None if local is None else local.view(-1)[start:end],
                    decay,
                    chunk_ranges,
                )
            )
    while pending:
        _apply_chunk(*pending.popleft(), streams.h2d)
        yield


def _apply_chunk(
    master: Tensor,
    staged: Tensor,
    event: torch.cuda.Event,
    local: Tensor | None,
    decay: float,
    ranges: list[tuple[int, int, float]],
    h2d: torch.cuda.Stream,
) -> None:
    start = time.perf_counter()
    event.synchronize()
    apply_start = time.perf_counter()
    for low, high, scale in ranges:
        update = staged[low:high]
        muon_apply_(master[low:high], update, decay=decay, scale=scale, compute=update if local is not None else None)
    timings["muon_d2h_wait"] += apply_start - start
    timings["muon_apply"] += time.perf_counter() - apply_start
    if local is not None:
        with torch.cuda.stream(h2d):
            local.copy_(staged, non_blocking=True)
            event.record()


def _step_adamw_group(optimizer: Muon, group: dict, gradients: dict[int, Tensor], gradient_scale: float) -> None:
    params = [param for param in group["params"] if id(param) in gradients]
    if not params:
        return
    moments = [optimizer._state(param, "momentum", "variance") for param in params]
    # The native Muon keeps one step count per group; the kernel increments the per-parameter counts it is given.
    native_cpu_adamw_step(
        params,
        [gradients[id(param)] for param in params],
        [momentum for momentum, _ in moments],
        [variance for _, variance in moments],
        [torch.full((), group["step"] - 1, dtype=torch.float32) for _ in params],
        lr=group["lr"],
        beta1=group["beta1"],
        beta2=group["beta2"],
        weight_decay=group["weight_decay"],
        eps=group["epsilon"],
        gradient_scale=gradient_scale,
    )


@dataclass(eq=False)
class _UnitState:
    unit: MuonUnit
    # Matrices whose gradient the final backward has not offloaded yet
    missing: int = field(init=False)
    # The count of offloaded gradients when the unit's last one was
    complete_at: int | None = None
    prepared: threading.Event = field(default_factory=threading.Event)
    skipped: bool = False
    buffer: Tensor | None = None
    copied: torch.cuda.Event | None = None
    outputs: list[Tensor] | None = None
    updated: torch.cuda.Event | None = None


@dataclass(eq=False)
class _HiddenStep:
    """The progress of a step during backward."""

    plan: list[MuonUnit]
    scale: float
    states: list[_UnitState] = field(init=False)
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
        self.states = [_UnitState(unit) for unit in self.plan]
        for state in self.states:
            state.missing = len(state.unit.param_ids)


class OffloadedMuon:
    """The native Muon's step on CPU-resident FP32 masters and momenta, unit by unit of its plan: the CPU forms the
    BF16 Newton-Schulz inputs (``_prepare``), the GPU orthogonalizes them with the native Muon's all-to-alls and
    Newton-Schulz (``_launch``), and the CPU applies them to the masters and uploads the BF16 model parameters
    (``_apply``).

    During the final backward (``progress`` and ``param_ready`` drive it), one worker thread prepares each unit once
    its gradients are complete and another applies it once it is orthogonalized; the backward thread launches the
    units in the plan's order at fixed points of the backward, ``LAUNCH_LAG`` offloaded gradients after the unit's
    last one, so that their collectives keep the same order relative to FSDP's on every rank. The step assumes that
    clipping leaves the gradients unscaled; ``finish_hidden`` completes it and, when clipping does scale them,
    replaces every hidden update with the clipped one.
    """

    LAUNCH_LAG = 96
    # Launched units whose orthogonalized matrices wait on the GPU to be applied, at most. Input buffers are not
    # counted: a unit's is allocated when its first Newton-Schulz input is staged and freed at its launch, at least
    # LAUNCH_LAG gradients later.
    MAX_IN_FLIGHT = 3
    # Whole matrices each rank receives per bucket: smaller than the native step's, since several units hold GPU
    # memory next to the backward's
    BUCKET_BYTES = 64 * 2**20

    def __init__(
        self,
        optimizer: Muon,
        model_params: dict[int, DTensor],
        matrix_partitions: dict[Tensor, tuple[int, ...]],
        num_threads: int,
        timeout: float,
    ):
        """``optimizer`` holds the CPU masters, ``model_params`` maps each master's id to its FSDP2 model parameter
        (in the model's order), and ``matrix_partitions`` each packed model parameter to its matrices' row counts."""
        if optimizer.schedule.dtype != torch.bfloat16:
            raise NotImplementedError("Full offload streams BF16 Newton-Schulz outputs: use a BF16 schedule")
        self.optimizer = optimizer
        self._timeout = timeout
        self._model_params = model_params
        # By model parameter id: its master and the index of its param group
        self._masters: dict[int, Tensor] = {}
        self._group_index: dict[int, int] = {}
        planner_groups = []
        for index, group in enumerate(optimizer.param_groups):
            params = [model_params[id(master)] for master in group["params"]]
            for master, param in zip(group["params"], params):
                self._masters[id(param)] = master
                self._group_index[id(param)] = index
            planner_groups.append(dict(params=params, algorithm=group["algorithm"]))
        # The same Muon over the model parameters plans the step: their placements decide how each matrix moves,
        # and the plan is the same on every rank. It holds no state and never steps.
        self._planner = Muon(
            planner_groups,
            lr=0.0,
            update_rms=optimizer.update_rms,
            matrix_partitions=matrix_partitions,
            bucket_bytes=self.BUCKET_BYTES,
        )
        self._planner.schedule = optimizer.schedule
        self._lr_ratios = {
            id(param): _lr_ratios(matrix, optimizer.update_rms) for param, matrix in self._planner._matrices.items()
        }
        self.plan = self._build_plan()
        self._unit_index = {param_id: index for index, unit in enumerate(self.plan) for param_id in unit.param_ids}
        # Preparing a unit can interrupt applying another, so each has its own staging buffers.
        self._prepare_staging = PinnedStagingRing()
        self._apply_staging = PinnedStagingRing()
        self._streams = Streams(h2d=torch.cuda.Stream(), d2h=torch.cuda.Stream())
        self._stream = torch.cuda.Stream()
        self._device = torch.cuda.current_device()
        self._num_threads = num_threads
        self._condition = threading.Condition()
        self._hidden: _HiddenStep | None = None
        self._warmed_up = False
        # The gradient pipeline copies the Newton-Schulz inputs it forms into their unit's buffer (see stage): the
        # buffers and their views by model parameter id, by unit index, and the staged model parameter ids
        self._buffers: dict[int, tuple[Tensor, dict[int, Tensor]]] = {}
        self._staged: set[int] = set()
        self._nesterov = {
            param_id: optimizer.param_groups[index]["nesterov"] for param_id, index in self._group_index.items()
        }

    def _group(self, param_id: int) -> dict:
        """The param group of a model parameter's master, read at every use: a checkpoint load replaces the groups."""
        return self.optimizer.param_groups[self._group_index[param_id]]

    def _build_plan(self, include: set[int] | None = None) -> list[MuonUnit]:
        """The native plan of every Muon matrix (or those whose model parameter's id is in ``include``), its units
        ordered by when backward completes their gradients, the same on every rank."""
        params = list(self._model_params.values())
        position = {id(param): index for index, param in enumerate(params)}
        # Backward's order, so that each bucket holds matrices whose gradients complete close together
        selected = [
            param
            for param in reversed(params)
            if param in self._planner._matrices and (include is None or id(param) in include)
        ]
        by_group, local = defaultdict(list), []
        for param in selected:
            sharding = self._planner._matrices[param].sharding
            (local if sharding is None else by_group[sharding.group]).append(param)
        units = []
        bucket_bytes = self._planner.bucket_bytes
        for members in by_group.values():
            # Every bucket holds at least one matrix per rank of the group, so that its owners orthogonalize at once:
            # a matrix larger than the native bucket (an expert stack) shares its bucket with as many others.
            self._planner.bucket_bytes = max(bucket_bytes, max(2 * param.numel() for param in members))
            units += [MuonUnit(bucket, bucket.sent) for bucket in self._planner._plan(members).buckets]
        self._planner.bucket_bytes = bucket_bytes
        units += [MuonUnit(None, chunk) for chunk in self._planner._plan(local).local]
        for unit in units:
            unit.ready_at = min(position[param_id] for param_id in unit.param_ids)
        # Stable: units that complete together keep the plan's order
        units.sort(key=lambda unit: -unit.ready_at)
        return units

    def _gradients(self, unit: MuonUnit, gradients: dict[int, Tensor]) -> dict[int, Tensor] | None:
        """The unit's gradient sums, or None if a matrix has none; ``_run_leftovers`` plans the others anew."""
        if any(id(self._masters[param_id]) not in gradients for param_id in unit.param_ids):
            return None
        return gradients

    def _scales(self, decay: float | None):
        """``scales_of(matrix)`` for ``_apply``: the decay (by default the native Muon's ``1 - lr * weight_decay``,
        in FP32) and the element ranges with ``-adjusted_lr``, ``adjusted_lr = lr_ratio * lr`` in FP32."""

        def scales_of(matrix: _Matrix) -> tuple[float, list[tuple[int, int, float]]]:
            group = self._group(id(matrix.param))
            lr = torch.tensor(group["lr"])
            matrix_decay = decay if decay is not None else (1 - lr * torch.tensor(group["weight_decay"])).item()
            return matrix_decay, [
                (low, high, -(lr * ratio).item()) for low, high, ratio in self._lr_ratios[id(matrix.param)]
            ]

        return scales_of

    def _run(
        self,
        units: list[MuonUnit],
        gradients: dict[int, Tensor],
        scales_of,
        *,
        negate: bool = False,
        decay: float | None = None,
        upload: bool = True,
        store_fp8: bool = True,
    ) -> list[MuonUnit]:
        """Update ``units`` in order on the current thread, the CPU work of one unit overlapping the GPU work of the
        next. Returns the units skipped for a matrix without a gradient."""
        skipped, launched = [], deque()
        apply_scales = self._scales(decay)
        for unit in units:
            if self._gradients(unit, gradients) is None:
                skipped.append(unit)
                continue
            buffer, copied = _prepare(
                unit,
                self.optimizer,
                self._masters,
                {param_id: self._group(param_id) for param_id in unit.param_ids},
                gradients,
                self._prepare_staging,
                scales_of,
                self._streams,
                store_fp8=store_fp8,
            )
            launched.append((unit, *_launch(unit, self._planner, buffer, copied, negate)))
            if len(launched) > 1:
                self._apply_now(*launched.popleft(), apply_scales, upload)
        while launched:
            self._apply_now(*launched.popleft(), apply_scales, upload)
        return skipped

    def _apply_now(self, unit, outputs, updated, scales_of, upload: bool = True) -> None:
        deque(
            _apply(unit, outputs, updated, self._masters, scales_of, self._apply_staging, self._streams, upload),
            maxlen=0,
        )

    def _run_leftovers(self, skipped: list[MuonUnit], gradients: dict[int, Tensor], scales_of) -> None:
        """Plan anew the matrices with a gradient whose unit had a matrix without one."""
        include = {
            param_id for unit in skipped for param_id in unit.param_ids if id(self._masters[param_id]) in gradients
        }
        if include:
            self._run(self._build_plan(include), gradients, scales_of)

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
        """Copy the Newton-Schulz input the gradient pipeline formed in pinned memory to the GPU, into its unit's
        input buffer. Returns an event after the copy."""
        index = self._unit_index[param_id]
        with self._condition:
            if index not in self._buffers:
                unit = self.plan[index]
                buffer = _unit_buffer(unit, self._streams.h2d)
                views = Muon._shard_views(buffer, unit.inputs)
                self._buffers[index] = buffer, {id(m.param): view for m, view in zip(unit.inputs, views)}
            view = self._buffers[index][1].get(param_id)
        with torch.cuda.stream(self._streams.h2d):
            # A local chunk's buffer leaves out empty shards
            if view is not None:
                view.copy_(update, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        with self._condition:
            self._staged.add(param_id)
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
        the backward thread in the backward's order, which is the same on every rank: launches the units whose
        launch point the backward passed."""
        if not self._warmed_up:
            return
        with self._condition:
            hidden = self._hidden_step(manager)
        if param_id is not None:
            hidden.offloaded += 1
            index = self._unit_index.get(param_id)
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
            deadline = wait_start + self._timeout
            # A failed gradient pipeline never completes the unit's gradients
            while not state.prepared.wait(timeout=1.0):
                manager._raise_worker_error()
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"A Muon unit was not prepared within {self._timeout:.0f} s")
            prepared = time.perf_counter()
            timings["muon_launch_wait_prepare"] += prepared - wait_start
            with self._condition:
                if not self._condition.wait_for(
                    lambda: hidden.next_launch - hidden.applied < self.MAX_IN_FLIGHT or hidden.error is not None,
                    timeout=self._timeout,
                ):
                    raise TimeoutError(f"No Muon unit was applied within {self._timeout:.0f} s")
            timings["muon_launch_wait_apply"] += time.perf_counter() - prepared
            if hidden.error is not None:
                raise RuntimeError("The Muon step during backward failed") from hidden.error
            if not state.skipped:
                with torch.no_grad(), torch.cuda.stream(self._stream):
                    state.outputs, state.updated = _launch(state.unit, self._planner, state.buffer, state.copied)
                state.buffer = None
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
        """Prepare the units in the plan's order as their gradients complete, ahead of their launch."""
        scales = (1.0, 0.0, hidden.scale)
        for index, state in enumerate(hidden.states):
            unit = state.unit
            with self._condition:
                while not unit.param_ids <= hidden.ready:
                    if hidden.error is not None or manager._worker_error is not None:
                        return
                    self._condition.wait(timeout=1.0)
            gradients = {}
            for param_id in unit.param_ids:
                gradient = manager.gradient(param_id)
                if gradient is not None:
                    gradients[id(self._masters[param_id])] = gradient
            if self._gradients(unit, gradients) is None:
                state.skipped = True
                with self._condition:
                    self._buffers.pop(index, None)
            else:
                with self._condition:
                    buffer, _ = self._buffers.pop(index, (None, None))
                    staged = unit.param_ids & self._staged
                    self._staged -= staged
                state.buffer, state.copied = _prepare(
                    unit,
                    self.optimizer,
                    self._masters,
                    {param_id: self._group(param_id) for param_id in unit.param_ids},
                    gradients,
                    self._prepare_staging,
                    lambda group: scales,
                    self._streams,
                    buffer,
                    staged,
                    store_fp8=False,
                )
            state.prepared.set()

    def _apply_loop(self, hidden: "_HiddenStep", manager) -> None:
        """Apply the launched units in order as their orthogonalization completes on the GPU."""
        started = time.perf_counter()
        scales_of = self._scales(None)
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
                self._apply_now(state.unit, state.outputs, state.updated, scales_of)
                state.outputs = None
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
            self._buffers.clear()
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
            self._run_leftovers([state.unit for state in hidden.states if state.skipped], gradients, lambda g: scales)
            units = [state.unit for state in hidden.states if not state.skipped]
            if gradient_scale != accumulation_scale:
                # Clipping scaled the gradients: take back each hidden update, recomputed exactly, and apply the
                # clipped one. The momentum takes the clipped gradients through their BF16 sum.
                unclipped = (1.0, 0.0, accumulation_scale)
                self._run(units, gradients, lambda g: unclipped, decay=1.0, negate=True, upload=False, store_fp8=False)
                self._run(units, gradients, lambda g: scales, decay=1.0)
            else:
                self._store_fp8_momenta(units, gradients, gradient_scale)
        torch.cuda.current_stream().wait_stream(self._stream)
        torch.cuda.current_stream().wait_stream(self._streams.h2d)
        self._step_adamw(gradients, gradient_scale)

    def _store_fp8_momenta(self, units: list[MuonUnit], gradients: dict[int, Tensor], gradient_scale: float) -> None:
        """Update the FP8 momenta of ``units``, whose step ran during backward without changing them."""
        start = time.perf_counter()
        for unit in units:
            for matrix in unit.inputs:
                master = self._masters[id(matrix.param)]
                state = self.optimizer.state[master]
                if "momentum_fp8" not in state or not master.numel():
                    continue
                group = self._group(id(matrix.param))
                muon_update_input_fp8_(
                    state["momentum_fp8"].view(-1),
                    state["momentum_scale"].view(-1),
                    gradients[id(master)].view(-1),
                    None,
                    cols=master.shape[-1],
                    mu=group["mu"],
                    gradient_scale=gradient_scale,
                    nesterov=group["nesterov"],
                    store=True,
                )
        timings["muon_prepare"] += time.perf_counter() - start

    def _step_adamw(self, gradients: dict[int, Tensor], gradient_scale: float) -> None:
        start = time.perf_counter()
        for group in self.optimizer.param_groups:
            if group["algorithm"] == "adamw":
                _step_adamw_group(self.optimizer, group, gradients, gradient_scale)
            elif group["algorithm"] != "muon":
                raise ValueError(f"Full offload does not support Muon's {group['algorithm']} groups")
        timings["muon_adamw"] += time.perf_counter() - start
