"""Muon (https://kellerjordan.github.io/posts/muon/) and Dimuon (https://github.com/anpaure/dimuon) for FSDP2 and
expert-parallel models.

Matrix parameters use either Muon (orthogonalized momentum scaled to an RMS of ``update_rms``) or Dimuon (EMA
momentum with diagonal row/column conditioners from the previous momentum around Newton-Schulz, normalized to an
RMS of ``update_rms``); Sinkhorn groups (embeddings) use Sinkhorn-balanced momentum; every other parameter gets
AdamW. Orthogonalization needs whole matrices:

- A parameter whose matrix dims are not sharded (an expert stack sharded only along the expert dim, a
  replicated or a single-device parameter) is orthogonalized where it lives, as one batch of matrices.
- A parameter sharded along a matrix dim is gathered onto one rank of its shard group, orthogonalized there
  and scattered back, with uneven all-to-alls and no padding. Ranks own matrices by Newton-Schulz FLOPs, and
  the matrices move in buckets: bucket k+1 gathers while bucket k is orthogonalized.

Matrices packed into one parameter (runtime fusions, per-head partitions, grouped linears) are orthogonalized
each on its own, and every Newton-Schulz runs batched over all matrices of one shape. The state ("momentum", or
"momentum_fp8" and "momentum_scale" with ``fp8_momentum``, plus "variance" for AdamW) and the param group keys are
those Muon checkpoints have used so far, so older checkpoints resume.
"""

import functools
import heapq
import importlib.util
import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.optim import Optimizer
from torch.optim.adamw import adamw

from prime_rl.trainer.models.layers.quantized_weights import master_tensor
from prime_rl.trainer.optim import fp8_momentum
from prime_rl.utils.logger import get_logger

# The state of an FP8 momentum (fp8_momentum)
_FP8_STATE = ("momentum_fp8", "momentum_scale")
# Whole matrices each rank receives per bucket. Bounds the step's transient memory to a few buckets.
BUCKET_BYTES = 256 * 2**20
# CTAs per NCCL collective on Muon's communicators
MAX_CTAS = 4


@dataclass(frozen=True)
class NewtonSchulz:
    """Odd polynomial iterations X <- aX + (bA + cA²)X with A = XXᵀ, one (a, b, c) per iteration, on
    X = G / (safety·‖G‖_F + epsilon), normalized in bf16 and iterated in ``dtype``."""

    coefficients: tuple[tuple[float, float, float], ...]
    safety: float = 1.0
    dtype: torch.dtype = torch.bfloat16


# Default 5-step per-step quintic coefficients
DEFAULT_QUINTIC = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
# Standard fast-converging quintic step (DeepSeek-V4.1 uses 8) and cubic refinement step that pins singular
# values at 1 (DeepSeek-V4.1 appends 2)
QUINTIC_STEP = (3.4445, -4.7750, 2.0315)
REFINE_STEP = (2.0, -1.5, 0.5)

# Polar Express (arXiv 2505.16932), divided by the safety factor except for the last polynomial, which repeats
POLAR_EXPRESS = tuple(
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for a, b, c in (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
        (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    )
) + ((1.875, -1.25, 0.375),)

_NS_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def build_newton_schulz(
    method: str = "default",
    steps: int = 5,
    refine_steps: int = 0,
    dtype: str = "bf16",
) -> NewtonSchulz:
    """Build a Newton-Schulz schedule from its polynomial family, step counts and iteration dtype.

    Common recipes:
    - Muon default: ``method="default", steps=5, refine_steps=0, dtype="bf16"``
    - DeepSeek-V4.1: ``method="quintic", steps=8, refine_steps=2, dtype="bf16"``
    - Polar Express: ``method="polar_express", steps=5, refine_steps=0, dtype="bf16"``
    - Step 3.5 Flash: ``method="polar_express", steps=6, refine_steps=0, dtype="fp16"``
    - Dimuon (Tinker): ``method="polar_express", steps=5, refine_steps=0, dtype="fp16"``
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if refine_steps < 0:
        raise ValueError(f"refine_steps must be >= 0, got {refine_steps}")
    if dtype not in _NS_DTYPES:
        raise ValueError(f"Unknown Newton-Schulz dtype {dtype!r}; expected one of {tuple(_NS_DTYPES)}")
    if method == "default":
        if steps > len(DEFAULT_QUINTIC):
            raise ValueError(f"method='default' defines at most {len(DEFAULT_QUINTIC)} steps, got {steps}")
        coeffs, safety = DEFAULT_QUINTIC[:steps], 1.0
    elif method == "quintic":
        coeffs, safety = (QUINTIC_STEP,) * steps, 1.0
    elif method == "polar_express":
        coeffs = tuple(POLAR_EXPRESS[min(i, len(POLAR_EXPRESS) - 1)] for i in range(steps))
        safety = 1.01
    else:
        raise ValueError(f"Unknown Newton-Schulz method {method!r}; expected 'default', 'quintic', or 'polar_express'")
    if refine_steps:
        coeffs = coeffs + (REFINE_STEP,) * refine_steps
    return NewtonSchulz(coeffs, safety=safety, dtype=_NS_DTYPES[dtype])


@functools.cache
def _quack_gemm_symmetric():
    """QuACK's symmetric GEMM (computes one triangle and mirrors it), or None without QuACK or before SM80."""
    if importlib.util.find_spec("quack") is None or torch.cuda.get_device_capability()[0] < 8:
        return None
    from quack.gemm_interface import gemm_symmetric

    return gemm_symmetric


@torch.compile(dynamic=True)
def _divide(X: Tensor, divisor: Tensor) -> Tensor:
    """X / divisor in X's dtype. Flat rows keep the compiled graphs few: one per device and batch size class."""
    return (X / divisor).to(X.dtype)


def _normalize(X: Tensor, safety: float, epsilon: float) -> Tensor:
    """X / (safety·‖X‖ + epsilon) per row of X [B, m·n]."""
    # The norm stays out of torch.compile, which may pick a different reduction kernel on every GPU. These round
    # differently, and HSDP replicas must get the same bits
    norms = X.norm(dim=-1, keepdim=True, dtype=torch.float32)
    return _divide(X, norms * safety + epsilon)


# Numerical floor for Newton-Schulz Frobenius normalization and Sinkhorn row/column L2 normalization, kept
# independent of AdamW's ``epsilon`` so raising AdamW eps (e.g. to damp RL softmax residuals) does not affect them.
_NORM_EPS = 1e-8


def newton_schulz(G: Tensor, schedule: NewtonSchulz, epsilon: float = _NORM_EPS) -> Tensor:
    """Orthogonalize every matrix of the batch ``G`` [B, m, n]. Returns [B, m, n] in ``schedule.dtype``.

    The Gram matrix A is the smaller of XXᵀ and XᵀX. For tall matrices this iterates X <- aX + X(bA + cA²) on
    A = XᵀX, the transpose of the wide iteration, without transposing X."""
    X = G.to(torch.bfloat16).reshape(G.size(0), -1)
    X = _normalize(X, schedule.safety, epsilon).reshape(G.shape).to(schedule.dtype)
    tall = X.size(-2) > X.size(-1)
    # QuACK needs 16-byte aligned rows
    gemm_symmetric = _quack_gemm_symmetric() if X.is_cuda and X.size(-1) % 8 == 0 and X.size(-2) % 8 == 0 else None
    gram = gemm_symmetric or torch.bmm
    for a, b, c in schedule.coefficients:
        A = gram(X.mT, X) if tall else gram(X, X.mT)
        if gemm_symmetric is not None:
            B = gemm_symmetric(A, A, C=A, alpha=c, beta=b)
        else:
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, X, B, beta=a) if tall else torch.baddbmm(X, B, X, beta=a)
    return X


def _batch(stacks: list[Tensor]) -> Tensor:
    """Concatenate stacks of matrices [B_i, m, n], as a view when they lie back to back in memory."""
    first = stacks[0]
    adjacent = all(
        x.is_contiguous() and x.untyped_storage().data_ptr() == first.untyped_storage().data_ptr() for x in stacks
    )
    for previous, x in zip(stacks, stacks[1:]):
        adjacent = adjacent and x.storage_offset() == previous.storage_offset() + previous.numel()
    if not adjacent:
        return torch.cat(stacks)
    size = (sum(x.size(0) for x in stacks), *first.shape[1:])
    return first.as_strided(size, (first[0].numel(), first.size(-1), 1))


@functools.cache
def _segments(partitions: tuple[int, ...]) -> tuple[tuple[int, tuple[int, ...], int], ...]:
    """Cut row partitions into runs of a repeated pattern: (first row, pattern, repeats). Each position of a
    pattern is then one strided batch of matrices, e.g. the heads of queries and keys before a whole value
    projection, or MLA's [W_UK; W_UV] per head."""
    segments, i, row = [], 0, 0
    while i < len(partitions):
        period, repeats = 1, 1
        for p in range(1, (len(partitions) - i) // 2 + 1):
            pattern, r = partitions[i : i + p], 1
            while partitions[i + r * p : i + (r + 1) * p] == pattern:
                r += 1
            if r > 1 and p * r > period * repeats:
                period, repeats = p, r
        pattern = partitions[i : i + period]
        segments.append((row, pattern, repeats))
        i += period * repeats
        row += sum(pattern) * repeats
    return tuple(segments)


def orthogonalize(
    matrices: Sequence[Tensor],
    partitions: Sequence[tuple[int, ...]],
    schedule: NewtonSchulz,
    epsilon: float = _NORM_EPS,
) -> list[Tensor]:
    """Orthogonalize tensors [..., M, n] whose dim -2 packs matrices of the given row counts, one Newton-Schulz
    per matrix shape over all of them. Leading dims are batches of matrices."""
    outputs: list[Tensor | None] = [None] * len(matrices)
    classes = defaultdict(list)
    for i, (x, parts) in enumerate(zip(matrices, partitions)):
        x = x.reshape(-1, *x.shape[-2:])
        n = x.size(-1)
        if len(set(parts)) == 1:
            # Equal partitions are a reshape: [B, P·r, n] -> [B·P, r, n]
            classes[parts[0], n].append((i, None, x.reshape(-1, parts[0], n)))
            continue
        outputs[i] = torch.empty(matrices[i].shape, dtype=schedule.dtype, device=x.device)
        output = outputs[i].view(x.shape)
        for start, pattern, repeats in _segments(tuple(parts)):
            # [B, repeats, sum(pattern), n]: each position of the pattern is one batch [B·repeats, rows, n]
            source, target = (
                t.narrow(-2, start, sum(pattern) * repeats).unflatten(-2, (repeats, sum(pattern))) for t in (x, output)
            )
            for offset, rows in zip(_offsets(pattern), pattern):
                part = source.narrow(-2, offset, rows).reshape(-1, rows, n)
                classes[rows, n].append((i, target.narrow(-2, offset, rows), part))
    for members in classes.values():
        Y = newton_schulz(_batch([x for _, _, x in members]), schedule, epsilon)
        for (i, target, x), y in zip(members, Y.split([x.size(0) for _, _, x in members])):
            if target is None:
                outputs[i] = y.reshape(matrices[i].shape)
            else:
                target.copy_(y.view(target.shape))
    return outputs


def plan_buckets(
    costs: Sequence[float], nbytes: Sequence[int], world_size: int, bucket_bytes: int
) -> list[list[tuple[int, int]]]:
    """Cut the matrices, in order, into buckets of about ``bucket_bytes`` per rank, and give each matrix an owner
    rank: (matrix, owner) pairs per bucket. Within a bucket, owners balance the Newton-Schulz cost, longest
    first onto the least loaded rank, so every bucket keeps all ranks equally busy. Bucket k's owners are shifted
    by k ranks, so the ranks that win the ties (the largest matrices) differ from bucket to bucket and the whole
    step stays balanced too. Keeping the order keeps a bucket to a few consecutive layers."""
    buckets, bucket, size = [], [], 0
    for i, n in enumerate(nbytes):
        if bucket and size + n > world_size * bucket_bytes:
            buckets.append(bucket)
            bucket, size = [], 0
        bucket.append(i)
        size += n
    buckets += [bucket] * bool(bucket)
    owned = []
    for k, bucket in enumerate(buckets):
        loads = [(0.0, rank) for rank in range(world_size)]
        pairs = []
        for i in sorted(bucket, key=lambda i: (-costs[i], i)):
            load, rank = heapq.heappop(loads)
            # The heap breaks ties by rank: shift the owner, not the heap, so bucket k's ties land on other ranks
            pairs.append((i, (rank + k) % world_size))
            heapq.heappush(loads, (load + costs[i], rank))
        owned.append(sorted(pairs))
    return owned


def newton_schulz_cost(shape: Sequence[int], partitions: Sequence[int]) -> float:
    """FLOPs of one Newton-Schulz iteration over a tensor [..., M, n] packing matrices of ``partitions`` rows."""
    batch = math.prod(shape[:-2])
    return batch * sum(
        4 * min(rows, shape[-1]) ** 2 * max(rows, shape[-1]) + 2 * min(rows, shape[-1]) ** 3 for rows in partitions
    )


def _offsets(sizes: Sequence[int]) -> list[int]:
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size
    return offsets


def _local(tensor: Tensor) -> Tensor:
    # The plain master of a quantized all-gather weight: the compiled updates then see one tensor type
    return master_tensor(tensor)


def _shape_class(matrix: "_Matrix") -> tuple:
    """Matrices with equal keys orthogonalize as one batch (see orthogonalize)."""
    return _local(matrix.param).shape[-1], matrix.partitions


def _owned_class(matrix: "_Matrix") -> tuple:
    """``_shape_class`` of the gathered matrix: the same on every rank, so senders and owner order a bucket alike
    even when the last dim is sharded unevenly."""
    return matrix.whole_shape()[-1], matrix.partitions


def _num_shards(param: Tensor) -> int:
    if not isinstance(param, DTensor):
        return 1
    mesh = param.device_mesh
    return math.prod(mesh.size(d) for d, p in enumerate(param.placements) if isinstance(p, (Shard, _StridedShard)))


@dataclass(frozen=True)
class _Sharding:
    """How a parameter's shard group splits one of its matrix dims, in torch.chunk layout."""

    dim: int
    group: ProcessGroup
    rank: int
    sizes: tuple[int, ...]

    @property
    def offsets(self) -> list[int]:
        return _offsets(self.sizes)


_MUON_GROUPS: dict[tuple[tuple[int, ...], ...], ProcessGroup] = {}


def _muon_group(mesh: DeviceMesh, mesh_dim: int) -> ProcessGroup:
    """This rank's group along ``mesh_dim``, as a communicator of Muon's own: on FSDP's, Muon's all-to-alls
    would queue behind (or ahead of) FSDP's all-gathers. Every rank creates every group, in the same order."""
    # Both checks see the whole layout, so they fail on every rank alike instead of leaving the others to hang
    if mesh.mesh.numel() != dist.get_world_size():
        # A submesh that does not span the world shows each rank only its own slice: ranks would create different
        # groups (e.g. under pipeline parallelism)
        raise NotImplementedError(f"Muon gathers over device meshes that span the world, got {mesh}")
    layout = tuple(map(tuple, mesh.mesh.movedim(mesh_dim, -1).reshape(-1, mesh.size(mesh_dim)).tolist()))
    if any(list(ranks) != sorted(ranks) for ranks in layout):
        # The all-to-all splits are in group rank order (ascending), DTensor's shards in mesh order
        raise ValueError(f"Muon needs the shard ranks along dim {mesh_dim} of {mesh} in ascending order")
    if layout not in _MUON_GROUPS:
        options = None
        if dist.get_backend() == "nccl":
            # Muon moves little data: few channels keep the communicator's buffers small (2.8 GiB per rank on
            # 8 GPUs with NCCL's default) and leave the SMs to Newton-Schulz
            options = dist.ProcessGroupNCCL.Options()
            options.config.max_ctas = MAX_CTAS
        groups = [list(ranks) for ranks in layout]
        _MUON_GROUPS[layout], _ = dist.new_subgroups_by_enumeration(groups, pg_options=options)
        _warmup_all_to_all(_MUON_GROUPS[layout])
    return _MUON_GROUPS[layout]


def _matrix_sharding(param: Tensor) -> _Sharding | None:
    """The sharding of ``param``'s matrix dims, or None when every rank holds whole matrices."""
    if not isinstance(param, DTensor):
        return None
    mesh = param.device_mesh
    shards = [
        (mesh_dim, placement)
        for mesh_dim, placement in enumerate(param.placements)
        if isinstance(placement, (Shard, _StridedShard)) and mesh.size(mesh_dim) > 1 and placement.dim >= param.ndim - 2
    ]
    if not shards:
        return None
    if len(shards) > 1 or isinstance(shards[0][1], _StridedShard):
        raise NotImplementedError(f"Muon gathers matrices over one plain Shard, got placements {param.placements}")
    mesh_dim, placement = shards[0]
    group = _muon_group(mesh, mesh_dim)
    size, world_size = param.shape[placement.dim], mesh.size(mesh_dim)
    chunk = -(-size // world_size)
    sizes = tuple(max(0, min(chunk, size - rank * chunk)) for rank in range(world_size))
    rank = mesh.get_local_rank(mesh_dim)
    assert param.to_local().shape[placement.dim] == sizes[rank]
    return _Sharding(placement.dim, group, rank, sizes)


def _shard_groups(param: Tensor, dim: int) -> tuple[ProcessGroup, ...]:
    """Muon's communicators over the mesh dims that shard ``dim`` of ``param``."""
    if not isinstance(param, DTensor):
        return ()
    mesh = param.device_mesh
    return tuple(
        _muon_group(mesh, mesh_dim)
        for mesh_dim, placement in enumerate(param.placements)
        if isinstance(placement, (Shard, _StridedShard)) and placement.dim == dim and mesh.size(mesh_dim) > 1
    )


def _all_reduce(tensor: Tensor, groups: Sequence[ProcessGroup], op: dist.ReduceOp = dist.ReduceOp.SUM) -> Tensor:
    for group in groups:
        dist.all_reduce(tensor, op=op, group=group)
    return tensor


def _norms(U: Tensor, dim: int, groups: Sequence[ProcessGroup]) -> Tensor:
    """L2 norms of the local shard ``U`` along ``dim``, summed over the communicators that shard that dim."""
    return _all_reduce(U.square().sum(dim=dim), groups).sqrt()


def _segment_reduce(values: Tensor, sizes: list[int], reduce: str) -> Tensor:
    """Sum or max of ``values`` [B, rows, ...] over consecutive row segments of ``sizes``: [B, len(sizes), ...].
    Splits instead of index_add/scatter_reduce, whose CUDA kernels are not deterministic. The max assumes values
    are nonnegative, so an empty segment is 0."""
    chunks = values.split(sizes, dim=1)
    if reduce == "sum":
        return torch.stack([chunk.sum(1) for chunk in chunks], 1)
    pad = values.new_zeros(values.shape[0], 1, *values.shape[2:])
    return torch.stack([torch.cat([chunk, pad], 1).amax(1) for chunk in chunks], 1)


def _conditioner(energy: Tensor, peak: Tensor, damping: float) -> Tensor:
    """Dimuon's (energy / peak + damping)^-1/4, the identity where the peak (the previous momentum) is zero."""
    cond = (energy / peak.clamp_min(torch.finfo(energy.dtype).tiny) + damping) ** -0.25
    return torch.where(peak > 0, cond, torch.ones_like(cond))


class _DimuonShard:
    """Dimuon's diagonal conditioning on the local shard of a [..., m, n] parameter, with matrices packed along its
    rows (``partitions``). Leading dims are batches of matrices (experts). Row, column and Frobenius norms
    all-reduce over the mesh dims that shard the matrix rows (``row_groups``) or columns (``col_groups``)."""

    def __init__(self, param: Tensor, partitions: tuple[int, ...]):
        self.n = param.shape[-1]
        self.row_groups = _shard_groups(param, param.ndim - 2)
        self.col_groups = _shard_groups(param, param.ndim - 1)
        segments = torch.repeat_interleave(torch.arange(len(partitions)), torch.tensor(partitions))
        for group in self.row_groups:  # torch.chunk layout
            world_size, rank = dist.get_world_size(group), dist.get_rank(group)
            chunk = -(-len(segments) // world_size)
            segments = segments[rank * chunk : (rank + 1) * chunk]
        device = _local(param).device
        self.segments = segments.to(device)
        self.local_sizes = torch.bincount(segments, minlength=len(partitions)).tolist()
        rows = torch.tensor(partitions, dtype=torch.float32, device=device)
        # Precomputed sqrt(m_k * n) per local row: [m_local, 1]
        self.target_rms = (rows[self.segments] * self.n).sqrt().unsqueeze(-1)

    def conditioners(self, M: Tensor, damping: float) -> tuple[Tensor, Tensor]:
        """Row conditioner [B, m_local, 1] and per-partition column conditioner [B, K, n_local]."""
        energy = M.square()
        rows = _all_reduce(energy.sum(-1), self.col_groups)
        row_peak = _all_reduce(_segment_reduce(rows, self.local_sizes, "max"), self.row_groups, dist.ReduceOp.MAX)
        cols = _all_reduce(_segment_reduce(energy, self.local_sizes, "sum"), self.row_groups)
        col_max = cols.amax(-1, keepdim=True) if cols.size(-1) else cols.new_zeros(*cols.shape[:-1], 1)
        col_peak = _all_reduce(col_max, self.col_groups, dist.ReduceOp.MAX)
        L = _conditioner(rows, row_peak[:, self.segments], damping).unsqueeze(-1)
        col_cond = _conditioner(cols, col_peak, damping)
        return L, col_cond

    def scale(self, X: Tensor, L: Tensor, col_cond: Tensor) -> Tensor:
        """Apply row conditioner L [B, m_local, 1] and column conditioner col_cond [B, K, n_local] to X."""
        C = col_cond if col_cond.size(1) == 1 else col_cond[:, self.segments]
        return L * X.reshape(L.shape[0], L.shape[1], col_cond.shape[-1]).float() * C

    def norms(self, D: Tensor) -> Tensor:
        """Frobenius norm of each matrix's update, per local row [B, m_local, 1]."""
        squares = _segment_reduce(D.square().sum(-1), self.local_sizes, "sum")
        return _all_reduce(squares, self.row_groups + self.col_groups).sqrt()[:, self.segments].unsqueeze(-1)


@dataclass(frozen=True)
class _Sinkhorn:
    """A Sinkhorn parameter [m, n] and the communicators that shard its rows and its columns."""

    param: Tensor
    row_shards: tuple[ProcessGroup, ...]
    column_shards: tuple[ProcessGroup, ...]


@dataclass(frozen=True)
class _Matrix:
    """A Muon or Dimuon parameter: its matrix partitions along dim -2, sharding and update scale."""

    param: Tensor
    partitions: tuple[int, ...]
    sharding: _Sharding | None
    lr_ratio: float | Tensor  # per local row for packed parameters

    def local_shape(self, rank: int) -> list[int]:
        """The shape of ``rank``'s shard."""
        shape = list(_local(self.param).shape)
        shape[self.sharding.dim] = self.sharding.sizes[rank]
        return shape

    def whole_shape(self) -> list[int]:
        """The shape of the gathered matrices: whole along the sharded dim, local along batch dims."""
        shape = list(_local(self.param).shape)
        shape[self.sharding.dim] = sum(self.sharding.sizes)
        return shape


@dataclass(frozen=True)
class _Bucket:
    """Sharded matrices that move together. Shards are laid out by owner rank on the sender's side (``sent``)
    and by sender rank on the owner's side (``owned``), the same way in both directions."""

    group: ProcessGroup
    sent: list[_Matrix]
    owned: list[_Matrix]
    send_splits: list[int]
    recv_splits: list[int]


@dataclass(frozen=True)
class _Plan:
    """The work of one step, in units that update together: buckets of sharded matrices, chunks of local
    matrices orthogonalized as one batch, AdamW groups (each one fused update), and Sinkhorn parameters."""

    buckets: list[_Bucket]
    local: list[list[_Matrix]]
    adamw: list[list[Tensor]]  # params per AdamW group
    sinkhorn: list[_Sinkhorn]

    @property
    def units(self) -> list[list[Tensor]]:
        return (
            [[m.param for m in bucket.sent] for bucket in self.buckets]
            + [[m.param for m in chunk] for chunk in self.local]
            + self.adamw
            + [[s.param] for s in self.sinkhorn]
        )

    def restrict(self, params: Iterable[Tensor]) -> "_Plan":
        """The units of ``params``, a union of whole units."""
        selected = set(map(id, params))
        return _Plan(
            buckets=[bucket for bucket in self.buckets if id(bucket.sent[0].param) in selected],
            local=[chunk for chunk in self.local if id(chunk[0].param) in selected],
            adamw=[params for params in self.adamw if id(params[0]) in selected],
            sinkhorn=[s for s in self.sinkhorn if id(s.param) in selected],
        )


@dataclass
class _Step:
    """One Muon step as partial updates (``SubsetStep``): the hyperparameters and gradients are captured when
    the step begins, so a unit updated later updates as it would have then."""

    optimizer: "Muon"
    plan: _Plan
    hyperparameters: dict[Tensor, dict]  # per parameter
    grads: dict[Tensor, Tensor]

    @property
    def units(self) -> list[list[Tensor]]:
        return self.plan.units

    def step_params(self, params: Collection[Tensor]) -> None:
        self.optimizer._run(self.plan.restrict(params), self.hyperparameters, self.grads)


# The compiled helpers take one tensor each, flattened where the arithmetic allows, so they compile few graphs. They
# have no graph breaks, but are not fullgraph: past dynamo's recompile limit they run eagerly instead of raising.
@torch.compile(dynamic=True)
def _momentum_(M: Tensor, G: Tensor, U: Tensor, mu: Tensor, nesterov: bool) -> None:
    """M <- μM + G and U <- μM + G (Nesterov) or M. Accumulates in FP32 when M is stored in BF16."""
    if M.dtype == torch.bfloat16:
        G_f = G.float()
        M_new = M.float() * mu + G_f
        M.copy_(M_new)
        U.copy_(M_new * mu + G_f if nesterov else M_new)
    else:
        G = G.to(M.dtype)
        M.mul_(mu).add_(G)
        U.copy_(M * mu + G if nesterov else M)


@torch.compile(dynamic=True)
def _muon_update_(X: Tensor, U: Tensor, lr: Tensor, adjusted_lr: Tensor, weight_decay: Tensor) -> None:
    X.mul_(1 - lr * weight_decay)
    X.sub_(U * adjusted_lr)


def _warmup_all_to_all(group: ProcessGroup) -> None:
    """Establish NCCL peer connections before the first optimizer step.

    This is a correctness workaround, not an optional performance warm-up: multi-node GLM-Air training can
    deadlock on Muon's first bulk all-to-all without it.
    """
    size = dist.get_world_size(group)
    if size <= 1 or dist.get_backend(group) != "nccl":
        return
    get_logger().info(f"Warming Muon all-to-all connections on group {group.group_name} ({size} ranks)")
    # A bulk transfer, like the step's, rather than a scalar collective that may leave bulk channels unset
    inputs = torch.zeros(size * 3 * 2**20, dtype=torch.bfloat16, device="cuda")
    dist.all_to_all_single(torch.empty_like(inputs), inputs, group=group)
    torch.cuda.synchronize()


class Muon(Optimizer):
    """Muon / Dimuon for matrix param groups (``algorithm="muon"`` or ``"dimuon"``, ndim >= 2), Sinkhorn for
    embedding groups (``algorithm="sinkhorn"``, 2-D matrices), and AdamW for ``algorithm="adamw"``.

    - Muon: M <- μM + G, U <- orthogonalize(μM + G) (Nesterov) or orthogonalize(M), and
      X <- (1 - lr·λ)X - lr·update_rms·√max(m, n)·U for every matrix m x n.
    - Dimuon (github.com/anpaure/dimuon): diagonal conditioners L, C from the previous momentum's row/column
      energies, EMA momentum M <- μM + (1 - μ)G, pre-conditioned Newton-Schulz O <- orthogonalize(L·U·C),
      post-conditioned D = L·O·C normalized to Frobenius norm lr·update_rms·√(m·n), and decoupled weight decay.
    - Sinkhorn (DeepSeek-V4.1, Algorithm 1): M <- μM + (1 - μ)G, U = μM + (1 - μ)G (or M without Nesterov),
      rows with norm <= τ·mean_row_norm zeroed, ``iters`` alternating row/column L2 normalizations, and
      X <- X - lr·lr_scale·update_rms·√n·U without weight decay.

    ``matrix_partitions`` maps a parameter to the row counts of the matrices packed along its dim -2, each
    orthogonalized and scaled as its own matrix.

    ``step()`` runs ``begin_subset_step()`` and updates all of its units, so an offloaded step that updates
    one chunk of units at a time (``SupportsSubsetStep``) is bitwise the same step. Units are identical on
    every rank, and the step never synchronizes with the host.
    """

    def __init__(
        self,
        params: Iterable[dict],
        *,
        lr: float,
        mu: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        epsilon: float = 1e-8,
        nesterov: bool = True,
        update_rms: float = 0.18,
        newton_schulz: NewtonSchulz | None = None,
        damping: float = 1e-4,
        bf16_momentum: bool = False,
        fp8_momentum: bool = False,
        matrix_partitions: Mapping[Tensor, Sequence[int]] | None = None,
        bucket_bytes: int = BUCKET_BYTES,
    ):
        defaults = dict(
            algorithm="muon",
            lr=lr,
            mu=mu,
            beta1=betas[0],
            beta2=betas[1],
            weight_decay=weight_decay,
            epsilon=epsilon,
            nesterov=nesterov,
            step=0,
            # Not read here: they keep this optimizer's checkpoints loadable by the Muon before it
            flatten=False,
            adjust_lr="rms_norm",
        )
        super().__init__(params, defaults)
        self.update_rms = update_rms
        self.schedule = newton_schulz if newton_schulz is not None else build_newton_schulz()
        self.damping = damping
        if bf16_momentum and fp8_momentum:
            raise ValueError("bf16_momentum and fp8_momentum are exclusive")
        self.bf16_momentum = bf16_momentum
        self.fp8_momentum = fp8_momentum
        self.bucket_bytes = bucket_bytes
        self._plans: dict[tuple[int, ...], _Plan] = {}
        self._adamw_steps: dict[tuple[int, ...], tuple[Tensor, list[Tensor]]] = {}

        partitions = {param: tuple(sizes) for param, sizes in (matrix_partitions or {}).items()}
        self._matrices: dict[Tensor, _Matrix] = {}
        self._dimuon: dict[Tensor, _DimuonShard] = {}
        self._sinkhorn: dict[Tensor, _Sinkhorn] = {}
        for group in self.param_groups:
            algorithm = group["algorithm"]
            if algorithm not in ("muon", "dimuon", "adamw", "sinkhorn"):
                raise ValueError(f"Unknown algorithm {algorithm}")
            if algorithm in ("muon", "dimuon"):
                for param in group["params"]:
                    matrix = self._matrix(param, partitions.pop(param, (param.size(-2),)))
                    self._matrices[param] = matrix
                    if algorithm == "dimuon" and matrix is not None:
                        self._dimuon[param] = _DimuonShard(param, matrix.partitions)
            elif algorithm == "sinkhorn":
                for param in group["params"]:
                    if param.ndim != 2:
                        raise ValueError(f"Sinkhorn parameters must be matrices, got shape {tuple(param.shape)}")
                    self._sinkhorn[param] = _Sinkhorn(param, _shard_groups(param, 0), _shard_groups(param, 1))
        if partitions:
            raise ValueError("matrix_partitions has parameters that are not Muon/Dimuon parameters of this optimizer")

    def _matrix(self, param: Tensor, partitions: tuple[int, ...]) -> _Matrix:
        if param.ndim < 2:
            raise ValueError(f"Muon parameters must be matrices, got shape {tuple(param.shape)}")
        if sum(partitions) != param.size(-2) or min(partitions) <= 0:
            raise ValueError(f"Partitions {partitions} do not split dim -2 of shape {tuple(param.shape)}")
        sharding = _matrix_sharding(param)
        ratios = [self.update_rms * math.sqrt(max(rows, param.size(-1))) for rows in partitions]
        lr_ratio = ratios[0]
        if len(partitions) > 1:
            # Per row, on the device, so the step scales packed matrices without a host-to-device copy
            rows = torch.tensor(ratios).repeat_interleave(torch.tensor(partitions))
            if sharding is not None and sharding.dim == param.ndim - 2:
                rows = rows.narrow(0, sharding.offsets[sharding.rank], sharding.sizes[sharding.rank])
            lr_ratio = rows.unsqueeze(-1).to(_local(param).device)
        return _Matrix(param, partitions, sharding, lr_ratio)

    def _hyperparameters(self, group: dict) -> dict:
        algorithm = group["algorithm"]
        if algorithm == "adamw":
            return {key: group[key] for key in ("lr", "beta1", "beta2", "weight_decay", "epsilon", "step")}
        momentum = {
            "bf16_momentum": group.get("bf16_momentum", self.bf16_momentum),
            "fp8_momentum": group.get("fp8_momentum", self.fp8_momentum),
        }
        if algorithm == "sinkhorn":
            return {key: group[key] for key in ("lr", "mu", "nesterov", "tau", "iters")} | {
                "lr_scale": group.get("lr_scale", 1.0),
                **momentum,
            }
        if algorithm == "dimuon":
            return {key: group[key] for key in ("lr", "mu", "weight_decay", "nesterov")} | {
                "damping": group.get("damping", self.damping),
                **momentum,
            }
        # 0-d CPU tensors, so the compiled updates do not recompile when the scheduler changes the lr.
        tensors = {key: torch.tensor(group[key]) for key in ("lr", "mu", "weight_decay")}
        return tensors | {"nesterov": group["nesterov"], **momentum}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        step = self.begin_subset_step()
        step.step_params([param for unit in step.units for param in unit])
        return loss

    def begin_subset_step(self) -> _Step:
        """Start a step: advance the step counters and capture the hyperparameters and gradients. The returned
        step updates any union of its ``units`` with ``step_params``."""
        for group in self.param_groups:
            group["step"] += 1
        params = [param for group in self.param_groups for param in group["params"] if param.grad is not None]
        key = tuple(map(id, params))
        if key not in self._plans:
            self._plans[key] = self._plan(params)
        # By parameter, not by group index: an offloaded step presents one param group at a time
        hyperparameters = {}
        for group in self.param_groups:
            hyperparameters |= dict.fromkeys(group["params"], self._hyperparameters(group))
        return _Step(self, self._plans[key], hyperparameters, {param: _local(param.grad) for param in params})

    def _plan(self, params: list[Tensor]) -> _Plan:
        matrices = [self._matrices[param] for param in params if param in self._matrices]
        by_group = defaultdict(list)
        for matrix in matrices:
            if matrix.sharding is not None:
                by_group[matrix.sharding.group].append(matrix)
        buckets = []
        for group, members in by_group.items():
            world_size, rank = dist.get_world_size(group), dist.get_rank(group)
            costs = [newton_schulz_cost(m.param.shape, m.partitions) for m in members]
            nbytes = [2 * m.param.numel() for m in members]
            for pairs in plan_buckets(costs, nbytes, world_size, self.bucket_bytes):
                # Every owner's matrices grouped by shape, in the same order on the sender's and owner's side
                owned = [
                    sorted((members[i] for i, owner in pairs if owner == r), key=_owned_class)
                    for r in range(world_size)
                ]
                send_splits = [sum(math.prod(m.local_shape(rank)) for m in owned[r]) for r in range(world_size)]
                recv_splits = [sum(math.prod(m.local_shape(q)) for m in owned[rank]) for q in range(world_size)]
                sent = [m for r in range(world_size) for m in owned[r]]
                buckets.append(_Bucket(group, sent, owned[rank], send_splits, recv_splits))

        # Chunked by shard sizes that are the same on every rank, so that every rank has the same units
        local, chunk, chunk_bytes = [], [], 0
        for matrix in (m for m in matrices if m.sharding is None):
            nbytes = 2 * matrix.param.numel() // _num_shards(matrix.param)
            if chunk and chunk_bytes + nbytes > self.bucket_bytes:
                local.append(chunk)
                chunk, chunk_bytes = [], 0
            chunk.append(matrix)
            chunk_bytes += nbytes
        local += [chunk] * bool(chunk)

        selected = set(map(id, params))
        adamw = [
            [param for param in group["params"] if id(param) in selected]
            for group in self.param_groups
            if group["algorithm"] == "adamw"
        ]
        sinkhorn = [self._sinkhorn[param] for param in params if param in self._sinkhorn]
        return _Plan(buckets, local, [params for params in adamw if params], sinkhorn)

    @torch.no_grad()
    def _run(self, plan: _Plan, hyperparameters: dict[Tensor, dict], grads: dict[Tensor, Tensor]) -> None:
        # Bucket k+1 gathers and bucket k-1 scatters while bucket k is orthogonalized. Local chunks fill in.
        slots = len(plan.buckets) + 1
        local = [plan.local[i * len(plan.local) // slots : (i + 1) * len(plan.local) // slots] for i in range(slots)]
        gathering = self._gather(plan.buckets[0], hyperparameters, grads) if plan.buckets else None
        scattering = None
        for i, bucket in enumerate(plan.buckets):
            work, recv, send, conditioners = gathering
            if i + 1 < len(plan.buckets):
                gathering = self._gather(plan.buckets[i + 1], hyperparameters, grads)
            for chunk in local[i]:
                self._update_local(chunk, hyperparameters, grads)
            orthogonalized = self._orthogonalize_and_scatter(bucket, work, recv, send)
            if scattering is not None:
                self._apply(*scattering, hyperparameters)
            scattering = (bucket, *orthogonalized, conditioners)
        for chunk in local[-1]:
            self._update_local(chunk, hyperparameters, grads)
        if scattering is not None:
            self._apply(*scattering, hyperparameters)

        for params in plan.adamw:
            self._adamw(params, hyperparameters[params[0]], grads)
        for sinkhorn in plan.sinkhorn:
            self._sinkhorn_update(sinkhorn, hyperparameters[sinkhorn.param], grads)

    def _state(self, param: Tensor, *keys: str, dtype: torch.dtype | None = None) -> list[Tensor]:
        """State tensors, read at every use: an offloaded step swaps them for GPU copies between updates."""
        state = self.state[param]
        for key in keys:
            if key not in state:
                state[key] = torch.zeros_like(param, dtype=dtype)
            elif dtype is not None and state[key].dtype != dtype:
                # Optimizer.load_state_dict casts loaded state tensors to the parameter's dtype
                state[key] = state[key].to(dtype)
        return [_local(state[key]) for key in keys]

    def _momentum_dtype(self, h: dict) -> torch.dtype | None:
        return torch.bfloat16 if h["bf16_momentum"] else None

    def load_state_dict(self, state_dict: dict) -> None:
        # Optimizer.load_state_dict casts every state tensor to its parameter's dtype: the FP8 momentum and its scales
        # go back as they were saved.
        saved = {
            index: {key: value for key, value in state.items() if key in _FP8_STATE}
            for index, state in state_dict["state"].items()
        }
        super().load_state_dict(state_dict)
        saved_ids = [index for group in state_dict["param_groups"] for index in group["params"]]
        params = [param for group in self.param_groups for param in group["params"]]
        for index, param in zip(saved_ids, params):
            for key, value in saved.get(index, {}).items():
                self.state[param][key] = value if value.device == _local(param).device else value.to(param.device)

    def _momentum(self, param: Tensor, h: dict) -> tuple[Tensor, ...]:
        """The local momentum: ``(M,)`` in FP32 or BF16, or ``(values, scales)`` in FP8. A momentum loaded in the
        other format (a checkpoint from before switching fp8_momentum) is converted."""
        state = self.state[param]
        if h["fp8_momentum"]:
            if "momentum_fp8" not in state:
                dim = fp8_momentum.block_dim(param)
                state["momentum_fp8"], state["momentum_scale"] = fp8_momentum.empty_state(param, dim)
                if "momentum" in state:
                    loaded = _local(state.pop("momentum"))
                    fp8_momentum.quantize_(_local(state["momentum_fp8"]), _local(state["momentum_scale"]), loaded, dim)
            return _local(state["momentum_fp8"]), _local(state["momentum_scale"])
        if "momentum_fp8" in state:
            values, scales = _local(state.pop("momentum_fp8")), _local(state.pop("momentum_scale"))
            state["momentum"] = torch.zeros_like(param, dtype=self._momentum_dtype(h))
            _local(state["momentum"]).copy_(fp8_momentum.dequantize(values, scales, fp8_momentum.block_dim(param)))
        return tuple(self._state(param, "momentum", dtype=self._momentum_dtype(h)))

    def _momentum_fp32(self, param: Tensor, momentum: tuple[Tensor, ...]) -> Tensor:
        if len(momentum) == 2:
            return fp8_momentum.dequantize(*momentum, fp8_momentum.block_dim(param))
        return momentum[0].float()

    def _store_momentum(self, param: Tensor, momentum: tuple[Tensor, ...], M: Tensor) -> None:
        if len(momentum) == 2:
            fp8_momentum.quantize_(*momentum, M.reshape(momentum[0].shape), fp8_momentum.block_dim(param))
        else:
            momentum[0].copy_(M.reshape(momentum[0].shape))

    def _prepare_updates(
        self,
        matrices: list[_Matrix],
        updates: list[Tensor],
        hyperparameters: dict[Tensor, dict],
        grads: dict[Tensor, Tensor],
    ) -> list[tuple[Tensor, Tensor] | None]:
        """Update momentum and write the Newton-Schulz inputs into ``updates``. Returns per-matrix Dimuon
        conditioners ``(L, col_cond)``, or None for Muon matrices."""
        conditioners: list[tuple[Tensor, Tensor] | None] = []
        for matrix, U in zip(matrices, updates):
            h = hyperparameters[matrix.param]
            shard = self._dimuon.get(matrix.param)
            if shard is not None:
                momentum = self._momentum(matrix.param, h)
                shape = momentum[0].shape
                G = grads[matrix.param].reshape(math.prod(shape[:-2]), *shape[-2:]).float()
                M_old = self._momentum_fp32(matrix.param, momentum).reshape(G.shape)
                L, col_cond = shard.conditioners(M_old, h["damping"])
                if U.numel():
                    M_new = M_old.lerp(G, 1 - h["mu"])
                    self._store_momentum(matrix.param, momentum, M_new)
                    step_input = G.lerp(M_new, h["mu"]) if h["nesterov"] else M_new
                    U.copy_(shard.scale(step_input, L, col_cond).reshape_as(U))
                conditioners.append((L, col_cond))
            else:
                # Also for an empty shard: every rank needs the entry for the checkpoint's state dict
                momentum = self._momentum(matrix.param, h)
                if U.numel() and h["fp8_momentum"]:
                    dim = fp8_momentum.block_dim(matrix.param)
                    G = grads[matrix.param]
                    fp8_momentum.momentum_(*momentum, dim, G, U, float(h["mu"]), h["nesterov"])
                elif U.numel():
                    (M,) = momentum
                    _momentum_(M.view(-1), grads[matrix.param].reshape(-1), U.view(-1), h["mu"], h["nesterov"])
                conditioners.append(None)
        return conditioners

    def _update(
        self,
        matrices: list[_Matrix],
        updates: list[Tensor],
        conditioners: list[tuple[Tensor, Tensor] | None],
        hyperparameters: dict[Tensor, dict],
    ) -> None:
        for matrix, U, cond in zip(matrices, updates, conditioners):
            h = hyperparameters[matrix.param]
            if cond is not None:
                shard = self._dimuon[matrix.param]
                D = shard.scale(U, *cond)
                norm = shard.norms(D)
                if U.numel():
                    scale = (h["lr"] * self.update_rms * shard.target_rms) / norm.clamp_min(torch.finfo(D.dtype).tiny)
                    update = torch.where(norm > 0, D * scale, torch.zeros_like(D))
                    X = _local(matrix.param)
                    X.mul_(1 - h["lr"] * h["weight_decay"])
                    X.sub_(update.reshape_as(X).to(X.dtype))
            elif U.numel():
                X = _local(matrix.param)
                if isinstance(matrix.lr_ratio, Tensor):  # per row
                    _muon_update_(X, U, h["lr"], matrix.lr_ratio * h["lr"], h["weight_decay"])
                else:
                    _muon_update_(X.view(-1), U.reshape(-1), h["lr"], matrix.lr_ratio * h["lr"], h["weight_decay"])

    def _update_local(
        self, chunk: list[_Matrix], hyperparameters: dict[Tensor, dict], grads: dict[Tensor, Tensor]
    ) -> None:
        """Orthogonalize matrices that every rank holds whole, as one batch per matrix shape. The chunk's inputs
        share one buffer in which matrices of one shape lie back to back, so each batch is a view of it."""
        for matrix in chunk:
            # Empty shards are left out below, but every rank needs their state for the checkpoint's state dict
            self._momentum(matrix.param, hyperparameters[matrix.param])
        matrices = sorted((m for m in chunk if _local(m.param).numel()), key=_shape_class)
        if not matrices:
            return
        device = _local(matrices[0].param).device
        buffer = torch.empty(sum(_local(m.param).numel() for m in matrices), dtype=torch.bfloat16, device=device)
        updates = self._shard_views(buffer, matrices)
        conditioners = self._prepare_updates(matrices, updates, hyperparameters, grads)
        updates = orthogonalize(updates, [m.partitions for m in matrices], self.schedule)
        self._update(matrices, updates, conditioners, hyperparameters)

    def _gather(
        self, bucket: _Bucket, hyperparameters: dict[Tensor, dict], grads: dict[Tensor, Tensor]
    ) -> tuple[dist.Work, Tensor, Tensor, list[tuple[Tensor, Tensor] | None]]:
        """Momentum into this rank's shards, sent to their owners."""
        device = _local(bucket.sent[0].param).device
        send = torch.empty(sum(bucket.send_splits), dtype=torch.bfloat16, device=device)
        conditioners = self._prepare_updates(bucket.sent, self._shard_views(send, bucket.sent), hyperparameters, grads)
        recv = send.new_empty(sum(bucket.recv_splits))
        work = dist.all_to_all_single(
            recv, send, bucket.recv_splits, bucket.send_splits, group=bucket.group, async_op=True
        )
        return work, recv, send, conditioners

    def _orthogonalize_and_scatter(
        self, bucket: _Bucket, work: dist.Work, recv: Tensor, send: Tensor
    ) -> tuple[dist.Work, Tensor, Tensor]:
        """Orthogonalize the matrices this rank owns and send each rank its shards back."""
        work.wait()
        world_size = len(bucket.recv_splits)
        pieces = iter(recv.split([math.prod(m.local_shape(q)) for q in range(world_size) for m in bucket.owned]))
        shards = [[next(pieces) for _ in bucket.owned] for _ in range(world_size)]
        # Whole matrices back to back, grouped by shape (see _plan), so each Newton-Schulz batch is a view
        shapes = [m.whole_shape() for m in bucket.owned]
        buffer = recv.new_empty(sum(math.prod(shape) for shape in shapes))
        matrices = [piece.view(shape) for piece, shape in zip(buffer.split([math.prod(s) for s in shapes]), shapes)]
        for j, (m, matrix) in enumerate(zip(bucket.owned, matrices)):
            torch.cat([shards[q][j].view(m.local_shape(q)) for q in range(world_size)], dim=m.sharding.dim, out=matrix)
        outputs = orthogonalize(matrices, [m.partitions for m in bucket.owned], self.schedule)
        scattered = [
            output.narrow(m.sharding.dim, m.sharding.offsets[q], m.sharding.sizes[q]).reshape(-1)
            for q in range(world_size)
            for output, m in zip(outputs, bucket.owned)
        ]
        send = torch.cat(scattered) if scattered else recv.new_empty(0, dtype=self.schedule.dtype)
        recv = send.new_empty(sum(bucket.send_splits))
        work = dist.all_to_all_single(
            recv, send, bucket.send_splits, bucket.recv_splits, group=bucket.group, async_op=True
        )
        return work, recv, send

    def _apply(
        self,
        bucket: _Bucket,
        work: dist.Work,
        recv: Tensor,
        send: Tensor,
        conditioners: list[tuple[Tensor, Tensor] | None],
        hyperparameters: dict[Tensor, dict],
    ) -> None:
        work.wait()
        self._update(bucket.sent, self._shard_views(recv, bucket.sent), conditioners, hyperparameters)

    @staticmethod
    def _shard_views(buffer: Tensor, matrices: list[_Matrix]) -> list[Tensor]:
        shapes = [_local(m.param).shape for m in matrices]
        return [piece.view(shape) for piece, shape in zip(buffer.split([math.prod(s) for s in shapes]), shapes)]

    def _adamw(self, params: list[Tensor], h: dict, grads: dict[Tensor, Tensor]) -> None:
        """torch's fused AdamW over the whole group."""
        M, V = zip(*(self._state(param, "momentum", "variance") for param in params))
        X, G = [_local(param) for param in params], [grads[param] for param in params]
        adamw(
            X,
            G,
            list(M),
            list(V),
            [],
            self._adamw_step_counts(params, h["step"]),
            fused=True,
            amsgrad=False,
            beta1=h["beta1"],
            beta2=h["beta2"],
            lr=h["lr"],
            weight_decay=h["weight_decay"],
            eps=h["epsilon"],
            maximize=False,
        )

    def _adamw_step_counts(self, params: list[Tensor], step: int) -> list[Tensor]:
        """Fused AdamW's per-parameter step counts: views of one device buffer, set to ``step - 1`` for AdamW to
        increment."""
        key = tuple(map(id, params))
        if key not in self._adamw_steps:
            buffer = torch.empty(len(params), dtype=torch.float32, device=_local(params[0]).device)
            self._adamw_steps[key] = (buffer, list(buffer.unbind()))
        buffer, steps = self._adamw_steps[key]
        buffer.fill_(step - 1)
        return steps

    def _sinkhorn_update(self, sinkhorn: _Sinkhorn, h: dict, grads: dict[Tensor, Tensor]) -> None:
        """Sinkhorn on the local shard: row norms all-reduce over the shards of the columns, column norms and the
        mean row norm over the shards of the rows."""
        param, rows, columns = sinkhorn.param, sinkhorn.row_shards, sinkhorn.column_shards
        X, momentum = _local(param), self._momentum(param, h)
        G = grads[param].float()
        M_new = self._momentum_fp32(param, momentum).lerp(G, 1 - h["mu"])
        self._store_momentum(param, momentum, M_new)
        U = G.lerp(M_new, h["mu"]) if h["nesterov"] else M_new
        row_norms = _norms(U, 1, columns)
        mean_row_norm = _all_reduce(row_norms.sum(), rows) / param.shape[0]
        U = U * (row_norms > h["tau"] * mean_row_norm).unsqueeze(1)
        for k in range(h["iters"]):
            if k % 2 == 0:
                U = U / (_norms(U, 1, columns) + _NORM_EPS).unsqueeze(1)
            else:
                U = U / (_norms(U, 0, rows) + _NORM_EPS).unsqueeze(0)
        X.sub_(U.to(X.dtype), alpha=h["lr"] * h["lr_scale"] * self.update_rms * math.sqrt(param.shape[1]))
