import gc
import json
import math
import mmap
import os
import pickle
import shutil
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future
from datetime import timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import triton
from rich import print as rich_print
from rich.text import Text
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.control.controller import Controller
from prime_rl.control.types import StepActionType
from prime_rl.trainer.world import get_world
from prime_rl.utils.distributed import all_gather_bytes, broadcast_bytes
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import get_ckpt_dir

if TYPE_CHECKING:
    from prime_rl.trainer.optim import GradientOffloadManager

DEFAULT_TIMEOUT = timedelta(seconds=600)
DCP_TIMEOUT = timedelta(hours=4)
STEP_ACTIONS: tuple[StepActionType | None, ...] = (None, "checkpoint", "pause")
"""Step actions by the code ranks broadcast them as."""


class GarbageCollection:
    """Controls Python garbage collection to avoid stragglers in distributed training.

    In multi-GPU training, Python's automatic GC can trigger unpredictably on one rank
    while others wait at a synchronization point, stalling the entire step. This class
    disables automatic GC and runs deterministic collections every `interval` steps so
    all ranks collect simultaneously. It also collects right after any uncached Triton autotuning in which a
    config failed to launch (out of shared memory): each failure leaves a reference cycle pinning the
    Python stack that autotuned, including any compiled layer backward's buffers.

    Based on the approach from torchtitan (https://arxiv.org/abs/2505.05713).
    """

    def __init__(self, interval: int = 50):
        assert interval > 0, "gc interval must be a positive integer"
        self.interval = interval
        self.frozen = False
        gc.disable()
        triton.knobs.autotuning.listener = self._collect_after_failed_autotune
        self._collect()

    def freeze(self, collect: bool) -> None:
        """On the first call, freeze every live object out of later collections, after a full collection if
        ``collect``."""
        if self.frozen:
            return
        if collect:
            gc.collect()
        gc.freeze()
        self.frozen = True

    def run(self, step: int):
        if step > 0 and step % self.interval == 0:
            self._collect()

    def _collect_after_failed_autotune(self, *, configs_timings: dict, cache_hit: bool, **_) -> None:
        if not cache_hit and any(math.inf in timings for timings in configs_timings.values()):
            self._collect()

    def _collect(self, generation: int = 1):
        begin = time.monotonic()
        gc.collect(generation)
        get_logger().debug(f"Collected garbage in {format_time(time.monotonic() - begin)}")


def prepare_gradient_offload(
    manager: "GradientOffloadManager | None",
    gradient_scale: float,
    *,
    overlap_optimizer: bool,
) -> None:
    if manager is not None:
        manager.begin_step(gradient_scale, overlap_optimizer=overlap_optimizer)


def begin_backward(manager: "GradientOffloadManager | None", *, final_backward: bool) -> None:
    if manager is not None:
        manager.begin_backward(final_backward=final_backward)


def finish_backward(manager: "GradientOffloadManager | None", *, wait_for_copies: bool = False) -> None:
    if manager is not None:
        manager.finish_backward(wait_for_copies=wait_for_copies)


@torch.no_grad()
def scale_gradients_(manager: "GradientOffloadManager | None", model: nn.Module, factor: float | Tensor) -> None:
    """Multiply every gradient by ``factor``, a number or a 0-dim tensor on the gradients' device (no host sync)."""
    if manager is not None:
        manager.scale_(factor)
        return
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    torch._foreach_mul_([grad.to_local() if isinstance(grad, DTensor) else grad for grad in grads], factor)


MOE_SUBMODULES = ("experts", "router", "shared_expert")
WRAPPER_PREFIXES = ("_orig_mod", "_checkpoint_wrapped_module", "_fsdp_wrapped_module")


def grad_norm_group(name: str) -> str:
    """The module group a parameter's gradient norm is reported under: its block in a decoder layer (`self_attn`,
    `linear_attn`, `mlp`, or a MoE's `mlp.experts`, `mlp.router`, `mlp.shared_expert`), any norm as `norm`, and
    outside the layers the top-level module (`embed_tokens`, `lm_head`)."""
    parts = [part for part in name.split(".")[:-1] if part not in WRAPPER_PREFIXES]
    if "layers" in parts:
        parts = parts[parts.index("layers") + 2 :]
    else:
        parts = [part for part in parts if part not in ("model", "language_model")]
    if not parts:
        return "other"
    if "norm" in parts[0]:
        return "norm"
    if parts[0] == "mlp" and len(parts) > 1 and parts[1] in MOE_SUBMODULES:
        return f"mlp.{parts[1]}"
    return parts[0]


def clip_grad_norm_(
    manager: "GradientOffloadManager | None",
    model: nn.Module,
    max_norm: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clip the gradients to `max_norm`. Returns the total gradient norm before clipping and, without gradient
    offloading, the norm of each module group (see `grad_norm_group`), whose squares sum to the total's."""
    group_norms: dict[str, Tensor] = {}
    if manager is not None:
        grad_norm = manager.clip_grad_norm_(max_norm)
    else:
        # Norm reductions must complete on each parameter mesh before combining
        # dense, expert-parallel, and other model-parallel gradients.
        group_parameters = defaultdict(list)
        for name, param in model.named_parameters():
            if param.grad is not None:
                mesh = param.grad.device_mesh if isinstance(param.grad, DTensor) else None
                group_parameters[grad_norm_group(name), mesh].append(param)
        squares = defaultdict(list)
        for (group, _), parameters in group_parameters.items():
            norm = torch.nn.utils.get_total_norm([param.grad for param in parameters])
            squares[group].append((norm.full_tensor() if isinstance(norm, DTensor) else norm).square())
        group_norms = {group: torch.stack(values).sum().sqrt() for group, values in squares.items()}
        grad_norm = (
            torch.linalg.vector_norm(torch.stack(list(group_norms.values()))) if group_norms else torch.tensor(0.0)
        )
        for parameters in group_parameters.values():
            torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, grad_norm)
    return (grad_norm.cuda() if grad_norm.device.type == "cpu" else grad_norm), group_norms


class _PageLockedMapping(mmap.mmap):
    """Anonymous shared mapping that stays page-locked with cudaHostRegister until it is freed.

    Shared (the `mmap` default) rather than private: on fork, Linux eagerly copies page-locked private
    pages into the child, so every forked worker would duplicate the whole buffer.
    """

    registered_ptr: int | None = None

    def __del__(self):
        if self.registered_ptr is not None:
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.registered_ptr))


def empty_pinned(shape: tuple[int, ...] | torch.Size, dtype: torch.dtype) -> Tensor:
    """Allocate a page-locked CPU tensor of exactly the requested size.

    `pin_memory=True` goes through torch's caching host allocator, which rounds every block up to the
    next power of two, so a 1.1 GiB buffer pins 2 GiB. This pins a page-aligned mapping instead. The
    tensor owns the mapping through `torch.frombuffer`, so the memory is unregistered and unmapped
    only when the last view of its storage is freed.
    """
    nbytes = torch.Size(shape).numel() * dtype.itemsize
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    mapping = _PageLockedMapping(-1, nbytes)
    tensor = torch.frombuffer(mapping, dtype=torch.uint8)
    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0))
    mapping.registered_ptr = tensor.data_ptr()
    return tensor.view(dtype).view(shape)


def get_ckpt_disk_metrics(output_dir: Path) -> dict[str, float]:
    """
    Disk usage metrics for the checkpoint directory (<output_dir>/checkpoints).

    Intended to be called by trainer(s) on rank 0 and included in an existing
    monitors.log(...) call (once per step).
    """
    ckpt_dir = get_ckpt_dir(output_dir)
    try:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(str(ckpt_dir))
    except OSError as e:
        # Monitoring only: a transient filesystem error (e.g. a network filesystem timing out) must not stop training
        get_logger().warning(f"Skipping checkpoint disk metrics: {e}")
        return {}
    total = float(usage.total) if usage.total else 0.0
    return {
        "system/ckpt_disk_free_gib": usage.free / 1024**3,
        "system/ckpt_disk_used_gib": usage.used / 1024**3,
        "system/ckpt_disk_total_gib": usage.total / 1024**3,
        "system/ckpt_disk_free_ratio": (usage.free / total) if total else 0.0,
    }


def memory_cgroup() -> Path | None:
    """The closest cgroup v2 of this process with a memory limit (the container's or the job's), if any."""
    root = Path("/sys/fs/cgroup")
    unified = [line for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")]
    if not unified:
        return None
    relative = Path(unified[0].removeprefix("0::").lstrip("/"))
    for directory in [relative, *relative.parents]:
        limit = root / directory / "memory.max"
        if limit.exists() and limit.read_text().strip() != "max":
            return root / directory
    return None


def get_memory_metrics(cgroup: Path) -> dict[str, float]:
    """The memory use of ``cgroup`` against its limit."""
    stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    return {
        "system/memory_used_gib": int((cgroup / "memory.current").read_text()) / 1024**3,
        "system/memory_limit_gib": int((cgroup / "memory.max").read_text()) / 1024**3,
        "system/memory_page_cache_gib": (int(stat["file"]) - int(stat["shmem"])) / 1024**3,
        "system/memory_shmem_gib": int(stat["shmem"]) / 1024**3,
    }


SYSTEM_METRICS_STALE_STEPS = 10
MEMORY_WARNING_FRACTION = 0.9


class BackgroundSystemMetrics:
    """Reads ``get_ckpt_disk_metrics`` (with ``output_dir``) and, under a cgroup v2 memory limit, ``get_memory_metrics``
    in one daemon thread, so no step waits on the checkpoint filesystem while a write is flushing. ``poll`` returns the
    latest finished result and requests the next, and warns once when memory use nears the limit. A failed disk read
    keeps the last disk metrics; a failed memory read is warned about once and stops the memory metrics."""

    def __init__(self, output_dir: Path | None):
        self.output_dir = output_dir
        self.cgroup = memory_cgroup()
        self.pending: Future | None = None
        self.pending_step = 0
        self.warned_stale = False
        self.warned_memory = False
        self.latest: dict[str, float] = {}
        self.requested = threading.Event()
        if output_dir is not None or self.cgroup is not None:
            threading.Thread(target=self._run, name="system-metrics", daemon=True).start()

    def poll(self, step: int) -> dict[str, float]:
        if self.output_dir is None and self.cgroup is None:
            return {}
        if self.pending is not None and self.pending.done():
            self.latest = self.pending.result()
            self.pending = None
        if self.pending is None:
            self.pending = Future()
            self.pending_step = step
            self.warned_stale = False
            self.requested.set()
        elif step - self.pending_step >= SYSTEM_METRICS_STALE_STEPS and not self.warned_stale:
            get_logger().warning(
                f"System metrics requested at step {self.pending_step} have not finished; logging those from before"
            )
            self.warned_stale = True
        used, limit = self.latest.get("system/memory_used_gib"), self.latest.get("system/memory_limit_gib")
        if used is not None and used > MEMORY_WARNING_FRACTION * limit and not self.warned_memory:
            get_logger().warning(
                f"Memory use is {used:.0f} GiB of the {limit:.0f} GiB limit of {self.cgroup}, "
                f"{self.latest['system/memory_page_cache_gib']:.0f} GiB of it page cache: at the limit every "
                "allocation in this cgroup waits for reclaim"
            )
            self.warned_memory = True
        return dict(self.latest)

    def _run(self) -> None:
        disk_metrics = {}
        while True:
            self.requested.wait()
            self.requested.clear()
            future = self.pending
            try:
                if self.output_dir is not None:
                    # A failed read (get_ckpt_disk_metrics warns and returns none) keeps the last disk metrics
                    disk_metrics = get_ckpt_disk_metrics(self.output_dir) or disk_metrics
                metrics = dict(disk_metrics)
                if self.cgroup is not None:
                    try:
                        metrics |= get_memory_metrics(self.cgroup)
                    except (OSError, ValueError, KeyError) as error:
                        get_logger().warning(
                            f"Not logging memory metrics any more: reading {self.cgroup} failed: {error!r}"
                        )
                        self.cgroup = None
                future.set_result(metrics)
            except BaseException as error:
                future.set_exception(error)


def bind_process_to_gpu_numa_node() -> None:
    """Pin this rank's CPUs to its GPU's NUMA node.

    Host memory is placed by first-touch, so an unbound rank's offloaded state and pinned copy
    buffers land on whichever socket its thread ran on, and its GPU copies then cross the socket
    interconnect. Binding before they are allocated keeps them, and the full-offload CPU
    optimizer's OMP threads, local to the socket the GPU hangs off. Must run before any
    offload buffer is allocated and before the OMP thread pool spins up.
    """
    import pynvml

    logger = get_logger()
    device_id = torch.cuda.current_device()
    # NVML indexes every GPU on the node and CUDA only the visible ones (CUDA_VISIBLE_DEVICES): match by UUID
    uuid = f"GPU-{torch.cuda.get_device_properties(device_id).uuid}"
    pynvml.nvmlInit()
    try:
        bus_id = pynvml.nvmlDeviceGetPciInfo(pynvml.nvmlDeviceGetHandleByUUID(uuid)).busId
    finally:
        pynvml.nvmlShutdown()
    if isinstance(bus_id, bytes):
        bus_id = bus_id.decode()
    domain, rest = bus_id.split(":", 1)
    sysfs_bus_id = f"{int(domain, 16):04x}:{rest}".lower()
    numa_path = Path(f"/sys/bus/pci/devices/{sysfs_bus_id}/numa_node")
    numa_node = int(numa_path.read_text()) if numa_path.exists() else -1
    if numa_node < 0:
        logger.warning(f"GPU {device_id} ({sysfs_bus_id}) reports no NUMA node; skipping NUMA binding")
        return
    cpus: set[int] = set()
    for part in Path(f"/sys/devices/system/node/node{numa_node}/cpulist").read_text().strip().split(","):
        if "-" in part:
            start, end = part.split("-")
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(part))
    os.sched_setaffinity(0, cpus)
    logger.info(f"Bound rank with GPU {device_id} ({sysfs_bus_id}) to NUMA node {numa_node} ({len(cpus)} CPUs)")


def configure_cpu_optimizer_threads() -> None:
    available = os.sched_getaffinity(0)
    fair_share = (os.cpu_count() or len(available)) // get_world().local_world_size
    threads = max(1, min(len(available), fair_share))
    torch.set_num_threads(threads)
    get_logger().info(
        f"CPU optimizer uses {threads} intra-op threads "
        f"({len(available)} CPUs in this rank's affinity mask, {get_world().local_world_size} local ranks)"
    )


def setup_cpu_offload(config: TrainerModelConfig) -> None:
    """NUMA-bind ranks that copy optimizer state, gradients or activations to host memory."""
    if config.offload != "none" or config.ac_offloading is not None:
        bind_process_to_gpu_numa_node()
    if config.offload == "full":
        configure_cpu_optimizer_threads()


def setup_torch_distributed(timeout: timedelta = DEFAULT_TIMEOUT, enable_gloo: bool = False):
    get_logger().info(f"Initializing torch distributed (timeout={int(timeout.total_seconds())}s)")
    t0 = time.perf_counter()
    device_id = get_world().local_rank
    torch.cuda.set_device(device_id)
    # Use Gloo backend for CPU and NCCL for GPU when CPU offloading is enabled
    # Otherwise use NCCL for better GPU performance
    backend = None  # by default nccl
    if enable_gloo:
        get_logger().info("Using Gloo backend for CPU and NCCL backend for GPU")
        backend = "cpu:gloo,cuda:nccl"

    # init_process_group applies `timeout` only to the default PG; device-mesh
    # sub-groups (dp/cp/ep) are created via new_group without a timeout and fall
    # back to torch's 10-minute module default — dist_timeout_seconds silently
    # never reached the PGs doing the real work (watchdogs at 600s). Patch the
    # module defaults so every subsequently created PG inherits it. NCCL groups
    # read `default_pg_nccl_timeout`, not `default_pg_timeout` (which only
    # covers the other backends), so both must be set.
    dist.distributed_c10d.default_pg_timeout = timeout
    dist.distributed_c10d.default_pg_nccl_timeout = timeout

    dist.init_process_group(backend=backend, timeout=timeout, device_id=device_id)
    get_logger().debug(f"Initialized torch distributed in {format_time(time.perf_counter() - t0)}")


@cache
def get_dcp_group() -> dist.ProcessGroup:
    """A gloo group for DCP checkpoint save/load. DCP's collectives wait for the slowest rank's
    writes or reads (and, on the first HF load, its download), which can outlast
    ``dist_timeout_seconds``; on this group they wait up to ``DCP_TIMEOUT`` instead. Every rank must
    make its first call at the same point."""
    return dist.new_group(backend="gloo", timeout=DCP_TIMEOUT)


def run_on_local_master(fn: Callable[..., None], *args: Any, error_context: str) -> None:
    """Run ``fn(*args)`` on each node's local rank 0, and fail every rank if any of them raised."""
    error: BaseException | None = None
    if get_world().local_rank == 0:
        try:
            fn(*args)
        except BaseException as err:
            error = err
    failed = torch.tensor([int(error is not None)], dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=get_dcp_group())
    if error is not None:
        raise error
    if failed.item():
        raise RuntimeError(f"A local rank 0 failed while {error_context}; see its logs")


def master_value(fn: Callable[..., int | None], *args: Any, error_context: str) -> int | None:
    """``fn(*args)`` (a bool, an int or None) on rank 0, sent to every rank as JSON over ``get_dcp_group()`` so that
    every rank acts on rank 0's view of the files, failing every rank if rank 0 raised."""
    payload: bytes | None = None
    master_error: BaseException | None = None
    if get_world().is_master:
        try:
            payload = json.dumps({"value": fn(*args)}).encode()
        except BaseException as err:
            master_error = err
            payload = json.dumps({"error": f"{type(err).__name__}: {err}"}).encode()
    reply = json.loads(broadcast_bytes(payload, group=get_dcp_group()))
    if master_error is not None:
        raise master_error
    if "error" in reply:
        raise RuntimeError(f"Rank 0 failed while {error_context}: {reply['error']}")
    return reply["value"]


def broadcast_step_action(controller: Controller, step: int) -> StepActionType | None:
    """The pause or checkpoint the master's controller applies at ``step``, applied by every rank."""
    code = torch.tensor(STEP_ACTIONS.index(controller.update(step)), device="cuda")
    dist.broadcast(code, src=0)
    return STEP_ACTIONS[code.item()]


def get_peak_memory_across_ranks() -> tuple[float, float, float]:
    """Peak GPU memory in GiB including memory outside the caching allocator (symmetric memory, NCCL, CUDA context),
    that outside share, and the peak of live tensors plus the outside share, each maxed over ranks; every rank must
    call it. The first counts the allocator's cache, so it reads near-full whenever memory is tight; the last shows
    the real headroom."""
    free_memory, total_memory = torch.cuda.mem_get_info()
    non_torch_memory = (total_memory - free_memory - torch.cuda.memory_reserved()) / 1024**3
    peak_memory = torch.cuda.max_memory_reserved() / 1024**3 + non_torch_memory
    peak_allocated_memory = torch.cuda.max_memory_allocated() / 1024**3 + non_torch_memory
    memory = torch.tensor([peak_memory, non_torch_memory, peak_allocated_memory], device="cuda")
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    peak_memory, non_torch_memory, peak_allocated_memory = memory.tolist()
    return peak_memory, non_torch_memory, peak_allocated_memory


def print_sample(input_ids: list[int], loss_mask: list[bool], tokenizer: PreTrainedTokenizer):
    """
    Visualize the loss mask of a tokenized sample using rich.
    Reference: https://huggingface.co/Qwen/Qwen3-8B/discussions/14
    """
    text = Text()
    for token, mask in zip(tokenizer.convert_ids_to_tokens(input_ids), loss_mask):
        text.append(token.replace("Ġ", " ").replace("Ċ", "\n"), style="cyan" if mask else "white")
    rich_print(text)


# Log2 bins over token staleness: bucketizing by the edges (``right=True``) gives each token's bin
STALENESS_BIN_EDGES = [1, 2, 4, 8, 16, 32, 64]
STALENESS_BINS = ["0", "1", "2-3", "4-7", "8-15", "16-31", "32-63", "64+"]


class TensorStats:
    """Accumulates a step's tensor metrics on the GPU and reduces them across ranks once per step.

    Values are folded into a running count, sum, sum of squares, min and max per key, so memory
    stays constant however many tokens a step trains on. Each key reports mean, std, min and max
    over all its values on all ranks. Keys without any value on any rank are left out."""

    def __init__(self):
        assert dist.is_initialized(), "TensorStats requires a distributed environment"
        # Per key: count, sum, sum of squares, -min, max
        self.moments: dict[str, Tensor] = {}

    def add(
        self,
        key: str,
        values: Tensor,
        mask: Tensor | None = None,
        env_ids: Tensor | None = None,
        env_names: list[str] | None = None,
        fold_all: bool = True,
    ) -> None:
        """Fold ``values`` (where ``mask`` is set) into ``key``. With ``env_ids`` (each value's index into
        ``env_names``), fold them into ``{key}/{env}`` per env and, with ``fold_all``, into ``{key}/all``
        instead.

        Uses masked reductions instead of boolean indexing, so it never waits for the GPU."""
        # A custom loss may emit a metric on the CPU
        values = values.detach().reshape(-1).to(device="cuda", dtype=torch.float64)
        if values.numel() == 0:
            return
        mask = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.reshape(-1).to(values.device)
        if env_ids is None:
            self._fold(key, _moments(values, mask[:, None])[0])
            return
        env_ids = env_ids.reshape(-1).to(values.device)
        members = (env_ids[:, None] == torch.arange(len(env_names), device=values.device)) & mask[:, None]
        rows = _moments(values, members)
        for env_name, row in zip(env_names, rows):
            self._fold(f"{key}/{env_name}", row)
        if fold_all:
            self._fold(f"{key}/all", torch.cat([rows[:, :3].sum(0), rows[:, 3:].amax(0)]))

    def _fold(self, key: str, row: Tensor) -> None:
        if (moments := self.moments.get(key)) is None:
            self.moments[key] = row
        else:
            moments[:3] += row[:3]
            torch.maximum(moments[3:], row[3:], out=moments[3:])

    def compute_stats(self) -> dict[str, float]:
        """Reduce every key across all ranks and compute its statistics. Collective: every rank must call it."""
        gathered_keys = [json.loads(payload) for payload in all_gather_bytes(json.dumps(list(self.moments)).encode())]
        keys = sorted({key for rank_keys in gathered_keys for key in rank_keys})
        if not keys:
            return {}

        empty = torch.tensor([0, 0, 0, -math.inf, -math.inf], dtype=torch.float64, device="cuda")
        rows = torch.stack([self.moments.get(key, empty) for key in keys])
        sums, extremes = rows[:, :3].contiguous(), rows[:, 3:].contiguous()
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX)
        self.moments.clear()

        metrics = {}
        for key, (count, total, total_sq), (neg_min, max_) in zip(keys, sums.tolist(), extremes.tolist()):
            if count == 0:
                continue
            mean = total / count
            metrics[f"{key}/mean"] = mean
            # Bessel-corrected like torch.std
            variance = max(total_sq - total * mean, 0.0) / (count - 1) if count > 1 else math.nan
            metrics[f"{key}/std"] = math.sqrt(variance)
            metrics[f"{key}/min"] = -neg_min
            metrics[f"{key}/max"] = max_
        return metrics


def _moments(values: Tensor, members: Tensor) -> Tensor:
    """Count, sum, sum of squares, -min and max of ``values`` for each column of the boolean
    ``members`` [values, groups]. Plain reductions, so no atomics contend on a few addresses."""
    values = values[:, None]
    member_values = torch.where(members, values, 0.0)
    return torch.stack(
        [
            members.sum(0, dtype=torch.float64),
            member_values.sum(0),
            member_values.square().sum(0),
            torch.where(members, -values, -math.inf).amax(0),
            torch.where(members, values, -math.inf).amax(0),
        ],
        dim=1,
    )


def _is_env_tensor_stat(key: str, allowed_stats: set[str]) -> bool:
    parts = key.split("/")
    return len(parts) >= 3 and parts[-1] in allowed_stats


def filter_rl_trainer_tensor_stats_for_wandb(metrics: dict[str, float | int]) -> dict[str, float | int]:
    """Drop noisy per-token distribution keys before sending RL trainer stats to W&B."""
    skip_prefixes = ("trainer_probs/", "inference_probs/")
    mean_max_only_prefixes = (
        "is_masked/",
        "mismatch_kl/",
        "mismatch_kl_by_staleness/",
        "masked_mismatch_kl/",
        "unmasked_mismatch_kl/",
        "ref_kl/is_masked/",
        "ref_kl/masked_mismatch_kl/",
        "ref_kl/unmasked_mismatch_kl/",
    )
    out: dict[str, float | int] = {}
    for k, v in metrics.items():
        if k == "step":
            out[k] = v
            continue
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        if k.startswith("entropy/") and not _is_env_tensor_stat(k, {"mean", "std", "max"}):
            continue
        if any(k.startswith(p) for p in mean_max_only_prefixes):
            if _is_env_tensor_stat(k, {"mean", "std", "max"}):
                out[k] = v
                continue
            if not (k.endswith("/mean") or k.endswith("/max")):
                continue
        out[k] = v
    return out


MEMORY_SNAPSHOT_MAX_ENTRIES = 100000


class MemoryProfiler:
    def __init__(self, step_num: int, snapshot_path: Path):
        torch.cuda.memory._record_memory_history(max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES)
        self.logger = get_logger()
        snapshot_path.mkdir(parents=True, exist_ok=True)
        self.snapshot_path = snapshot_path
        self.step_num = step_num

    def step(self):
        self.logger.info(f"Dumping memory snapshot at step {self.step_num} at {self.snapshot_path}")
        begin = time.monotonic()
        step_folder = self.snapshot_path / f"step_{self.step_num}"
        step_folder.mkdir(parents=True, exist_ok=True)
        file_path = step_folder / f"rank_{get_world().rank}.pickle"
        with open(file_path, "wb") as output:
            pickle.dump(torch.cuda.memory._snapshot(), output)
        self.logger.info(
            f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds, load {file_path} at https://docs.pytorch.org/memory_viz to visualize the memory usage"
        )
        self.step_num += 1
