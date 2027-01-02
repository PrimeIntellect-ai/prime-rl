"""One host copy of a CPU-offloaded Qwen4Exp PLE table for all engines of a node.

vLLM pins a private copy of the n-gram table in every engine that offloads it to the CPU (40.96 GB for Qwen4-35B-A3B,
which torch's pinned allocator rounds up to 64 GiB), and shares it only between the data parallel ranks of one engine.
An engine of independent rank servers (8 TP1 servers on a node) therefore pins eight copies. With
``PRIME_SHARED_PLE_KEY`` set, every process with that key maps its TP shard of the table from one /dev/shm file per
NUMA node instead, pinned with ``cudaHostRegister`` so that the UVA lookups stay as they are.

Every engine still loads and updates its table: the processes write identical bytes into the same memory, so no engine
waits for another, and an engine serves only after its own copy completed.
"""

import atexit
import ctypes
import fcntl
import functools
import glob
import mmap
import os
import platform

import numpy as np
import torch

SHARED_PLE_KEY_VAR = "PRIME_SHARED_PLE_KEY"
SHM_DIR = "/dev/shm"
FILE_PREFIX = "prime_rl_ple_"


def gpu_numa_node() -> int:
    """NUMA node of the current GPU's PCI device, 0 if the kernel does not say."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    try:
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            return max(int(f.read()), 0)
    except (OSError, ValueError):
        return 0


def prefer_numa_node(address: int, num_bytes: int, node: int) -> None:
    """Place the pages of a mapping that are not faulted in yet on ``node`` (mbind MPOL_PREFERRED)."""
    sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    if sys_mbind is None:
        return
    mask = ctypes.c_ulong(1 << node)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.syscall(
        ctypes.c_long(sys_mbind),
        ctypes.c_void_p(address),
        ctypes.c_ulong(num_bytes),
        ctypes.c_int(1),  # MPOL_PREFERRED
        ctypes.byref(mask),
        ctypes.c_ulong(node + 2),
        ctypes.c_uint(0),
    )


def _unlink_if_last(fd: int, path: str) -> None:
    """Remove the table's file when no other process holds it (each holder keeps a shared lock)."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def remove_unheld_tables() -> None:
    """Remove the tables that no process holds: those of engines that were killed before they could remove them."""
    for path in glob.glob(os.path.join(SHM_DIR, FILE_PREFIX + "*")):
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.unlink(path)
        except OSError:
            pass
        finally:
            os.close(fd)


def shared_host_table(name: str, num_bytes: int) -> torch.Tensor:
    """A pinned uint8 view of the node's /dev/shm table ``name``, created on first use."""
    remove_unheld_tables()
    path = os.path.join(SHM_DIR, FILE_PREFIX + name)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_SH)
    if os.fstat(fd).st_size < num_bytes:
        os.ftruncate(fd, num_bytes)
    mapping = mmap.mmap(fd, num_bytes, flags=mmap.MAP_SHARED)
    owner = np.frombuffer(mapping, dtype=np.uint8)
    prefer_numa_node(owner.ctypes.data, num_bytes, gpu_numa_node())
    result = torch.cuda.cudart().cudaHostRegister(owner.ctypes.data, num_bytes, 0)
    if result.value != 0:
        raise RuntimeError(f"cudaHostRegister of the shared PLE table {path} failed: {result}")
    atexit.register(_unlink_if_last, fd, path)
    table = torch.from_numpy(owner)
    if not table.is_pinned():
        raise RuntimeError(f"cudaHostRegister did not pin the shared PLE table {path}")
    return table


def remove_shared_tables(key: str) -> None:
    """Remove the tables of ``key`` that a killed process left behind. Call it after every process using them exited."""
    for path in glob.glob(os.path.join(SHM_DIR, f"{FILE_PREFIX}{key}_*")):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def patch_shared_host_ple() -> None:
    """Allocate Qwen4Exp's pinned-host PLE tables from the node's shared files when ``PRIME_SHARED_PLE_KEY`` is set."""
    key = os.environ.get(SHARED_PLE_KEY_VAR)
    if not key:
        return
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding

    original = Qwen4ExpPLEPinnedHostEmbedding.allocate_embedding_weight
    if getattr(original, "_prime_rl_shared", False):
        return

    @functools.wraps(original)
    def allocate_embedding_weight(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
        # Subclasses keep their own storage (vLLM's DP-shared, host-staged and disk tables)
        if type(self) is not Qwen4ExpPLEPinnedHostEmbedding or torch.get_default_device().type == "meta":
            return original(self, num_embeddings, embedding_dim, dtype)
        shard = self.shard_indices
        name = (
            f"{key}_{shard.org_vocab_start_index}-{shard.org_vocab_end_index}"
            f"_{num_embeddings}x{embedding_dim}_{str(dtype).removeprefix('torch.')}_numa{gpu_numa_node()}"
        )
        table = shared_host_table(name, num_embeddings * embedding_dim * dtype.itemsize)
        return table.view(dtype).view(num_embeddings, embedding_dim)

    allocate_embedding_weight._prime_rl_shared = True
    Qwen4ExpPLEPinnedHostEmbedding.allocate_embedding_weight = allocate_embedding_weight
