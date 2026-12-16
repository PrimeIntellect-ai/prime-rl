import hashlib
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Shard

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import get_fp32_modules
from prime_rl.trainer.models.layers.quantized_weights import QuantizedMaster
from prime_rl.utils.logger import get_logger

# Process large shards in bounded chunks so peak scratch memory stays <= ~64 MiB regardless of model size.
_CHUNK_SIZE = 1 << 23  # 8,388,608 elements

# Signed int32 equivalents of the uint32 constants in lowbias32 and IEEE-754 bit masks.
_HASH_MUL1 = 0x7FEB352D
_HASH_MUL2 = 0x846CA68B - (1 << 32)
_UPPER_16_MASK = -0x10000  # 0xFFFF0000
_EXP_MASK = 0x7F800000
_MANTISSA_MASK = 0x007FFFFF


def _to_signed_i32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def _hash_u16(indices: Tensor, seed: int) -> Tensor:
    """Stateless 16-bit uniform hash (lowbias32) matching ``kernel.cpp`` bit-for-bit on CPU and CUDA."""
    x = indices + _to_signed_i32(seed)
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * _HASH_MUL1
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * _HASH_MUL2
    x = x ^ ((x >> 16) & 0xFFFF)
    return x & 0xFFFF


def parameter_rounding_seed(name: str, param: Tensor) -> int:
    """Deterministic 32-bit per-shard seed for stochastic rounding.

    Includes only ``Shard`` placements of a ``DTensor`` so replicated peers (HSDP ``dp_replicate``, CP, or
    replicated parameters) compute identical rounded weights while disjoint shards use independent thresholds.
    """
    shard_coord: tuple[int, ...] = ()
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        shard_coord = tuple(
            mesh.get_local_rank(dim) for dim, placement in enumerate(param.placements) if isinstance(placement, Shard)
        )
    digest = hashlib.blake2b(f"{name}:{shard_coord}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _unwrap_local_tensor(param: Tensor) -> Tensor:
    local = param.to_local() if isinstance(param, DTensor) else param.data
    if isinstance(local, QuantizedMaster):
        local = local._tensor
    return local


@torch.no_grad()
def stochastic_round_bf16_into(
    dst: Tensor,
    src: Tensor,
    seed: int,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> Tensor:
    """Round FP32 ``src`` into BF16 ``dst`` using unbiased deterministic stochastic rounding."""
    if src.dtype != torch.float32:
        raise TypeError(f"Expected float32 source tensor, got {src.dtype}")
    if dst.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16 destination tensor, got {dst.dtype}")
    if src.numel() != dst.numel():
        raise ValueError(f"Shape mismatch: src has {src.numel()} elements, dst has {dst.numel()}")
    numel = src.numel()
    if numel == 0:
        return dst

    src_flat = src.contiguous().view(-1)
    dst_contiguous = dst.is_contiguous()
    dst_flat = dst.view(-1) if dst_contiguous else torch.empty(numel, dtype=torch.bfloat16, device=dst.device)

    max_chunk = min(numel, chunk_size)
    idx_buf = torch.arange(max_chunk, dtype=torch.int32, device=src.device)
    for offset in range(0, numel, chunk_size):
        end = min(offset + chunk_size, numel)
        length = end - offset
        chunk = src_flat[offset:end]
        bits = chunk.view(torch.int32)
        r = _hash_u16(idx_buf[:length], (seed + offset) & 0xFFFFFFFF)
        is_finite = (bits & _EXP_MASK) != _EXP_MASK
        rounded_bits = torch.where(is_finite, (bits + r) & _UPPER_16_MASK, bits)
        rounded_bf16 = rounded_bits.view(torch.float32).to(torch.bfloat16)
        dst_flat[offset:end].copy_(rounded_bf16, non_blocking=dst.device != src.device)

    if not dst_contiguous:
        dst.copy_(dst_flat.view_as(dst))
    return dst


class WeightRounder:
    """No-op weight rounder (used for round-to-nearest, BF16 masters, and full offload)."""

    def apply(self) -> None:
        pass

    def restore(self) -> None:
        pass

    @contextmanager
    def masters(self) -> Iterator[None]:
        """Temporarily expose exact FP32 master weights (for optimizer step or checkpointing)."""
        yield


class StochasticWeightRounder(WeightRounder):
    """Exact-BF16 served weight storage with lossless FP32 master restoration.

    Stores the stochastically rounded BF16 value (exact in FP32, low 16 mantissa bits zero) inside each trainable
    FP32 parameter during forward, backward, and weight broadcasts so trainer and inference evaluate bit-identical
    weights. The truncated low 16 bits are kept in a single CPU ``uint16`` slab (2 bytes/param, 0 GPU VRAM), and
    deterministic thresholds let ``restore()`` recover every FP32 master bit-for-bit before ``optimizer.step()``
    and checkpoint saves.
    """

    def __init__(
        self,
        entries: list[tuple[Tensor, int]],
        *,
        chunk_size: int = _CHUNK_SIZE,
    ):
        self._chunk_size = chunk_size
        self._applied = False
        self._entries: list[tuple[Tensor, int, Tensor]] = []

        total_numel = sum(tensor.numel() for tensor, _ in entries)
        use_pinned = any(tensor.is_cuda for tensor, _ in entries)
        slab = torch.empty(total_numel, dtype=torch.uint16, device="cpu", pin_memory=use_pinned)

        offset = 0
        for tensor, seed in entries:
            numel = tensor.numel()
            self._entries.append((tensor, seed, slab[offset : offset + numel]))
            offset += numel

    @torch.no_grad()
    def apply(self) -> None:
        """Replace FP32 master storage in-place with stochastically rounded exact-BF16 values."""
        if self._applied or not self._entries:
            self._applied = True
            return

        idx_cache: dict[torch.device, Tensor] = {}
        max_chunk = min(max(t.numel() for t, _, _ in self._entries), self._chunk_size)

        for tensor, seed, low_bits_cpu in self._entries:
            numel = tensor.numel()
            if numel == 0:
                continue
            contiguous = tensor.is_contiguous()
            flat = tensor.view(-1) if contiguous else tensor.contiguous().view(-1)
            device = flat.device
            idx_buf = idx_cache.get(device)
            if idx_buf is None:
                idx_buf = torch.arange(max_chunk, dtype=torch.int32, device=device)
                idx_cache[device] = idx_buf

            for offset in range(0, numel, self._chunk_size):
                end = min(offset + self._chunk_size, numel)
                length = end - offset
                bits = flat[offset:end].view(torch.int32)
                low_bits_cpu[offset:end].copy_((bits & 0xFFFF).to(torch.uint16), non_blocking=device.type == "cuda")
                r = _hash_u16(idx_buf[:length], (seed + offset) & 0xFFFFFFFF)
                is_finite = (bits & _EXP_MASK) != _EXP_MASK
                bits.copy_(torch.where(is_finite, (bits + r) & _UPPER_16_MASK, bits))

            if not contiguous:
                tensor.copy_(flat.view_as(tensor))

        self._applied = True

    @torch.no_grad()
    def restore(self) -> None:
        """Restore bit-exact FP32 master weights from the rounded storage and saved low 16 bits."""
        if not self._applied or not self._entries:
            self._applied = False
            return

        idx_cache: dict[torch.device, Tensor] = {}
        max_chunk = min(max(t.numel() for t, _, _ in self._entries), self._chunk_size)

        for tensor, seed, low_bits_cpu in self._entries:
            numel = tensor.numel()
            if numel == 0:
                continue
            contiguous = tensor.is_contiguous()
            flat = tensor.view(-1) if contiguous else tensor.contiguous().view(-1)
            device = flat.device
            idx_buf = idx_cache.get(device)
            if idx_buf is None:
                idx_buf = torch.arange(max_chunk, dtype=torch.int32, device=device)
                idx_cache[device] = idx_buf

            for offset in range(0, numel, self._chunk_size):
                end = min(offset + self._chunk_size, numel)
                length = end - offset
                q_bits = flat[offset:end].view(torch.int32)
                m_lo = low_bits_cpu[offset:end].to(device=device, non_blocking=device.type == "cuda").to(torch.int32)
                r = _hash_u16(idx_buf[:length], (seed + offset) & 0xFFFFFFFF)
                carried = ((m_lo + r) >= 0x10000).to(torch.int32)
                is_nan = ((q_bits & _EXP_MASK) == _EXP_MASK) & ((q_bits & _MANTISSA_MASK) != 0)
                restored = torch.where(is_nan, q_bits, (q_bits - (carried << 16)) | m_lo)
                q_bits.copy_(restored)

            if not contiguous:
                tensor.copy_(flat.view_as(tensor))

        self._applied = False

    @contextmanager
    def masters(self) -> Iterator[None]:
        was_applied = self._applied
        if was_applied:
            self.restore()
        try:
            yield
        finally:
            if was_applied:
                self.apply()


def setup_weight_rounder(model: nn.Module, config: TrainerModelConfig) -> WeightRounder:
    """Create the weight rounder for ``model``.

    Full offload performs stochastic rounding directly when writing its persistent BF16 compute weights from the CPU
    FP32 masters, so it uses the no-op rounder here.
    """
    if config.weight_rounding != "stochastic" or config.optimization_dtype != "float32" or config.offload == "full":
        return WeightRounder()

    fp32_param_ids = {id(param) for module in get_fp32_modules(model) for param in module.parameters()}
    entries: list[tuple[Tensor, int]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in fp32_param_ids:
            continue
        local = _unwrap_local_tensor(param)
        if local.dtype != torch.float32 or local.numel() == 0:
            continue
        entries.append((local, parameter_rounding_seed(name, param)))

    if not entries:
        return WeightRounder()

    low_bits_gib = sum(tensor.numel() * 2 for tensor, _ in entries) / 1024**3
    get_logger().info(
        f"Enabled stochastic FP32->BF16 weight rounding for {len(entries)} parameters "
        f"({low_bits_gib:.2f} GiB CPU uint16 residual)"
    )
    return StochasticWeightRounder(entries)
