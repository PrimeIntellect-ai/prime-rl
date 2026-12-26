"""Evict checkpoint pages with posix_fadvise, check page residency with mincore, or populate clean page cache."""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

GIB = 1 << 30
MIB = 1 << 20
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIBC.munmap.restype = ctypes.c_int
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_LIBC.mincore.restype = ctypes.c_int
_MAP_FAILED = ctypes.c_void_p(-1).value


def _safetensors_files(model_dir: Path) -> list[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No *.safetensors files found under {model_dir}")
    return files


def evict_files(files: list[Path]) -> int:
    total_bytes = 0
    for path in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
            total_bytes += size
        finally:
            os.close(fd)
    return total_bytes


def check_residency(files: list[Path]) -> tuple[int, int]:
    total_pages = 0
    resident_pages = 0
    for path in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size == 0:
                continue
            num_pages = (size + _PAGE_SIZE - 1) // _PAGE_SIZE
            total_pages += num_pages
            addr = _LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr == _MAP_FAILED:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), str(path))
            try:
                vec = np.empty(num_pages, dtype=np.uint8)
                rc = _LIBC.mincore(
                    ctypes.c_void_p(addr),
                    ctypes.c_size_t(size),
                    vec.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(path))
                resident_pages += int(np.count_nonzero(vec & 1))
            finally:
                _LIBC.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
        finally:
            os.close(fd)
    return resident_pages, total_pages


def _read_file_sequentially(path: Path, max_bytes: int | None = None) -> int:
    read_total = 0
    chunk_size = 16 * MIB
    with open(path, "rb") as f:
        while True:
            to_read = chunk_size if max_bytes is None else min(chunk_size, max_bytes - read_total)
            if to_read <= 0:
                break
            buf = f.read(to_read)
            if not buf:
                break
            read_total += len(buf)
    return read_total


def fill_cache_from_dir(fill_dir: Path, target_gib: float, num_files: int = 8, workers: int = 8) -> int:
    """Create temporary files in fill_dir and fsync so clean inactive_file sits in page cache."""
    fill_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_gib * GIB)
    per_file = (target_bytes + num_files - 1) // num_files
    chunk = b"\xab" * (16 * MIB)

    def _write_one(idx: int) -> int:
        path = fill_dir / f"cache_fill_{idx:02d}.bin"
        written = 0
        with open(path, "wb") as f:
            while written < per_file:
                n = min(len(chunk), per_file - written)
                f.write(chunk if n == len(chunk) else chunk[:n])
                written += n
            f.flush()
            os.fsync(f.fileno())
        return written

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(_write_one, range(num_files)))


def fill_cache_from_paths(paths: list[Path], target_gib: float, workers: int = 8) -> int:
    """Read existing unrelated files once sequentially into page cache up to target_gib."""
    target_bytes = int(target_gib * GIB)
    selected: list[tuple[Path, int]] = []
    planned = 0
    for root in paths:
        candidates = sorted(root.rglob("*")) if root.is_dir() else [root]
        for p in candidates:
            if planned >= target_bytes:
                break
            if not p.is_file():
                continue
            size = p.stat().st_size
            if size < MIB:
                continue
            take = min(size, target_bytes - planned)
            selected.append((p, take))
            planned += take

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(lambda item: _read_file_sequentially(item[0], item[1]), selected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None, help="Local model directory containing *.safetensors")
    parser.add_argument("--evict", action="store_true", help="Evict model safetensors pages with POSIX_FADV_DONTNEED")
    parser.add_argument("--check", action="store_true", help="Check model safetensors page residency with mincore")
    parser.add_argument(
        "--require-cold",
        action="store_true",
        help="Raise an error when --check finds any resident checkpoint pages",
    )
    parser.add_argument("--fill-dir", type=Path, default=None, help="Directory for temporary local cache-fill files")
    parser.add_argument("--fill-from", type=Path, nargs="*", default=None, help="Unrelated paths to read into cache")
    parser.add_argument("--fill-gib", type=float, default=0.0, help="Target GiB of clean page cache to populate")
    parser.add_argument("--cleanup-fill-dir", type=Path, default=None, help="Delete temporary cache_fill_*.bin files")
    args = parser.parse_args()

    if args.cleanup_fill_dir is not None:
        removed = 0
        for p in sorted(args.cleanup_fill_dir.glob("cache_fill_*.bin")):
            p.unlink(missing_ok=True)
            removed += 1
        print(f"Removed {removed} temporary filler files from {args.cleanup_fill_dir}")

    if args.fill_gib > 0:
        if args.fill_from:
            read_bytes = fill_cache_from_paths(args.fill_from, args.fill_gib)
            print(f"Populated page cache by reading {read_bytes / GIB:.2f} GiB from unrelated files")
        elif args.fill_dir is not None:
            read_bytes = fill_cache_from_dir(args.fill_dir, args.fill_gib)
            print(f"Populated page cache with {read_bytes / GIB:.2f} GiB via {args.fill_dir}")
        else:
            parser.error("--fill-gib requires either --fill-from or --fill-dir")

    if args.model_dir is not None:
        files = _safetensors_files(args.model_dir)
        if args.evict:
            total = evict_files(files)
            print(f"Evicted {len(files)} safetensors files ({total / GIB:.2f} GiB) via POSIX_FADV_DONTNEED")
        if args.check:
            resident, total = check_residency(files)
            pct = (100.0 * resident / total) if total else 0.0
            res_mib = (resident * _PAGE_SIZE) / MIB
            print(
                f"mincore residency: {resident}/{total} pages ({res_mib:.2f} MiB, {pct:.4f}%) "
                f"across {len(files)} safetensors files"
            )
            if args.require_cold and resident != 0:
                raise RuntimeError(
                    f"Checkpoint is not cold: {resident}/{total} pages ({res_mib:.2f} MiB) remain resident"
                )


if __name__ == "__main__":
    main()
