"""Evict checkpoint pages with posix_fadvise, check page residency with mincore, or populate clean page cache.

Prefer ``--fill-from`` (``fill_cache_from_paths``) as the default way to create clean page-cache pressure: reading
existing large files populates ``inactive_file`` without local disk writes or temporary files to clean up. Use
``--fill-dir`` only when no large readable files are available; disk writes are split into ~1 GiB files with per-file
``fsync``, capped at 256 GiB per run unless ``--allow-large-fill`` is passed, and automatically removed on exit
(including ``SIGTERM`` and ``KeyboardInterrupt``) unless ``--keep-fill`` is specified.
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

GIB = 1 << 30
MIB = 1 << 20
MAX_WRITE_FILL_GIB = 256.0
DEFAULT_FILL_FILE_MIB = 1024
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


def _cleanup_paths(paths: list[Path]) -> int:
    removed = 0
    for path in paths:
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    return removed


def fill_cache_from_dir(
    fill_dir: Path,
    target_gib: float,
    *,
    file_size_bytes: int = DEFAULT_FILL_FILE_MIB * MIB,
    allow_large_fill: bool = False,
    keep_fill: bool = False,
) -> tuple[int, int, int]:
    """Write temporary ~1 GiB files in fill_dir with per-file fsync, cleaning up on exit unless keep_fill is set.

    Prefer ``fill_cache_from_paths`` whenever existing large files are available so no disk writes are needed.
    Returns ``(bytes_written, files_written, files_removed)``.
    """
    if target_gib > MAX_WRITE_FILL_GIB and not allow_large_fill:
        raise ValueError(
            f"Refusing to write {target_gib:.2f} GiB (> {MAX_WRITE_FILL_GIB:.0f} GiB cap) to local disk. "
            "Prefer --fill-from to read existing large files into page cache without disk writes, "
            "or pass --allow-large-fill explicitly."
        )
    if file_size_bytes <= 0:
        raise ValueError(f"file_size_bytes must be positive, got {file_size_bytes}")

    fill_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = max(1, int(round(target_gib * GIB)))
    sizes = [min(file_size_bytes, target_bytes - offset) for offset in range(0, target_bytes, file_size_bytes)]
    chunk = b"\xab" * (16 * MIB)
    pid = os.getpid()

    created_files: list[Path] = []
    stop_event = threading.Event()
    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()

    if is_main_thread:

        def _handle_sigterm(signum: int, _frame: object) -> None:
            stop_event.set()
            raise SystemExit(128 + signum)

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    total_written = 0
    files_written = 0
    files_removed = 0
    try:
        for idx, file_bytes in enumerate(sizes):
            if stop_event.is_set():
                break
            path = fill_dir / f"cache_fill_{pid}_{idx:04d}.bin"
            created_files.append(path)
            written = 0
            with open(path, "wb") as f:
                while written < file_bytes:
                    if stop_event.is_set():
                        break
                    n = min(len(chunk), file_bytes - written)
                    f.write(chunk if n == len(chunk) else chunk[:n])
                    written += n
                f.flush()
                if not stop_event.is_set():
                    os.fsync(f.fileno())
            total_written += written
            files_written += 1
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if not keep_fill:
            files_removed = _cleanup_paths(created_files)

    return total_written, files_written, files_removed


def fill_cache_from_paths(paths: list[Path], target_gib: float, workers: int = 8) -> int:
    """Default cache-pressure method: read existing unrelated files sequentially into page cache without disk writes."""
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
    parser.add_argument(
        "--fill-from",
        type=Path,
        nargs="*",
        default=None,
        help="Preferred: existing unrelated paths to read into page cache (no disk writes)",
    )
    parser.add_argument(
        "--fill-dir",
        type=Path,
        default=None,
        help="Fallback: directory for temporary ~1 GiB filler files (capped at 256 GiB, auto-cleaned on exit)",
    )
    parser.add_argument("--fill-gib", type=float, default=0.0, help="Target GiB of clean page cache to populate")
    parser.add_argument(
        "--fill-file-mib",
        type=int,
        default=DEFAULT_FILL_FILE_MIB,
        help=f"Per-file size in MiB for --fill-dir writes (default: {DEFAULT_FILL_FILE_MIB} MiB = 1 GiB)",
    )
    parser.add_argument(
        "--allow-large-fill",
        action="store_true",
        help=f"Override the {MAX_WRITE_FILL_GIB:.0f} GiB safety cap on --fill-dir writes",
    )
    parser.add_argument(
        "--keep-fill",
        action="store_true",
        help="Keep --fill-dir temporary files after exit (requires --cleanup-fill-dir afterward)",
    )
    parser.add_argument("--cleanup-fill-dir", type=Path, default=None, help="Delete temporary cache_fill_*.bin files")
    args = parser.parse_args()

    if args.cleanup_fill_dir is not None:
        removed = _cleanup_paths(sorted(args.cleanup_fill_dir.glob("cache_fill_*.bin")))
        print(f"Removed {removed} temporary filler files from {args.cleanup_fill_dir}")

    if args.fill_gib > 0:
        if args.fill_from:
            read_bytes = fill_cache_from_paths(args.fill_from, args.fill_gib)
            print(f"Populated page cache by reading {read_bytes / GIB:.2f} GiB from unrelated files")
        elif args.fill_dir is not None:
            try:
                written_bytes, files_written, files_removed = fill_cache_from_dir(
                    args.fill_dir,
                    args.fill_gib,
                    file_size_bytes=args.fill_file_mib * MIB,
                    allow_large_fill=args.allow_large_fill,
                    keep_fill=args.keep_fill,
                )
            except ValueError as exc:
                parser.error(str(exc))
            action = (
                f"kept {files_written} files (--keep-fill)"
                if args.keep_fill
                else f"auto-removed {files_removed}/{files_written} files on exit"
            )
            print(f"Wrote {written_bytes / GIB:.4f} GiB ({files_written} files) via {args.fill_dir}; {action}")
        else:
            parser.error("--fill-gib requires --fill-from (preferred) or --fill-dir")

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
