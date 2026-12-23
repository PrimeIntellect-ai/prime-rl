"""Stage the pinned router on storage-free router pods in this experiment."""

import hashlib
import itertools
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from fastapi import FastAPI

SHA256 = "63cfd8c4392cc9b31d2257cce384fedb7c14993ae4e99b8394911b1bb81a54c1"
SIZE = 36103840
PATH = "/_inline_router_build/" + SHA256
VOLUME = Path("/volume/router-builds")


def verify(binary: bytes) -> None:
    if len(binary) != SIZE or hashlib.sha256(binary).hexdigest() != SHA256:
        raise RuntimeError("Inline image router failed its SHA-256 integrity check")


def install_route(app: "FastAPI") -> None:
    """Only serve this exact public-code build to the in-job router. No path or query inputs."""
    from fastapi import Response

    source = VOLUME / SHA256 / "vllm-router"
    if not source.is_file():
        return

    @app.get(PATH, include_in_schema=False)
    def router_build() -> Response:
        with source.open("rb") as f:
            data = f.read(SIZE + 1)
        verify(data)
        return Response(content=data, media_type="application/octet-stream")


def stage(root: Path, engines: list[str], timeout: float = 4200) -> str:
    """Wait for a reachable worker if the local pod does not mount the volume."""
    source = root / SHA256 / "vllm-router"
    if source.is_file():
        with source.open("rb") as f:
            binary = f.read(SIZE + 1)
    else:
        binary = fetch(engines, timeout)
    verify(binary)
    executable = Path(tempfile.mkdtemp(prefix="pd-inline-")) / "vllm-router"
    executable.write_bytes(binary)
    executable.chmod(0o700)
    return os.fspath(executable)


def fetch(engines: list[str], timeout: float) -> bytes:
    if not engines:
        raise ValueError("No inference workers configured")
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(45, connect=3)) as client:
        for i, url in enumerate(itertools.cycle(engines)):
            if time.monotonic() >= deadline:
                break
            try:
                with client.stream("GET", url.rstrip("/") + PATH, headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    if response.headers.get("content-length") != str(SIZE):
                        raise RuntimeError("Unexpected inline router build size")
                    return response.read()
            except httpx.HTTPError as error:
                if i % 12 == 0:
                    print(f"Waiting for an engine to stage the inline router ({type(error).__name__})", flush=True)
                time.sleep(5)
    raise TimeoutError("Inference workers did not supply the pinned router build")
