"""One request per asset type, without a separate build step.

Only the HTML is revalidated on every navigation. Versioned subresources
can be reused even over a slow tunnel. Keep the original files available
too (in particular the search worker) and revalidate those on every load.
"""

import base64
import gzip
import hashlib
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pyzstd
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from prime_rl.dashboard.compression import encoding
from prime_rl.dashboard.discovery import directory_map

SCRIPTS = (
    "vendor/uPlot.iife.min.js",
    "metrics.js",
    "tokens.js",
    "pages.js",
    "replay.js",
    "timeline.js",
    "log-search.js",
    "logs.js",
    "config.js",
    "config-view.js",
    "app.js",
)
STYLES = ("vendor/uPlot.min.css", "style.css")
ICON = "butterfly-white.svg"
WORKERS = ("config.js", "log-search.js")


@dataclass
class Asset:
    body: bytes
    mime: str

    def __post_init__(self):
        self._compression = threading.Lock()
        self.version = hashlib.sha256(self.body).hexdigest()[:24]

    @cached_property
    def policy(self) -> str:
        # Include the exact inline prefetch script, with HTML newline normalization.
        script = self.body.partition(b"<script>")[2].partition(b"</script>")[0]
        script = script.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest = base64.b64encode(hashlib.sha256(script).digest()).decode("ascii")
        return (
            f"script-src 'self' 'sha256-{digest}'; worker-src 'self'; connect-src 'self' blob:; "
            "object-src 'none'; base-uri 'none'; img-src 'self' data:; form-action 'self'"
        )

    # The first HTML response only needs version hashes. Compress a bundle
    # when the browser requests it, and only for the negotiated encoding.
    @cached_property
    def gzip_body(self) -> bytes:
        return gzip.compress(self.body, compresslevel=5, mtime=0)

    @cached_property
    def zstd_body(self) -> bytes:
        return pyzstd.compress(self.body, 5)

    def serve(self, request: Request, versioned: bool) -> Response:
        current = versioned and request.query_params.get("v") == self.version
        etag = f'"{self.version}"'
        headers = {
            "Vary": "Accept-Encoding",
            "ETag": f"W/{etag}",
            "Cache-Control": "private, max-age=31536000, immutable" if current else "no-cache",
        }
        if self.mime == "text/html":
            headers["Content-Security-Policy"] = self.policy
            headers["Referrer-Policy"] = "no-referrer"
        tags = request.headers.get("if-none-match", "")
        if any(tag.strip().removeprefix("W/") in (etag, "*") for tag in tags.split(",")):
            return Response(status_code=304, headers=headers)
        body = self.body
        if codec := encoding(request.headers):
            # cached_property can compute the same body once per competing
            # request. Share one compression workspace across a cold burst.
            with self._compression:
                body = self.zstd_body if codec == "zstd" else self.gzip_body
            headers["Content-Encoding"] = codec
        return Response(body, media_type=self.mime, headers=headers)


class Originals(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        if path.endswith(".html"):
            response.headers["Content-Security-Policy"] = "script-src 'self'; object-src 'none'; base-uri 'none'"
        return response


def mount_assets(app: FastAPI, root: Path) -> None:
    paths = [root / name for name in ("index.html", ICON, *SCRIPTS, *STYLES)]
    # A single build at a time. The static files can be on a different
    # mount from the runs, so do not queue behind a directory scan.
    lock = threading.Lock()

    def build() -> dict[str, Asset]:
        # Worker scripts also appear in dashboard.js. Use the same
        # bytes for both so a refresh cannot mix two copies of a worker.
        source = dict(zip(paths, directory_map(paths, Path.read_bytes, gate=nullcontext()), strict=True))

        def join(names, separator=b"\n"):
            return separator.join(source[root / name] for name in names)

        files = {
            "dashboard.js": Asset(join(SCRIPTS, b"\n;\n"), "text/javascript"),
            "dashboard.css": Asset(join(STYLES), "text/css"),
            ICON: Asset(source[root / ICON], "image/svg+xml"),
            **{worker: Asset(source[root / worker], "text/javascript") for worker in WORKERS},
        }
        page = source[root / "index.html"]
        for name, asset in files.items():
            url = f"static/{name}"
            page = page.replace(url.encode(), f"{url}?v={asset.version}".encode())
        files["index.html"] = Asset(page, "text/html")
        return files

    stamp = None
    checked = 0
    files = {}

    def serve(request: Request) -> Response:
        nonlocal stamp, files, checked
        name = request.url.path.rsplit("/", 1)[-1]
        asset = files.get(name)
        # The HTML just validated this version. Avoid another metadata
        # round trip per file on shared filesystems.
        if asset is not None and request.query_params.get("v") == asset.version:
            return asset.serve(request, True)
        requested = time.monotonic_ns()
        with lock:
            # Only share a scan that started after this request arrived.
            if checked <= requested:
                started = time.monotonic_ns()
                current = tuple(
                    (s.st_dev, s.st_ino, s.st_ctime_ns, s.st_mtime_ns, s.st_size)
                    for s in directory_map(paths, Path.stat, gate=nullcontext())
                )
                if current != stamp:
                    files = build()
                    stamp = current
                checked = started
            asset = files[name or "index.html"]
        return asset.serve(request, bool(name))

    generated = ("dashboard.js", "dashboard.css", ICON, *WORKERS)
    for path in ("/", *(f"/static/{name}" for name in generated)):
        app.add_api_route(path, serve, methods=["GET", "HEAD"], include_in_schema=False)
    app.mount("/static", Originals(directory=root), name="static")
