"""HTTP and reload contracts for the versioned dashboard shell."""

import asyncio
import base64
import hashlib
import os
import re
import shutil

import httpx
import pyzstd
from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from prime_rl.dashboard import assets, server
from prime_rl.dashboard.compression import Compression, _encoder, encoding


def urls(page):
    return dict(re.findall(r'(?:href|src)="(static/[^"?]+)(\?v=[0-9a-f]+)"', page.text))


def test_burst_of_cold_requests_compresses_one_copy(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from fastapi import Request

    script = assets.Asset(b"const value = 123;\n" * 4096, "text/javascript")
    original = pyzstd.compress
    started, finish = threading.Event(), threading.Event()
    callers = threading.Barrier(8)
    calls = []

    def compress(*args):
        calls.append(1)
        started.set()
        assert finish.wait(timeout=5)
        return original(*args)

    def fetch():
        request = Request({"type": "http", "headers": [(b"accept-encoding", b"zstd")], "query_string": b""})
        callers.wait(timeout=5)
        return script.serve(request, False)

    monkeypatch.setattr(pyzstd, "compress", compress)
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = [pool.submit(fetch) for _ in range(8)]
        try:
            assert started.wait(timeout=5)
        finally:
            finish.set()
        bodies = [reply.result().body for reply in replies]
    assert calls == [1]
    assert all(body is bodies[0] for body in bodies)
    assert pyzstd.decompress(bodies[0]) == script.body


def test_each_worker_and_embedded_copy_come_from_one_read(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / "static"
    shutil.copytree(server.STATIC_DIR, root)
    app = FastAPI()
    assets.mount_assets(app, root)
    original = Path.read_bytes
    worker = root / "config.js"
    seen = []

    def refresh(path):
        raw = original(path)
        if path == worker and not seen:
            seen.append(raw)
            worker.write_bytes(raw + b"\n// next version")
        return raw

    monkeypatch.setattr(Path, "read_bytes", refresh)
    with TestClient(app) as client:
        first = client.get("/")
        urls1 = urls(first)
        before = client.get("static/dashboard.js" + urls1["static/dashboard.js"]).content
        assert seen[0] in before and original(worker) not in before
        # The HTML pins the same content hash for its standalone worker.
        assert assets.Asset(seen[0], "text/javascript").version in first.text
        latest = urls(client.get("/"))
        assert latest["static/dashboard.js"] != urls1["static/dashboard.js"]
        after = client.get("static/dashboard.js" + latest["static/dashboard.js"]).content
        assert original(worker) in after


def test_immutable_only_for_current_asset_versions(tmp_path):
    root = tmp_path / "static"
    shutil.copytree(server.STATIC_DIR, root)
    app = FastAPI()
    assets.mount_assets(app, root)
    with TestClient(app, base_url="http://local.test/proxy/", root_path="/proxy") as client:
        index = client.get("")
        assert index.status_code == 200
        assert index.headers["cache-control"] == "no-cache"
        policy = index.headers["content-security-policy"]
        script = re.search(rb"<script>(.*?)</script>", index.content, re.DOTALL)[1]
        digest = base64.b64encode(hashlib.sha256(script.replace(b"\r\n", b"\n")).digest()).decode()
        assert f"script-src 'self' 'sha256-{digest}'" in policy
        assert "worker-src 'self'" in policy and "unsafe-inline" not in policy
        assert client.head("").headers["content-security-policy"] == policy
        assert index.headers["referrer-policy"] == "no-referrer"
        original = urls(index)
        assert set(original) == {"static/dashboard.js", "static/dashboard.css", "static/butterfly-white.svg"}
        cached = client.get("", headers={"If-None-Match": index.headers["etag"]})
        assert cached.status_code == 304 and cached.headers["content-security-policy"] == policy
        for name, version in original.items():
            path = name + version
            asset = client.get(path, headers={"Accept-Encoding": "gzip"})
            assert asset.status_code == 200
            assert "immutable" in asset.headers["cache-control"]
            assert "Accept-Encoding" in asset.headers["vary"]
            assert asset.headers["content-encoding"] == "gzip"
            plain = client.get(path, headers={"Accept-Encoding": "identity"})
            assert "content-encoding" not in plain.headers
            assert plain.content == asset.content
            with client.stream("GET", path, headers={"Accept-Encoding": "gzip, zstd"}) as compressed:
                assert compressed.headers["content-encoding"] == "zstd"
                assert compressed.headers["etag"] == asset.headers["etag"]
                assert pyzstd.decompress(b"".join(compressed.iter_raw())) == plain.content
            assert plain.headers["etag"] == asset.headers["etag"]
            assert client.head(path).headers["etag"] == asset.headers["etag"]
            cond = client.get(path, headers={"If-None-Match": '"old", ' + asset.headers["etag"].removeprefix("W/")})
            assert cond.status_code == 304 and not cond.content
            assert client.get(name).headers["cache-control"] == "no-cache"
            assert client.get(name + "?v=stale").headers["cache-control"] == "no-cache"
        worker = client.get("static/log-search.js")
        assert worker.content == (root / "log-search.js").read_bytes()
        assert worker.headers["cache-control"] == "no-cache"
        js = "static/dashboard.js"
        file = root / "metrics.js"
        stamp = file.stat()
        changed = b"/* edited in place */".ljust(stamp.st_size)
        file.write_bytes(changed)
        os.utime(file, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        updated = client.get("", headers={"If-None-Match": index.headers["etag"]})
        assert updated.status_code == 200 and updated.text != index.text
        new = urls(updated)
        assert new[js] != original[js]
        assert all(new[name] == original[name] for name in original if name != js)
        assert client.get(js + original[js]).headers["cache-control"] == "no-cache"
        assert changed in client.get(js + new[js]).content
        html = root / "index.html"
        html.write_bytes(html.read_bytes().replace(b"<script>", b"<script>\r\n  "))
        assert client.get("").headers["content-security-policy"] != policy


def test_dashboard_request_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "MAX_POST_BYTES", 4)
    monkeypatch.setattr(server, "_run_registry", {"demo": tmp_path})
    path = "/api/runs/demo/logs"

    async def body():
        yield b"[  "
        yield b" ]"

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as client:
            response = await client.post(path, content=b"[  ]", headers={"Content-Type": "application/json"})
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["cross-origin-resource-policy"] == "same-origin"
            assert (await client.post(path, content=body())).status_code == 413
            assert (await client.post(path, json=["long"])).status_code == 413
            assert (await client.post(path, json=[], headers={"Sec-Fetch-Site": "cross-site"})).status_code == 403
            assert "content-security-policy" not in (await client.get("/docs")).headers

    asyncio.run(check())


def test_dashboard_compression_negotiation_and_streams():
    app = FastAPI()
    app.add_middleware(Compression)
    payload = bytes(range(256)) * 1000

    @app.get("/data")
    def data():
        return Response(payload)

    @app.get("/stream")
    def stream():
        return StreamingResponse(iter((payload[:1], payload[1:], payload)))

    @app.get("/events")
    def events():
        return StreamingResponse(iter((payload,)), media_type="text/event-stream")

    with TestClient(app) as client:
        for accept, wanted in (
            ("gzip;q=0, zstd;q=0", None),
            ("gzip, identity;q=0.5", "gzip"),
            ("GZIP, zstd;q=0.4", "gzip"),
            ("gzip;q=0.2, identity", None),
        ):
            for route, expected in (("/data", payload), ("/stream", payload * 2), ("/events", payload)):
                response = client.get(route, headers={"accept-encoding": accept})
                assert response.content == expected
                assert response.headers.get("content-encoding") == (None if route == "/events" else wanted)
                if route == "/data":
                    assert int(response.headers["content-length"]) == response.num_bytes_downloaded
                    assert response.headers["vary"] == "Accept-Encoding"
                else:
                    assert "content-length" not in response.headers

    # httpx does not always install a Zstandard decoder.
    assert encoding(Headers({"Accept-Encoding": "br, gzip, zstd"})) == "zstd"
    encode = _encoder("zstd")
    wire = encode(payload, True) + encode(payload, True) + encode(b"", False)
    assert pyzstd.decompress(wire) == payload * 2
