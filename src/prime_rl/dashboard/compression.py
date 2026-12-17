"""HTTP response compression for the browser and CLI clients."""

import zlib

import pyzstd
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def encoding(headers: Headers, supported=("zstd", "gzip")) -> str | None:
    """Choose only advertised decoders. Prefer Zstandard at equal quality."""
    weights = {}
    for header in headers.getlist("accept-encoding"):
        for item in header.lower().split(","):
            name, _, args = item.partition(";")
            name = name.strip()
            if name not in supported and name != "identity":
                continue
            quality = args.strip().partition("=")[2]
            try:
                weight = float(quality) if args else 1.0
            except ValueError:
                continue
            if 0 <= weight <= 1:
                weights[name] = weight
    best = max(supported, key=lambda key: weights.get(key, 0))
    return best if weights.get(best, 0) > 0 and weights[best] >= weights.get("identity", 0) else None


class Compression:
    """Keep large responses off the event loop. Never buffer a whole download."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = None
        compress = None

        async def respond(message: Message) -> None:
            nonlocal start, compress
            if message["type"] == "http.response.start":
                headers = Headers(raw=message["headers"])
                if (
                    message["status"] == 200
                    and "content-encoding" not in headers
                    and "content-range" not in headers
                    and not headers.get("content-type", "").startswith("text/event-stream")
                ):
                    # Wait for the first body chunk to distinguish downloads
                    # from fixed-size responses and file transfers.
                    start = message
                    return
            elif message["type"] == "http.response.body":
                raw = message.get("body", b"")
                more = message.get("more_body", False)
                if start is not None and (more or len(raw) >= 1000):
                    headers = MutableHeaders(raw=start["headers"])
                    if "accept-encoding" not in headers.get("vary", "").lower():
                        headers.add_vary_header("Accept-Encoding")
                    if codec := encoding(Headers(scope=scope)):
                        headers["content-encoding"] = codec
                        compress = _encoder(codec, "x-metrics-pages" in headers)
                        del headers["content-length"]
                if compress is not None:
                    if len(raw) >= 65536:
                        body = await run_in_threadpool(compress, raw, more)
                    else:
                        body = compress(raw, more)
                    if start is not None and not more:
                        MutableHeaders(raw=start["headers"])["content-length"] = str(len(body))
                    message["body"] = body
            if start is not None:
                await send(start)
                start = None
            await send(message)

        await self.app(scope, receive, respond)


def _encoder(codec: str, pages: bool = False):
    # Flush after each metric page (not the 12-byte header). This permits
    # incremental decoding without resetting the compression dictionary.
    if codec == "zstd":
        encoder = pyzstd.ZstdCompressor(1)

        def zstd(data, more):
            mode = encoder.FLUSH_BLOCK if pages and len(data) > 12 else encoder.CONTINUE
            return encoder.compress(data, mode if more else encoder.FLUSH_FRAME)

        return zstd
    encoder_gzip = zlib.compressobj(1, wbits=31)

    def gzip(data, more):
        chunk = encoder_gzip.compress(data)
        if not more:
            return chunk + encoder_gzip.flush()
        if pages and len(data) > 12:
            return chunk + encoder_gzip.flush(zlib.Z_SYNC_FLUSH)
        return chunk

    return gzip
