"""Independent pages of the text a recorded tokenizer would decode.

A page of token IDs generally cannot be decoded in isolation. Only use
range reads for decoders whose context at a cut is known. Other decoders
continue to receive the complete branch.
"""

from __future__ import annotations

import codecs
import re
from array import array
from bisect import bisect_right
from contextlib import closing
from functools import lru_cache

import msgspec

TEXT_PAGE = 16384
INLINE_TOKENS = 131072
_CONTEXT = 8
_BYTE = re.compile(r"<0x[+0-9a-fA-F][0-9a-fA-F]>")


@lru_cache(maxsize=512)
def _byte(word: str) -> int | None:
    return int(word[3:5], 16) if _BYTE.fullmatch(word) else None


def decoder_mode(tokenizer) -> str | None:
    try:
        decoder = tokenizer.decoder
        if decoder is None:
            return "prefix"  # tokens joined by spaces
        state = msgspec.json.decode(decoder.__getstate__())
    except (AttributeError, TypeError, ValueError):
        return None
    kind = state.get("type")
    if kind == "ByteLevel":
        return "utf8"
    if kind == "Fuse":
        return "fuse"
    if kind in ("Metaspace", "WordPiece"):
        return "prefix"
    if kind == "BPEDecoder":
        return "suffix"
    chain = state.get("decoders", []) if kind == "Sequence" else [state]
    if chain and chain[0] == {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}:
        chain = chain[1:]
    strip = chain and chain[-1] == {"type": "Strip", "content": " ", "start": 1, "stop": 0}
    if strip:
        if len(chain) < 2 or chain[-2].get("type") != "Fuse":
            return None
        chain = chain[:-1]
    if [item.get("type") for item in chain] in (["ByteFallback"], ["ByteFallback", "Fuse"]):
        return "bytes_strip" if strip else "bytes"
    return None


class _ByteTail:
    """Decoder state carried only between consecutive chunks of one copy."""

    def __init__(self, tokenizer):
        self.lookup = lru_cache(maxsize=512)(tokenizer.id_to_token)
        self.active = False
        self.state = None


class Branch:
    """Map branch offsets to node slices without materializing a flattened ID list."""

    def __init__(self, index, trace: int, path: list[int]):
        self.index = index
        self.trace = trace
        self.path = path
        self.offsets = array("Q", [0])
        for i in path:
            self.offsets.append(self.offsets[-1] + index.token_count(trace, i))

    def __len__(self):
        return self.offsets[-1]

    def read(self, start: int, stop: int) -> list[int]:
        offsets = self.offsets

        def spans():
            i = bisect_right(offsets, start) - 1
            while i < len(self.path) and offsets[i] < stop:
                if offsets[i + 1] > offsets[i]:
                    yield self.path[i], max(0, start - offsets[i]), min(stop, offsets[i + 1]) - offsets[i]
                i += 1

        ids = []
        for group in self.index.id_ranges(self.trace, spans()):
            ids.extend(group)
        return ids

    def _json_ids(self):
        # Concatenate canonical integer arrays directly. Noncanonical
        # spelling (spaces, signed numbers, etc.) still gets normalized.
        buf = bytearray(b"[")
        seen = False
        for raw in self.index.raw_ids(self.trace, self.path, split=True):
            data = bytes(raw)
            if data in (b"null", b"[]"):
                continue
            content = data[1:-1]
            if content.translate(None, b"0123456789,"):
                content = msgspec.json.encode(msgspec.json.decode(data))[1:-1]
            if content:
                if seen:
                    buf.append(ord(","))
                seen = True
                buf.extend(content)
            if len(buf) >= 256 << 10:
                yield bytes(buf)
                buf.clear()
        buf.append(ord("]"))
        yield bytes(buf)

    def download(self, tokenizer=None, mode=None):
        """Copy the entire path, including offscreen pages. Keep a sliding
        window on one sequential reader. Only unusually long cross-page
        byte sequences or unknown IDs need extra seeks.
        """
        if tokenizer is None:
            yield from self._json_ids()
            return
        size = 4 * TEXT_PAGE
        start_at = 0
        buf = []
        continuation = _ByteTail(tokenizer) if mode in ("bytes", "bytes_strip") else None

        def read(a, b):
            if start_at <= a and b <= start_at + len(buf):
                return buf[a - start_at : b - start_at]
            return self.read(a, b)

        with closing(self.index.ids(self.trace, self.path, split=True)) as chunks:
            for start in range(0, len(self), size):
                stop = min(len(self), start + size)
                while start_at + len(buf) < min(len(self), stop + _CONTEXT):
                    buf.extend(next(chunks))
                yield decode_page(tokenizer, mode, read, len(self), start, stop, continuation=continuation).encode()
                if stop < len(self):
                    del buf[: stop - _CONTEXT - start_at]
                    start_at = stop - _CONTEXT

    def page(self, tokenizer, mode: str, part: int, size: int = TEXT_PAGE) -> str:
        start = part * size
        if not 0 <= start < max(1, len(self)):
            raise IndexError(part)
        return decode_page(tokenizer, mode, self.read, len(self), start, min(len(self), start + size))


def _fallback(body, start, stop, strip, decode, nearby, context, continuation):
    """ByteFallback validates each entire consecutive byte run. Even one
    invalid byte replaces every byte in that run. Decode complete interior
    runs normally. For the two edges, check adjoining bytes incrementally
    and assign each valid character to the page containing its last byte.
    """

    def edge(at, step):
        values = bytearray()
        for pos, _, word in nearby(at, step, local=True):
            if not start <= pos < stop:
                break
            if len(word) != 6 or (value := _byte(word)) is None:
                return pos, values
            values.append(value)
        return None, values

    def fragment(values, before, after, first_position):
        # Sequential copies already checked the rest of this byte run.
        # Keep only the UTF-8 decoder state at the cut, or None for a
        # run containing any invalid byte. Unknown IDs do not end a run.
        if before and continuation is not None and continuation.active:
            continuation.active = after
            if continuation.state is None:
                return "\ufffd" * len(values)
            decoder = codecs.getincrementaldecoder("utf-8")()
            decoder.setstate(continuation.state)
            text = decoder.decode(values)
            if after:
                continuation.state = decoder.getstate()
            return text
        if not values:
            return ""
        decoder = codecs.getincrementaldecoder("utf-8")()

        def check(at, limit):
            buf = bytearray()
            for pos, _, word in nearby(at, 1):
                if (limit is not None and pos >= limit) or len(word) != 6 or (value := _byte(word)) is None:
                    break
                buf.append(value)
                if len(buf) == 4096:
                    decoder.decode(buf)
                    buf.clear()
            decoder.decode(buf)

        try:
            if before and continuation is None:
                first = start
                for pos, _, word in nearby(start - 1, -1):
                    if not _BYTE.fullmatch(word):
                        break
                    first = pos
                if first < start:
                    check(first, start)
            text = decoder.decode(values)
            if after:
                state = decoder.getstate()
                check(stop, None)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            if after and continuation is not None:
                continuation.active = True
                continuation.state = None
            return "\ufffd" * len(values)
        if after and continuation is not None:
            continuation.active = True
            continuation.state = state
        if strip and not context(first_position - 1, -1, 1):
            return text.removeprefix(" ")
        return text

    a, head = edge(start, 1)
    if a is None:
        return fragment(head, True, True, start)
    b, tail = edge(stop - 1, -1)
    tail.reverse()
    prefix = context(a - 1, -1, 1) if strip else []
    middle = decode(prefix + body[a - start : b - start + 1])[len(decode(prefix)) :]
    return fragment(head, True, False, start) + middle + fragment(tail, False, True, b + 1)


def decode_page(
    tokenizer, mode, read, count: int, start: int, stop: int, *, continuation: _ByteTail | None = None
) -> str:
    """One bounded read in the common case. Skip unknown IDs just like
    Tokenizer.decode. Extend the window if they obscure the cut.
    """
    begin, end = max(0, start - _CONTEXT), min(count, stop + _CONTEXT)
    data = read(begin, end)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    def nearby(at, step, *, local=False):
        i = at
        while 0 <= i < count and (not local or start <= i < stop):
            if begin <= i < end:
                pos = i - begin
                block = data[pos : pos + 4096] if step > 0 else data[max(0, pos - 4095) : pos + 1][::-1]
            elif step > 0:
                # Forward validation of one long byte run may cross many pages.
                width = 4 * TEXT_PAGE if continuation is not None else 4096
                block = read(i, min(count, i + width))
            else:
                block = read(max(0, i - 4095), i + 1)[::-1]
            if not block:
                raise ValueError("incomplete token range")
            for token in block:
                word = continuation.lookup(token) if continuation is not None else tokenizer.id_to_token(token)
                if word is not None:
                    yield i, token, word
                i += step

    def context(at, step, limit):
        out = []
        for _, token, word in nearby(at, step):
            if word or mode in ("prefix", "suffix"):
                out.append(token)
                if len(out) == limit:
                    break
        return out if step > 0 else out[::-1]

    body = data[start - begin : stop - begin]
    if mode == "fuse":
        return decode(body)
    if mode == "suffix":
        right = context(stop, 1, 1)
        text = decode(body + right)
        return text[: len(text) - len(decode(right))]
    if mode in ("bytes", "bytes_strip"):
        return _fallback(body, start, stop, mode == "bytes_strip", decode, nearby, context, continuation)
    if mode == "prefix":
        left = context(start - 1, -1, 1)
        return decode(left + body)[len(decode(left)) :]

    # ByteLevel uses lossy UTF-8 on concatenated bytes. At a boundary,
    # only the final incomplete scalar can change when more bytes arrive.
    # Keep exactly the prefix shared with the longer decoding. Four
    # nonempty tokens on either side cover even a four-byte scalar.
    left = context(start - 1, -1, 4)
    before = decode(left)
    text = decode(left + body)
    full = decode(left + body + context(stop, 1, 4)) if text.endswith("\ufffd") else text
    a = len(before) - int(not full.startswith(before))
    b = len(text) - int(not full.startswith(text))
    return full[a:b]
