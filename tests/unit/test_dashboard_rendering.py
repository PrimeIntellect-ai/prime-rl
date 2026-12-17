"""Rendered text must be identical across token, message, and page boundaries."""

import msgspec
import pytest
from tokenizers import Tokenizer, decoders, models

from prime_rl.dashboard import server
from prime_rl.dashboard.rendering import INLINE_TOKENS, TEXT_PAGE, Branch, decode_page, decoder_mode
from prime_rl.dashboard.signals import SignalIndex


def _tokenizer(decoder):
    words = [
        "hello",
        "▁world",
        "##s",
        "!",
        "x</w>",
        "你",
        " ",
        "",
        "<0xE2>",
        "<0x82>",
        "<0xAC>",
        "<0x61>",
        "<0xFF>",
        "<0x+F>",
        "<0x20>",
        "â",
        "Ĥ",
        "¬",
        "Ĥ¬â",
        "�",
    ]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="hello"))
    if decoder is not None:
        tokenizer.decoder = decoder
    return tokenizer


@pytest.mark.parametrize(
    "decoder",
    [
        None,
        decoders.Fuse(),
        decoders.ByteFallback(),
        decoders.ByteLevel(),
        decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
        ),
        decoders.Metaspace(),
        decoders.WordPiece(),
        decoders.BPEDecoder(),
    ],
)
def test_rendered_windows_match_whole_decoding(decoder):
    tokenizer = _tokenizer(decoder)
    mode = decoder_mode(tokenizer)
    assert mode
    ids = [14, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 11, 12, 11, 13, 5, 15, 16, 17, 19]
    # Unknown IDs are skipped. Invalid bytes can invalidate the entire
    # byte-fallback run. Every ByteLevel boundary can split a scalar.
    ids += [8] + [999] * 23 + [9, 10, 11, 12, 0, 15] + [18] * 31 + [16, 17]
    expected = tokenizer.decode(ids, skip_special_tokens=False)
    for width in (1, 2, 3, 7, 12, 24, 63):
        parts = []
        for start in range(0, len(ids), width):
            end = min(start + width, len(ids))
            parts.append(decode_page(tokenizer, mode, lambda a, b: ids[a:b], len(ids), start, end))
        assert "".join(parts) == expected


def test_piece_cache_distinguishes_tokenizer_instances_and_releases_them(monkeypatch):
    import gc
    import weakref

    class EqualTokenizer:
        def __init__(self, prefix):
            self.prefix = prefix
            self.calls = 0

        def __eq__(self, other):
            return isinstance(other, EqualTokenizer)

        def __hash__(self):
            return 1

        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            self.calls += 1
            return f"{self.prefix}{ids[0]}"

    tokens = {"model": EqualTokenizer("a")}
    monkeypatch.setattr(server, "get_tokenizer", tokens.get)
    assert server.decode_pieces("missing", [1]) is None
    assert server.decode_pieces("model", [1] * 2048) == ["a1"] * 2048
    assert server.decode_pieces("model", [1, 2, 1]) == ["a1", "a2", "a1"]
    assert tokens["model"].calls == 2
    first = tokens["model"]
    tokens["model"] = EqualTokenizer("b")
    assert server.decode_pieces("model", [1, 2, 1]) == ["b1", "b2", "b1"]
    ref = weakref.ref(first)
    del first
    gc.collect()
    assert ref() is None


def test_validity_check_crosses_many_pages_in_bounded_reads():
    tokenizer = _tokenizer(decoders.ByteFallback())
    ids = [0] + [8, 9, 10] * 32768 + [0]

    def read(a, b):
        assert 0 <= a <= b <= len(ids) and b - a <= 4096
        return ids[a:b]

    assert decode_page(tokenizer, "bytes", read, len(ids), 8, 11) == "€"
    ids[-2] = 12
    assert decode_page(tokenizer, "bytes", read, len(ids), 8, 11) == "���"
    assert decoder_mode(_tokenizer(decoders.CTC())) is None


@pytest.mark.parametrize("strip", [False, True])
def test_byte_download_continues_valid_and_invalid_runs_across_unknown_ids(monkeypatch, strip):
    from prime_rl.dashboard import rendering

    decoder = decoders.ByteFallback()
    if strip:
        decoder = decoders.Sequence([decoder, decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    tokenizer = _tokenizer(decoder)
    mode = decoder_mode(tokenizer)
    monkeypatch.setattr(rendering, "TEXT_PAGE", 8)
    # Split a scalar around a complete page of unknown IDs, then invalidate
    # a later run with one bad byte and truncate the final run.
    ids = [14] + [8, 9, 10] * 10 + [8] + [999] * 64 + [9, 10] + [8, 9, 10] * 70
    ids += [0] + [11] * 130 + [12] + [11] * 97 + [0] + [11] * 135 + [8, 9]
    raw = msgspec.json.encode({"traces": [{"nodes": [{"token_ids": ids}]}]})
    index = SignalIndex(raw, lambda _: [], 0.1)
    branch = Branch(index, 0, [0])
    expected = [branch.page(tokenizer, mode, i, size=32) for i in range((len(ids) + 31) // 32)]
    monkeypatch.setattr(branch, "read", lambda *_: pytest.fail("rewound the validated byte run"))
    chunks = [part.decode() for part in branch.download(tokenizer, mode)]
    assert chunks == expected
    assert "".join(chunks) == tokenizer.decode(ids, skip_special_tokens=False)


def test_download_reads_long_id_arrays_in_blocks_without_losing_decoder_context(monkeypatch):
    import asyncio
    from array import array
    from io import BytesIO

    from prime_rl.dashboard.projection import TokenLocations
    from prime_rl.dashboard.signals import LocatedSignals

    tokenizer = _tokenizer(decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()]))
    tokenizer.add_special_tokens(["<special>"])
    # One UTF-8 scalar straddles both the ID read boundary and the decoder window.
    ids = [0] * 65535 + [8, 9, 10, 20, 999] + [1] * 70000
    raw = msgspec.json.encode(ids)
    loc = TokenLocations("t", None, [0], array("Q", [0, len(raw), len(ids)]), {0: {"token_ids": (0, len(raw))}}, None)
    streams = []
    reads = []

    class Reader(BytesIO):
        def read(self, size):
            reads.append(size)
            return super().read(size)

    def source():
        streams.append(Reader(raw))
        return streams[-1]

    index = LocatedSignals([loc], source, "test")
    branch = Branch(index, 0, [0])
    chunks = branch.download(tokenizer, "bytes")
    assert next(chunks)
    chunks.close()
    assert streams[-1].closed
    assert b"".join(branch.download()) == raw
    expected = tokenizer.decode(ids, skip_special_tokens=False)
    assert b"".join(branch.download(tokenizer, "bytes")).decode() == expected
    assert max(reads) <= 128 << 10
    assert not index.boundaries
    assert list(index.ids(0, [0])) == [ids]

    monkeypatch.setattr(server, "_token_snapshot", lambda *args: index)
    monkeypatch.setattr(server, "get_tokenizer", lambda _: tokenizer)

    async def disconnect(message):
        if message["type"] == "http.response.body":
            raise ConnectionResetError

    for copy_ids in (True, False):
        response = server.rendered_branch("test", 1, "v", 0, [0], ids=copy_ids, download=True)
        assert not streams[-1].closed
        with pytest.raises(ConnectionResetError):
            asyncio.run(response.stream_response(disconnect))
        assert streams[-1].closed


def test_short_overlays_and_copy_skip_large_tool_bodies():
    from io import BytesIO

    from prime_rl.dashboard.projection import Projection
    from prime_rl.dashboard.signals import SIGNAL_FIELDS, LocatedSignals

    message = {"role": "tool", "content": "x" * (300 << 10)}
    nodes = [
        {"message": message},
        {
            "mask": [False, True, True, False],
            "logprobs": [-0.1, -0.2],
            "message": message,
            "token_ids": [3, 4, 5],
            "entropies": [],
        },
    ]
    raw = msgspec.json.encode({"traces": [{"nodes": nodes}]})
    snapshot = Projection(BytesIO(raw), ("test",))
    reference = SignalIndex(raw, lambda _: [], 0.1)

    class Reader(BytesIO):
        def read(self, size):
            assert 0 <= size < 1024
            return super().read(size)

    index = LocatedSignals(snapshot.locations, lambda: Reader(raw), None)
    branch = Branch(index, 0, [0, 1])
    assert b"".join(branch.download()) == b"[3,4,5]"
    assert branch.read(1, 3) == [4, 5]
    for signal in SIGNAL_FIELDS:
        parts = [(0, 0), (1, 0)]
        assert list(index.pages(0, parts, signal)) == list(reference.pages(0, parts, signal))


def test_rendered_pages_and_download_match_selected_path(tmp_path, monkeypatch):
    tokenizer = _tokenizer(decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()]))
    nodes = [{"token_ids": ids} for ids in ([9, 10, 3] * 10, [], [0, 1, 2, 3] * int(INLINE_TOKENS / 4) + [8], [11])]
    raw = msgspec.json.encode({"traces": [{"nodes": nodes}]})
    index = SignalIndex(raw, lambda _: [], 0.1, "test")
    monkeypatch.setattr(server, "_signals", {(tmp_path, 1, "v"): index})
    monkeypatch.setitem(server._run_registry, "test", tmp_path)
    monkeypatch.setattr(server, "get_tokenizer", lambda _: tokenizer)
    path = [2, 1, 0]
    tokens = [token for i in path for token in nodes[i]["token_ids"]]
    expected = tokenizer.decode(tokens, skip_special_tokens=False)

    def page(i):
        response = server.rendered_branch("test", 1, "v", 0, path, paged=True, part=i)
        return msgspec.json.decode(response.body)

    last = page(len(tokens) // TEXT_PAGE)
    assert last["text"].startswith("€")
    assert "".join(page(i)["text"] for i in range(last["pages"])) == expected
    branch = Branch(index, 0, path)
    assert b"".join(branch.download()) == msgspec.json.encode(tokens)
    assert b"".join(branch.download(tokenizer, "bytes")).decode() == expected
    assert b"".join(Branch(index, 0, []).download()) == b"[]"
    with pytest.raises(server.HTTPException) as error:
        page(-1)
    assert error.value.status_code == 400
