"""Bounded reads of unusually structured JSONL episodes."""

import io

import msgspec
import pytest

from prime_rl.dashboard import transcript
from prime_rl.dashboard.projection import Projection
from prime_rl.dashboard.signals import SignalIndex


class _ForwardOnly(io.BytesIO):
    def readline(self, size=-1):
        assert 0 <= size <= transcript._BLOCK
        return super().readline(size)

    def read(self, size=-1):
        assert 0 <= size <= transcript._BLOCK
        return super().read(size)

    def seek(self, *args):
        raise AssertionError("a streaming projection should not restart the read")


@pytest.mark.parametrize("tools", [[None, {"id": "ok"}], {"name": "partial"}, 1])
def test_partial_call_arrays_preserve_bodies_and_positions(monkeypatch, tools):
    from prime_rl.dashboard import live, projection, server

    monkeypatch.setattr(projection, "_INLINE", 1)
    monkeypatch.setattr(live, "_BODY_THRESHOLD", 1)
    message = {"role": "assistant", "content": "ok", "tool_calls": tools}
    trace = {"nodes": [{"message": message}], "calls": [None, {"node": 0}]}
    view = Projection(io.BytesIO(msgspec.json.encode({"traces": [trace]})), ("partial",))
    assert msgspec.json.decode(view.messages(0, [0])[0]) == message
    assert server._activity_index(trace)[0][0]["call_index"] == 1
    server.project_episode_timeline(view.record(timeline=True))
    change = {"nodes": [{"message": message}]}
    live._BodyIndex().observe(change, 0, b"")
    if isinstance(tools, list):
        for node in (change["nodes"][0], view.record()["traces"][0]["nodes"][0]):
            assert node["message"]["tool_calls"][1]["id"] == "ok"


def test_probability_counts_handle_whitespace_and_mixed_values_near_cutoffs():
    def count(data):
        value = msgspec.json.decode(b" \r\n" + data + b"\t", type=msgspec.Raw)
        return transcript._number_count(value)

    assert count(b"null") == 0
    assert count(b"[ \t\r\n]") == 0
    assert count(b"[-0, 1.2e-03,4E+1]") == 3
    for width in (511, 512, 513, 4095, 4096, 4097):
        assert count(b"[0." + b"0" * (width - 4) + b"]") == 1
        assert count(b"[1," + b" " * (width - 5) + b"2]") == (2 if width < 512 else None)
        for value in (b'"1,2"', b"null", b"true", b"false", b"[2,3]", b'{"x":1}'):
            assert count(b"[0." + b"0" * (width - 5 - len(value)) + b"," + value + b"]") is None


def test_repeated_sampling_masks_release_source_and_keep_independent_positions():
    transcript._short_sampling.cache_clear()
    for i in range(300):
        mask = [bool(i & (1 << bit)) for bit in range(9)] + [None, -2, "0", "", 0.0, 1.5]
        for offset in (10, 1000):
            raw = bytearray(msgspec.json.encode({"mask": mask, "logprobs": [-1.5], "parent": i}))
            node = transcript._locate_node(raw)
            sample = transcript.Sampling.from_node(node, memoryview(raw), offset)
            assert sample.position == (offset + raw.index(b"[-1.5]"), 6)
            assert sample.parent == i and sample.probabilities == 1
            assert sample.mask().tolist() == list(map(bool, mask))
            del node
            raw.clear()
    cache = transcript._short_sampling.cache_info()
    assert cache.hits == 300 and cache.currsize == cache.maxsize == 128
    transcript._short_sampling.cache_clear()


@pytest.mark.parametrize("burst", [False, True])
def test_cancelled_live_snapshot_does_not_publish_partial_cursor(tmp_path, monkeypatch, burst):
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import live, server

    def _line(data):
        return msgspec.json.encode(data) + b"\n"

    monkeypatch.setitem(server._run_registry, "watch", tmp_path)
    monkeypatch.setattr(server, "_DISCONNECT_POLL", 0)
    path = server.live_path(tmp_path, "t")
    path.parent.mkdir(parents=True)
    node = {"message": {"role": "assistant", "content": "x" * 2048}}
    count = 1100
    rows = _line({"trace": "t", "nodes": [node] * count}) if burst else _line({"trace": "t", "nodes": [node]}) * count
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}}) + rows)
    viewer = live.live_viewer(path)
    url = "/api/runs/watch/live/t?compact=true&updates=true&paged=true"
    seen = 0

    async def disconnected(request):
        nonlocal seen
        seen += 1
        return seen >= 2

    monkeypatch.setattr(server.Request, "is_disconnected", disconnected)
    with TestClient(server.app) as client:
        assert client.get(url).status_code == 499
        assert not viewer.cursors and not viewer.bodies and not server._manifest_readers
        with server._watch_reader(object(), "watch", "t"):
            first = client.get(url).json()
        version = first["etag"]
        assert len(first["traces"][0]["nodes"]) == count
        with path.open("ab") as f:
            f.write(rows)
        seen = 0
        assert client.get(url + "&etag=" + version).status_code == 499
        assert list(viewer.cursors) == [(version, True)]
        assert len(viewer.bodies[version][1].locations) == count
        # The original cursor can resume the same growth after a disconnect.
        delta = server.live_trace("watch", "t", etag=version, compact=True, updates=True, paged=True)
        assert sum(len(change["nodes"]) for change in msgspec.json.decode(delta.body)["changes"]) == count
        assert len(viewer.bodies[version][1].locations) == 2 * count


@pytest.mark.parametrize("link", [False, True])
def test_disconnected_reader_abandons_only_unshared_projection(tmp_path, monkeypatch, link):
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import projection, server
    from prime_rl.monitors.file.traces import get_index_path, get_trace_stream

    monkeypatch.setitem(server._run_registry, "cancel", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_DISCONNECT_POLL", 0)
    monkeypatch.setattr(projection, "_cache", {})
    path = get_trace_stream(tmp_path)
    path.mkdir(parents=True)
    row = dict(id="e", line=1, trace_ids=["t"], offset=0, padding="x" * (256 << 10))
    get_index_path(path).write_bytes(msgspec.json.encode(row) + b"\n")
    node = {"message": {"role": "assistant", "content": "body" * 500}}
    episode = {"id": "e", "traces": [{"id": "t", "nodes": [node] * 256}]}
    (path / "00000.jsonl").write_bytes(msgspec.json.encode(episode) + b"\n")
    seen = 0

    async def disconnect(request):
        nonlocal seen
        seen += 1
        return seen >= 2

    monkeypatch.setattr(server.Request, "is_disconnected", disconnect)
    endpoint = "trace-preview?trace=t" if link else "episodes/1?compact=true&paged=true"
    with TestClient(server.app) as client:
        url = "/api/runs/cancel/" + endpoint
        response = client.get(url)
        assert response.json() == {} if link else response.status_code == 499
        assert seen == 2 and not projection._cache and not server._manifest_readers
        # Another tab is waiting on the same projection. Finish the build
        # so that reader need not restart it after the first tab disappears.
        with server._watch_reader(object(), "cancel", 1):
            result = client.get(url).json()
            assert (result["episode"] if link else result)["id"] == "e"
        assert len(projection._cache) == 1 and not server._manifest_readers
        assert client.get(url).json() == result


def test_framed_manifests_keep_fresh_annotations_and_external_client_compatibility(tmp_path, monkeypatch):
    import gzip

    import pyzstd
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import projection, server
    from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
    from prime_rl.monitors.file.traces.index import index_row
    from prime_rl.monitors.file.traces.update import make_update, update_index_row

    monkeypatch.setitem(server._run_registry, "framed", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(projection, "_cache", {})
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    node = {"message": {"role": "assistant", "content": "line\n\x00 🚀"}}
    call = {"node": 0, "info": "t" * (33 << 10)}
    trace = {"id": "t", "nodes": [node] * 128, "calls": [call] * 128, "info": {"key": "a\x00b"}}
    ep = {"id": "e", "traces": [trace, {"id": "small", "nodes": [node]}, {"id": "last", "nodes": [node] * 128}]}
    (stream / "00000.jsonl").write_bytes(msgspec.json.encode(ep) + b"\n")
    row = index_row(1, ep, 0, 0)
    row["padding"] = "x" * (256 << 10)
    get_index_path(stream).write_bytes(msgspec.json.encode(row) + b"\n")

    def reference():
        return server.episode_response("framed", 1, compact=True, paged=True).body

    with TestClient(server.app) as client:

        def check(accept, codec, framed=True, link=False):
            endpoint = "trace-preview?trace=t" if link else "episodes/1?compact=true&paged=true"
            url = "/api/runs/framed/" + endpoint + ("&framed=true" if framed else "")
            with client.stream("GET", url, headers={"Accept-Encoding": accept}) as response:
                assert response.status_code == 200
                assert response.headers.get("content-encoding") == codec
                assert "accept-encoding" in response.headers["vary"].lower()
                data = b"".join(response.iter_raw())
            if codec == "zstd":
                first = pyzstd.ZstdDecompressor()
                first.decompress(data)
                assert first.eof and bool(first.unused_data) == framed
                return pyzstd.decompress(data)
            return gzip.decompress(data) if codec == "gzip" else data

        # A bookmark arrives before the cohort reader has opened the table.
        linked = server.trace_preview("framed", "t").body
        for accept, codec in [("zstd", "zstd"), ("gzip", "gzip"), ("identity", None)]:
            assert check(accept, codec, link=True) == linked
        assert check("zstd", "zstd", False, link=True) == linked
        expected = reference()
        assert linked == b'{"line":1,"episode":' + expected + b"}"
        assert check("zstd, gzip", "zstd") == expected
        assert check("zstd", "zstd", False) == expected
        assert check("gzip, zstd;q=0.5", "gzip") == expected
        assert check("identity, zstd;q=0.5", None) == expected

        url = "/api/runs/framed/episodes/1?compact=true&paged=true&framed=true"
        headers = {"Accept-Encoding": "zstd"}
        with client.stream("GET", url, headers=headers) as response:
            tag = response.headers["etag"]
            assert response.headers["cache-control"] == "no-store"
        headers["If-None-Match"] = tag
        same = client.get(url, headers=headers)
        assert same.status_code == 304 and not same.content
        assert same.headers["etag"] == tag and same.headers["cache-control"] == "no-store"
        assert same.headers["vary"] == "Accept-Encoding"

        updates = get_annotations_dir(tmp_path) / "orchestrator"
        updates.mkdir(parents=True)
        update = make_update("t", info={"ship": {"step": 6}})
        (updates / "00000.jsonl").write_bytes(msgspec.json.encode(update) + b"\n")
        get_index_path(updates).write_bytes(msgspec.json.encode(update_index_row(update, 0, 0)) + b"\n")
        assert expected != reference() == check("zstd", "zstd")
        with client.stream("GET", url, headers=headers) as changed:
            assert changed.status_code == 200 and changed.headers["etag"] != tag
            assert pyzstd.decompress(b"".join(changed.iter_raw())) == reference()
        assert len(projection._cache) == 1

        # Highly compressible calls can produce a tiny response which
        # expands beyond the tab's decoded document budget.
        call["info"] = "t" * (48 << 10)
        (stream / "00000.jsonl").write_bytes(msgspec.json.encode(ep) + b"\n")
        with client.stream("GET", url, headers=headers) as oversized:
            assert oversized.status_code == 200 and "etag" not in oversized.headers
            assert pyzstd.decompress(b"".join(oversized.iter_raw())) == reference()


def test_message_frames_opt_in_and_exclude_unrequested_siblings(tmp_path, monkeypatch):
    import base64
    import gzip
    import random

    import pyzstd
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import projection, server
    from prime_rl.monitors.file.traces import get_index_path, get_trace_stream
    from prime_rl.monitors.file.traces.index import index_row

    monkeypatch.setitem(server._run_registry, "body-frames", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(projection, "_INLINE", 0)
    compressed = base64.b64encode(random.Random(77).randbytes(1280 << 10)).decode()
    texts = ["first\0", "omitted sibling", "hello 💬" * 32768, compressed, "last"]
    messages = [{"role": "tool", "content": text} for text in texts]
    episode = {"id": "e", "traces": [{"id": "t", "nodes": [{"message": m} for m in messages]}]}
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    (stream / "00000.jsonl").write_bytes(msgspec.json.encode(episode) + b"\n")
    get_index_path(stream).write_bytes(msgspec.json.encode(index_row(1, episode, 0, 0)) + b"\n")
    tag = server.get_episode("body-frames", 1, compact=True, paged=True)["bodyTag"]
    owner = projection.snapshot(stream, 1, tag)
    assert owner.body_frames[0] == owner.body_frames[1]
    uri = f"/api/runs/body-frames/episodes/1/messages?trace=0&version={tag}"

    with TestClient(server.app) as client:

        def check(order, encoding, framed):
            path = uri + ("&framed=true" if framed else "")
            with client.stream("POST", path, json=order, headers={"Accept-Encoding": encoding}) as response:
                assert response.status_code == 200
                assert response.headers.get("content-encoding", "identity") == encoding
                assert "accept-encoding" in response.headers["vary"].lower()
                raw = b"".join(response.iter_raw())
            if encoding == "zstd":
                decoder = pyzstd.ZstdDecompressor()
                decoder.decompress(raw)
                assert decoder.eof and bool(decoder.unused_data) == framed
                raw = pyzstd.decompress(raw)
            elif encoding == "gzip":
                raw = gzip.decompress(raw)
            assert raw == msgspec.json.encode({i: messages[i] for i in order})

        for encoding in ("identity", "gzip", "zstd"):
            check([4, 2, 0, 2], encoding, True)
        check([2], "zstd", False)
        check([3, 2, 0, 4], "zstd", True)
        assert client.post(uri + "&framed=true", json=[2, 5]).status_code == 400


def test_streamed_manifest_bounds_large_metadata_and_preserves_nul():
    import pyzstd

    body = "a" * (1 << 20) + "\0💬"
    trace = {"nodes": [{}] * 128, "calls": [{"body": body}] * 4, "info": {"judge": body}}
    raw = msgspec.json.encode({"task": body, "traces": [trace]})
    owner = Projection(_ForwardOnly(raw), ("large-wrapper",))
    expected = msgspec.json.encode(owner.record(view="encoded"))
    parts = list(owner.record(view="stream").parts())
    assert max(map(len, parts)) <= 512 << 10
    assert b"".join(parts) == expected
    packed = owner.record(view="zstd")
    assert pyzstd.decompress(b"".join(packed.parts())) == expected
    assert packed.decoded_size == len(expected)


def test_streamed_manifest_recovers_from_partial_reads_and_releases_on_close(monkeypatch):
    import weakref

    from prime_rl.dashboard import server

    node = {"message": {"content": "hello"}}
    call = {"node": 0, "body": "x" * (33 << 10)}
    row = msgspec.json.encode({"traces": [{"nodes": [node] * 128, "calls": [call] * 128}]})
    owner = Projection(_ForwardOnly(row), ("wire",))
    expected = msgspec.json.encode(owner.record(view="encoded"))
    record = owner.record(view="stream")
    read = owner.file.read
    with monkeypatch.context() as patch:
        patch.setattr(owner.file, "read", lambda size: b"")
        with pytest.raises(EOFError):
            next(record.chunks())
    with monkeypatch.context() as patch:
        patch.setattr(owner.file, "read", lambda size: read(min(size, 31)))
        assert b"".join(record.chunks()) == expected

    # A disconnect before sending the first chunk must release the owner
    # even while the response object itself is still reachable.
    response = server._DocumentStream(record.chunks(), "application/json")
    ref = weakref.ref(owner)
    del owner, record
    assert ref() is not None
    response._stop()
    assert ref() is None


def test_nested_messages_and_custom_metadata_stream_in_one_pass(monkeypatch):
    calls = [{"id": str(i), "argument": '\\\\\\"{}]},{ 👋'} for i in range(48)]
    node = {
        "message": {"role": "assistant", "tool_calls": calls, "content": 'a {"nodes":[}], \\\\"},{'},
        "token_ids": [1, 2],
        "mask": [False, True],
    }
    trace = {"id": "nodes", "info": {"nodes": [1, "two"]}, "nodes": [node, {}, node]}
    row = msgspec.json.encode({"traces": [trace, {"nodes": []}], "task": {"a": {"nodes": [None]}}})
    row = row.replace(b'"traces"', b'"\\u0074races"').replace(b'"nodes":', b'"\\u006Eodes"  : ' + 48 * b"\t")
    row = row.replace(b"},{", b"}  ,  {").replace(b"}]", b"}   ]").replace(b"[]", b"[ ]")
    expected = transcript.decode_transcript(row, timeline=True)
    for block in (1, 11, 83, 512, 2048):
        monkeypatch.setattr(transcript, "_BLOCK", block)
        stream = _ForwardOnly(row + b'\n{"traces":[]}\n')
        result = Projection(stream, ("test", block))
        assert result.record(timeline=True) == expected
        assert result.locations[0].flags == [1, 0, 1]
        positions = result.locations[0].positions
        for i in range(3):
            offset, length, size = positions[3 * i : 3 * i + 3]
            original = msgspec.json.decode(row[offset : offset + length])
            assert original.get("message") == expected["traces"][0]["nodes"][i]["message"]
            assert size == len(original.get("token_ids", []))
        assert SignalIndex(_ForwardOnly(row), lambda _: [], 0.1).complete(0)["flags"] == [1, 0, 1]
        with pytest.raises(msgspec.DecodeError):
            transcript.read_transcript(_ForwardOnly(row[:-7] + b"\n{}\n"))


def test_mixed_node_separators_preserve_exact_offsets(monkeypatch):
    # The first apparent separator is inside a string. Others are inside a tool call.
    raw = [
        b'{"message":{"content":"},{"}}',
        b'{"message":{"tool_calls":[{"id":"a"},{"id":"b"}]}}',
        b'{"message":{"content":"last"},"token_ids":[2]}',
        b"{}",
    ]
    prefix = b'{"traces":[{"nodes":['
    row = prefix + raw[0] + b", " + raw[1] + b",\t" + raw[2] + b"," + raw[3] + b"]}]}"
    for block in (len(prefix) + len(raw[0]) + 1, 67, len(row) - 1):
        monkeypatch.setattr(transcript, "_BLOCK", block)
        view = Projection(_ForwardOnly(row + b"\n{}\n"), ("mixed", block))
        assert view.record(timeline=True) == transcript.decode_transcript(row, timeline=True)
        pos = view.locations[0].positions
        assert [row[offset : offset + size] for offset, size in zip(pos[::3], pos[1::3], strict=True)] == raw


def test_brace_free_fragments_carry_escape_and_quote_state():
    width = 32 << 10
    # Backslash runs cross both ends of a brace-free block. The quote after
    # the run can be a string terminator or part of the following message.
    for extra in range(4):
        text = "x" * (width - 10) + "\\" * (width // 2 + extra) + '"}],"'
        row = msgspec.json.encode({"text": text, "more": {"key": text}})
        for split in (width - 1, 2 * width, 2 * width + 1, len(row)):
            stream = io.BytesIO(row + b",{}\n")
            reader = transcript._Record(stream, stream.read(split), None, None)
            assert reader.boundary(0) == len(row)


def test_long_trace_views_share_only_immutable_arrays(monkeypatch):
    from prime_rl.dashboard import projection

    monkeypatch.setattr(transcript, "_BLOCK", 1024)
    monkeypatch.setattr(projection, "_INLINE", 256)
    nodes = [
        {
            "message": {"role": "assistant", "content": f"text {i}", "tool_calls": [{"id": str(i)}]},
            "semantic_parents": [{"node": i - 1}] if i else [],
            "token_ids": [1, 2],
            "mask": [False, bool(i % 2)],
        }
        for i in range(130)
    ]
    info = {"nested": {"key": 1}}
    trace = {"id": "first", "info": info, "nodes": nodes, "calls": [{"node": 1}]}
    raw = msgspec.json.encode({"id": "ep", "traces": [trace, {"nodes": [{}]}]})
    snapshot = Projection(_ForwardOnly(raw), ("long",), annotated=True)
    record = snapshot.record()
    encoded = snapshot.record(view="encoded")
    assert isinstance(encoded["traces"][0]["nodes"], msgspec.Raw)
    assert msgspec.json.encode(encoded) == msgspec.json.encode(record)
    encoded["traces"][0]["info"]["nested"]["key"] = 2
    assert snapshot.record(view="info") == {
        "id": "ep",
        "traces": [{"id": "first", "info": info}, {"id": None, "info": None}],
    }
    timeline = snapshot.record(timeline=True)["traces"][0]
    assert timeline["calls"] == trace["calls"]
    for i, node in enumerate(timeline["nodes"]):
        assert node["mask"] == [bool(i % 2)]
        assert node["message"] == nodes[i]["message"]
    last = record["traces"][0]["nodes"][-1]
    assert last["deferred"] and "content" not in last["message"] and "mask" not in last
    assert bytes(snapshot.messages(0, [129])[129]) == msgspec.json.encode(nodes[-1]["message"])


@pytest.mark.parametrize("embedded", [False, True])
def test_batched_nodes_match_single_pass_including_duplicate_arrays_and_late_fallback(monkeypatch, embedded):
    import pyzstd

    from prime_rl.dashboard import projection

    monkeypatch.setattr(transcript, "_BLOCK", 4096)
    monkeypatch.setattr(projection, "_INLINE", 0)
    nodes = [
        {
            "parent": i - 1 if i else None,
            "message": {"role": "assistant", "content": f"line\n 💡{i}"},
            "token_ids": [i, 0],
            "mask": [False, True],
            "logprobs": [-0.125],
        }
        for i in range(2051)
    ]
    if embedded:
        nodes[2048]["advantages"] = [0.25]
    nodes[1024]["token_ids"] = list(range(4097))
    first = b'{"nodes":' + msgspec.json.encode(nodes[:1024]) + b","
    last = msgspec.json.encode({"nodes": nodes, "calls": [{"node": 1024}]})
    row = b'{"traces":[' + first + last[1:] + b',{"nodes":[{}]}]}\r\n'
    with monkeypatch.context() as patch:
        patch.setattr(Projection, "node_buffer", None)
        reference = Projection(_ForwardOnly(row), ("deep",), annotated=True)

    with pytest.raises(msgspec.DecodeError):
        Projection(_ForwardOnly(row[:-9]), ("torn",), annotated=True)
    view = Projection(_ForwardOnly(row), ("deep",), annotated=True)
    expected = msgspec.json.encode(reference.record())
    assert msgspec.json.encode(view.record(view="encoded")) == expected
    assert pyzstd.decompress(b"".join(view.record(view="zstd").chunks())) == expected
    assert view.record(timeline=True) == reference.record(timeline=True)
    assert view.record(view="bounds") == reference.record(view="bounds")
    order = [2050, 2047, 1024, 1023, 0, 2048]
    assert view.message_page(0, order) == reference.message_page(0, order)
    if embedded:
        assert view.locations is None
    else:
        actual = view.locations[0]
        baseline = reference.locations[0]
        assert actual.flags == baseline.flags
        assert actual.positions == baseline.positions
        assert actual.ranges == baseline.ranges and 1024 in actual.ranges
        assert list(actual.sampling) == list(baseline.sampling)


def test_long_sampling_tables_preserve_random_access_and_trainer_pages(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from prime_rl.dashboard.projection import _SamplingTable
    from prime_rl.dashboard.signals import LocatedSignals

    monkeypatch.setattr(transcript, "_BLOCK", 4096)
    nodes = [
        {
            "parent": i - 1 if i else None,
            "token_ids": [i, 2, 3, 4],
            "mask": [False, 1, None, -1] if i % 2 else [True] * 4,
            "logprobs": [-0.25] * (2 if i % 2 else 4),
        }
        for i in range(1057)
    ]
    raw = msgspec.json.encode({"traces": [{"nodes": nodes}]})
    snapshot = Projection(io.BytesIO(raw), ("sampled",), annotated=True)
    samples = snapshot.locations[0].sampling
    assert isinstance(samples, _SamplingTable)
    assert snapshot.record(view="bounds")["bounds"] == ((len(nodes), 1),)
    assert samples[-3:] == list(samples)[-3:]

    def check(i):
        sample = samples[i]
        offset, length = sample.position
        assert msgspec.json.decode(raw[offset : offset + length]) == nodes[i]["logprobs"]
        assert sample.parent == nodes[i]["parent"]
        assert sample.mask().tolist() == list(map(bool, nodes[i]["mask"]))
        assert sample.rank(3) == (1 if i % 2 else 3)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, [1056, 512, 31, 32, 0, 1055, 33] * 10))
    index = LocatedSignals(snapshot.locations, lambda: io.BytesIO(raw), None)
    index.annotate(0, [{"info": {"advantage": 0.25}}], 0.1)
    assert index.complete(0)["maxAbsAdv"] == 0.25
    parts = [(i, 0) for i in (1056, 1, 32, 31, 512)]
    for (i, _), page in zip(parts, index.pages(0, parts, "advantage"), strict=True):
        assert page["token_ids"] == nodes[i]["token_ids"]
        assert page["advantages"] == [0.25] * samples[i].sampled

    # Blocks that would overflow MessagePack or need large scratch space
    # can coexist with packed rows and retain the same sample API.
    rows = list(samples)
    rows[63] = transcript.Sampling(1 << 80, 0, 0, None, 0, None)
    rows[64] = transcript.Sampling(None, 2097153, 1, b"\x80" + b"\0" * (256 << 10), 0, None)
    assert list(_SamplingTable(rows)) == rows


def test_empty_logprobs_preserve_sparse_token_pages(monkeypatch):
    from prime_rl.dashboard.signals import PAGE_TOKENS, LocatedSignals

    # Exercise ordinary short rows, short rows in large messages, and the
    # independent array reader on both sides of the long-page cutoff.
    nodes = []
    for count in (0, 2, 4095, 4096, 4097):
        for logprobs in (None, []):
            for wide in (False, True):
                nodes.append(
                    {
                        "message": {"role": "tool", "content": "x" * (260 << 10) if wide else "ok"},
                        "token_ids": [3] * count,
                        "mask": [False] * count,
                        "is_content": [False] * count,
                        "logprobs": logprobs,
                    }
                )
    raw = msgspec.json.encode({"traces": [{"id": "t", "nodes": nodes}]})
    projection = Projection(io.BytesIO(raw), ("empty",), annotated=True)
    loc = projection.locations[0]
    index = LocatedSignals(projection.locations, lambda: io.BytesIO(raw), None)
    monkeypatch.setattr(index, "_logits", lambda *_: pytest.fail("empty logits must never be decoded"))
    index.annotate(0, [], 0.1)
    reference = SignalIndex(raw, lambda _: [], 0.1)
    assert index.complete(0) == reference.complete(0)
    parts = []
    for i, node in enumerate(nodes):
        count = len(node["token_ids"])
        sample = loc.sampling[i]
        assert sample.probabilities == 0
        if count < 4096 or node["logprobs"] is None:
            assert sample.position is None
        else:
            offset, length = sample.position
            assert raw[offset : offset + length] == b"[]"
        parts.extend((i, start // PAGE_TOKENS) for start in range(0, max(1, count), PAGE_TOKENS))
    for signal in ("mismatch_kl", "stable_mask"):
        assert list(index.pages(0, parts, signal)) == list(reference.pages(0, parts, signal))


def test_short_coverage_keeps_full_mask_and_token_prefix_distinct():
    for mask in (None, [], [False, True], [1, 0], [None, 1], [[], [False]], [False] * 80 + [True]):
        for n in (0, 1, 2, 80, 81):
            raw = msgspec.json.encode({"mask": mask, "is_content": mask, "token_ids": [118] * n})
            node = transcript._node(transcript._locate_node(raw), True)
            assert node["mask"] == ([any(mask)] if mask else None)
            assert node["token_count"] == n
            assert node["_bits"] == (3 if mask and any(mask[:n]) else 0)
    # An out-of-range number may still yield a safe count and mask from
    # JSON syntax alone, including when the prefix starts with true.
    raw = b'{"mask":[true,1e999,' + b"false," * 8 + b'false],"token_ids":[' + b"1e999," * 7 + b"2]}"
    node = transcript._node(transcript._locate_node(raw), True)
    assert node["token_count"] == 8 and node["mask"] == [True] and node["_bits"] == 1


def test_compact_masks_preserve_timeline_sampling_and_original_json_types():
    flags = [False, 1, 0, True] * 20000 + [False, True, False]
    nodes = [
        {"token_ids": [1] * len(flags), "mask": flags, "is_content": flags},
        {"token_ids": [1], "mask": [False] * 200 + [True]},
        {"token_ids": [2], "mask": [None] * 200},
        {"token_ids": [3], "mask": None},
    ]
    raw = msgspec.json.encode({"traces": [{"nodes": nodes}]})
    snapshot = Projection(_ForwardOnly(raw), ("mask",), annotated=True)
    assert [node["mask"] for node in snapshot.record(True)["traces"][0]["nodes"]] == [
        [True],
        [True],
        [False],
        None,
    ]
    location = snapshot.locations[0]
    assert location.flags == [3, 0, 0, 0]
    sample = location.sampling[0]
    assert sample.mask().tolist() == [bool(x) for x in flags]
    for stop in [0, 1, 7, 8, 65537, len(flags) + 1]:
        assert sample.rank(stop) == sum(map(bool, flags[:stop]))
    index = SignalIndex(raw, lambda _: [], 0.1)
    page = index.page(0, 0, "is_content", 32)
    for name in ("mask", "is_content"):
        assert msgspec.json.encode(page[name]) == msgspec.json.encode(flags[65536:67584])


@pytest.mark.parametrize("value", [b"null", b"-1", b"10", b"1e0", b'"true"', b"[false]", b"{}"])
def test_compact_masks_fall_back_for_non_boolean_values(value):
    raw = b"[" + b"false," * 21845 + value + b"]"
    assert transcript._compact_mask(msgspec.Raw(raw)) is None
    assert transcript._timeline_mask(msgspec.Raw(raw)) == [any(msgspec.json.decode(raw))]


def test_medium_strings_stream_without_changing_escaped_or_inline_bodies(monkeypatch):
    from prime_rl.dashboard import projection

    monkeypatch.setattr(transcript, "_BLOCK", 64)
    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 512)
    monkeypatch.setattr(projection, "_INLINE", 512)
    text = 'escaped "line"\n\t\\ 💬' * 90
    messages = [
        {"role": "assistant", "content": text},
        {"role": "assistant", "reasoning_content": text},
        {"content": [{"type": "text", "text": text}, " tail"]},
        {"tool_calls": [{"function": {"arguments": text}}]},
    ]
    for message in messages:
        raw = msgspec.json.encode(message)
        assert 512 < len(raw) < 6 * 512
        row = b'{"traces":[{"nodes":[{"message":' + raw + b"}]}]}"
        view = Projection(_ForwardOnly(row), ("direct",))
        assert bytes(view.messages(0, [0])[0]) == raw
        stub = view.record(timeline=True)["traces"][0]["nodes"][0]["message"]
        assert stub["content"] == projection.snippet(message, 241)
    for escaped in (b"\\u0041", b"\\/"):
        for first in range(61, 68):
            raw = b'{"content":"' + b"a" * first + escaped * 350 + b'"}'
            row = b'{"traces":[{"nodes":[{"message":' + raw + b"}]}]}"
            view = Projection(_ForwardOnly(row), ("escaped",))
            assert view.record()["traces"][0]["nodes"][0]["message"] == msgspec.json.decode(raw)
    damaged = msgspec.json.encode(messages[-1]).replace(b'"arguments":', b'"arguments":1e999,"arguments":')
    with pytest.raises(msgspec.ValidationError):
        Projection(_ForwardOnly(b'{"traces":[{"nodes":[{"message":' + damaged + b"}]}]}"), ("bad",))


def test_large_message_frame_and_preview_match_whole_decode(monkeypatch):
    from prime_rl.dashboard import projection

    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 128)
    monkeypatch.setattr(projection, "_INLINE", 128)
    # Split a surrogate pair, a UTF-8 character and a quoted backslash.
    for token in (b"\\ud83d\\udcac", "💬".encode(), b"\\\\"):
        for cut in range(1, len(token)):
            text = b"x" * 240 + b" " * ((128 << 10) - 240 - cut) + token
            message = b'{"role":"tool","content":"' + text + b'","tool_call_id":"abc"}'
            media = b'{"content":[{"text":"ok","image_url":{"url":"' + b"x" * 1000 + b'"}}]}'
            row = b'{"traces":[{"nodes":[{"message":' + media + b'},{"message":' + message + b"}]}]}"
            snapshot = Projection(_ForwardOnly(row), ("test", cut))
            first, second = snapshot.record(True)["traces"][0]["nodes"]
            expected = msgspec.json.decode(message)
            assert first["message"] == {"content": [{"text": "ok"}]}
            assert second["message"]["content"] == projection.snippet(expected, 241)
            assert second["messageBytes"] == len(msgspec.json.encode(expected))
            assert bytes(snapshot.messages(0, [1])[1]) == msgspec.json.encode(expected)
    with pytest.raises(UnicodeDecodeError):
        Projection(_ForwardOnly(row.replace(b"x" * 1000, b"\xff" * 1000, 1)), ("error",))


def test_large_live_preview_still_checks_utf8_after_the_cut(tmp_path, monkeypatch):
    from prime_rl.dashboard import live

    path = tmp_path / "stream.jsonl"
    prefix = b'{"trace":"t","open":{"id":"t"},"nodes":[{"message":{"role":"assistant","content":"'
    suffix = b'"}}]}' + b"\n"
    text = b"x" * ((256 << 10) - 1) + "🙂".encode() + b"\\u2764" * 1024
    row = prefix + text + suffix
    path.write_bytes(row)
    monkeypatch.setattr(live, "ROW_PROBE", 64)
    summary = live._Summary()
    summary.read(path, path.stat())
    restored = live._Summary.restore(path, summary.tail.stamp, summary.position())
    assert restored.last == summary.last == "x" * live.SNIPPET_CHARS
    assert restored.tail.offset == len(row)
    with pytest.raises(FileNotFoundError):
        live._committed(io.BytesIO(row), len(row) - 1)

    for bad in (b"\xff", b"\xc2", b"\xf4\x90\x80\x80"):
        path.write_bytes(prefix + text + bad + suffix)
        with pytest.raises(UnicodeDecodeError):
            live._Summary().read(path, path.stat())


def test_chunked_message_page_matches_whole_response_and_validates_first():
    messages = [{"content": str(i) + "🙂" * (1 << 19)} for i in range(3)]
    raw = msgspec.json.encode({"traces": [{"nodes": [{"message": m} for m in messages]}]})
    snapshot = Projection(_ForwardOnly(raw), ("stream",))
    with pytest.raises(IndexError):
        snapshot.message_page(0, [2, 1, 0, -1])
    order = [2, 1, 1, 0]
    chunks = snapshot.message_page(0, order)
    expected = msgspec.json.encode({i: messages[i] for i in order})
    assert not isinstance(chunks, bytes)
    pieces = []
    for piece in chunks:
        assert len(piece) <= 512 << 10
        assert not snapshot.lock.locked()
        pieces.append(piece)
    assert b"".join(pieces) == expected
    assert snapshot.message_page(0, [1]) == msgspec.json.encode({1: messages[1]})


@pytest.mark.parametrize("ascii_only", [False, True])
def test_multipart_streams_keep_canonical_bytes_and_distinct_previews(tmp_path, monkeypatch, ascii_only):
    import json

    from prime_rl.dashboard import live, projection

    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 128)
    monkeypatch.setattr(projection, "_INLINE", 128)
    monkeypatch.setattr(live, "_BODY_THRESHOLD", 128)
    text = " \r\n" * (64 << 10) + '🚀\x00\t"\\tail'
    content = [
        {"type": "text", "text": "before"},
        {"type": "image_url", "image_url": {"url": "🚀" * 1024}},
        {"type": "text", "text": text},
        "!",
        {"type": "text", "text": "after"},
    ]
    raw = json.dumps({"role": "assistant", "content": content}, ensure_ascii=ascii_only).encode()
    content[1].pop("image_url")
    expected = {"role": "assistant", "content": content}
    row = b'{"traces":[{"nodes":[{"message":' + raw + b"}]}]}\r\n"
    snapshot = Projection(_ForwardOnly(row), ("multipart",))
    node = snapshot.record(True)["traces"][0]["nodes"][0]
    assert node["message"]["content"] == projection.snippet(expected, 241)
    assert node["message"]["content"].endswith("tail!after")
    assert node["messageBytes"] == len(msgspec.json.encode(expected))
    assert bytes(snapshot.messages(0, [0])[0]) == msgspec.json.encode(expected)

    path = tmp_path / "stream.jsonl"
    path.write_bytes(b'{"trace":"t","open":{"id":"t"},"nodes":[{"message":' + raw + b"}]}\r\n")
    summary = live._Summary()
    summary.read(path, path.stat())
    assert summary.last == " ".join(("before " + text + " after").split())
    viewer = live.live_viewer(path)
    result = viewer.read(path, path.stat(), "a", None, paged=True)
    assert result["traces"][0]["nodes"][0]["messageBytes"] == node["messageBytes"]
    assert msgspec.json.encode(viewer.messages(path, "a", [0], encoded=True)) == msgspec.json.encode({0: expected})


def test_multipart_preview_validates_after_the_visible_cut():
    from prime_rl.dashboard import live

    prefix = b'[{"text":"' + b"x" * (130 << 10) + b'"},'
    for suffix in (b'{"text":"\xff"}]', b'{"image_url":{"url":"\xc3"}}]'):
        with pytest.raises(UnicodeDecodeError):
            live._preview(msgspec.Raw(prefix + suffix))
    with pytest.raises(msgspec.DecodeError):
        live._preview(msgspec.Raw(prefix + b'{"text":"\\uZZZZ"}]'))
    with pytest.raises(msgspec.ValidationError):
        media = b'{"image_url":{"url":"' + b"z" * (130 << 10) + b'","width":1e400}}]'
        live._preview(msgspec.Raw(prefix + media))
    with pytest.raises(TypeError):
        live._preview(msgspec.Raw(prefix + b'{"text":42}]'))


def test_grouped_body_frames_cross_trace_boundaries_and_stream_large_selections(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from prime_rl.dashboard import projection

    monkeypatch.setattr(projection, "_INLINE", 0)

    def sized(n):
        message = {"role": "assistant", "content": ""}
        message["content"] = "x" * (n - len(msgspec.json.encode(message)))
        return message

    first = [{"role": "user", "content": "before 🔥"}]
    messages = [{"role": "assistant", "content": f"message {i} 💡"} for i in range(20)]
    messages[3:3] = [sized(n) for n in (4095, 4096, 4097, (4 << 20) + 1)]
    traces = [{"nodes": [{"message": item} for item in group]} for group in (first, messages)]
    view = Projection(_ForwardOnly(msgspec.json.encode({"traces": traces})), ("groups",))
    assert view.body_frames[0] == view.body_frames[1]
    assert len(view.offsets) - 1 < len(view.sizes)
    assert view.message_page(0, [0]) == msgspec.json.encode({0: first[0]})

    def check(ids):
        assert view.message_page(1, ids) == msgspec.json.encode({i: messages[i] for i in ids})

    ids = [5, 7, 4, 9, 0, 3, 8, 0]
    mixed = [7, 1, 6, *ids]
    page = view.message_page(1, mixed)
    next(page)
    page.close()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, [ids, ids[::-1], [0], [7, 5]] * 8))
    assert b"".join(view.message_page(1, mixed)) == msgspec.json.encode({i: messages[i] for i in mixed})

    view.reset()
    view.collect({"message": first[0]})
    view.reset()
    assert not view._pending and not view.body_starts and not view.body_frames


def test_torn_nested_record_releases_encoder_and_preserves_random_message_reads(monkeypatch):
    from prime_rl.dashboard import projection

    monkeypatch.setattr(transcript, "_BLOCK", 2048)
    monkeypatch.setattr(projection, "_INLINE", 0)
    builds = {}

    class Observe(Projection):
        def collect(self, node):
            super().collect(node)
            builds.setdefault(self, set()).add(self._compressor)

    messages = [
        {
            "role": "assistant",
            "content": f"{i} " + '\\\\" }],},{🙂' * (i % 16),
            "tool_calls": [{"id": str(j), "function": {"arguments": "}],{{"}} for j in range(8)],
        }
        for i in range(135)
    ]
    nodes = [{"message": message, "token_ids": [i], "mask": [True]} for i, message in enumerate(messages)]
    row = msgspec.json.encode({"traces": [{"nodes": nodes}]})
    with pytest.raises(msgspec.DecodeError):
        Observe(_ForwardOnly(row[:-13]), ("partial",))
    view = Observe(_ForwardOnly(row + b"\r\n"), ("complete",))
    assert len(builds) == 2
    for owner, encoders in builds.items():
        assert len(encoders) == 1 and None not in encoders
        assert owner._compressor is None
    order = [134, 0, 77, 29, 133]
    assert view.message_page(0, order) == msgspec.json.encode({i: messages[i] for i in order})
    positions = view.locations[0].positions
    for i, node in enumerate(nodes):
        offset, width, count = positions[3 * i : 3 * i + 3]
        assert count == 1 and msgspec.json.decode(row[offset : offset + width]) == node


def test_link_counts_do_not_reload_inline_messages_or_judge_data(monkeypatch):
    traces = [
        {"nodes": [{"parent": 1}, {"parent": 1}, {"parent": -1}], "info": {"judge": "x" * (256 << 10)}},
        {"nodes": [{"parent": i - 1} for i in range(130)]},
        {"nodes": []},
    ]
    view = Projection(_ForwardOnly(msgspec.json.encode({"traces": traces})), ("link-counts",))
    original = view._load

    def load(frame):
        assert frame != view.manifest
        return original(frame)

    monkeypatch.setattr(view, "_load", load)
    assert view.record(view="bounds")["bounds"] == ((3, 2), (130, 1), (0, 0))
