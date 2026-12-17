"""An open token page must survive unrelated updates to its stream."""

import struct
from concurrent.futures import ThreadPoolExecutor

import msgspec
import pytest

from prime_rl.dashboard import projection, series, server, transcript
from prime_rl.dashboard.episodes import EpisodeIndex, Source
from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.chunks import open_chunk, seal
from prime_rl.monitors.file.traces.index import index_row
from prime_rl.monitors.file.traces.update import make_update, update_index_row


def test_short_token_batches_preserve_order_and_limits(tmp_path, monkeypatch):
    nodes = [{"token_ids": [i], "mask": [True]} for i in range(67)]
    nodes.extend([{"token_ids": [1], "mask": [True] * 4000}, {}, {"token_ids": [5] * 8}])
    index = SignalIndex(msgspec.json.encode({"traces": [{"nodes": nodes}]}), lambda _: [], 0.1)
    monkeypatch.setattr(server, "_signals", {(tmp_path, 1, "v1"): index})
    monkeypatch.setitem(server._run_registry, "short", tmp_path)

    def load(parts, **kwargs):
        result = server.token_nodes("short", 1, "v1", 0, "mismatch_kl", parts, **kwargs)
        return msgspec.json.decode(result.body)

    parts = [(i, 0) for i in reversed(range(67))] + [(12, 0)]
    pages = load(parts, short=True, normalize=True)
    assert [page["token_ids"][0] for page in pages] == [i for i, _ in parts]
    assert "deltas" in pages[0] and all("deltas" not in page for page in pages[1:])
    assert load(parts[-64:]) == pages[-64:]
    with pytest.raises(server.HTTPException) as error:
        load(parts)
    assert error.value.status_code == 400
    for invalid in ([(0, 0)] * 513, [(0, 1)], [(-1, 0)], [(70, 0)], [(68, 0)], [(69, 0)] * 257):
        with pytest.raises(server.HTTPException) as error:
            load(invalid, short=True)
        assert error.value.status_code == 400
    # One recorded token with an excessively long mask can still
    # exceed the byte budget. Ordinary requests remain available.
    with pytest.raises(server.HTTPException) as error:
        load([(67, 0)] * 65, short=True)
    assert error.value.status_code == 413
    assert load([(67, 0)])[0]["mask"] == nodes[67]["mask"]


def test_large_episode_metadata_stays_mergeable_without_expanding_judge_calls(tmp_path, monkeypatch):
    import pyzstd

    monkeypatch.setitem(server._run_registry, "wide", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(projection, "_cache", {})
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    calls = [{"content": "A" * (300 << 10) + " 🌍\0"}]
    info = {"judge_calls": calls, "ship": {"step": 2, "detail": {"old": True}}, "scalar": 7}
    small = {"id": "small", "nodes": [{"message": {"role": "user", "content": "hello"}}]}
    large = {"id": "large", "nodes": [{"parent": i - 1 if i else None} for i in range(1500)], "info": info}
    episode = {"id": "ep", "task": {"value": "ticket"}, "traces": [small, large]}
    (stream / "00000.jsonl").write_bytes(msgspec.json.encode(episode) + b"\n")
    get_index_path(stream).write_bytes(msgspec.json.encode(index_row(1, episode, 0, 0)) + b"\n")
    updates = get_annotations_dir(tmp_path) / "trainer"
    updates.mkdir(parents=True)
    update = make_update("large", info={"ship": {"detail": {"new": False}}, "scalar": {"x": 7}})
    (updates / "00000.jsonl").write_bytes(msgspec.json.encode(update) + b"\n")
    get_index_path(updates).write_bytes(msgspec.json.encode(update_index_row(update, 0, 0)) + b"\n")

    def read(view):
        return server.get_episode("wide", 1, compact=True, paged=True, view=view)

    expected = read("full")
    merged = {"judge_calls": calls, "ship": {"step": 2, "detail": {"old": True, "new": False}}, "scalar": {"x": 7}}
    assert expected["traces"][1]["info"] == merged
    assert read("info")["traces"][1]["info"] == merged
    assert server.episode_info("wide", 1).body == msgspec.json.encode(read("info"))
    assert msgspec.json.encode(read("stream")) == msgspec.json.encode(expected)
    packed = read("zstd")
    assert isinstance(packed["traces"][1]["info"]["judge_calls"], msgspec.Raw)
    assert pyzstd.decompress(b"".join(packed.chunks())) == msgspec.json.encode(expected)


def test_paged_agents_keep_first_turns_and_linked_results(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setitem(server._run_registry, "agents", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(projection, "_HEAD_MESSAGES", 2)
    monkeypatch.setattr(projection, "_INLINE", 4096)
    monkeypatch.setattr(transcript, "_BLOCK", 512)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    path = stream / "00000.jsonl"
    first = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "tool_calls": [{"id": "call"}]},
        *({"role": "tool", "tool_call_id": "call", "content": str(i)} for i in range(8)),
    ]
    later = [{"role": "assistant", "content": f"{i} " + "x" * 400} for i in range(18)]
    messages = first + later
    nodes = [{"message": m, "token_ids": [i], "mask": [True]} for i, m in enumerate(messages)]
    traces = [{"id": str(i), "nodes": nodes} for i in range(3)]
    with path.open("wb") as f, get_index_path(stream).open("wb") as index:
        for line, items in enumerate(([{"id": "short", "nodes": nodes[:12]}], traces), 1):
            episode = {"id": str(line), "traces": items}
            index.write(msgspec.json.encode(index_row(line, episode, 0, f.tell())) + b"\n")
            f.write(msgspec.json.encode(episode) + b"\n")

    short = server.get_episode("agents", 1, compact=True, paged=True)
    assert "bodyTag" not in short
    assert [n["message"] for n in short["traces"][0]["nodes"]] == messages[:12]
    record = server.get_episode("agents", 2, compact=True, paged=True)
    tag = record["bodyTag"]
    for i, trace in enumerate(record["traces"]):
        assert [n["message"] for n in trace["nodes"][: len(first)]] == first
        ids = list(reversed(range(len(first), len(messages))))
        assert all(trace["nodes"][j]["deferred"] for j in ids)
        page = server.episode_messages("agents", 2, i, tag, ids)
        assert msgspec.json.decode(page.body) == {str(j): messages[j] for j in ids}

    # Old clients can still request a previously deferred node that is
    # now inline. Ask them to refresh instead of failing that page.
    old = hashlib.blake2s(repr(projection.snapshot(stream, 2, tag).source.key).encode(), digest_size=12).hexdigest()
    with pytest.raises(server.HTTPException) as exc:
        server.episode_messages("agents", 2, 1, old, [0])
    assert exc.value.status_code == 409
    projection._cache.clear()
    menu = msgspec.json.decode(server.signal_coverage("agents", 2, menu=True).body)
    assert menu["version"].partition(".")[0].endswith(tag)
    assert server.get_episode("agents", 2, compact=True, paged=True) == record


def test_active_body_pages_survive_neighbor_reads_and_unrelated_appends(tmp_path, monkeypatch):
    monkeypatch.setitem(server._run_registry, "open", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(projection, "_INLINE", 64)
    monkeypatch.setattr(transcript, "_BLOCK", 512)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    path = stream / "00000.jsonl"
    message = {"role": "assistant", "content": "hello\n🌕" * 200}
    node = {"message": message, "token_ids": [11, 5], "mask": [0, 1], "advantages": [0, 0.75]}

    def append(line):
        nodes = [node] if line == 1 else []
        ep = {"id": f"ep-{line}", "traces": [{"id": f"t-{line}", "nodes": nodes}]}
        with path.open("ab") as f, get_index_path(stream).open("ab") as index:
            row = index_row(line, ep, 0, f.tell())
            f.write(msgspec.json.encode(ep) + b"\n")
            index.write(msgspec.json.encode(row) + b"\n")

    def read(line=1):
        return server.get_episode("open", line, compact=True, paged=True)

    def menu():
        return msgspec.json.decode(server.signal_coverage("open", 1, menu=True).body)

    append(1)
    original = read()
    tag = original["bodyTag"]
    assert projection.snapshot(stream, 1, tag).locations is None
    first = menu()
    for line in range(2, 13):
        append(line)
        read(line)
        # The first tab requests only message pages while another browses.
        page = server.episode_messages("open", 1, 0, tag, [0])
        assert msgspec.json.decode(page.body) == {"0": message}
    assert len(projection._cache) == 8
    assert {key.line for key in projection._cache} == {1, *range(6, 13)}
    assert read() == original and menu() == first
    seal(path)
    assert read() == original and menu() == first
    assert sum(key.line == 1 for key in projection._cache) == 1

    # A new annotation must still be seen by the already open tab.
    updates = get_annotations_dir(tmp_path) / "orchestrator"
    updates.mkdir(parents=True)
    update = make_update("t-1", info={"ship": {"step": 43}})
    get_index_path(updates).write_bytes(msgspec.json.encode(update_index_row(update, 0, 0)) + b"\n")
    (updates / "00000.jsonl").write_bytes(msgspec.json.encode(update) + b"\n")
    assert read()["traces"][0]["info"]["ship"]["step"] == 43
    assert menu()["version"] != first["version"]


def test_revisiting_old_body_does_not_hide_newer_source(tmp_path, monkeypatch):
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(projection, "_INLINE", 64)
    path = tmp_path / "00000.jsonl"

    def read():
        with path.open("rb") as f:
            return projection.projection(tmp_path, 1, f)

    def row(value):
        node = {"message": {"role": "assistant", "content": value}, "advantages": [1]}
        return msgspec.json.encode({"id": "e", "traces": [{"id": "t", "nodes": [node]}]})

    content = row("a" * 128)
    path.write_bytes(content)
    partial = read()
    with path.open("ab") as f:
        f.write(b"junk\n")
    with pytest.raises(msgspec.DecodeError):
        read()
    path.write_bytes(content + b"\n")
    first = read()
    assert first is not partial
    path.write_bytes(row("b" * 128) + b"\n")
    second = read()
    assert second is not first
    path.write_bytes(row("c" * 100) + b"\n")
    third = read()
    assert third is not second

    replacement = path.with_suffix(".new")
    replacement.write_bytes(path.read_bytes() + b"{}\n")
    replacement.replace(path)
    current = read()
    assert current is not third
    assert projection.snapshot(tmp_path, 1, first.tag) is first
    with path.open("ab") as f:
        f.write(b"{}\n")
    assert read() is current
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read()
    assert projection.snapshot(tmp_path, 1, first.tag) is first


def test_open_token_snapshot_survives_append_and_seal(tmp_path, monkeypatch):
    monkeypatch.setitem(server._run_registry, "growing", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(transcript, "_BLOCK", 1024)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    path = stream / "00000.jsonl"
    ids = list(range(PAGE_TOKENS + 12))

    def append(line, tokens):
        ep = {"id": f"ep-{line}", "traces": [{"id": f"t-{line}", "nodes": [{"token_ids": tokens}]}]}
        with path.open("ab") as f, get_index_path(stream).open("ab") as index:
            row = index_row(line, ep, 0, f.tell())
            f.write(msgspec.json.encode(ep) + b"\n")
            index.write(msgspec.json.encode(row) + b"\n")

    append(1, [5])
    append(2, ids)
    server.get_episode("growing", 2, compact=True, paged=True)
    append(3, [6])
    version = msgspec.json.decode(server.signal_coverage("growing", 2, menu=True).body)["version"]
    assert isinstance(server._token_snapshot("growing", 2, version, 0), server.LocatedSignals)

    def check_page():
        page = server.token_nodes("growing", 2, version, 0, "mask", [(0, 1)])
        assert msgspec.json.decode(page.body)[0]["token_ids"] == ids[PAGE_TOKENS:]

    append(4, [7])
    check_page()
    seal(path)
    check_page()
    server._signals.clear()
    assert msgspec.json.decode(server.signal_coverage("growing", 2, menu=True).body)["version"] == version
    check_page()


def test_located_ranges_reject_incomplete_reads_and_bad_seals(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from prime_rl.dashboard import signals

    monkeypatch.setitem(server._run_registry, "short", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(transcript, "_BLOCK", 1024)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    path = stream / "00000.jsonl"
    ids = list(range(65536))
    ep = {"id": "episode", "traces": [{"id": "t", "nodes": [{"token_ids": ids}]}]}
    path.write_bytes(msgspec.json.encode(ep) + b"\n")
    get_index_path(stream).write_bytes(msgspec.json.encode(index_row(1, ep, 0, 0)) + b"\n")
    server.get_episode("short", 1, compact=True, paged=True)
    version = msgspec.json.decode(server.signal_coverage("short", 1, menu=True).body)["version"]
    index = server._token_snapshot("short", 1, version, 0)
    assert isinstance(index, server.LocatedSignals)

    def page():
        return server.token_nodes("short", 1, version, 0, "mask", [(0, 18)]).body

    original = server._episode_stream

    @contextmanager
    def truncated(*args):
        with original(*args) as f:
            read = f.read
            f.read = lambda n: read(n - 1)
            yield f

    with monkeypatch.context() as patch:
        patch.setattr(server, "_episode_stream", truncated)
        with pytest.raises(server.HTTPException) as error:
            page()
        assert error.value.status_code == 409
        assert not index.boundaries
    expected = ids[18 * PAGE_TOKENS : 19 * PAGE_TOKENS]
    scans = []
    cuts = signals._array_cuts

    def count_scan(*args):
        scans.append(args[1])
        return cuts(*args)

    monkeypatch.setattr(signals, "_array_cuts", count_scan)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(page) for _ in range(4)]
        assert all(msgspec.json.decode(result.result())[0]["token_ids"] == expected for result in results)
    assert len(scans) == len(index.boundaries) == 1
    seal(path)
    assert msgspec.json.decode(page())[0]["token_ids"] == expected
    # Rebuilding the token snapshot still uses the same projection and offsets.
    server._signals.clear()
    assert msgspec.json.decode(server.signal_coverage("short", 1, menu=True).body)["version"] == version
    fresh = server._token_snapshot("short", 1, version, 0)
    assert fresh.boundaries is index.boundaries

    reads = []
    fetch = fresh._fetch

    def count_read(stream, at, size):
        reads.append((at, size))
        return fetch(stream, at, size)

    monkeypatch.setattr(fresh, "_fetch", count_read)
    parts = [(0, i) for i in (5, 6, 7, 8, 13, 2, 2, 29, 30, 31)]
    for _ in range(2):
        response = server.token_nodes("short", 1, version, 0, "mask", parts)
        for (_, i), data in zip(parts, msgspec.json.decode(response.body), strict=True):
            assert data["token_ids"] == ids[i * PAGE_TOKENS : (i + 1) * PAGE_TOKENS]
    assert len(scans) == 1
    assert len(reads) == 4
    path.with_suffix(".jsonl.zst").write_bytes(b"broken")
    with pytest.raises(server.HTTPException) as error:
        page()
    assert error.value.status_code == 409


def test_giant_token_scan_resumes_only_at_complete_pages_and_recovers_after_short_read():
    from io import BytesIO

    from prime_rl.dashboard.signals import PAGE_TOKENS, LocatedSignals

    values = list(range(262145))
    raw = b"prefix" + msgspec.json.encode(values)
    index = LocatedSignals([], None, None)
    position = (6, len(raw) - 6)
    stream = BytesIO(raw)
    assert index._range(stream, position, 0, PAGE_TOKENS) == values[:PAGE_TOKENS]
    assert stream.tell() < len(raw) // 4
    first = index.boundaries[6]
    assert first[-1] < len(raw)
    with pytest.raises(EOFError):
        index._range(BytesIO(raw[:-1]), position, len(values) - 3, len(values))
    assert index.boundaries[6] is first
    for start in (PAGE_TOKENS - 1, 131071, len(values) - 3, 0):
        stop = start + PAGE_TOKENS
        assert index._range(stream, position, start, stop) == values[start:stop]
    assert index.boundaries[6][-1] == len(raw)

    # A nested value in a later block requires normal JSON decoding.
    nested = raw[:-1] + b',[1,2],"a,b"]'
    index = LocatedSignals([], None, None)
    position = (6, len(nested) - 6)
    stream = BytesIO(nested)
    assert index._range(stream, position, 0, 1) == [0]
    assert index._range(stream, position, len(values), len(values) + 2) == [[1, 2], "a,b"]
    assert not index.boundaries


def test_token_separators_after_the_first_window_still_detect_nested_values():
    from io import BytesIO

    index = server.LocatedSignals([], None, None)
    raw = b"[" + b"0," * 65536 + b'[1,2],"a,b"]'
    stream = BytesIO(b"prefix" + raw)
    assert index._range(stream, (6, len(raw)), 65535, 65538) == [0, [1, 2], "a,b"]
    assert not index.boundaries


@pytest.mark.parametrize("replace", [False, True])
def test_growing_chunk_rejects_rewrite(tmp_path, replace):
    path = tmp_path / "00000.jsonl"
    original = b'{"id":"a"}\n'
    path.write_bytes(original)
    with path.open("rb") as stream:
        key = projection.record_key(tmp_path, 1, stream)
        source = projection.RecordSource.capture(key, stream)
    if replace:
        replacement = path.with_suffix(".tmp")
        replacement.write_bytes(original * 2)
        replacement.replace(path)
    else:
        path.write_bytes(b'{"id":"b"}\n' + original)
    with path.open("rb") as stream:
        assert not source.matches(projection.record_key(tmp_path, 1, stream), stream)

    # Index replacement may point the same line at a different sealed
    # chunk, even with an identical offset and matching boundary bytes.
    other = tmp_path / "00001.jsonl"
    other.write_bytes(original)
    seal(other)
    with open_chunk(tmp_path, 1) as stream:
        assert not source.matches(projection.record_key(tmp_path, 1, stream), stream)


@pytest.mark.parametrize("located", [False, True])
@pytest.mark.parametrize("bare", [False, True])
def test_cold_bookmark_signals_match_the_completed_index(tmp_path, monkeypatch, located, bare):
    monkeypatch.setitem(server._run_registry, "cold", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    if located:
        monkeypatch.setattr(transcript, "_BLOCK", 64)
    node = {"token_ids": [1, 2], "mask": [True, True], "logprobs": [-1.5, -0.5]}
    ep = {"id": "e", "traces": [{"id": name, "nodes": [node]} for name in ["one", "two"]]}
    encode = msgspec.json.encode
    if bare:
        stream = tmp_path / "traces.jsonl"
        stream.write_bytes(encode(ep) + b"\n")

        def cached(fd, buffers, offset, flags):
            with stream.open("rb") as f:
                f.seek(offset)
                return f.readinto(buffers[0])

        monkeypatch.setattr(series.os, "RWF_NOWAIT", 8, raising=False)
        monkeypatch.setattr(series.os, "preadv", cached, raising=False)
        monkeypatch.setattr(series, "_MIN_PREVIEW", 1)
        summaries = server.summary_index(stream, server.STATE_DIR / "summaries-v3")
        assert summaries.recent(Source.capture(stream), 128, "two")
    else:
        stream = get_trace_stream(tmp_path)
        stream.mkdir(parents=True)
        (stream / "00000.jsonl").write_bytes(encode(ep) + b"\n")
        with get_index_path(stream).open("wb") as index:
            index.write(encode(index_row(1, ep, 0, 0)) + b"\n")
            for line in range(2, 1002):
                index.write(encode({"line": line, "trace_ids": [f"t{line}"], "padding": "*" * 300}) + b"\n")
    for source in ("trainer", "orchestrator"):
        producer = get_annotations_dir(tmp_path) / source
        producer.mkdir(parents=True)
        with (producer / "00000.jsonl").open("wb") as body, get_index_path(producer).open("wb") as index:
            for name in ("two", "one", "two"):
                fields = {0: {"trainer_logprobs": [-0.25, -0.5]}} if source == "trainer" else {}
                update = make_update(name, info={"advantage": 0.5}, branches=fields)
                raw = encode(update_index_row(update, 0, body.tell()))
                index.write(raw.replace(b'"two"', rb'"tw\u006f"') + b"\n")
                body.write(encode(update) + b"\n")
    table = server.episode_index(tmp_path, server.STATE_DIR / "episodes-v3")
    calls = []
    scan = table._scan_updates

    def count(*args):
        assert not server._signal_build.locked()
        calls.append(1)
        return scan(*args)

    def menu(_):
        return server.signal_coverage("cold", 1, menu=True).body

    with monkeypatch.context() as patch:
        patch.setattr(table, "_scan_updates", count)
        patch.setattr(server, "browse_index", lambda *a: pytest.fail("blocked on cohort construction"))
        linked = msgspec.json.decode(server.trace_preview("cold", "two").body)["episode"]
        assert linked["pendingInfo"]
        if bare:
            assert server.get_episode("cold", 1, compact=True, paged=True, preview=True) == linked
        assert not calls
        with ThreadPoolExecutor(max_workers=4) as pool:
            menus = list(pool.map(menu, range(8)))
        assert len(set(menus)) == 1 and len(calls) == 1
        version = msgspec.json.decode(menus[0])["version"]
        assert isinstance(server._token_snapshot("cold", 1, version, 0), server.LocatedSignals) == located
        page = server.token_nodes("cold", 1, version, 1, "mismatch_kl", [(0, 0)]).body
        assert msgspec.json.decode(page)[0]["trainer_logprobs"] == [-0.25, -0.5]
    server._signals.clear()
    with server.browse_index(tmp_path, stream):
        pass
    assert menu(0) == menus[0]
    info = msgspec.json.decode(server.episode_info("cold", 1).body)
    assert [t["info"]["advantage"] for t in info["traces"]] == [0.5, 0.5]
    assert "pendingInfo" not in server.get_episode("cold", 1, compact=True, paged=True, preview=True)
    assert server.token_nodes("cold", 1, version, 1, "mismatch_kl", [(0, 0)]).body == page


@pytest.mark.parametrize("extra", [b"{", b"{\n", b" " * (1 << 20) + b"\n"], ids=["partial", "malformed", "oversized"])
def test_cold_signal_lookup_defers_to_the_table_on_incomplete_or_oversized_rows(tmp_path, extra):
    index = tmp_path / "updates.jsonl"
    row = b'{"trace_id":"one","offset":12}\n'
    index.write_bytes(row + extra)
    table = EpisodeIndex(tmp_path / "db")
    assert table.preview_updates((Source.capture(index, tmp_path),), ["one"]) is None


@pytest.mark.parametrize("length", [65535, 65536, 65537, 1 << 20, (1 << 20) + 1])
def test_cold_signal_matches_across_read_boundaries(tmp_path, length):
    index = tmp_path / "updates.jsonl"
    first = b'{"trace_id":"other"}'
    escaped = b'{"trace_id":"\\u006fne","offset":17}\r\n'
    index.write_bytes(first.ljust(length - 1) + b"\n" + escaped)
    table = EpisodeIndex(tmp_path / "db")
    expected = {"one": [(tmp_path, {"chunk": 0, "offset": 17})]} if length <= 1 << 20 else None
    assert table.preview_updates((Source.capture(index, tmp_path),), ["one"]) == expected


def test_cold_signal_lookup_discards_stale_references(tmp_path):
    index = tmp_path / "updates.jsonl"
    index.write_bytes(b'{"trace_id":"one","offset":12,"info":{"advantage":0.1}}\n')
    source = Source.capture(index, tmp_path)
    table = EpisodeIndex(tmp_path / "db")
    assert table.preview_updates((source,), ["one"]) == {"one": [(tmp_path, {"chunk": 0, "offset": 12})]}
    with index.open("ab") as f:
        f.write(b'{"trace_id":"one","offset":23}\n')
    assert table.preview_updates((Source.capture(index, tmp_path),), ["one"]) is None


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize(
    "fault", ["missing", "partial", "foreign", "short", "missing_bin", "invalid", "sealed", "utf8", "deep"]
)
def test_pending_annotation_recovers_without_rewriting_the_index(tmp_path, monkeypatch, preview, fault):
    monkeypatch.setitem(server._run_registry, "late", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    if preview:
        monkeypatch.setattr(transcript, "_BLOCK", 64)
    encode = msgspec.json.encode
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    node = {"token_ids": [10, 11], "mask": [True, True], "logprobs": [-1.5, -0.5]}
    episode = {"id": "e", "traces": [{"id": "target", "nodes": [node]}]}
    (stream / "00000.jsonl").write_bytes(encode(episode) + b"\n")
    with get_index_path(stream).open("wb") as index:
        index.write(encode(index_row(1, episode, 0, 0)) + b"\n")
        if preview:
            for line in range(2, 1002):
                index.write(encode({"line": line, "trace_ids": [f"t{line}"], "padding": "*" * 300}) + b"\n")
    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)
    body, binary = producer / "00000.jsonl", producer / "00000.bin"
    ref = {"bin": 0, "offset": 0, "count": 2}
    update = make_update("target", branches={0: {"trainer_logprobs": ref}})
    get_index_path(producer).write_bytes(encode(update_index_row(update, 0, 0)) + b"\n")
    raw = encode(update) + b"\n"
    floats = struct.pack("<ff", -0.25, -0.5)
    if fault == "partial":
        body.write_bytes(raw[:12])
    elif fault == "utf8":
        body.write_bytes(raw.replace(b"target", b"\xffarget"))
    elif fault == "deep":
        body.write_bytes(b'{"extra":' + b"[" * 40000 + b"0" + b"]" * 40000 + b"," + raw[1:])
    elif fault == "foreign":
        body.write_bytes(encode(make_update("other", branches={0: {"trainer_logprobs": [-9, -7]}})) + b"\n")
        assert not server._updates_at([(producer, {"trace_id": "target"})], packed=False)
    elif fault == "invalid":
        body.write_bytes(raw.replace(b'"count":2', b'"count":null'))
    elif fault != "missing":
        body.write_bytes(raw)
        if fault == "short":
            binary.write_bytes(floats[:-1])
        elif fault == "sealed":
            binary.write_bytes(floats)
            seal(binary)
            with binary.with_suffix(".bin.zst").open("r+b") as f:
                f.write(b"bad!")

    def menu(previous=None):
        return msgspec.json.decode(server.signal_coverage("late", 1, menu=True, previous=previous).body)

    def values(version):
        data = server.token_nodes("late", 1, version, 0, "mismatch_kl", [(0, 0)])
        return msgspec.json.decode(data.body)[0].get("trainer_logprobs")

    if preview:
        assert server.trace_preview("late", "target").status_code == 200
        monkeypatch.setattr(server, "browse_index", lambda *a: pytest.fail("blocked on the full table"))
    else:
        server.get_episode("late", 1, compact=True, paged=True)
    first = menu()
    assert first["pending"] and first["traces"][0]["annotated"] == 0
    with monkeypatch.context() as patch:
        patch.setattr(server, "annotation_streams", lambda *a: pytest.fail("scanned producers on a retry"))
        assert menu(first["version"]) == {"unchanged": True}
        assert values(first["version"]) is None

    binary.write_bytes(floats)
    body.write_bytes(raw)
    fixed = menu(first["version"])
    assert "pending" not in fixed and fixed["version"] != first["version"]
    assert values(fixed["version"]) == [-0.25, -0.5]
    with pytest.raises(server.HTTPException) as stale:
        values(first["version"])
    assert stale.value.status_code == 409
    replacement = producer / "replacement"
    replacement.write_bytes(struct.pack("<ff", -2, -3))
    replacement.replace(binary)
    # Token pages belong to the materialized snapshot, even after a replacement.
    assert values(fixed["version"]) == [-0.25, -0.5]
    latest = menu()
    assert latest["version"] != fixed["version"]
    assert values(latest["version"]) == [-2, -3]
    assert menu() == latest


def test_menu_refresh_after_first_producer_and_episode_replacement(tmp_path, monkeypatch):
    monkeypatch.setitem(server._run_registry, "open", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    encode = msgspec.json.encode
    node = {"token_ids": [3, 5], "mask": [True, True], "logprobs": [-1.5, -0.5]}

    def write(tid):
        episode = {"id": "episode-" + tid, "traces": [{"id": tid, "nodes": [node]}]}
        new = stream / "new"
        new.write_bytes(encode(episode) + b"\n")
        new.replace(stream / "00000.jsonl")
        get_index_path(stream).write_bytes(encode(index_row(1, episode, 0, 0)) + b"\n")

    def menu(previous=None):
        return msgspec.json.decode(server.signal_coverage("open", 1, menu=True, previous=previous).body)

    write("one")
    server.get_episode("open", 1, compact=True, paged=True)
    initial = menu()
    assert menu(initial["version"]) == {"unchanged": True}
    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)
    update = make_update("one", branches={0: {"trainer_logprobs": [-0.25, -0.5]}})
    (producer / "00000.jsonl").write_bytes(encode(update) + b"\n")
    row = encode(update_index_row(update, 0, 0)) + b"\n"
    index = get_index_path(producer)
    index.write_bytes(row[:-3])
    partial = menu(initial["version"])
    assert partial["traces"][0]["annotated"] == 0
    with index.open("ab") as f:
        f.write(row[-3:])
    ready = menu(partial["version"])
    assert ready["traces"][0]["annotated"] == 1
    assert menu(ready["version"]) == {"unchanged": True}
    write("two")
    with pytest.raises(server.HTTPException) as changed:
        menu(ready["version"])
    assert changed.value.status_code == 409
    assert menu()["traces"][0]["annotated"] == 0


def test_damaged_annotation_index_preserves_the_last_committed_cursor(tmp_path):
    stream = tmp_path / "episodes"
    stream.write_bytes(b'{"trace_ids":["one"]}\n')
    updates = tmp_path / "updates"
    table = EpisodeIndex(tmp_path / "db")
    first = b'{"trace_id":"one","chunk":0,"offset":20,"info":{"bad":"\xff"}}\n'
    second = b'{"trace_id":"one","offset":40}\n'
    updates.write_bytes(first + second.replace(b"one", b"\xffne"))
    with table.open((Source.capture(stream), Source.capture(updates, tmp_path))):
        assert [row["offset"] for _, row in table.annotations("one")] == [20]
        assert table.state.cursors[1].position == len(first)
    updates.write_bytes(first + second + b"{}")
    with table.open((Source.capture(stream), Source.capture(updates, tmp_path))):
        assert [row["offset"] for _, row in table.annotations("one")] == [20, 40]
        assert table.state.cursors[1].position == len(first) + len(second)


@pytest.mark.parametrize("mode", ["inline", "located", "full"])
@pytest.mark.parametrize("change", ["append", "rotate_index", "rotate_body"])
def test_annotation_batch_cannot_mix_snapshots(tmp_path, monkeypatch, mode, change):
    monkeypatch.setitem(server._run_registry, "batch", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    if mode == "located":
        monkeypatch.setattr(transcript, "_BLOCK", 64)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    encode = msgspec.json.encode
    node = {"token_ids": [1], "mask": [True], "logprobs": [-1.5]}
    traces = [{"id": str(i), "nodes": [node]} for i in range(10)]
    episode = {"id": "episode", "traces": traces}
    (stream / "00000.jsonl").write_bytes(encode(episode) + b"\n")
    get_index_path(stream).write_bytes(encode(index_row(1, episode, 0, 0)) + b"\n")
    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)
    index = get_index_path(producer)
    body = producer / "00000.jsonl"

    def append(tid, value):
        update = make_update(tid, branches={0: {"trainer_logprobs": [value]}})
        with body.open("ab") as data, index.open("ab") as rows:
            row = update_index_row(update, 0, data.tell())
            data.write(encode(update) + b"\n")
            rows.write(encode(row) + b"\n")

    append("0", -0.5)
    append("9", -0.5)
    server.get_episode("batch", 1, compact=True, paged=True)
    read = server._updates_at
    calls = []

    def mutate(rows, **kwargs):
        result = read(rows, **kwargs)
        calls.append(kwargs["trace_id"])
        if len(calls) == 1:
            if change == "append":
                append("9", -0.25)
            else:
                path = index if change == "rotate_index" else body
                replacement = producer / "part"
                replacement.write_bytes(path.read_bytes().replace(b'"9"', b'"8"'))
                replacement.replace(path)
        return result

    def values():
        if mode == "full":
            return server.get_episode("batch", 1)["traces"][9]["nodes"][0]["trainer_logprobs"]
        version = msgspec.json.decode(server.signal_coverage("batch", 1, menu=True).body)["version"]
        snap = server._token_snapshot("batch", 1, version, 9)
        assert isinstance(snap, server.LocatedSignals) == (mode == "located")
        page = server.token_nodes("batch", 1, version, 9, "mismatch_kl", [(0, 0)])
        return msgspec.json.decode(page.body)[0]["trainer_logprobs"]

    monkeypatch.setattr(server, "_updates_at", mutate)
    if change == "append":
        assert values() == [-0.5]
        assert values() == [-0.25]
    else:
        with pytest.raises(server.HTTPException) as stale:
            values()
        assert stale.value.status_code == 409 and not server._signals
