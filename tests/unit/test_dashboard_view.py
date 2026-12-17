"""View commands, replay and snapshot sharing for deep trace links."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import msgspec
import pytest
from fastapi import HTTPException

from prime_rl.dashboard import projection, server
from prime_rl.dashboard.episodes import EpisodeIndex, Source
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_run_registry", {"demo": tmp_path})
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_view_seq", 0)
    monkeypatch.setattr(server, "_view_command", None)
    monkeypatch.setattr(server, "_view_clients", set())
    return tmp_path


def _command(**values):
    return {"run": "demo", "tab": "traces", "step": 1, "kind": "train", "subset": "all", **values}


def test_view_projects_large_episode_once_and_revalidates_on_rewrite(run, monkeypatch):
    path = run / "traces.jsonl"
    record = {"id": "id", "traces": [{"id": "t", "nodes": [{"message": {"content": "x" * (3 << 20)}}]}]}
    path.write_bytes(msgspec.json.encode(record) + b"\n")
    calls = []
    original = projection.read_transcript

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(projection, "read_transcript", count)
    opts = dict(episode="id", branch=0, highlight=[{"node": "0", "quote": "x"}])
    cmd = server.validate_view_command(_command(**opts))
    assert cmd["line"] == 1 and cmd["highlight"][0]["node"] == 0
    ep = server.get_episode("demo", 1, compact=True, paged=True)
    assert ep["traces"][0]["nodes"][0]["deferred"]
    assert len(calls) == 1
    assert server.validate_view_command(_command(line="1"))["line"] == 1
    assert len(calls) == 1
    record["traces"][0]["nodes"] = []
    path.write_bytes(msgspec.json.encode(record) + b"\n")
    with pytest.raises(HTTPException) as error:
        server.validate_view_command(_command(**opts))
    assert error.value.status_code == 404
    assert len(calls) == 2


@pytest.mark.parametrize("annotated", [False, True])
def test_view_validates_node_and_branch_counts_once_per_snapshot(run, monkeypatch, annotated):
    if annotated:
        get_annotations_dir(run).mkdir(parents=True)
    # Include a self-cycle, an out-of-bounds parent and a repeated parent.
    nodes = [{"parent": i - 1, "message": {"content": "x" * 1024}} for i in range(130)]
    nodes.extend([{"parent": 130}, {"parent": 999}, {"parent": 0}])
    row = {"traces": [{"id": "first", "nodes": nodes}, {"id": "empty"}]}
    (run / "traces.jsonl").write_bytes(msgspec.json.encode(row) + b"\n")
    calls = []
    original = projection.Projection._bounds

    def count(snapshot):
        calls.append(snapshot.tag)
        return original(snapshot)

    monkeypatch.setattr(projection.Projection, "_bounds", count)
    server.get_episode("demo", 1, compact=True, paged=True)
    assert not calls

    def check(branch):
        return server.validate_view_command(_command(line=1, branch=branch, highlight=[{"node": 132, "quote": "x"}]))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert [cmd["branch"] for cmd in pool.map(check, [-1, 0, 1, 2])] == [-1, 0, 1, 2]
    assert len(calls) == 1
    assert server.validate_view_command(_command(line=1, trace=1, branch=-1))["trace"] == 1
    for invalid in (
        {"branch": 3},
        {"trace": 1, "branch": 0},
        {"trace": 2},
        {"highlight": [{"node": 133, "quote": "x"}]},
    ):
        with pytest.raises(HTTPException) as error:
            server.validate_view_command(_command(line=1, **invalid))
        assert error.value.status_code == 404
    assert len(calls) == 1


def test_preview_rejects_invalid_index_rows_and_locations(run):
    stream = get_trace_stream(run)
    stream.mkdir(parents=True)
    index = get_index_path(stream)
    prefix = b" " * (256 << 10) + b"\n"
    for row in [[], None, {"line": True}, {"line": 1.0}]:
        index.write_bytes(prefix + msgspec.json.encode(row) + b"\n")
        assert server._recent_location(run, stream, 1) is None
    for at in [("0", 0), (True, 0), (-1, 0), (1, -1), (0, 2**80)]:
        with pytest.raises(HTTPException) as error:
            server.read_episode_at(stream, 1, at)
        assert error.value.status_code == 422


def test_preview_skips_cold_cohort_lock_and_returns_exact_details_later(run, monkeypatch):
    stream = get_trace_stream(run)
    stream.mkdir(parents=True)
    annotations = get_annotations_dir(run) / "orchestrator"
    annotations.mkdir(parents=True)
    encode = msgspec.json.encode
    with get_index_path(stream).open("wb") as index, (stream / "00000.jsonl").open("wb") as raw:
        for line in range(1, 1001):
            tid = f"t{line}"
            row = {
                "id": f"e{line}",
                "trace_ids": [tid],
                "line": line,
                "chunk": 0,
                "offset": raw.tell(),
                "padding": "*" * 270,
            }
            index.write(encode(row) + b"\n")
            message = {"content": f"body {line}", "role": "user"}
            node = {"message": message}
            t = {"id": tid, "info": {"kind": "train"}, "nodes": [node]}
            raw.write(encode({"id": row["id"], "traces": [t]}) + b"\n")
        # Never grant a seek from an unpublished tail row.
        index.write(b'{"line":1001,"chunk":0,"offset":0}')
    info = {"ship": {"step": 50}, "effective": True, "advantage": 0.3}
    get_index_path(annotations).write_bytes(encode({"trace_id": "t900", "info": info}) + b"\n")
    with monkeypatch.context() as patch:
        patch.setattr(server, "browse_index", lambda *a: pytest.fail("blocked on full index"))
        first = server.list_stream_episodes("demo", preview=True, limit=128, offset=0, upto=None)
        assert first["preview"] and first["episodes"][0]["line"] == 1000
        assert server._recent_location(run, stream, 1001) is None
        result = server.get_episode("demo", 900, compact=True, paged=True, preview=True)
        linked = msgspec.json.decode(server.trace_preview("demo", "t8").body)
        assert linked["line"] == 8 and linked["episode"]["pendingInfo"]
        assert linked["episode"]["traces"][0]["nodes"][0]["message"]["content"] == "body 8"
        assert server.trace_preview("demo", "missing") == {}
        timeline = server.get_episode_timeline("demo", 8, compact=True)
        with monkeypatch.context() as without_annotations:
            without_annotations.setattr(server, "get_annotations_dir", lambda _run: run / "no-annotations")
            assert server.signal_coverage("demo", 8, menu=True).status_code == 200
        chunk = stream / "00000.jsonl"
        replacement = stream / "new"
        replacement.write_bytes(chunk.read_bytes())
        chunk.rename(stream / "previous")
        assert server._recent_location(run, stream, 8) is None
        replacement.replace(chunk)
        assert server._recent_location(run, stream, 8) is None
    assert server.get_episode_timeline("demo", 8, compact=True) == timeline
    trace = result["traces"][0]
    assert result.pop("pendingInfo")
    assert trace["nodes"][0]["message"]["content"] == "body 900"
    assert trace["info"] == {"kind": "train"}
    updates = msgspec.json.decode(server.episode_info("demo", 900).body)
    assert updates["id"] == result["id"]
    assert updates["traces"] == [{"id": "t900", "info": {"kind": "train", **info}}]
    trace["info"] = updates["traces"][0]["info"]
    assert result == server.get_episode("demo", 900, compact=True, paged=True, preview=True)
    assert result == server.get_episode("demo", 900, compact=True, paged=True)


def test_link_preview_matches_newest_published_owner_or_defers_to_table(run, monkeypatch):
    stream = get_trace_stream(run)
    stream.mkdir(parents=True)
    index = get_index_path(stream)
    encode = msgspec.json.encode
    with index.open("wb") as f, (stream / "00000.jsonl").open("wb") as raw:
        for line, ids in enumerate([["target"], ["other", "target"], ["target-longer"], ["target"]], 1):
            row = {"trace_ids": ids, "id": f"e{line}", "line": line, "offset": raw.tell(), "unrelated": "target"}
            data = encode(row)
            if line == 2:
                data = data.replace(b'"target"', rb'"targ\u0065t"').replace(b":", b" : ")
            if line == 3:
                # Push the real match across the initial search window.
                data += b" " * (256 << 10)
            f.write(data + (b"\n" if line < 4 else b""))
            raw.write(encode({"id": row["id"], "traces": [{"id": tid, "nodes": []} for tid in ids]}) + b"\n")
    found = msgspec.json.decode(server.trace_preview("demo", "target").body)
    assert found["line"] == 2 and found["episode"]["traces"][1]["id"] == "target"
    read = server.read_episode_at

    def rotating(*args, **kwargs):
        record = read(*args, **kwargs)
        new = index.with_suffix(".new")
        new.write_bytes(index.read_bytes())
        new.replace(index)
        return record

    with monkeypatch.context() as patch:
        patch.setattr(server, "read_episode_at", rotating)
        assert server.trace_preview("demo", "target") == {}
        patch.setattr(server, "read_episode_at", lambda *a, **kw: pytest.fail("stale seek after rotation"))
        assert server.trace_preview("demo", "target") == {}
    page = server.list_stream_episodes("demo", trace="target", limit=1, offset=0, upto=None)
    assert page["episodes"][0]["line"] == found["line"]
    opts = {"limit": 1, "offset": 0, "upto": None}
    recent = server.list_stream_episodes("demo", **opts)
    assert recent["episodes"][0]["line"] == 3
    assert server.list_stream_episodes("demo", preview_trace="target", **opts) == {
        **recent,
        "linked": {"trace": "target", "line": found["line"]},
    }
    for skip in ("missing", "target-longer", "x" * 1025):
        assert server.list_stream_episodes("demo", preview_trace=skip, **opts) == recent
    pinned = server.list_stream_episodes("demo", limit=1, offset=0, upto=3, preview_trace="target")
    assert "linked" not in pinned
    assert server.get_episode("demo", 2, compact=True, paged=True) == found["episode"]
    assert server.trace_preview("demo", "target") == {}  # warm index


@pytest.mark.parametrize(
    ("append", "valid"),
    [
        (b'other"]}\n', True),
        (b'other"]}', False),  # partial line
        (b'other"]}\n{\n', False),  # malformed append
        (b'get"]}\n', False),  # duplicate completes across the original EOF
        (b'other"]}\n{"trace_ids":["tar\\u0067et"]}\n', False),
    ],
)
def test_bookmark_rechecks_committed_appends(run, append, valid):
    path = run / "index.jsonl"
    path.write_bytes(b'{"line":1,"id":"e","trace_ids":["target"]}\n{"trace_ids":["tar')
    table = EpisodeIndex(run / "db")
    result = table.bookmark(Source.capture(path), "target")
    assert result.current("target")
    with path.open("ab") as f:
        f.write(append)
    assert result.current("target") is valid


def test_bookmarks_share_hits_and_misses_without_retaining_the_page(run, monkeypatch):
    path = run / "index.jsonl"
    path.write_bytes(b'{"line":1,"id":"e","trace_ids":["target"]}\n')
    source = Source.capture(path)
    table = EpisodeIndex(run / "db")
    scan = table._scan_bookmarks
    calls = []

    def count(source, pending):
        calls.extend(pending)
        scan(source, pending)

    monkeypatch.setattr(table, "_scan_bookmarks", count)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda trace: table.bookmark(source, trace), ["target", "miss"] * 8))
    assert all(row.line == 1 for row in results[::2])
    assert results[1::2] == [None] * 8
    assert sorted(calls) == ["miss", "target"]


def test_link_preview_checks_live_status_without_following_paths(run):
    live = server.live_path(run, "running")
    live.parent.mkdir(parents=True)
    live.touch()
    assert server.trace_preview("demo", "running") == {"live": True}
    assert server.trace_preview("demo", "../live/running") == {}
    assert server.trace_preview("demo", str(live.with_suffix(""))) == {}
    live.unlink()
    assert server.trace_preview("demo", "running") == {}


def test_view_events_late_subscriber_and_bounded_replay(run):
    (run / "traces.jsonl").write_bytes(b'{"id":"first","traces":[]}\n')

    async def listen():
        with pytest.raises(HTTPException) as error:
            await server.post_view(_command())
        assert error.value.status_code == 409 and error.value.detail["stored"]
        stream = await server.view_events()
        messages = stream.body_iterator

        def read(data):
            key, payload = data.splitlines()[:2]
            assert key == f"id: {server._view_session}"
            return msgspec.json.decode(payload.removeprefix("data: "))

        try:
            assert "retry: " in await anext(messages)
            late = read(await anext(messages))
            assert late["seq"] == 1 and late["replay"]
            for n in range(1, server.MAX_VIEW_QUEUE + 6):
                result = await server.post_view(_command(step=n))
                assert result["clients"] == 1
            for n in range(6, server.MAX_VIEW_QUEUE + 6):
                cmd = read(await anext(messages))
                assert cmd["step"] == n and cmd["seq"] == n + 1 and "replay" not in cmd
        finally:
            await messages.aclose()
        assert not server._view_clients

    asyncio.run(listen())


@pytest.mark.parametrize("bad", [{"tab": []}, {"step": float("inf")}, {"step": True}, {"step": -1}, {"kind": "other"}])
def test_view_rejects_invalid_commands_before_broadcast(run, bad):
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.post_view(_command(**bad)))
    assert error.value.status_code == 400
    assert server._view_seq == 0
