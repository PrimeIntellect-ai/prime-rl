"""Batched citation proof against the same transcript fields as the viewer."""

import json
import os
from types import SimpleNamespace

import msgspec
import pytest
from fastapi.testclient import TestClient

from prime_rl.dashboard import citations, episodes, projection, server, transcript


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_run_registry", {"demo": tmp_path})
    return tmp_path


@pytest.mark.parametrize("size", [0, 1024, 1 << 20])
def test_report_json_stream_preserves_text_and_metadata(run, size):
    reports = run / "reports"
    reports.mkdir()
    file = 'report "🚀".md'
    path = reports / file
    content = b"x" * size
    if size:
        content = content[: (256 << 10) - 1] + b'\r\n\0\xff"\t\\' + "🚀".encode() + content[(256 << 10) - 1 :]
    path.write_bytes(content)
    stat = path.stat()
    expected = {"file": file, "text": path.read_text(errors="replace"), "mtime": stat.st_mtime, "size": stat.st_size}
    with TestClient(server.app) as client:
        for codec in ("identity", "gzip"):
            response = client.get("/api/runs/demo/report", params={"file": file}, headers={"Accept-Encoding": codec})
            assert response.status_code == 200
            assert response.json() == expected
            if size >= 1 << 20:
                assert "content-length" not in response.headers
            plain = client.get(
                "/api/runs/demo/report", params={"file": file, "plain": "true"}, headers={"Accept-Encoding": codec}
            )
            assert plain.status_code == 200
            assert plain.headers["content-type"].startswith("text/plain")
            assert plain.content.decode(errors="replace") == expected["text"]
        assert client.get("/api/runs/demo/report?file=missing.md").status_code == 404


@pytest.mark.parametrize("preview", [True, False])
def test_large_replacement_skips_small_report_read(run, monkeypatch, preview):
    reports = run / "reports"
    reports.mkdir()
    path = reports / "file.md"
    path.write_text("first")
    server.list_reports("demo")  # Cache the title before switching files.
    replacement = run / "new"
    text = "b" * (1 << 20)
    replacement.write_text(text)
    original = type(path).open

    def switch(target, *args, **kwargs):
        if target == path and replacement.exists():
            replacement.replace(path)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(type(path), "open", switch)
    with TestClient(server.app) as client:
        if preview:
            listing = client.get("/api/runs/demo/reports?version=").json()
            assert "preview" not in listing
        else:
            response = client.get("/api/runs/demo/report?file=file.md")
            assert "content-length" not in response.headers
            assert response.json() == {
                "file": path.name,
                "text": text,
                "mtime": path.stat().st_mtime,
                "size": len(text),
            }
    assert not replacement.exists()


@pytest.mark.parametrize("codec", [b"identity", b"gzip", b"zstd"])
def test_report_stream_fails_before_sending_and_closes_on_disconnect(run, codec):
    import asyncio

    path = run / "large.md"
    with pytest.raises(FileNotFoundError):
        server._ReportStream(path, path.name)
    path.write_bytes(b"data" * (1 << 19))
    handle = path.open()
    response = server._ReportStream(SimpleNamespace(open=lambda *args, **kwargs: handle), path.name)
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "headers": [(b"accept-encoding", codec)]}

    async def disconnect(message):
        if message["type"] == "http.response.start":
            assert dict(message["headers"]).get(b"content-encoding", b"identity") == codec
        else:
            assert len(message["body"]) < path.stat().st_size
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(server.Compression(response)(scope, None, disconnect))
    assert handle.closed


def _row(key, content):
    return msgspec.json.encode({"id": key, "traces": [{"nodes": [{"message": {"content": content}}]}]}) + b"\n"


def test_cold_index_shares_only_published_citation_locations(run, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    stream = server.get_trace_stream(run)
    stream.mkdir(parents=True)
    index = server.get_index_path(stream)
    chunk = stream / "00000.jsonl"
    chunk.write_bytes(_row("target", "right"))
    row = b'{"id":"target","offset":0}\n'
    other = b'{"id":"alias"}\n'
    index.write_bytes(other + row + other + b'{"id":')
    monkeypatch.setattr(episodes, "_checksum", lambda _: 0)
    table = episodes.EpisodeIndex(run / "cache.db")
    monkeypatch.setattr(server, "episode_index", lambda *_: table)
    quotes = [citations.Quote(episode=k, quote="right") for k in ("target", "alias", "absent")]
    # Hold back the cohort fold. The normal lookup would have to wait for
    # the same table lock. A cold reader must not touch SQLite itself.
    with ThreadPoolExecutor(1) as pool, table.lock, table.share_citations():
        preview = table._citations
        waiting = Event()
        wait = preview.ready.wait

        def started(timeout):
            waiting.set()
            return wait(timeout)

        monkeypatch.setattr(preview.ready, "wait", started)
        result = pool.submit(server.check_citations, "demo", quotes)
        assert waiting.wait(3)
        assert table.preview_citations(index, {"unrequested"}) is None
        with table.open(server.stream_sources(run, stream)):
            assert msgspec.json.decode(result.result(timeout=3).body) == [
                {"matched": True, "line": 2, "nodeIdx": 0, "field": "content"},
                {"matched": False, "reason": "episode alias is not unique"},
                {"matched": False, "reason": "episode absent not found"},
            ]
            assert table.cited_at(index, 2) == (0, 0)
            assert table.cited_at(index, 1) is None
            assert table.cited_at(chunk, 2) is None
            with index.open("ab") as f:
                f.write(b'"different"}\n')
            assert table.cited_at(index, 2) == (0, 0)
            with index.open("ab") as f:
                f.write(row)
            assert table.cited_at(index, 2) is None
            replacement = run / "new"
            replacement.write_bytes(other + row + other + b'{"id":')
            replacement.replace(index)
            assert table.cited_at(index, 2) is None
    assert table.cited_at(index, 2) is None


def test_citation_locations_confirm_collisions_and_duplicate_ids(run, monkeypatch):
    path = run / "traces.jsonl"
    monkeypatch.setattr(episodes, "_checksum", lambda _: 0)
    monkeypatch.setattr(episodes, "_BATCH", 5)
    rows = [_row(key, "right") for key in ("one", "two", "two", "three", "four", "five", "six")]
    path.write_bytes(b"".join(rows))
    check = server.check_citations
    quotes = [citations.Quote(episode=k, quote="right") for k in ("two", "six", "missing", "three")]
    want = [
        {"matched": False, "reason": "episode two is not unique"},
        {"matched": True, "line": 7, "nodeIdx": 0, "field": "content"},
        {"matched": False, "reason": "episode missing not found"},
        {"matched": True, "line": 4, "nodeIdx": 0, "field": "content"},
    ]
    assert msgspec.json.decode(check("demo", quotes).body) == want
    with server.browse_index(run, path) as table:
        assert table.select(episodes.Filter(episode="two"), 7).tolist() == [1, 2]
        assert table.select(episodes.Filter(episode="six"), 6).size == 0
    with path.open("ab") as f:
        f.write(_row("three", "right"))
    assert msgspec.json.decode(check("demo", quotes).body)[-1]["reason"] == "episode three is not unique"


def test_indexed_references_check_identity_before_paging(run, monkeypatch):
    # Force an ID checksum collision across several pages and a partial final page.
    monkeypatch.setattr(episodes, "_checksum", lambda _: 0)
    monkeypatch.setattr(episodes, "_BATCH", 3)
    path = run / "index.jsonl"
    with path.open("wb") as stream:
        for i, key in enumerate(("x", None, "y", "x", "", "x", "x", "last")):
            row = dict(id=key, line=i + 1, chunk=i // 3, offset=i * 11, ok=i % 2, arrival=i)
            stream.write(msgspec.json.encode(row) + b"\n")
    index = episodes.episode_index(run, run / "cache")
    with index.lock, index.open((episodes.Source.capture(path, path),)):
        assert index.locate_episodes({"x", "last", "missing"}) == {
            "x": [(1, (0, 0)), (4, (1, 33))],
            "last": [(8, (2, 77))],
            "missing": [],
        }
        rows, count = index.page(episodes.Filter(episode="x", ok=True), 6, "arrival", True, 1, 1)
        assert count == 2 and rows[0]["line"] == 4
        assert index.select(episodes.Filter(episode=""), 8).tolist() == [4]
        assert index.select(episodes.Filter(episode="x", start=1), 7).tolist() == [3, 5, 6]


@pytest.mark.parametrize("padding", [0, 3 << 20])
def test_citation_verdicts_and_viewer_branch_order(run, padding):
    # Leaf 3 was written first, but Viewer branch 0 follows the first child to 4.
    nodes = [
        {"message": {"content": "x" * padding}},
        {"parent": 0, "message": {"content": "aaaa"}},
        {"parent": 0, "message": {"content": "other"}},
        {"parent": 2, "message": {"content": "also other", "reasoning": {"number": 42}}},
        {
            "parent": 1,
            "message": {
                "content": [{"type": "text", "text": "test 🚀"}, {"type": "image_url"}],
                "reasoning_content": "one \t\r\n two\nleft\none\u00a0two\ufeffright",
            },
        },
    ]
    path = run / "traces.jsonl"
    path.write_bytes(msgspec.json.encode({"id": "first", "traces": [{"nodes": nodes}]}) + b"\n")
    quotes = [
        {"quote": "🚀[image_url]", "branch": 0},
        {"quote": "🚀[image_url]", "node": 4, "branch": 1},
        {"quote": "one two", "node": 4, "field": "reasoning"},
        {"quote": "one two", "node": 4, "prefix": "left", "suffix": "right"},
        {"quote": "aaa", "node": 1},
        {"quote": "aaa", "node": 1, "prefix": "a"},
        {"quote": "aaa", "branch": 2},
        {"quote": "aaa", "trace": 2},
        {"quote": "number", "field": "reasoning", "node": 3},
        {"quote": "Other", "field": "content"},
    ]
    endpoint = "/api/runs/demo/citations"
    with TestClient(server.app) as client:
        body = [{"episode": "first", **q} for q in quotes]
        results = client.post(endpoint, json=body).json()
        assert client.post(endpoint, json=body * 13).status_code == 400
        assert client.post(endpoint, json=[]).status_code == 400

    def hit(node, field="content"):
        return {"matched": True, "line": 1, "nodeIdx": node, "field": field}

    def miss(why):
        return {"matched": False, "reason": why, "line": 1}

    ambiguous = miss("quote is ambiguous — add node and prefix or suffix")
    assert results == [
        hit(4),
        miss("node 4 not found"),
        ambiguous,
        hit(4, "reasoning"),
        ambiguous,
        hit(1),
        miss("branch not found"),
        miss("trace not found"),
        None,
        miss("quote not found in any node"),
    ]


def test_deferred_citation_fields_keep_canonical_message_bytes(run, monkeypatch):
    monkeypatch.setattr(transcript, "_BLOCK", 4096)
    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 4096)
    monkeypatch.setattr(projection, "_INLINE", 4096)
    # Split both the escaped surrogate pair and its canonical UTF-8 form.
    pad = ("z" * ((128 << 10) - 2) + "🚀\r\n") * 3
    messages = [
        {"role": "tool", "content": pad + "result"},
        {"role": "assistant", "content": "short", "reasoning_content": pad + "thought"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "one", "function": {"name": "f", "arguments": pad + "ignored"}},
                {"id": "two", "arguments": pad + "ignored"},
            ],
        },
    ]
    path = run / "traces.jsonl"
    path.write_text(json.dumps({"id": "x", "traces": [{"nodes": [{"message": m} for m in messages]}]}) + "\n")
    with path.open("rb") as stream:
        evidence = citations.Evidence(path, 1, stream, False)
    assert evidence.item.message_page(0, [0, 1, 2]) == msgspec.json.encode(dict(enumerate(messages)))

    def check(word):
        return evidence.verify(citations.Quote(episode="x", quote=f"🚀 {word}"))

    assert check("result") == {"matched": True, "line": 1, "nodeIdx": 0, "field": "content"}
    assert check("thought") == {"matched": True, "line": 1, "nodeIdx": 1, "field": "reasoning"}
    assert check("ignored") == {"matched": False, "line": 1, "reason": "quote not found in any node"}

    # Distinct quotes with the same target must share the frame expansion.
    words = ("result", "thought", "ignored")
    expected = [check(word) for word in words]
    seen = []
    read = evidence.item.messages

    def record(trace, indices):
        seen.extend(indices)
        return read(trace, indices)

    monkeypatch.setattr(evidence.item, "messages", record)
    batch = [citations.Quote(episode="x", quote=f"🚀 {word}") for word in words]
    assert evidence.verify_many(batch) == expected
    assert seen == [0, 1, 2]


def test_shared_citation_scan_preserves_early_ambiguity_before_fallback(run):
    # The first occurrence crosses a decoded text block boundary.
    message = {"content": "x" * ((128 << 10) - 7) + " left word right word", "reasoning_content": {"number": 3.5}}
    record = {"id": "x", "traces": [{"nodes": [{"message": message}]}]}
    (run / "traces.jsonl").write_bytes(msgspec.json.encode(record) + b"\n")
    batch = [citations.Quote(episode="x", quote="word", prefix=p) for p in ("", "left", "missing")]
    batch += [citations.Quote(episode="x", quote="word", field="content", prefix=p) for p in ("left", "right")]
    response = msgspec.json.decode(server.check_citations("demo", batch).body)
    assert response == [
        {"matched": False, "line": 1, "reason": "quote is ambiguous — add node and prefix or suffix"},
        None,
        None,
        {"matched": True, "line": 1, "nodeIdx": 0, "field": "content"},
        {"matched": True, "line": 1, "nodeIdx": 0, "field": "content"},
    ]


def test_repeated_episode_citations_respect_budget_and_resume_in_order(run, monkeypatch):
    (run / "traces.jsonl").write_bytes(_row("x", "unique"))
    batch = [citations.Quote(episode="x", quote="unique" if i % 3 else "missing") for i in range(41)]
    # Each additional clock read expires the current response budget.
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=iter(range(1000)).__next__))
    results = []
    while len(results) < len(batch):
        prefix = msgspec.json.decode(server.check_citations("demo", batch[len(results) :]).body)
        assert 1 <= len(prefix) <= 16
        results.extend(prefix)
    assert [r["matched"] for r in results] == [q.quote == "unique" for q in batch]


def test_versioned_reports_notice_replaced_contents_and_preserve_plain_api(run, monkeypatch):
    reports = run / "reports"
    reports.mkdir()
    path = reports / "one.md"
    path.write_text("---\ntitle: Old\n---\nBody")
    st = path.stat()
    expected = {"file": "one.md", "title": "Old", "mtime": st.st_mtime, "size": st.st_size}
    assert server.list_reports("demo") == {"reports": [expected]}
    large = reports / "large.md"
    large.write_text("x" * (129 << 10))
    listing = server.list_reports("demo", version="", selected="one.md")
    assert listing["preview"] == {"file": "one.md", "text": path.read_text()}
    assert "preview" not in server.list_reports("demo", version="", selected="large.md")
    version = listing["version"]
    with monkeypatch.context() as patch:
        patch.setattr(server, "_report_title", lambda *a: pytest.fail("reopened unchanged report"))
        assert server.list_reports("demo", version) == {"version": version}
    replacement = reports / "new"
    replacement.write_text(path.read_text().replace("Old", "New"))
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(path)
    changed = server.list_reports("demo", version)
    assert changed["version"] != version
    assert next(r for r in changed["reports"] if r["file"] == "one.md")["title"] == "New"


def test_selected_report_update_round_trips_sorted_listing(run, monkeypatch):
    reports = run / "reports"
    reports.mkdir()
    for i in range(4):
        path = reports / f"{i}.md"
        path.write_text(f"---\ntitle: Old {i}\n---\nDoc {i}")
        os.utime(path, (100 + i, 100 + i))

    selected = reports / "2.md"
    listing = server.list_reports("demo", "")
    for mtime in (110, 98, 103, 101):
        before = listing["reports"]
        prior = next(row for row in before if row["file"] == selected.name)
        text = f"---\ntitle: Updated {mtime}\n---\n" + ("a" * (129 << 10) if mtime == 98 else "one more line")
        selected.write_text(text)
        os.utime(selected, (mtime, mtime))
        # Updating a single file in place shouldn't reopen the other titles.
        with monkeypatch.context() as patch:

            def title(path, stamp):
                assert path == selected
                return server.report_title(path)

            patch.setattr(server, "_report_title", title)
            change = server.list_reports("demo", listing["version"], selected.name, prior["version"])
        before.remove(prior)
        before.insert(change["index"], change["updated"])
        listing = server.list_reports("demo", "full")
        assert listing == {"reports": before, "version": change["version"]}
        if mtime != 98:
            assert change["preview"] == {"file": selected.name, "text": text}
        else:
            assert "preview" not in change

    previous = change["updated"]["version"]
    version = listing["version"]
    selected.write_text("after")
    for invalid in ("", "00", "zz" * 12, "ab" * 12):
        assert "reports" in server.list_reports("demo", version, selected.name, invalid)
    (reports / "1.md").write_text("another edit")
    assert "reports" in server.list_reports("demo", version, selected.name, previous)
    selected.unlink()
    assert "reports" in server.list_reports("demo", version, selected.name, previous)


def test_long_quote_context_across_space_runs_and_overlapping_windows():
    size = 128 << 10
    text = "x" * (size - 3) + "p a" + " \t" * size + "\ufeffb\ns"
    assert list(citations._matches(text, "a b", "p", "s")) == [size - 1]
    for i in range(size - 7, size + 2):
        text = "x" * i + "pabsp abspab sp ab s"
        assert list(citations._matches(text, "ab", "p", "s")) == [i + n for n in (1, 6, 10, 16)]
        text = "x" * i + "aaaaa"
        assert list(citations._matches(text, "aa", "a", "a")) == [i + 1, i + 2]


def test_quote_space_matches_javascript():
    for space in ("\u00a0", "\u2009", "\ufeff", "\t", "\u3000", "\r\n"):
        assert list(citations._matches(f"l{space}a{space}b{space}c", "a b", "l", "c")) == [2]
    for other in ("\u001c", "\u0085", "\u180e"):
        assert not list(citations._matches(f"a{other}b", "a b", "", ""))
