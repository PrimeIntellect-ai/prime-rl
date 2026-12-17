"""Range, boundary and generation invariants for the log viewer."""

import json
import os
import zlib

import pytest

from prime_rl.dashboard import logs, server
from prime_rl.dashboard.logs import LogCursor


def _request(cursors, older=False):
    response = server.read_logs("run", cursors, older)
    index, data = response.body.split(b"\n", 1)
    index = json.loads(index)
    chunks = {}
    for header in index["chunks"]:
        size = header["end"] - header["start"]
        chunks[header["index"]] = (header, data[:size])
        data = data[size:]
    assert not data
    return index["count"], chunks


def _after(cursor, header):
    return LogCursor(
        cursor.id,
        header["start"] if header["op"] != "append" else cursor.head,
        header["end"] if header["op"] != "older" else cursor.end,
        header["version"],
        header["anchor"],
    )


@pytest.fixture
def run(monkeypatch, tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    monkeypatch.setattr(server, "_run_registry", {"run": path})
    return path


def test_file_listing_preserves_path_order_rank_labels_and_unscoped_envs(run):
    root = run / "logs/attempt_3"
    for name in [
        "trainer/torchrun/rdzv/attempt_0/17/stderr.log",
        "envs/eval/snow雪.log",
        "trainer/node_0.log",
        "eval.log",
        "unrelated.txt",
        "../envs/legacy.log",
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"A\n")
    (root.parent / "latest").symlink_to(root.name)
    (root / "trainer.log").symlink_to("trainer/node_0.log")
    (root / "bad.log").symlink_to("missing")
    data = server.list_logfiles("run")
    assert data["attempt"] == 3 and data["attempts"] == [3]
    assert [(f["component"], f["label"], f["master"]) for f in data["files"]] == [
        ("env:snow雪", "snow雪 (eval)", False),
        ("eval", "eval", True),
        ("trainer", "node_0", False),
        ("trainer", "rank17/stderr", False),
        ("trainer", "trainer", True),
        ("env:legacy", "legacy (eval)", False),
    ]
    assert all(f["size"] == 2 and (run / f["id"]).read_bytes() == b"A\n" for f in data["files"])


@pytest.mark.parametrize("pack", [False, True])
def test_initial_listing_matches_the_default_log_cursors_in_order(run, monkeypatch, pack):
    root = run / "logs/attempt_2"
    selected = [
        "trainer.log",
        "orchestrator.log",
        "inference/worker-1.log",
        "eval.log",
        "envs/train/snow雪.log",
    ]
    for name in [*selected, "trainer/rank-0.log", "inference/worker-2.log", "other.log", "../envs/legacy.log"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "\n").encode() * 4096)
    (root.parent / "latest").symlink_to(root.name)
    listing = server.list_logfiles("run")
    ids = [f"logs/attempt_2/{name}" for name in selected] + ["logs/envs/legacy.log"]
    for limit in [150000, logs.PAGE_BYTES]:
        monkeypatch.setattr(server, "PAGE_BYTES", limit)
        initial = server.list_logfiles("run", initial=True, pack=pack)
        head, payload = initial.body.split(b"\n", 1)
        meta = json.loads(head)
        assert meta.pop("listing") == listing
        assert meta.pop("ids") == ids
        separate = server.read_logs("run", [LogCursor(name) for name in ids], pack=pack)
        expected, body = separate.body.split(b"\n", 1)
        assert meta == json.loads(expected) and payload == body
        assert (meta["count"] < len(ids)) == (limit < logs.PAGE_BYTES)
        assert initial.headers.get("content-encoding") == separate.headers.get("content-encoding")


@pytest.mark.parametrize("proc", ["available", "missing", "deleted"])
def test_log_parent_containment_survives_retargeting(run, monkeypatch, proc):
    readlink = os.readlink

    def read(path, *args, **kwargs):
        if str(path).startswith("/proc/self/fd/"):
            if proc == "missing":
                raise FileNotFoundError
            if proc == "deleted":
                return str(run) + " (deleted)"
        return readlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", read)
    root = run / "logs" / "attempt_1"
    for name in ("first", "second"):
        (root / name).mkdir(parents=True)
        (root / name / "worker.log").write_bytes(b"row\n")
    files = logs.LogFiles(run)
    assert files.read(LogCursor("logs/attempt_1/first/worker.log"), False)[1] == b"row\n"
    moved = run.parent / "moved"
    root.rename(moved)
    root.symlink_to(moved)
    assert files.read(LogCursor("logs/attempt_1/first/worker.log"), False) is None
    assert files.read(LogCursor("logs/attempt_1/second/worker.log"), False) is None
    assert server.list_logfiles("run")["files"] == []


def test_log_page_limits_and_missing_files(run, monkeypatch):
    monkeypatch.setattr(server, "PAGE_BYTES", 16)
    monkeypatch.setattr(logs, "TAIL_BYTES", 8)
    (run.parent / "outside.log").write_text("outside\n")
    (run / "escape.log").symlink_to("../outside.log")
    (run / "a.log").write_text("a" * 7 + "\n")
    (run / "b.log").write_text("b" * 7 + "\n")
    (run / "node0").write_text("b" * 7 + "\n")
    (run / "c.log").symlink_to("node0")
    cursors = [LogCursor(name) for name in ("missing.log", "a.log", "escape.log", "../outside.log", "c.log", "b.log")]
    count, page = _request(cursors)
    assert count == 5
    assert {i: data for i, (_, data) in page.items()} == {1: b"aaaaaaa\n", 4: b"bbbbbbb\n"}
    count, page = _request(cursors[count:])
    assert count == 1 and page[0][1] == b"bbbbbbb\n"


def test_log_append_and_rotation(run, monkeypatch):
    monkeypatch.setattr(logs, "MAX_LOG_CHUNK", 4)
    path = run / "a.log"
    path.write_bytes(b"00\n")
    cursor = LogCursor(path.name)
    header, data = _request([cursor])[1][0]
    assert header["op"] == "tail" and data == b"00\n" and "more" not in header
    cursor = _after(cursor, header)
    assert _request([cursor]) == (1, {})
    appended = "ab🌏c\n".encode()
    with path.open("ab") as f:
        f.write(appended)
    for part, more in [(appended[:4], True), (appended[4:], False)]:
        header, data = _request([cursor])[1][0]
        assert header["op"] == "append" and data == part and header["start"] == cursor.end
        assert header.get("more", False) is more
        cursor = _after(cursor, header)
    assert _request([cursor]) == (1, {})
    for change, raw in [("shorter", b"x"), ("regrown", b"zxyzz"), ("replaced", b"zxyzzmore\n")]:
        if change == "replaced":
            path.rename(run / "old.log")
        path.write_bytes(raw)
        header, data = _request([cursor])[1][0]
        assert header["op"] == "tail" and data == raw and "more" not in header
        cursor = _after(cursor, header)


def test_over_budget_append_is_read_once_on_next_page(run, monkeypatch):
    block = b"row\n" * 16384
    monkeypatch.setattr(server, "PAGE_BYTES", 2 * len(block))
    cursors = []
    for name in ("first.log", "second.log", "third.log"):
        path = run / name
        path.write_bytes(b"initial\n")
        cursor = LogCursor(name)
        cursors.append(_after(cursor, _request([cursor])[1][0][0]))
        with path.open("ab") as f:
            f.write(block)

    reads = []

    def track(path, mode, **kwargs):
        stream = open(path, mode, **kwargs)
        read = stream.read

        def recorded(n):
            if n == len(block):
                reads.append(path)
            return read(n)

        stream.read = recorded
        return stream

    monkeypatch.setattr(logs, "open", track, raising=False)
    count, page = _request(cursors)
    assert count == 2 and [chunk for _, chunk in page.values()] == [block, block]
    assert _request(cursors[count:])[1][0][1] == block
    assert reads == [str(run / cursor.id) for cursor in cursors]


def test_page_budget_applies_after_checking_for_rotation(run, monkeypatch):
    monkeypatch.setattr(server, "PAGE_BYTES", 12)
    monkeypatch.setattr(logs, "TAIL_BYTES", 4)
    cursors = []
    for name in ("first.log", "rotated.log"):
        path = run / name
        path.write_bytes(b"initial\n")
        cursor = LogCursor(name)
        cursors.append(_after(cursor, _request([cursor])[1][0][0]))
    with (run / "first.log").open("ab") as f:
        f.write(b"append!\n")
    (run / "rotated.log").write_bytes(b"new\n" * 20)
    count, page = _request(cursors)
    assert count == 2 and page[0][1] == b"append!\n"
    assert page[1][0]["op"] == "tail" and page[1][1] == b"new\n"
    assert _request([_after(cursor, page[i][0]) for i, cursor in enumerate(cursors)]) == (2, {})


def test_packed_append_only_marks_remaining_forward_bytes(run, monkeypatch):
    block = b"line!!!\n" * 8192
    monkeypatch.setattr(logs, "MAX_LOG_CHUNK", len(block))
    monkeypatch.setattr(logs, "TAIL_BYTES", 32)
    path = run / "wake.log"
    path.write_bytes(block)
    cursor = LogCursor(path.name)
    cursor = _after(cursor, _request([cursor])[1][0][0])
    with path.open("ab") as f:
        f.write(block * 3)
    for remaining in [2, 1, 0]:
        head, data = server.read_logs("run", [cursor], pack=True).body.split(b"\n", 1)
        header = json.loads(head)["chunks"][0]
        assert header["packed"] == len(data) and zlib.decompress(data) == block
        assert header["start"] == cursor.end and header["end"] == cursor.end + len(block)
        assert header.get("more", False) is bool(remaining)
        cursor = _after(cursor, header)
    assert _request([cursor]) == (1, {})
    assert "more" not in _request([cursor], older=True)[1][0][0]


@pytest.mark.parametrize("page", [1, 2, 3, 4, 8, 14, 29, 99])
def test_log_pages_reconstruct_exact_bytes(run, monkeypatch, page):
    monkeypatch.setattr(logs, "TAIL_BYTES", page)
    raw = b"\n" + "🎯 café\n\nabc\n".encode() + b"x" * 34 + b"\r\nlast"
    path = run / "a.log"
    path.write_bytes(raw)
    cursor = LogCursor(path.name)
    collected = b""
    while True:
        header, block = _request([cursor], older=bool(collected))[1][0]
        assert 0 < len(block) <= page
        assert header["end"] == len(raw) - len(collected)
        assert header["left"] == (header["start"] > 0 and raw[header["start"] - 1] != 10)
        collected = block + collected
        cursor = _after(cursor, header)
        if not cursor.head:
            break
    assert collected == raw
    assert _request([cursor], older=True) == (1, {})


def test_packed_blocks_are_independent_and_byte_exact(run):
    raw = "00:01:02 INFO café 🌈\n".encode() * 6400
    (run / "a.log").write_bytes(raw)
    (run / "b.log").write_bytes(b"small\n")
    (run / "c.log").write_bytes(raw[:-1])  # unfinished line
    cursors = [LogCursor(name) for name in ["a.log", "b.log", "c.log"]]
    response = server.read_logs("run", cursors, pack=True)
    head, payload = response.body.split(b"\n", 1)
    first, small, partial = json.loads(head)["chunks"]
    assert response.headers["content-encoding"] == "identity"
    assert first["packed"] < len(raw)
    assert zlib.decompress(payload[: first["packed"]]) == raw
    assert "packed" not in small and "packed" not in partial
    assert payload[first["packed"] :] == b"small\n" + raw[:-1]


def test_legacy_log_reversed_range_is_empty(run):
    path = run / "a.log"
    path.write_bytes(b"a\nb\n" * 4096)
    assert server.read_log("run", path.name, start=10, end=2) == {"text": "", "start": 10, "end": 10}
    assert server.read_log("run", path.name, start=-4, end=4)["text"] == "a\nb\n"
