"""A truncated file can grow past an existing cursor with identical trailing bytes."""

import gzip
import hashlib
import json

from prime_rl.dashboard import episodes, live, logs, metrics, series
from prime_rl.dashboard.cache import prefix_hash
from prime_rl.monitors.file.traces.live import get_live_dir


def _line(**values):
    return json.dumps(values).encode() + b"\n"


def test_metric_rotation_with_identical_trailer(tmp_path):
    path = tmp_path / "metrics.jsonl"
    original = _line(step=1, old=1, label="x" * 128)
    path.write_bytes(original)
    index = metrics.MetricIndex(path, tmp_path / "cache")
    before = index.catalog("rl", 0, None, 0)
    path.write_bytes(original.replace(b"old", b"new") + _line(step=2, loss=2))
    after = index.catalog("rl", 0, before["generation"], before["offset"])
    assert before["generation"] != after["generation"]
    assert {s[1] for s in after["series"]} == {"new", "loss"}


def test_episode_rotation_refreshes_filter_and_bare_summary(tmp_path):
    path = tmp_path / "traces.jsonl"
    summary = series.summary_index(path, tmp_path / "summaries")
    index = episodes.episode_index(tmp_path, tmp_path / "index")
    for tag, extra in [("old", b""), ("new", _line(id="two", traces=[]))]:
        path.write_bytes(_line(id=tag, traces=[{"id": tag}], label="x" * 128) + extra)
        source = episodes.Source.capture(path)
        with summary.open(source) as table, index.lock, index.open((source,), bare=table):
            assert table.at(0)[1]["id"] == tag
            page, count = index.page(episodes.Filter(trace=tag), None, "arrival", True, 0, 5)
            assert count == 1 and page[0]["id"] == tag


def test_live_rotation_checks_dispatch_after_large_nodes(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "_MIN_CHECKPOINT", 1)
    path = get_live_dir(tmp_path) / "t.jsonl"
    path.parent.mkdir(parents=True)
    cache = tmp_path / "cache"
    table = live.LiveTable(tmp_path, cache)
    viewer = live.LiveViewer()
    history = live.LiveTranscript()
    previous = None
    for tag, extra in [("old", b""), ("new", _line(trace="t", set={"num_turns": 2}))]:
        header = _line(trace="t", open={"id": "t"}, nodes=[{"message": {"content": "x" * 4096}}], dispatch={"id": tag})
        path.write_bytes(header + _line(trace="t", set={"num_turns": 1}) + extra)
        assert table.read(None, progressive=False)["rows"][0]["id"] == tag
        assert live.LiveTable(tmp_path, cache).read(None, progressive=False)["rows"][0]["id"] == tag
        assert viewer.read(path, path.stat(), tag, previous, paged=True)["live"]["id"] == tag
        assert history.read(path, path.stat(), True)[0]["id"] == tag
        previous = tag

    # A truncated and regrown file may still lack its first newline.
    path.write_bytes(_line(trace="t", open={"id": "t"}, dispatch={"id": "third", "task": "x" * 8192})[:-1])
    assert viewer.read(path, path.stat(), "third", previous, paged=True) is None


def test_log_cursor_upgrades_then_detects_reused_suffix(tmp_path):
    path = tmp_path / "worker.log"
    original = b"old" + b"x" * 128
    path.write_bytes(original)
    files = logs.LogFiles(tmp_path)
    first, _ = files.read(logs.LogCursor(path.name), False)
    legacy = hashlib.blake2s(original[-96:], digest_size=12).hexdigest()

    def cursor(header, anchor):
        return logs.LogCursor(path.name, 0, header["end"], header["version"], anchor)

    tail = b"y" * 128
    path.write_bytes(original + tail)
    second, data = files.read(cursor(first, legacy), False)
    assert second["op"] == "append" and data == tail
    fresh = original.replace(b"old", b"new") + tail + b"more"
    path.write_bytes(fresh)
    third, data = files.read(cursor(second, second["anchor"]), False)
    assert third["op"] == "tail" and data == fresh


def test_prefix_hash_preserves_logical_position_and_offsets(tmp_path):
    path = tmp_path / "data"
    raw = b"pre" + b"a" * 4096
    path.write_bytes(raw)
    with path.open("rb") as f:
        f.read(10)
        digest = prefix_hash(f, 1000, 3)
        assert f.tell() == 10
    path.write_bytes(gzip.compress(raw))
    with gzip.open(path, "rb") as f:
        f.read(10)
        assert prefix_hash(f, 1000, 3) == digest
        assert f.tell() == 10
