"""Parity checks for partial reads of append-only dashboard artifacts."""

import json
import struct

import numpy as np
from verifiers.v1.delta import EpisodeAssembly

from prime_rl.dashboard import metrics, server
from prime_rl.dashboard.episodes import Filter
from prime_rl.dashboard.live import LiveTable, LiveTranscript
from prime_rl.dashboard.transcript import decode_live_change
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.index import index_row
from prime_rl.monitors.file.traces.live import get_live_dir, get_pending_dir, live_rows, read_live
from prime_rl.monitors.file.traces.update import make_update, update_index_row


def _line(item: dict) -> bytes:
    return json.dumps(item).encode() + b"\n"


def _merge_frames(batch, columns):
    data, cursor = batch
    position = 0
    while position < len(data):
        slot, count = struct.unpack_from("<II", data, position)
        position += 8
        end = position + (count & 0x7FFFFFFF) * 16
        points = columns.setdefault(slot, {})
        pairs = list(struct.iter_unpack("<dd", data[position:end]))
        if count & 0x80000000:
            for x, y in reversed(pairs):
                points.setdefault(x, y)
        else:
            points.update(pairs)
        position = end
    return cursor


def test_new_metric_view_does_not_wait_for_indexing_or_see_uncommitted_rows(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import msgspec

    row = _line({"step": 1, 'loss "\t\n\x00雪🚀': 2.25, "producer": "orchestrator\\\u2028"})
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(row * 12)
    monkeypatch.setattr(metrics, "FIRST_BLOCK", 2 * len(row))
    index = metrics.MetricIndex(path, tmp_path / "cache")
    first = index.catalog("rl", None, None, 0)
    assert not first["complete"] and first["series"]
    with ThreadPoolExecutor(max_workers=1) as pool, index.lock, metrics.cache_transaction(index, metrics._SCHEMA) as db:
        db.execute("UPDATE series SET key='uncommitted'")
        result = pool.submit(index.catalog, "rl", None, None, 0, encoded=True).result(timeout=4)
        assert json.loads(msgspec.json.encode(result)) == json.loads(msgspec.json.encode(first))
        db.rollback()

    # Reading the prefix must not consume a page or prevent normal advancement.
    next_page = index.catalog("rl", None, first["generation"], first["offset"])
    assert next_page["offset"] > first["offset"]
    path.write_bytes(_line({"step": 1, "new": 1}))
    new = index.catalog("rl", None, None, 0, encoded=True)
    assert new["generation"] != first["generation"]
    assert json.loads(msgspec.json.encode(new))["series"][0][1] == "new"


def test_preserved_mtime_copy_invalidates_metric_catalog_and_rollout_steps(tmp_path, monkeypatch):
    import os
    import time

    import pytest

    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    path.write_bytes(_line({"time": 11, "step": 1, "loss": 1}))
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    get_index_path(stream).write_bytes(_line({"kind": "train", "line": 1, "trace_ids": ["t"]}))
    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)
    updates = get_index_path(producer)
    updates.write_bytes(_line({"trace_id": "t", "info": {"effective": True, "ship": {"step": 1}}}))
    catalog = server.metric_catalog("run")
    steps = json.loads(server.list_rollouts("run", compact=True).body)
    assert server.metric_catalog("run", if_none_match=catalog.headers["etag"]).status_code == 304
    assert server.list_rollouts("run", compact=True, etag=steps["etag"]) == {"unchanged": True}

    time.sleep(0.003)
    for file, old, new in ((path, b'"loss": 1', b'"loss": 2'), (updates, b'"step": 1', b'"step": 2')):
        before = file.stat()
        file.write_bytes(file.read_bytes().replace(old, new))
        os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
        if before.st_ctime_ns == file.stat().st_ctime_ns:
            pytest.skip("filesystem does not distinguish same-size copies")
    latest = server.metric_catalog("run", if_none_match=catalog.headers["etag"])
    assert latest.status_code == 200 and latest.headers["etag"] != catalog.headers["etag"]
    assert json.loads(latest.body)["generation"] != json.loads(catalog.body)["generation"]
    changed = json.loads(server.list_rollouts("run", compact=True, etag=steps["etag"]).body)
    assert changed["ranges"] != steps["ranges"]
    assert server.effective_steps(tmp_path) == {("train", 2)}


def test_catalog_preview_matches_exact_visible_slots_and_keeps_large_bodies_separate(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")

    def add(start, n):
        with path.open("ab") as f:
            for i in range(start, start + n):
                f.write(_line({"time": 100 + i, "a": -i, "b": i * 2, "c": 4}))

    add(0, 5)
    first = json.loads(server.metric_catalog("run").body)
    position = dict(generation=first["generation"], after=first["offset"])
    add(5, 16)
    small = server.metric_catalog("run", **position, visible="0,2")
    n = int(small.headers["X-Metrics-Preview"])
    header = json.loads(small.body[:-n])
    assert header["complete"] and 0 < n <= 16384
    index = server.metric_index(path, server.STATE_DIR / "metrics-v5")
    raw, end = index.read(**position, end=header["offset"], slots=[0, 2], delta=True)
    assert end == header["offset"] and small.body[-n:] == raw
    for slots in ("0,b", "4294967296", "-1", ",".join(["0"] * 65), ""):
        reply = server.metric_catalog("run", **position, visible=slots)
        assert json.loads(reply.body) == header
    add(21, 1400)
    large = server.metric_catalog("run", first["generation"], end, visible="0")
    assert "X-Metrics-Preview" not in large.headers and json.loads(large.body)["complete"]
    path.write_bytes(_line({"time": 1, "changed": 9}))
    reset = server.metric_catalog("run", **position, visible="0")
    assert json.loads(reset.body)["generation"] != first["generation"]


def test_metric_snapshot_matches_post_and_only_caches_a_complete_bounded_prefix(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    path.write_bytes(b"".join(_line({"step": i, "loss": i * 2, "value": 3.0}) for i in range(512)))
    url = "/api/runs/run/metrics/series"

    def point_range():
        header = json.loads(server.metric_catalog("run", ahead=True, compact=True).body)
        assert header["complete"] and header["snapshot"]
        return {"generation": header["generation"], "end": header["offset"]}

    with TestClient(server.app) as client:
        initial = point_range()
        params = {**initial, "slots": "0,1"}
        reply = client.get(url, params=params)
        original = client.post(url, params={**initial, "delta": True, "after": 0}, json=[1, 0])
        assert original.status_code == reply.status_code == 200
        assert reply.content == original.content
        assert reply.headers["x-metrics-encoding"] == original.headers["x-metrics-encoding"] == "delta32"
        assert reply.headers["cache-control"] == "private, max-age=60, immutable"
        for invalid in ("0,1,", "-1", "a", "4294967296", ",".join(["0"] * 65)):
            assert client.get(url, params={**initial, "slots": invalid}).status_code == 400
        with path.open("ab") as f:
            f.write(_line({"step": 21, "loss": -1.5}))
        changed = point_range()
        assert changed["generation"] == initial["generation"] and changed["end"] > initial["end"]
        assert client.get(url, params=params).content == reply.content
        assert client.get(url, params={**changed, "slots": "0,1"}).content != reply.content
        with path.open("ab") as f:
            for i in range(5000):
                f.write(_line({"step": i + 512, "loss": -i}))
        large = point_range()
        page = client.get(url, params={**large, "slots": "0"})
        assert len(page.content) > 65536 and page.headers["cache-control"] == "no-store"
        with monkeypatch.context() as limit:
            limit.setattr(metrics, "RESPONSE_BYTES", 4096)
            part = client.get(url, params={**large, "slots": "0"})
            assert int(part.headers["x-metrics-offset"]) < large["end"]
            assert part.headers["cache-control"] == "no-store"
        path.write_bytes(_line({"step": 0, "loss": 2}))
        assert point_range()["generation"] != initial["generation"]
        assert client.get(url, params=params).status_code == 409


def test_compact_metric_catalog_respects_dense_slots_and_first_seen_order(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 90)
    monkeypatch.setattr(metrics, "RECENT_BYTES", 70)
    # A known time origin lets the chart load a recent suffix before
    # backfill discovers additional columns in the earlier rows.
    monkeypatch.setattr(server, "metric_start", lambda *_: 10.0)

    def compare():
        original = json.loads(server.metric_catalog("run").body)
        assert original["complete"] and "columns" not in original
        response = server.metric_catalog("run", compact=True)
        packed = json.loads(response.body)
        assert packed["series"] == []
        keys, producers, axes, order = packed.pop("columns")
        assert len(keys) == len(axes) == len(producers)
        slots = np.cumsum(order).tolist() if order else range(len(keys))
        packed["series"] = [[i, keys[i], producers[i], axes[i]] for i in slots]
        assert packed == original
        tag = response.headers["etag"]
        assert server.metric_catalog("run", compact=True, if_none_match=tag).status_code == 304
        delta = server.metric_catalog("run", compact=True, generation=packed["generation"])
        assert json.loads(delta.body)["series"] == original["series"]
        return order

    path.write_bytes(_line({"step": 0, 'loss "\t\n\x00雪🚀': 0.5}))
    assert compare() == []
    with path.open("ab") as f:
        f.write(_line({"step": 1, "extra": 1}))
    assert compare() == []

    rows = [
        {"step": 1, 'loss "\t\n\x00雪🚀': 2.5, "producer": "a", "other": 4},
        {"time": 11, "other": 3.0, "producer": "b"},
        {"step": 2, "rollout/window": 2, "other": 7, "producer": "orchestrator"},
        {"step": 3, "new": 5, "producer": "c"},
    ]
    path.write_bytes(b"".join(map(_line, rows)))
    cursor = json.loads(server.metric_catalog("run", compact=True).body)
    assert not cursor["complete"] and cursor["columns"]
    while not cursor["complete"]:
        page = server.metric_catalog("run", generation=cursor["generation"], after=cursor["offset"], compact=True)
        newer = json.loads(page.body)
        assert "columns" not in newer and newer["offset"] > cursor["offset"]
        cursor = newer
    assert any(delta < 0 for delta in compare())


def test_metric_prefixes_roundtrip_dense_names_and_fall_back(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    # Some keys end at a complete prefix. Other keys agree beyond the
    # comparison limit. Neither case should lose text.
    stem = 'inference/"long\\agent /' * 2
    row = {"step": 1, **{stem + str(i): 0.0 for i in range(2200)}}
    row.update({stem: 3, stem * 3 + "a": 1, stem * 3 + "b": 2, "": 4})
    path.write_bytes(_line(row))
    literal = json.loads(server.metric_catalog("run", compact=True).body)
    compact = json.loads(server.metric_catalog("run", compact=True, prefixes=True).body)
    keys, _, _, _, cuts = compact["columns"]
    assert not any(cuts[::1024])
    assert sum(cuts) > 65536
    compact["columns"].pop()
    for i, n in enumerate(cuts):
        if n:
            keys[i] = keys[i - 1][:n] + keys[i]
    assert compact == literal

    for special in ("a\0b", "a\N{ROCKET}", "é", "雪"):
        path.write_bytes(_line({**row, special: 1}))
        response = server.metric_catalog("run", compact=True, prefixes=True)
        keys, _, _, _ = json.loads(response.body)["columns"]
        assert special in keys


def test_initial_overview_selects_eval_series_or_metric_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "resolved_config_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: tmp_path / "metrics.jsonl")
    monkeypatch.setattr(server, "traces_file", lambda _: tmp_path / "traces.jsonl")
    (tmp_path / "eval.json").write_text("{}")
    (tmp_path / "traces.jsonl").write_bytes(_line({"env": {"name": "env"}, "ok": True, "traces": []}))
    overview = server.metric_catalog("run", compact=True, overview=True)
    assert overview.body == server.episode_series("run", progressive=True, overview=True).body
    assert json.loads(overview.body)["count"] == 1
    assert json.loads(server.metric_catalog("run").body) == {"missing": True}

    (tmp_path / "metrics.jsonl").write_bytes(_line({"step": 1, "loss": 0.125}))
    rows = server.metric_catalog("run", compact=True)
    assert rows.body != overview.body
    assert server.metric_catalog("run", compact=True, overview=True).body == overview.body
    (tmp_path / "sft.json").write_text("{}")
    initial = server.metric_catalog("run", compact=True, overview=True)
    assert initial.body == server.metric_catalog("run", compact=True).body
    assert server.metric_catalog("run", overview=True, if_none_match=initial.headers["etag"]).status_code == 304


def test_metric_catalog_revalidates_only_complete_initial_views(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")

    path.write_bytes(_line({"step": 1, "loss": 2}))
    first = server.metric_catalog("run")
    tag = first.headers["etag"]
    data = json.loads(first.body)
    assert data["series"] and data["complete"]
    hit = server.metric_catalog("run", if_none_match=tag, ahead=True)
    assert hit.status_code == 304 and not hit.body
    for key in ("etag", "cache-control", "vary"):
        assert hit.headers[key] == first.headers[key]
    assert "private" in hit.headers["cache-control"] and "no-cache" in hit.headers["cache-control"]

    # A stale client's incremental request is not the original representation.
    delta = server.metric_catalog("run", generation=data["generation"], if_none_match=tag)
    assert delta.status_code == 200 and "etag" not in delta.headers
    assert json.loads(delta.body)["series"] == data["series"]

    with path.open("ab") as f:
        f.write(b'{"step": 2, "metric": 1}')
    partial = server.metric_catalog("run", if_none_match=tag)
    pending = json.loads(partial.body)
    assert pending["offset"] == data["offset"] and pending["size"] > data["size"]
    assert partial.headers.get("etag") != tag
    with path.open("ab") as f:
        f.write(b"\n")
    appended = server.metric_catalog("run", if_none_match=partial.headers.get("etag", tag))
    assert len(json.loads(appended.body)["series"]) == 2
    assert appended.headers["etag"] != tag
    path.rename(path.with_suffix(".old"))
    path.write_bytes(_line({"step": 1, "eval": 2}))
    rotated = server.metric_catalog("run", if_none_match=tag)
    assert rotated.headers["etag"] != tag
    assert json.loads(rotated.body)["series"][0][1] == "eval"


def test_metric_index_preserves_file_order_across_backfill_and_live_appends(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    cache = tmp_path / "cache"
    rows = [
        {"step": 3, "loss/main": 8, "k": 4, "flag": True},
        {"step": 2, "train/x": 7, "k": 6},
        {"step": None, "time": 10.5, "y": 3.25},
        {"step": 2, "k": 11, "producer": "orchestrator"},
        {"step": 1, "rollout/window": 4, "k": 12, "producer": "orchestrator"},
        {"step": 3, "k": 15, "producer": "trainer"},
        {"_timestamp": 9.0, "y": 2.0},
    ]
    path.write_bytes(b"".join(map(_line, rows)))
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 82)
    monkeypatch.setattr(metrics, "RECENT_BYTES", 72)
    index = metrics.MetricIndex(path, cache)
    data = index.catalog("rl", 10, None, 0)
    generation = data["generation"]
    assert not data["complete"] and data["max_step"] == 3
    columns = {}
    _merge_frames(index.read(generation, 0, data["offset"], [s[0] for s in data["series"]]), columns)
    with path.open("ab") as f:
        f.write(_line({"step": 3, "loss/main": 2.25, "k": 19}))
    while not data["complete"]:
        previous = data["offset"]
        data = index.catalog("rl", 10, generation, previous)
        assert previous < data["offset"] <= path.stat().st_size
        slots = list(columns) + [row[0] for row in data["series"]]
        _merge_frames(index.read(generation, previous, data["offset"], slots), columns)

    reopened = metrics.MetricIndex(path, cache)
    full = reopened.catalog("rl", 10, None, 0)
    assert full["offset"] == path.stat().st_size and full["time_zero"] == 10
    assert data["order"] == [row[0] for row in full["series"]]
    assert [(k, p, a, columns[s]) for s, k, p, a in full["series"]] == [
        ("loss/main", "trainer", 0, {3: 2.25}),
        ("k", "trainer", 0, {3: 19}),
        ("train/x", "orchestrator", 0, {2: 7}),
        ("k", "orchestrator", metrics.WINDOW, {2: 11, 4: 12}),
        ("y", "infer", metrics.TIME, {0: 2.0, 0.5: 3.25}),
    ]
    initial = {}
    monkeypatch.setattr(metrics, "RESPONSE_BYTES", 1)
    cursor = 0
    while cursor < full["offset"]:
        new = _merge_frames(reopened.read(generation, cursor, full["offset"], list(columns)), initial)
        assert new > cursor
        cursor = new
    assert initial == columns


def test_metrics_large_json_integers_preserve_browser_precision_and_cache_resume(tmp_path):
    path = tmp_path / "numbers"
    huge = 1 << 80
    overflow = 10**320
    rows = [
        {"step": 1, "a": 1},
        {"step": huge, "a": huge + 1},
        {"step": huge + 1, "a": 7},
        {"step": overflow, "a": 9},
        {"step": 4, "a": overflow, "b": 3.5},
        {"step": -huge, "a": -huge},
        {"time": huge + 1, "x": 1},
        {"time": huge + 2, "x": 2},
        {"time": overflow, "x": 3},
        {"step": 2, "a": -overflow, **{f"v{i}": i for i in range(40)}},
    ]
    path.write_bytes(b"".join(map(_line, rows)))
    cache = tmp_path / "cache"
    index = metrics.MetricIndex(path, cache)
    first = index.catalog("sft", huge, None, 0)
    assert first["max_step"] == huge and first["time_zero"] == huge
    index = metrics.MetricIndex(path, cache)
    catalog = index.catalog("sft", huge, None, 0)
    assert first["generation"] == catalog["generation"]
    columns = {}
    _merge_frames(index.read(catalog["generation"], 0, catalog["offset"], list(range(4))), columns)
    assert columns == {0: {1: 1, huge: 7, -huge: -huge}, 1: {4: 3.5}, 2: {0: 2}, 3: {2: 0}}


def test_fixed_step_batches_keep_page_cursors_and_resume_partial_rows(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    monkeypatch.setattr(metrics, "_PAGE_POINTS", 101)
    path = tmp_path / "metrics.jsonl"
    for scenario, extras in enumerate(({}, {"producer": "trainer", "time": 4.0})):
        rows = [_line({"step": i, "b": i, "a": -i, **extras}) for i in range(402)]
        rows[70] = _line({"a": 0.5, "b": -0.0, "step": 70, **extras})
        rows[110] = _line({"step": 110, "b": 4.0, "producer": "other"})
        rows[179] = b"{bad json}\n"
        rows[243] = _line({"step": 243, "c": 10, "a": "na"})
        rows[377] = _line({"step": 377, "a": False, "b": 8})
        data = b"".join(rows)
        path.write_bytes(data[:-9])

        def collect(folder):
            index = metrics.MetricIndex(path, tmp_path / folder)
            first = index.catalog("sft", None, None, 0)
            assert first["complete"] and first["offset"] == len(data) - len(rows[-1])
            with path.open("ab") as f:
                f.write(data[-9:])
            latest = index.catalog("sft", None, first["generation"], first["offset"])
            assert latest["generation"] == first["generation"] and latest["max_step"] == 401
            with closing(sqlite3.connect(index.database)) as db:
                return db.execute("SELECT * FROM pages ORDER BY cursor, page").fetchall()

        calls = []
        original = metrics._Block.fixed_rows

        def track(*args):
            batch = original(*args)
            if batch:
                calls.append(batch[0])
            return batch

        with monkeypatch.context() as batch:
            batch.setattr(metrics._Block, "fixed_rows", track)
            actual = collect(f"batch-{scenario}")
            assert calls[0] == sum(map(len, rows[:51]))
        path.write_bytes(data[:-9])
        with monkeypatch.context() as single:
            single.setattr(metrics._Block, "fixed_rows", lambda *args: None)
            assert actual == collect(f"single-{scenario}")


def test_fixed_sft_schema_retains_source_order_and_falls_back_on_changes(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(
        b"".join(
            _line(row)
            for row in (
                {"step": 5, "time": 11, "b": -0.0, "a": 8, "producer": "trainer"},
                {"a": 0.25, "b": 4, "step": 1, "time": 2, "producer": "trainer"},
                {"step": 1, "time": 3, "b": 3, "a": -1.25, "producer": "trainer"},
                {"step": 4, "time": 5, "b": 6, "a": 7, "producer": "other"},
                {"step": 9, "time": 7, "a": 13, "b": True, "c": 1},
            )
        )
    )
    index = metrics.MetricIndex(path, tmp_path / "cache")
    catalog = index.catalog("sft", None, None, 0)
    assert catalog["complete"] and catalog["max_step"] == 9
    assert [(k, p) for _, k, p, _ in catalog["series"]] == [
        ("b", "trainer"),
        ("a", "trainer"),
        ("b", "other"),
        ("a", "other"),
        ("c", "trainer"),
    ]
    result = {}
    _merge_frames(index.read(catalog["generation"], 0, catalog["offset"], list(range(5))), result)
    assert result == {0: {5: -0.0, 1: 3}, 1: {5: 8, 1: -1.25, 9: 13}, 2: {4: 6}, 3: {4: 7}, 4: {9: 1}}
    assert np.signbit(result[0][5])


def test_fixed_sft_schema_requires_numeric_values_and_accepts_escaped_names(tmp_path):
    for i, name in enumerate(("train/loss", 'train/"a"', "with\\slash", "π", "a\x00b")):
        path = tmp_path / f"metrics-{i}.jsonl"
        path.write_bytes(
            _line({"step": 1, name: 0.1})
            + _line({name: 0.3, "step": 3})
            + _line({"step": 2, name: False})
            + _line({"step": 5, name: "0.5"})
            + _line({"step": 4, name: 0.4})
            + b'{"step":6,'
        )
        index = metrics.MetricIndex(path, tmp_path / "cache")
        catalog = index.catalog("sft", None, None, 0)
        assert catalog["max_step"] == 5 and catalog["series"] == [(0, name, "trainer", 0)]
        result = {}
        _merge_frames(index.read(catalog["generation"], 0, catalog["offset"], [0]), result)
        assert result == {0: {1: 0.1, 3: 0.3, 4: 0.4}}


def test_wide_metric_page_compressor_emits_independent_frames():
    compressor = metrics.pyzstd.ZstdCompressor(1)
    pages = []
    for n in (128, 1, 4096, 8192, 17):
        values = {slot: memoryview(struct.pack("<dd", slot, -0.0) * n) for slot in range(3)}
        data = metrics._encode_page(values, n, compressor)
        pages.append((data, values))
    # Read in a different order. A new process needs no dictionary or
    # knowledge of the previous request to recover the raw point bits.
    for data, values in reversed(pages):
        assert dict(metrics._decode_page(data, set(values))) == values


def test_long_metric_columns_preserve_binary_values_and_only_inflate_selected(monkeypatch):
    # Include all bit patterns (even NaN payloads) and variable frame lengths.
    rng = np.random.default_rng(79)
    n = metrics._COLUMN_POINTS
    values = {i: memoryview(rng.bytes(length * 16)) for i, length in enumerate((n, n - 1, n // 2, 1))}
    count = 0
    decompress = metrics.pyzstd.decompress

    def measured(*args):
        nonlocal count
        count += 1
        return decompress(*args)

    monkeypatch.setattr(metrics.pyzstd, "decompress", measured)
    data = metrics._encode_page(values, n)
    assert dict(metrics._decode_page(data, {1, 3})) == {1: values[1], 3: values[3]}
    assert count == 2
    assert not dict(metrics._decode_page(data, {11}))
    assert count == 2
    assert dict(metrics._decode_page(data, set(values))) == values
    assert count == 6
    del values[0]
    assert dict(metrics._decode_page(metrics._encode_page(values, n), set(values))) == values
    assert count == 7  # One shared frame for short columns.


def test_metric_pages_merge_sparse_columns_across_inline_and_large_frames(tmp_path, monkeypatch):
    from contextlib import closing

    import msgspec

    index = metrics.MetricIndex(tmp_path / "run", tmp_path)
    head = metrics._Head("v", 0, 0, "rl", 0.0, high=4, complete=True)
    rng = np.random.default_rng(791)
    frames = {}
    slots = [page * metrics.PAGE_COLUMNS for page in range(metrics.MAX_SERIES)]
    with closing(metrics.sqlite3.connect(index.database)) as db:
        db.executescript(metrics._SCHEMA)
        db.execute("INSERT INTO progress VALUES(1, ?)", (msgspec.msgpack.encode(head),))
        # Physical order is unrelated to slot order or the reader's cursor.
        for cursor in (3, 1, 4, 2):
            for page, slot in reversed(list(enumerate(slots))):
                if page % 7 == cursor:
                    continue
                count = 3072 if cursor == 2 and page == 62 else 1
                raw = rng.bytes(16 * count)
                block = metrics._encode_page({slot: memoryview(raw)}, count)
                assert (len(block) > 32768) == (count > 1)
                older = cursor % 2
                db.execute("INSERT INTO pages VALUES(?,?,?,?,?)", (page, cursor, cursor, older, block))
                frames[cursor, page] = struct.pack("<II", slot, count | (older << 31)) + raw
        db.commit()

    monkeypatch.setattr(metrics, "RESPONSE_BYTES", 52 << 10)
    expected = [b"".join(frames[key] for key in sorted(frames) if key[0] == i) for i in range(1, 5)]
    assert index.read("v", 0, 1, slots, preview=True) == (expected[0], 1)
    assert index.read("v", 1, 2, slots, preview=True) is None
    for delta in (False, True):
        after = 0
        while after < head.offset:
            data, end = index.read("v", after, head.offset, slots[::-1], delta=delta)
            assert after < end <= head.offset
            if after == 0:
                assert end == 2
            want = b"".join(expected[after:end])
            assert data == (metrics.delta_encode(want) if delta else want)
            after = end
    index._last_block = (head.generation, 1, 2, False, [])
    assert index.read("v", 1, 2, slots) == (expected[1], 2)


def test_metric_pages_bound_bytes_and_preserve_latest_write_in_both_directions(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "RESPONSE_BYTES", 4096)
    monkeypatch.setattr(metrics, "_PAGE_POINTS", (4096 - 64 * 8) // 16 - 64)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 36_000)
    monkeypatch.setattr(metrics, "RECENT_BYTES", 32_000)
    path = tmp_path / "metrics.jsonl"

    def row(i):
        values = {f"metric/{j}": i + j / 4 for j in range(65)}
        return _line({"step": i % 113, "flag": True, "note": "x", **values})

    path.write_bytes(b"".join(map(row, range(260))))
    index = metrics.MetricIndex(path, tmp_path / "cache")
    cat = index.catalog("sft", 1.0, None, 0)
    gen = cat["generation"]
    assert not cat["complete"] and len(cat["series"]) == 65
    with path.open("ab") as f:
        f.writelines(map(row, range(260, 290)))
    while not cat["complete"]:
        cat = index.catalog("sft", 1.0, gen, cat["offset"])
    for slots in [list(range(64)), [2, 39, 64]]:
        columns = {}
        cursor = 0
        while cursor < cat["offset"]:
            batch = index.read(gen, cursor, cat["offset"], slots)
            assert 0 < len(batch[0]) <= 4096
            decoded = bytearray(metrics.delta_encode(batch[0]))
            for i in range(16, len(decoded), 4):
                delta = struct.unpack_from("<I", decoded, i)[0]
                prior = struct.unpack_from("<I", decoded, i - 16)[0]
                struct.pack_into("<I", decoded, i, (delta + prior) & 0xFFFFFFFF)
            assert decoded == batch[0]
            next_cursor = _merge_frames(batch, columns)
            assert next_cursor > cursor
            cursor = next_cursor
        for j in slots:
            assert columns[j] == {i % 113: i + j / 4 for i in range(290)}


def test_metric_recent_preview_includes_short_tail_but_not_partial_row(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "RECENT_BYTES", 128)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 128)
    path = tmp_path / "metrics.jsonl"
    prefix = _line({"step": 1, "x": 1})
    long_row = _line({"step": 2, "x": 2, "extra": "x" * 200})
    short_row = _line({"step": 3, "x": 3})
    tail = _line({"step": 4, "x": 4})
    path.write_bytes(prefix + long_row + short_row + tail[:-2])
    index = metrics.MetricIndex(path, tmp_path / "cache")
    first = index.catalog("rl", 1.0, None, 0)
    assert first["offset"] == len(long_row) + len(short_row)
    assert first["max_step"] == 3
    assert not first["complete"]
    with path.open("ab") as f:
        f.write(tail[-2:])
    head = first
    for _ in range(3):
        head = index.catalog("rl", 1.0, head["generation"], head["offset"])
        if head["complete"]:
            break
    assert head["generation"] == first["generation"] and head["complete"]
    assert head["offset"] == path.stat().st_size and head["max_step"] == 4


def test_metric_prefetch_reuses_only_one_exact_cursor_and_stops_on_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "FIRST_BLOCK", 1)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1)
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"".join(_line({"step": i, "producer": f"engine{i}", "value": i}) for i in range(6)))
    cache = tmp_path / "cache"
    index = metrics.MetricIndex(path, cache)
    first = index.catalog("rl", None, None, 0)
    generation = first["generation"]
    after = first["offset"]
    assert not first["complete"]
    assert not index.catalog("rl", None, "stale", after, prefetch=True)
    advanced = index.catalog("rl", None, generation, after, prefetch=True)
    assert advanced["offset"] > after and not advanced["series"]
    assert not index.catalog("rl", None, generation, after, prefetch=True)
    second = index.catalog("rl", None, generation, after)
    assert second["producers"] == ["engine1"]
    assert second["series"] == [(1, "value", "engine1", 0)]
    assert second["offset"] == advanced["offset"]

    # Another process finished the next block. No stale producer hint can
    # skip the new engine or the previous one for a client two blocks behind.
    other = metrics.MetricIndex(path, cache)
    third = other.catalog("rl", None, generation, second["offset"])
    lagging = index.catalog("rl", None, generation, after)
    assert lagging["offset"] == third["offset"] and lagging["producers"] is None
    assert lagging["series"] == second["series"] + third["series"]

    path.write_bytes(_line({"step": 1, "replacement": 10}))
    assert not index.catalog("rl", None, generation, third["offset"], prefetch=True)
    fresh = index.catalog("rl", None, generation, third["offset"])
    assert fresh["generation"] != generation
    assert fresh["series"] == [(0, "replacement", "trainer", 0)]
    assert not index.catalog("rl", None, fresh["generation"], fresh["offset"], prefetch=True)


def test_metric_mixed_delta_pages_cross_raw_frames_and_resume_exactly(tmp_path, monkeypatch):
    # Alternate packed long columns with raw pages. A sparse column and a
    # dense one can share a compressed block, including a single (x,y) pair.
    path = tmp_path / "metrics.jsonl"
    index = metrics.MetricIndex(path, tmp_path / "cache")
    monkeypatch.setattr(metrics, "_COLUMN_POINTS", 10)
    generation = None
    end = 0
    for n in (23, 41, 1, 2, 11, 48, 4, 17, 2):
        with path.open("ab") as f:
            for i in range(n):
                row = {"step": i, "a": -(i / 10), "b": 2 ** (i % 13)}
                if i == 0:
                    row["c"] = 1.2e-30
                f.write(_line(row))
        cat = index.catalog("sft", None, generation, end)
        generation, end = cat["generation"], cat["offset"]
        assert cat["complete"]

    for cap in (1 << 22, 1100, 3072):
        monkeypatch.setattr(metrics, "RESPONSE_BYTES", cap)
        for slots in ([0, 1, 2], [2], [1, 2], [0], [63]):
            cursor = 0
            while cursor < end:
                raw, pos = index.read(generation, cursor, end, slots)
                data, next_pos = index.read(generation, cursor, end, slots, delta=True)
                assert next_pos == pos > cursor
                assert data == metrics.delta_encode(raw)
                cursor = next_pos


def test_metric_first_page_keeps_single_response_wire_format(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    index = metrics.MetricIndex(path, tmp_path / "cache")
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda _: path)
    monkeypatch.setattr(server, "metric_index", lambda *_: index)
    for n in (3, 300, 9000):
        path.write_bytes(b"".join(_line({"step": i, "v": -0.0 if i == 1 else i + 0.25, "b": -i}) for i in range(n)))
        cat = index.catalog("sft", 1.0, None, 0)
        gen, end = cat["generation"], cat["offset"]
        for slots in ([0], [0, 1], [63]):
            raw, cursor = index.read(gen, 0, end, slots)
            assert cursor == end
            for delta in (False, True):
                response = server.metric_series("run", gen, 0, end, slots, delta=delta, stream=True)
                encoded = delta and len(raw) >= 4096
                assert response.headers.get("X-Metrics-Encoding") == ("delta32" if encoded else None)
                assert response.body == (metrics.delta_encode(raw) if encoded else raw)


def test_long_metric_columns_stop_before_opening_an_oversized_group(monkeypatch):
    raw = memoryview(np.arange(2 * metrics._COLUMN_POINTS, dtype="<f8")).cast("B")
    page = metrics._encode_page({0: raw, 1: raw}, metrics._COLUMN_POINTS)
    limit = 2 * (8 + len(raw))
    assert len(list(metrics._decode_page(page, {0, 1}, budget=limit))) == 2

    def unexpected_read(_):
        raise AssertionError("opened a column beyond the response budget")

    monkeypatch.setattr(metrics.pyzstd, "decompress", unexpected_read)
    assert list(metrics._decode_page(page, {0, 1}, budget=limit - 1)) == [(1, None)]


def test_metric_stream_page_limit_and_deadline(monkeypatch):
    import pytest

    for limit in (-1, 0, 19):
        with pytest.raises(server.HTTPException) as error:
            server.metric_series("run", "g", 0, 30, [0], delta=True, stream=True, pages=limit)
        assert error.value.status_code == 400

    elapsed = 0
    monkeypatch.setattr(server.time, "monotonic", lambda: elapsed)

    class Reader:
        calls = 0

        def read(self, generation, after, end, slots, *, delta):
            assert delta
            self.calls += 1
            return memoryview(bytes(24)), after + 1

    first = memoryview(bytes(24)), 1
    for limit in (1, 6, 18):
        reader = Reader()
        stream = server._metric_pages(reader, "g", 30, [0], first, limit)
        for n in range(1, limit + 1):
            assert next(stream) == struct.pack("<IQ", 24, n)
            assert next(stream) == bytes(24)
            assert reader.calls == n - 1
        assert list(stream) == [bytes(12)]
        assert reader.calls == limit - 1

    reader = Reader()
    stream = server._metric_pages(reader, "g", 30, [0], first, 18)
    assert next(stream) == struct.pack("<IQ", 24, 1)
    elapsed = 0.5
    assert list(stream) == [bytes(24), bytes(12)]
    assert reader.calls == 0


def test_metric_stream_matches_resumable_pages_and_stops_on_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "RESPONSE_BYTES", 4096)
    monkeypatch.setattr(metrics, "_PAGE_POINTS", 150)
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"".join(_line({"step": i, "v": i + 0.25}) for i in range(1300)))
    index = metrics.MetricIndex(path, tmp_path / "cache")
    cat = index.catalog("sft", 1.0, None, 0)
    gen, end = cat["generation"], cat["offset"]
    assert cat["complete"]
    cursor = requests = 0
    while cursor < end:
        requests += 1
        frame = index.read(gen, cursor, end, [0], delta=True)
        stream = server._metric_pages(index, gen, end, [0], frame)
        pages = 0
        for header in stream:
            if not any(header):
                assert len(header) == 12 and next(stream, None) is None
                break
            pages += 1
            data, pos = index.read(gen, cursor, end, [0])
            assert struct.unpack("<IQ", header) == (len(data), pos)
            assert next(stream) == metrics.delta_encode(data)
            assert pos > cursor
            cursor = pos
        else:
            raise AssertionError("missing end marker")
        assert 1 <= pages <= 6
    assert requests >= 2

    first = index.read(gen, 0, end, [0], delta=True)
    stream = server._metric_pages(index, gen, end, [0], first)
    assert next(stream) == struct.pack("<IQ", len(first[0]), first[1])
    assert next(stream) == first[0]
    path.write_bytes(_line({"step": 5, "v": -1}))
    assert index.catalog("sft", 1.0, gen, end)["generation"] != gen
    assert list(stream) == [bytes(12)]


def test_older_catalog_ranges_only_move_seen_columns():
    import sqlite3

    db = sqlite3.connect(":memory:")
    try:
        db.executescript(metrics._SCHEMA)
        head = metrics._Head("g", 1, 1, "rl", None)
        registry = metrics._Slots(db, head)
        # Offsets need not decrease across commits. Priority reads
        # and normal backfills can arrive in either order.
        first = {}
        for start, keys in [(900, "abcdefg"), (300, "abdcfgh"), (500, "bcdef"), (0, "xefbgda")]:
            block = metrics._Block(head)
            for offset, row in ((start, keys[:4]), (start + 50, keys[4:])):
                for i, key in enumerate(row):
                    first[key] = min(first.get(key, offset + i), offset + i)
                block.add({"step": offset, **dict.fromkeys(row, 0.1)}, offset)
            block.save(db, registry, start, start + 100, True, cursor=1000 - start)
            assert dict(db.execute("SELECT key, first FROM series")) == first
    finally:
        db.close()


def test_priority_step_history_preserves_cursor_and_producer_order(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 34_000)
    monkeypatch.setattr(metrics, "RECENT_BYTES", 29_000)
    monkeypatch.setattr(metrics, "_PRIORITY_BYTES", 52_000)
    monkeypatch.setattr(metrics, "_SCAN_BYTES", 73)  # split both header forms and measurements
    # Force several pages per pass. Each priority batch is limited to 64
    # series times the number of records it can select.
    monkeypatch.setattr(metrics, "_PAGE_POINTS", 1024)
    path = tmp_path / "metrics.jsonl"
    rows = []
    for i in range(300):
        if i % 25 == 0:
            rows.append({"step": i % 7, "metric/0": -i, "train": 10 - i, "producer": "a"})
        if i % 97 == 0:
            rows.append({"step": i, "metric/0": -i, "producer": "infer"})
        rows.append({"step": None, "time": 10 + i, **{f"metric/{j}": j + i for j in range(90)}})
    path.write_bytes(
        b"".join(_line(r) if i % 2 else _line(r).replace(b'":null,', b'": null,') for i, r in enumerate(rows))
    )
    cache = tmp_path / "cache"
    data = metrics.MetricIndex(path, cache).catalog("rl", 10, None, 0)
    assert data["training_remaining"] > 0
    generation = data["generation"]
    slots = {(k, p): s for s, k, p, _ in data["series"]}
    columns = {}
    position = 0
    advanced = False
    for i in range(100):
        index = metrics.MetricIndex(path, cache)
        while position < data["offset"]:
            selected = [s for (k, p), s in slots.items() if k in {"metric/0", "train", "metric/89"}]
            position = _merge_frames(index.read(generation, position, data["offset"], selected), columns)
        if not data["training_remaining"] and not advanced:
            advanced = True
            assert columns[slots["train", "a"]] == {r["step"]: r["train"] for r in rows if "train" in r}
            assert len(columns[slots["metric/89", "infer"]]) < 300
        if data["complete"]:
            break
        if i in (1, 6):
            rows.append({"step": 1, "train": i + 1, "producer": "a"})
            with path.open("ab") as f:
                f.write(_line(rows[-1]))
        data = index.catalog("rl", 10, generation, position)
        assert data["generation"] == generation
        assert position <= data["offset"] <= path.stat().st_size
        slots.update({(k, p): s for s, k, p, _ in data["series"]})
    assert advanced and data["complete"] and position == path.stat().st_size
    assert columns[slots["metric/0", "infer"]] == {i: i for i in range(300)}
    assert columns[slots["metric/89", "infer"]] == {i: i + 89 for i in range(300)}
    assert columns[slots["train", "a"]][1] == 7
    assert data["order"] == [
        slots["metric/0", "a"],
        slots["train", "a"],
        *[slots[f"metric/{j}", "infer"] for j in range(90)],
    ]


def test_training_preview_uses_first_producer_before_inference_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 5000)
    monkeypatch.setattr(metrics, "RECENT_BYTES", 4096)
    monkeypatch.setattr(metrics, "_PRIORITY_BYTES", 4096)
    timed = _line({"step": None, "time": 1, "rate": 10, "pad": "x" * 500})
    first = _line({"step": 1, "producer": "orchestrator", "shared": 5})
    recent = _line({"step": 2, "producer": "trainer", "shared": 11})
    for prefix in (0, 70):
        # The oldest scan may contain no step at all. Its cursor then does
        # not advance, even though the first step producer is now known.
        path = tmp_path / f"metrics-{prefix}.jsonl"
        path.write_bytes(timed * prefix + first + timed * 130 + recent + timed * 2)
        cache = tmp_path / "cache"
        index = metrics.MetricIndex(path, cache)
        data = index.catalog("rl", 10, None, 0)
        gen, start = data["generation"], data["offset"]
        slots = {(k, p): s for s, k, p, _ in data["series"]}
        assert ("shared", "trainer") in slots and ("shared", "orchestrator") not in slots
        for _ in range(50):
            if not data["training_remaining"]:
                break
            previous = data["offset"]
            data = index.catalog("rl", 10, gen, previous)
            slots.update({(k, p): s for s, k, p, _ in data["series"]})
        assert not data["training_remaining"] and not data["complete"]
        assert (previous == data["offset"]) == (prefix > 0)
        early = slots["shared", "orchestrator"]
        late = slots["shared", "trainer"]
        assert early > late
        assert data["order"].index(early) < data["order"].index(late)
        peer = metrics.MetricIndex(path, cache)
        behind = peer.catalog("rl", 10, gen, start)
        assert behind["order"] == data["order"]
        # A writer can have completed the final priority read in the
        # background. Its observer also needs the updated order.
        observed = peer.catalog("rl", 10, gen, previous)
        assert observed["order"] == data["order"]


def test_metric_slots_survive_rollback_and_external_writer(tmp_path, monkeypatch):
    import sqlite3

    import pytest

    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"".join(_line({"step": i, "a": i, f"k{i}": 1}) for i in range(9)))
    monkeypatch.setattr(metrics, "FIRST_BLOCK", 1)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1)
    readers = [metrics.MetricIndex(path, tmp_path / "cache") for _ in range(2)]
    cat = readers[0].catalog("rl", None, None, 0)
    gen = cat["generation"]
    save = metrics._Block.save

    def interrupted(*args, **kwargs):
        save(*args, **kwargs)
        raise sqlite3.OperationalError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(metrics._Block, "save", interrupted)
        with pytest.raises(sqlite3.OperationalError):
            readers[0].catalog("rl", None, gen, cat["offset"])
    for i in range(8):
        previous = cat["offset"]
        cat = readers[i % 2].catalog("rl", None, gen, previous)
        assert cat["producers"] == ["trainer"]
        stale = readers[1 - i % 2].catalog("rl", None, gen, previous)
        assert stale["offset"] == cat["offset"] and stale["producers"] is None
    final = readers[0].catalog("rl", None, None, 0)
    assert final["complete"] and final["generation"] == gen
    assert [s[:2] for s in final["series"]] == [(0, "a"), *[(i + 1, f"k{i}") for i in range(9)]]
    columns = {}
    _merge_frames(readers[1].read(gen, 0, final["offset"], [0]), columns)
    assert columns[0] == {i: i for i in range(9)}

    def append(reader, previous, **values):
        with path.open("ab") as stream:
            stream.write(_line(values))
        return reader.catalog("rl", None, gen, previous["offset"])

    first = append(readers[0], final, step=9, a=1)
    assert first["series"] == []
    second = append(readers[1], first, step=10, other=2)
    assert second["series"] == [(10, "other", "trainer", 0)]
    # The other writer has introduced a new slot. A lagging reader
    # also needs its name when the next row logs only known keys.
    third = append(readers[0], first, step=11, other=3)
    assert third["series"] == second["series"] and third["producers"] is None
    fourth = append(readers[0], third, step=12, other=4, **{"rollout/window": 8})
    assert fourth["series"] == [(10, "other", "trainer", metrics.WINDOW)]
    assert append(readers[0], fourth, step=13, other=5)["series"] == []


def test_metric_index_waits_for_newlines_and_invalidates_stale_cursors(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'invalid\n{"time":3,"v":-0.5}')
    index = metrics.MetricIndex(path, tmp_path / "cache")
    pending = index.catalog("sft", None, None, 0)
    assert pending["complete"] and pending["series"] == [] and pending["offset"] == 8
    with path.open("ab") as f:
        f.write(b'\n{"step":1,"train/a":2}\n')
    done = index.catalog("sft", None, None, 0)
    assert done["series"] == [(0, "v", "infer", metrics.TIME), (1, "train/a", "trainer", 0)]
    assert done["generation"] == pending["generation"]
    assert done["time_zero"] == 3
    replacement = tmp_path / "new"
    replacement.write_bytes(path.read_bytes().replace(b"train/a", b"train/b"))
    replacement.replace(path)
    new = index.catalog("sft", None, done["generation"], done["offset"])
    assert new["generation"] != done["generation"]
    assert new["series"][1][1] == "train/b"
    assert index.read(done["generation"], 0, done["offset"], [1]) is None
    path.write_bytes(b"")
    empty = index.catalog("sft", None, new["generation"], new["offset"])
    assert empty["series"] == [] and empty["offset"] == 0 and empty["max_step"] is None


def test_histogram_append_preserves_snapshot_and_rebins_after_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setitem(server._run_registry, "hist", tmp_path)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    arrivals = []
    snapshots = []
    for batch in ([121.0, 124.25, 128.75], [120.5, 130.0], [None], [1.7e11], [-53.25]):
        with get_index_path(stream).open("ab") as f:
            for t in batch:
                f.write(_line({"arrival": t}))
        arrivals.extend(t for t in batch if t is not None)
        actual = server.episode_histogram("hist", bars=80)
        snapshots.append((actual, server._histogram(np.array(arrivals), 80)))
    for actual, expected in snapshots:
        assert actual == expected


def test_histogram_bounds_mixed_units_and_preserves_click_ranges():
    ordinary = np.array([120.2, 120.9, 121.0, 123.0])
    assert server._histogram(ordinary, 80) == {
        "bins": [[120, 2], [121, 1], [122, 0], [123, 1]],
        "bin": 1,
        "start": 120,
        "end": 124,
        "total": 4,
    }
    for values in (
        [1.7e9, 1.7e12, 1.7e9 + 2],
        [1.7e18, 1.7e18 + 256],
        [-1e100, 1.7e9, 1e100],
        [-1.7976931348623157e308, 1.7976931348623157e308],
        [0.0, 0.5, 1.2, 250.0],
    ):
        for arrivals in (np.array(values), np.sort(np.tile(values, 2048))):
            for bars in (8, 80, 500):
                data = server._histogram(arrivals, bars)
                assert len(data["bins"]) <= 501
                assert sum(count for _, count in data["bins"]) == data["total"] == arrivals.size
                for start, count in data["bins"]:
                    assert np.isfinite(float(start))
                    assert count == np.count_nonzero(
                        (arrivals >= float(start)) & (arrivals < float(start) + float(data["bin"]))
                    )


def test_bare_preview_matches_nonblank_line_numbers_and_rejects_stale_seeks(tmp_path, monkeypatch):
    import pytest

    from prime_rl.dashboard import series

    path = tmp_path / "traces.jsonl"
    first = _line({"id": "first", "traces": [], "pad": "*" * (256 << 10)})
    last = _line({"id": "last", "traces": [{"id": "t", "nodes": [{"message": {"role": "user", "content": "hi"}}]}]})
    data = b"\n\t\r\n" + first + b"\n \f\v\t\n" + last
    path.write_bytes(data)
    reads = []

    def cached(fd, buffers, offset, flags):
        assert flags == 8
        reads.append(offset)
        buf = buffers[0]
        buf[:] = data[offset : offset + len(buf)]
        return len(buf)

    monkeypatch.setattr(series.os, "RWF_NOWAIT", 8, raising=False)
    monkeypatch.setattr(series.os, "preadv", cached, raising=False)
    monkeypatch.setattr(series, "_MIN_PREVIEW", 1)
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    index = series.summary_index(path, server.STATE_DIR / "summaries-v3")
    opts = {"offset": 0, "limit": 128, "upto": None}
    with monkeypatch.context() as patch:
        patch.setattr(index, "open", lambda *a: pytest.fail("blocked on the full summary"))
        preview = server.list_stream_episodes("bare", preview=True, **opts)
        assert preview["preview"]
        assert [(row["line"], row["id"]) for row in preview["episodes"]] == [(2, "last"), (1, "first")]
        assert reads[:2] == [len(data) - (256 << 10), 0]
        record = server.get_episode("bare", 2, compact=True, paged=True, preview=True)
        timeline = server.get_episode_timeline("bare", 2, compact=True)
    assert server.list_stream_episodes("bare", **opts)["episodes"] == [
        dict(row, step=None) for row in preview["episodes"]
    ]
    replacement = tmp_path / "new"
    replacement.write_bytes(data)
    replacement.replace(path)
    assert index.open_recent(2) is None
    assert server.get_episode("bare", 2, compact=True, paged=True) == record
    assert server.get_episode_timeline("bare", 2, compact=True) == timeline


def test_compact_bare_preview_uses_density_only_to_choose_the_reader(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    path = tmp_path / "traces.jsonl"
    probes = []

    def cached(fd, buffers, offset, flags):
        probes.append(len(buffers[0]))
        with path.open("rb") as f:
            f.seek(offset)
            return f.readinto(buffers[0])

    monkeypatch.setattr(series.os, "RWF_NOWAIT", 8, raising=False)
    monkeypatch.setattr(series.os, "preadv", cached, raising=False)
    data = (_line({"id": "e", "pad": "x" * 400}) + b"\n\t \n") * 6000
    path.write_bytes(data)
    index = series.SummaryIndex(tmp_path / "summary")
    assert [r["line"] for r in index.recent(Source.capture(path), 2)] == [6000, 5999]
    assert probes[0] == 256 << 10 and max(probes) <= 2 << 20

    # A short run, or a long final row spanning the initial probe, should
    # fall through immediately. A second reader must not repeat the probe.
    for content, reads in [
        (data[:1024], []),
        (_line({"pad": "x" * (128 << 10)}) * 20, [256 << 10]),
        (data + _line({"pad": "x" * (300 << 10)}), [256 << 10]),
    ]:
        probes.clear()
        path.write_bytes(content)
        index = series.SummaryIndex(tmp_path / "summary")
        for _ in range(2):
            assert not index.recent(Source.capture(path), 2)
        assert probes == reads


def test_bare_preview_requires_nonblocking_complete_reads(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    path = tmp_path / "traces.jsonl"
    path.write_bytes(b'{"traces":[]}\n{"id":')
    source = Source.capture(path)
    with path.open("rb") as f:
        monkeypatch.delattr(series.os, "RWF_NOWAIT", raising=False)
        assert not series._bare_offsets(f, source)
        monkeypatch.setattr(series.os, "RWF_NOWAIT", 8, raising=False)
        monkeypatch.setattr(series.os, "preadv", lambda *_: 0, raising=False)
        assert not series._bare_offsets(f, source)

        def unavailable(*_):
            raise BlockingIOError()

        monkeypatch.setattr(series.os, "preadv", unavailable)
        assert not series._bare_offsets(f, source)

        def cached(fd, buffers, offset, flags):
            f.seek(offset)
            return f.readinto(buffers[0])

        monkeypatch.setattr(series.os, "preadv", cached)
        assert not series._bare_offsets(f, source)  # unterminated tail


def test_bare_bookmark_uses_newest_complete_match_outside_the_page(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(series.os, "RWF_NOWAIT", 8, raising=False)
    monkeypatch.setattr(series, "_MIN_PREVIEW", 1)
    monkeypatch.setattr(server, "get_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")

    def cached(fd, buffers, offset, flags):
        with path.open("rb") as f:
            f.seek(offset)
            return f.readinto(buffers[0])

    monkeypatch.setattr(series.os, "preadv", cached, raising=False)
    first = _line({"id": "first", "traces": [{"id": "owner"}]})
    newer = b'{"id":"newer","traces":[{"id":"other"},{"id":"ow\\u006eer","nodes":[]}]}\n'
    tail = _line({"id": "tail", "traces": []}) * 140
    path.write_bytes(first + b"\t \n" + newer + tail)
    opts = {"offset": 0, "limit": 128, "upto": None}
    page = server.list_stream_episodes("bare", preview=True, preview_trace="owner", **opts)
    assert page["preview"] and page["episodes"][-1]["line"] > 2
    result = json.loads(server.trace_preview("bare", "owner").body)
    assert result["line"] == 2 and result["episode"]["id"] == "newer"
    assert server.trace_preview("bare", "other") == {}
    index = series.summary_index(path, server.STATE_DIR / "summaries-v3")
    with index.open_recent(2) as f:
        assert f.readline() == newer
    with path.open("ab") as f:
        f.write(first)
    assert server.trace_preview("bare", "owner") == {}
    assert index.open_recent(2) is None

    # A partial, invalid or unexamined later candidate invalidates an earlier hit.
    noisy = _line({"id": "owner", "traces": []}) * 32
    for suffix in (newer[:-1], newer[:-4] + b"\n", newer + noisy):
        path.write_bytes(first + suffix)
        index = series.SummaryIndex(tmp_path / "summary")
        source = Source.capture(path)
        index.recent(source, 128, "owner")
        assert index.linked_line(source, "owner") is None
    long_id = "雪" * 400
    path.write_bytes(_line({"id": "first", "traces": [{"id": long_id}]}))
    source = Source.capture(path)
    index = series.SummaryIndex(tmp_path / "summary")
    assert index.recent(source, 128, long_id)
    assert index.linked_line(source, long_id) is None


def test_bare_summary_mixes_legacy_blocks_with_short_random_access_groups(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    path = tmp_path / "traces.jsonl"
    rows = [_line({"id": f"e{i}", "traces": [{"id": f"t{i}", "metrics": {"μ": i}}]}) for i in range(13)]
    path.write_bytes(b"".join(rows[:6]) + rows[6][:-4])
    index = series.summary_index(path, tmp_path / "summary")
    with index.open(Source.capture(path)) as table:
        # Older caches stored one record group per chart block.
        assert table.state.count == 6
        generation = table.state.generation
    monkeypatch.setattr(series, "_RECORD_ROWS", 2)
    with path.open("ab") as f:
        f.write(rows[6][-4:] + b"".join(rows[7:]))
    with series.SummaryIndex(index.database).open(Source.capture(path)) as table:
        assert table.state.generation == generation
        assert [p for (p,) in table.db.execute("SELECT start FROM records ORDER BY start")] == [0, 6, 8, 10, 12]
        saved = list(table.records(0))
        for i in [6, 7, 12, 1, 5, 11, 4, 10, 0, 9]:
            offset, row = table.at(i)
            assert offset == sum(map(len, rows[:i]))
            assert row["id"] == f"e{i}" and row["metrics"] == {"μ": float(i)}
            assert list(table.records(i)) == saved[i:]
        assert json.loads(table.response(None, 5, "", False, None))["series"]["metrics/μ"] == list(range(5, 13))


def test_summary_legacy_nodes_and_torn_rows_do_not_reread(monkeypatch):
    import io

    from prime_rl.dashboard import series, transcript

    class ForwardOnly(io.BytesIO):
        def seek(self, *args):
            raise AssertionError("summary rewound a row")

        def readline(self, size=-1):
            assert size > 0
            return super().readline(size)

    monkeypatch.setattr(series, "_SUMMARY_LIMIT", 128)
    monkeypatch.setattr(transcript, "_BLOCK", 64)
    prefix = b'{"id":"mixed","traces":[{"nodes":[' + b'{"message":{}},' * 1024
    tail = b'null,["],",{"value":"\\""}],true,{},-1.5,"' + b"x" * 512 + b'"]}]}\n'
    row = prefix + tail
    stream = ForwardOnly(row + b'{"next":true}\n')
    header, end = series._record(stream, 0)
    assert end == stream.tell() == len(row)
    assert len(header) < 128 and series._summary(1, header) == series._summary(1, row)
    for suffix in (b"]}]}", b",null]}]}", b'"torn'):
        invalid = prefix + suffix
        assert series._record(ForwardOnly(invalid), 0) == (b"", len(invalid))
        assert series._record(ForwardOnly(invalid + b"\n{}\n"), 0) == (None, len(invalid) + 1)


def test_summary_retries_torn_utf8_and_skips_damaged_rows(tmp_path, monkeypatch):
    from prime_rl.dashboard import series, transcript
    from prime_rl.dashboard.episodes import Source

    monkeypatch.setattr(series, "_SUMMARY_LIMIT", 128)
    monkeypatch.setattr(transcript, "_BLOCK", 64)
    prefix = b'{"traces":[{"nodes":[{"s":"' + b"x" * 256 + b'"}],"info":{"judge":"'
    # A writer can still replace the unfinished row before committing it.
    path = tmp_path / "episodes.jsonl"
    index = series.summary_index(path, tmp_path / "summary")
    path.write_bytes(prefix + b'\xf0\x9f"}')
    with index.open(Source.capture(path)) as table:
        assert table.state.count == table.state.cursor.position == 0
    with path.open("ab") as stream:
        stream.write(b"}]}\n")
        stream.write(b'{"id":"\\n\xff","traces":[{"nodes":[{"s":"' + b"x" * 256 + b'"}]}]}\n')
        stream.write(b'{"id":"next"}\n')
    with index.open(Source.capture(path)) as table:
        assert table.state.count == 3
        assert table.at(0)[1]["error"] == table.at(1)[1]["error"] == "unparseable"
        assert table.at(2)[1]["id"] == "next"


def test_large_summary_rows_keep_offsets_across_partial_writes_and_sealing(tmp_path, monkeypatch):
    import msgspec

    from prime_rl.dashboard import series, transcript
    from prime_rl.dashboard.episodes import Source
    from prime_rl.monitors.file.traces.chunks import seal

    monkeypatch.setattr(series, "_SUMMARY_LIMIT", 1024)
    monkeypatch.setattr(transcript, "_BLOCK", 512)
    node = {"message": {"content": '},{}],{"nodes":[ 🍐'}, "token_ids": list(range(60))}
    trace = {"id": "t", "nodes": [node] * 40, "metrics": {"score": 2}}
    episode = {
        "id": "first",
        "task": {"nodes": [{"ignored": True}], "text": "p" * 65536},
        "traces": [trace, {**trace, "metrics": {"score": 4}}],
        "extra": "t" * 65536,
    }
    first = msgspec.json.encode(episode).replace(b'"nodes"', b'"n\\u006fdes"') + b"\n"
    bad = first.replace(b'"token_ids":[', b'"token_ids":[,', 1)
    legacy = _line({"id": "legacy", "traces": [{**trace, "nodes": [node] * 10 + [None]}]})
    last = msgspec.json.encode({"id": "last", "traces": [trace]}) + b"\n"
    partial = last[: len(last) // 2]
    prefix = first + bad + legacy
    bare = tmp_path / "traces.jsonl"
    bare.write_bytes(prefix + partial)
    index = series.summary_index(bare, tmp_path / "summary")
    with index.open(Source.capture(bare)) as table:
        assert table.state.cursor.position == len(prefix) and table.state.count == 3
        assert table.at(1)[1]["error"] == "unparseable"
        assert table.at(2)[0] == len(first + bad) and table.at(2)[1]["id"] == "legacy"
        generation = table.state.generation
    with bare.open("ab") as f:
        f.write(last[len(partial) :])
    with index.open(Source.capture(bare)) as table:
        assert table.state.generation == generation and table.at(3)[0] == len(prefix)
        values = json.loads(table.response(None, 0, "", False, None))["series"]
        assert values["metrics/score"] == [3.0, None, 2.0, 2.0]

    stream = tmp_path / "stream"
    stream.mkdir()
    path = stream / "00000.jsonl"
    path.write_bytes(prefix + partial)
    offsets = [0, len(first), len(first + bad), len(prefix)]
    idx = get_index_path(stream)
    idx.write_bytes(b"".join(_line({"line": i, "offset": pos}) for i, pos in enumerate(offsets, 1)))
    with series.summary_index(stream, tmp_path / "plain").open(Source.capture(idx, stream)) as table:
        assert not table.state.ready and table.state.count == 3
    with path.open("ab") as f:
        f.write(last[len(partial) :])
    seal(path)
    for cache in ("plain", "sealed"):
        with series.summary_index(stream, tmp_path / cache).open(Source.capture(idx, stream)) as table:
            assert table.state.ready
            assert json.loads(table.response(None, 0, "", False, None))["series"] == values


def test_bare_page_progress_does_not_discard_plot_metadata_across_appends(tmp_path):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    path = tmp_path / "traces.jsonl"
    index = series.summary_index(path, tmp_path / "cache")

    def row(kind, name, value):
        trace = {"info": {"kind": kind}, "metrics": {name: value}}
        return _line({"env": {"name": "env"}, "traces": [trace]})

    path.write_bytes(row("train", "a", 1) + row("eval", "b", 2) + row("train", "c", 3))
    source = Source.capture(path)
    with index.open(source, budget=0) as table:
        assert not table.state.ready
        generation = table.state.generation
    # Finishing a partial scan, or observing an append, must always use a
    # complete state even if a bare offset lookup triggered the write.
    for _ in range(2):
        with index.open(source, records_only=True) as table:
            assert table.at(2)[1]["metrics"] == {"c": 3.0}
    with path.open("ab") as f:
        f.write(row("eval", "b", 4) + row("train", "a", 1))
    source = Source.capture(path)
    with index.open(source, records_only=True) as table:
        assert table.state.count == 5 and table.state.generation == generation
    with index.open(source) as table:
        train = json.loads(table.response("train", 0, "", False, None))["series"]
        assert train["metrics/a"] == [1, None, 1] and train["metrics/c"] == [None, 3, None]
        assert "metrics/b" not in train
        assert table.state.shapes["env"][0] == {"metrics/a": (2, 1), "metrics/b": None, "metrics/c": (1, 3)}
    data = index.columns(generation, {"metrics/b"}, 0, 5)
    assert json.loads(data)["series"]["metrics/b"] == [None, 2, None, 4, None]


def test_eval_columns_resume_reset_and_keep_sparse_kind_alignment(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    monkeypatch.setattr(series, "_ROWS", 2)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    path = tmp_path / "traces.jsonl"

    def row(i, kind, value):
        trace = {
            "id": f"t{i}",
            "info": {"kind": kind},
            "metrics": value,
            "nodes": [{"message": {"content": "large" * 1500}}],
        }
        if i == 3:
            return _line({"id": "e3", "traces": [trace, {"id": "t4", "metrics": {"x": 3.5, "z": True}}]})
        return _line({"id": f"e{i}", "traces": [trace]})

    tail = row(4, "eval", {"late": 2})
    path.write_bytes(
        row(1, "eval", {"x": 1})
        + b"\n"
        + row(2, "train", {"other": -2})
        + row(3, "eval", {"x": 2.5, "y": 6})
        + tail[:9]
    )
    index = series.summary_index(path, server.STATE_DIR / "summaries-v3")
    after = 0
    generation = None
    for i in range(3):
        with index.open(Source.capture(path), budget=0) as table:
            data = json.loads(table.response(None, after, "v", True, generation))
            assert data["after"] == i and data["count"] == i + 1
            assert data["series"]["line"] == [i + 1]
            generation = data["generation"]
            after = data["count"]
    with path.open("ab") as f:
        f.write(tail[9:])
    with series.SummaryIndex(index.database).open(Source.capture(path)) as table:
        data = json.loads(table.response(None, after, "v2", True, generation))
        assert data["complete"] and data["after"] == 3 and data["series"]["metrics/late"] == [2.0]
        values = json.loads(table.response("eval", 0, "v2", False, None))["series"]
        assert values["line"] == [1, 3, 4]
        assert values["metrics/x"] == [1.0, 3.0, None]
        assert values["metrics/z"] == [None, 1.0, None]
        assert values["metrics/late"] == [None, None, 2.0]
        assert "metrics/other" not in values
        assert json.loads(table.response("eval", 2, "v2", False, None))["series"]["line"] == [4]
    with server.browse_index(tmp_path, path) as table:
        page, count = table.page(Filter(kind="eval"), None, "arrival", False, 0, 10)
        assert count == 3 and [r["line"] for r in page] == [1, 3, 4]
    assert server.read_episode_at(path, 3)["id"] == "e3"
    new = tmp_path / "new"
    new.write_bytes(b"".join(row(i, "eval", {"fresh": i}) for i in range(1, 6)))
    new.replace(path)
    with index.open(Source.capture(path)) as table:
        data = json.loads(table.response(None, 4, "v3", True, generation))
        assert data["generation"] != generation and data["after"] == 0 and data["count"] == 5
        assert data["series"]["metrics/fresh"] == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert "metrics/late" not in data["series"]


def test_eval_overview_omits_only_unused_trace_fields(tmp_path):
    from prime_rl.dashboard.episodes import Source
    from prime_rl.dashboard.series import summary_index

    path = tmp_path / "traces.jsonl"
    record = {
        "env": {"name": "primary"},
        "group": {"id": "shared"},
        "errors": [{"type": "error"}],
        "traces": [{"info": {"advantage": 1.25}, "stop_condition": "error", "metrics": {"score": 0.125}}],
    }
    path.write_bytes(_line(record) * 3)
    with summary_index(path, tmp_path / "cache").open(Source.capture(path)) as table:
        full = json.loads(table.response(None, 0, "", False, None))["series"]
        assert full.pop("advantage") == [1.25] * 3
        assert full.pop("num_errors") == [1] * 3
        assert full.pop("stop_condition") == ["error"] * 3
        assert full["env"] == ["primary"] * 3
        assert full["group"] == ["shared"] * 3
        assert full["metrics/score"] == [0.125] * 3
        for after in range(4):
            page = json.loads(table.response(None, after, "", True, table.state.generation, overview=True))
            assert page["series"] == {k: v[after:] for k, v in full.items()}


def test_wide_eval_selects_only_plotted_fields_and_tracks_outcomes(tmp_path, monkeypatch):
    from prime_rl.dashboard import series
    from prime_rl.dashboard.episodes import Source

    monkeypatch.setattr(series, "_ROWS", 2)
    path = tmp_path / "traces.jsonl"
    index = series.summary_index(path, tmp_path / "cache")
    records = []
    for i in range(9):
        fields = {f"k{j}": float(i + j) for j in range(34)}
        if i % 2:
            fields["odd"] = -1
        ok = i % 3 != 0
        fields["valid"] = ok
        records.append(_line({"env": {"name": "b" if i == 8 else "a"}, "ok": ok, "traces": [{"metrics": fields}]}))
    path.write_bytes(b"".join(records[:6]))
    with index.open(Source.capture(path)) as table:
        initial = json.loads(table.response(None, 0, "", True, None, overview=True))
        generation = initial["generation"]
        assert initial["series"]["line"] == list(range(1, 7))
        assert not any(k.startswith("metrics/") for k in initial["series"])
        ok, err = initial["distributions"]["a"]
        assert ok["metrics/valid"] == [4, 1.0]
        assert err["metrics/valid"] == [2, 0.0]
        assert ok["metrics/k0"] is err["metrics/k0"] is None
        assert ok["metrics/odd"] == [2, -1.0]
    with path.open("ab") as f:
        f.writelines(records[6:])
    with index.open(Source.capture(path)) as table:
        appended = json.loads(table.response(None, 6, "", True, generation, overview=True))
        assert appended["series"]["line"] == [7, 8, 9]
        assert appended["distributions"]["b"][0]["metrics/k33"] == [1, 41.0]
        assert "metrics/odd" not in appended["distributions"]["b"][0]
        expected = json.loads(table.response(None, 0, "", False, None))["series"]
    fields = {"metrics/odd", "metrics/k0", "metrics/k28"}
    for start, end in [(0, 6), (0, 9), (1, 4), (8, 9), (5, 5)]:
        result = json.loads(index.columns(generation, fields, start, end))
        assert result == {"after": start, "count": end, "series": {k: expected[k][start:end] for k in fields}}
    assert index.columns("old", fields, 0, 1) is None
    assert index.columns(generation, fields, 0, 10) is None
    assert index.columns(generation, {"metrics/unknown"}, 0, 2) is None


def test_invalid_cohort_steps_preserve_annotations_and_allow_later_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    producer = get_annotations_dir(tmp_path) / "actor"
    producer.mkdir(parents=True)
    values = [False, True, 1 << 63, -(1 << 63), 1 << 80, -(1 << 80), (1 << 63) - 1]
    get_index_path(stream).write_bytes(
        b"".join(_line({"line": i + 1, "trace_ids": [str(i)], "kind": "train"}) for i in range(len(values)))
    )

    def ship(i, step):
        return _line({"trace_id": str(i), "info": {"effective": True, "ship": {"step": step}}})

    path = get_index_path(producer)
    path.write_bytes(b"".join(ship(i, value) for i, value in enumerate(values)))
    with server.browse_index(tmp_path, stream) as table:
        assert table.steps() == {("train", 0), ("train", 1), ("train", (1 << 63) - 1)}
        for i, value in enumerate(values):
            assert table.annotations(str(i))[0][1]["info"]["ship"]["step"] == value
        assert not table.select(Filter(step=1 << 80), len(values)).size

    with path.open("ab") as f:
        f.write(b"".join(ship(i, -7) for i in range(len(values))))
    with server.browse_index(tmp_path, stream) as table:
        assert table.steps() == {("train", -7)}
        assert len(table.select(Filter(step=-7), len(values))) == len(values)


def test_compact_rollouts_keep_kinds_and_invalidate_on_backfills(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setitem(server._run_registry, "cohorts", tmp_path)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    producer = get_annotations_dir(tmp_path) / "actor"
    producer.mkdir(parents=True)
    steps = [-1, 0, 1, 1, 2]
    kinds = ["train"] * len(steps)

    def index():
        get_index_path(stream).write_bytes(
            b"".join(_line({"line": i + 1, "trace_ids": [str(i)], "kind": kind}) for i, kind in enumerate(kinds))
        )

    def ship(i, step):
        return _line({"trace_id": str(i), "info": {"ship": {"step": step}, "effective": True}})

    def check(previous=None):
        data = json.loads(server.list_rollouts("cohorts", compact=True, etag=previous).body)
        expanded = [
            {"step": start + i, "kinds": values} for start, count, values in data["ranges"] for i in range(count)
        ]
        assert expanded == server.list_rollouts("cohorts")["steps"]
        assert server.list_rollouts("cohorts", compact=True, etag=data["etag"]) == {"unchanged": True}
        return data["etag"], data["ranges"]

    index()
    path = get_index_path(producer)
    path.write_bytes(b"".join(ship(i, step) for i, step in enumerate(steps)))
    version, rows = check()
    assert rows == [[-1, 4, ["train"]]]
    kinds.extend(["eval", "custom"])
    index()
    with path.open("ab") as f:
        f.write(ship(5, 0) + ship(6, 0)[:-1])
    version, rows = check(version)
    assert rows[1] == [0, 1, ["eval", "train"]]
    with path.open("ab") as f:
        f.write(b"\n")
    version, rows = check(version)
    assert rows[1] == [0, 1, ["custom", "eval", "train"]]
    other = tmp_path / "fresh"
    other.write_bytes(b"".join(ship(i, step) for i, step in enumerate([*steps, 1, 1])))
    other.replace(path)
    version, rows = check(version)
    assert rows[1] == [1, 1, ["custom", "eval", "train"]]
    path.write_bytes(b"".join(ship(i, (1 << 53) + i) for i in range(5)))
    _, rows = check(version)
    assert all(count == 1 for _, count, _ in rows)


def test_step_ranges_keep_previous_snapshots_across_appends_and_backfills(tmp_path):
    from prime_rl.dashboard.episodes import EpisodeIndex, Source

    episodes = tmp_path / "episodes"
    updates = tmp_path / "updates"
    episodes.write_bytes(b"".join(_line({"kind": "train", "trace_ids": [str(i)]}) for i in range(5)))
    index = EpisodeIndex(tmp_path / "db")

    def ship(*entries):
        with updates.open("ab") as f:
            for i, step in entries:
                f.write(_line({"trace_id": str(i), "info": {"effective": True, "ship": {"step": step}}}))
        with index.open((Source.capture(episodes), Source.capture(updates))):
            return index.step_ranges()

    original = ship((0, 0), (1, 1))
    extended = ship((2, 2), (3, 3))
    split = ship((1, 0))
    assert ship((4, 1)) == [[0, 4, ["train"]]]
    assert split == [[0, 1, ["train"]], [2, 2, ["train"]]]
    assert extended == [[0, 4, ["train"]]]
    assert original == [[0, 2, ["train"]]]


def test_sparse_step_changes_preserve_shared_cohorts_and_empty_tail(tmp_path, monkeypatch):
    from prime_rl.dashboard import episodes

    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(episodes, "_BATCH", 4)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)

    def row(i, *traces):
        return _line({"line": i, "trace_ids": list(traces), "kind": "eval" if i == 3 else "train"})

    def update(*values):
        with get_index_path(producer).open("ab") as f:
            for trace, step in values:
                f.write(_line({"trace_id": trace, "info": {"effective": True, "ship": {"step": step}}}))
        with server.browse_index(tmp_path, stream) as index:
            return sorted(index.db.execute("SELECT page, kind, step FROM cohorts"))

    get_index_path(stream).write_bytes(row(1, "a", "z") + row(2, "b") + row(3, "c") + row(4, "d") + row(5, "a"))
    assert update(("a", 7), ("b", 7), ("c", 7)) == [(0, 1, 7), (0, 2, 7), (1, 1, 7)]
    assert update(("a", 5), ("z", 4)) == [(0, 1, 4), (0, 1, 7), (0, 2, 7), (1, 1, 5)]
    assert update(("d", 4), ("b", 4)) == [(0, 1, 4), (0, 2, 7), (1, 1, 5)]
    with get_index_path(stream).open("ab") as f:
        f.write(row(6, "e"))
    assert update(("c", 8)) == [(0, 1, 4), (0, 2, 7), (1, 1, 5)]
    with server.browse_index(tmp_path, stream) as index:
        assert index._records([5], include_steps=True)[0]["step"] is None
    assert update(("e", 5), ("a", 3)) == [(0, 1, 3), (0, 1, 4), (0, 2, 7), (1, 1, 3), (1, 1, 5)]


def test_cohorts_survive_late_rows_retries_and_index_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    episodes = get_index_path(stream)
    a = get_annotations_dir(tmp_path) / "actor"
    b = a.with_name("trainer")
    a.mkdir(parents=True)
    b.mkdir()

    def row(line, trace):
        return _line({"line": line, "trace_ids": [trace], "kind": "train", "env": "env", "id": str(line)})

    def ship(trace, step):
        return _line({"trace_id": trace, "info": {"ship": {"step": step}, "effective": True}})

    episodes.write_bytes(row(1, "x") + row(2, "y")[:-3])
    get_index_path(b).write_bytes(ship("y", 10) + ship("x", 4))
    with server.browse_index(tmp_path, stream) as table:
        assert table.steps() == {("train", 4)}
        assert table.latest_step() == 4
        assert table.state.count == 1
        first_tag = server.stream_etag(tmp_path, stream)
    with episodes.open("ab") as f:
        f.write(row(2, "y")[-3:] + row(3, "x"))
    get_index_path(a).write_bytes(ship("x", 2))
    with server.browse_index(tmp_path, stream) as table:
        assert table.steps() == {("train", 2), ("train", 10)}
        assert table.latest_step() == 10
        assert table.page(Filter(step=10), None, "arrival", False, 0, 2)[1] == 1
        assert [u[0] for u in table.annotations("x")] == [a, b]
        assert [r["line"] for r in table.page(Filter(trace="x"), 2, "arrival", False, 0, 3)[0]] == [1]
        assert [r["line"] for r in table.page(Filter(step=2), 3, "arrival", False, 0, 3)[0]] == [1, 3]
        assert [r["line"] for r in table.page(Filter(), 2, "arrival", True, 0, 2)[0]] == [2, 1]
        tag = server.stream_etag(tmp_path, stream)
        assert tag != first_tag
    replacement = tmp_path / "replacement"
    replacement.write_bytes(ship("x", 7))
    replacement.replace(get_index_path(a))
    assert server.stream_etag(tmp_path, stream) != tag
    assert server.effective_steps(tmp_path) == {("train", 4), ("train", 10)}
    get_index_path(b).unlink()
    assert server.effective_steps(tmp_path) == {("train", 7)}
    episodes.write_bytes(row(1, "z"))
    assert not server.effective_steps(tmp_path)
    with server.browse_index(tmp_path, stream) as table:
        assert table.state.count == 1
        assert not len(table.select(Filter(trace="x"), 1))
        assert [s[0] for s in table.annotations("x")] == [a]


def test_oversized_episode_order_reuses_only_valid_pages_and_survives_full_temp_storage(tmp_path, monkeypatch):
    from prime_rl.dashboard import episodes

    monkeypatch.setattr(episodes, "_QUERY_BYTES", 8)
    path = tmp_path / "index"
    annotations = tmp_path / "updates"
    index = episodes.EpisodeIndex(tmp_path / "cache")

    def sources():
        return episodes.Source.capture(path, tmp_path), episodes.Source.capture(annotations, tmp_path)

    def row(i, reward):
        return _line({"line": i, "kind": "train", "trace_ids": [str(i)], "reward": reward})

    def ship(i, step):
        return _line({"trace_id": str(i), "info": {"ship": {"step": step}, "effective": True}})

    def page(query=Filter(), offset=0):
        rows, count = index.page(query, 5, "reward", True, offset, 2)
        return [r["line"] for r in rows], count

    path.write_bytes(b"".join(row(i, i % 2) for i in range(1, 6)))
    annotations.write_bytes(b"".join(ship(i, 7) for i in range(1, 6)))
    with index.open(sources()):
        assert page() == ([1, 3], 5)
        saved = index.page_order
        assert saved and not index.queries
    with path.open("ab") as f:
        f.write(row(6, 2))
    with index.open(sources()):
        assert page(offset=2) == ([5, 2], 5) and index.page_order is saved
        assert page(offset=1 << 70) == ([], 5)
        saved.file.truncate(1)
        assert page() == ([1, 3], 5) and index.page_order is not saved
        assert page(Filter(step=7)) == ([1, 3], 5)
    with annotations.open("ab") as f:
        f.write(ship(3, 1))
    with index.open(sources()):
        assert page(Filter(step=7)) == ([1, 5], 4)

    replacement = tmp_path / "new"
    replacement.write_bytes(b"".join(row(i, i) for i in range(1, 6)))
    replacement.replace(path)
    with index.open(sources()):
        assert page(Filter(step=7)) == ([5, 4], 4)

    def unavailable(**kwargs):
        raise OSError("temp directory full")

    monkeypatch.setattr(episodes.tempfile, "TemporaryFile", unavailable)
    path.write_bytes(b"".join(row(i, i) for i in range(1, 4)))
    with index.open(sources()):
        assert page() == ([3, 2], 3) and index.page_order is None


def test_sparse_episode_filters_keep_pinned_sorts_across_late_annotations_and_appends(tmp_path, monkeypatch):
    from prime_rl.dashboard import episodes

    monkeypatch.setattr(episodes, "_BATCH", 16)
    monkeypatch.setattr(episodes, "_ORDINAL_BATCH", 7)
    monkeypatch.setattr(episodes, "_checksum", lambda _: 1)
    path = tmp_path / "index"
    annotations = tmp_path / "updates"
    index = episodes.EpisodeIndex(tmp_path / "cache")

    def sources():
        return episodes.Source.capture(path, tmp_path), episodes.Source.capture(annotations, tmp_path)

    def row(i):
        return _line(
            {
                "line": i + 1,
                "id": f"e{i}",
                "kind": "train",
                "env": "a",
                "arrival": None if i == 115 else i,
                "ok": True,
                "reward": -i,
                "trace_ids": ["shared" if i in (3, 119, 161) else f"t{i}"],
            }
        )

    def ship(step, trace="shared"):
        return _line({"trace_id": trace, "info": {"ship": {"step": step}, "effective": True}})

    path.write_bytes(b"".join(map(row, range(160))))
    annotations.write_bytes(ship(9) + ship(8, "t115") + ship(8, "t121"))
    query = Filter(trace="shared", kind="train", env="a", ok=True, start=3, end=120)
    with index.open(sources()) as table:
        # A step can start several pages in, with its last match beyond a pinned view.
        window = Filter(step=8, kind="train", env="a", ok=True)
        assert table.select(window, 122).tolist() == [115, 121]
        assert table.select(window._replace(start=0, end=1), 120).tolist() == [115]
        assert table.select(window._replace(end=0), 122).tolist() == []
        assert table.select(window._replace(episode="e121"), 121).tolist() == []
        assert table.select(window._replace(episode="e121"), 122).tolist() == [121]
        assert table.select(Filter(step=9), 160).tolist() == [3, 119]
        assert table.select(query._replace(episode="e3"), 160).tolist() == [3]
        assert table.select(query._replace(step=9, end=119), 160).tolist() == [3]
        pinned = table.select(query, 160, "reward")
        assert pinned.tolist() == [119, 3]
        table.histograms[Filter(), 80] = {"all": True}
        table.histograms[Filter(step=9), 80] = {"old": True}
    with annotations.open("ab") as f:
        f.write(ship(2))
    with index.open(sources()) as table:
        assert table.select(query, 160, "reward") is pinned
        assert list(table.histograms) == [(Filter(), 80)]
        assert not len(table.select(Filter(step=9), 160))
        assert table.select(query._replace(step=2), 160).tolist() == [3, 119]
        assert [r["step"] for r in table.page(query, 160, "reward", False, 0, 2)[0]] == [2, 2]
    with path.open("ab") as f:
        f.write(row(160) + row(161))
    with index.open(sources()) as table:
        assert table.select(query, 160, "reward") is pinned
        assert not table.histograms
        assert table.select(query._replace(end=None), 162, "reward").tolist() == [161, 119, 3]
    replacement = tmp_path / "new"
    replacement.write_bytes(row(0) * 160)
    replacement.replace(path)
    with index.open(sources()) as table:
        assert not len(table.select(query, 160, "reward"))


def test_sorted_prefix_stays_stable_after_appends(tmp_path, monkeypatch):
    from prime_rl.dashboard import episodes

    monkeypatch.setattr(episodes, "_BATCH", 8)
    monkeypatch.setattr(episodes, "_PREFIX_ROWS", 7)
    path = tmp_path / "index"
    index = episodes.EpisodeIndex(tmp_path / "cache")
    rows = []
    pages = {}
    for stop in (34, 38, 43):
        before = len(rows)
        with path.open("ab") as f:
            for i in range(len(rows), stop):
                group = ["a", "a\0", None, "😇"][i % 4] if i < 37 else "new-long-group"
                row = {"line": i + 1, "reward": None if i % 9 == 0 else i % 3, "ok": i % 5 != 0, "group": group}
                rows.append(row)
                f.write(_line(row))
        with index.open((episodes.Source.capture(path),)):
            for sort in ("reward", "group", "arrival"):
                for desc in (False, True):
                    if before:
                        assert index.page(Filter(ok=True), before, sort, desc, 1, 6) == pages[sort, desc]
                        assert not index.queries
                    expected = [r for r in rows if r["ok"]]
                    if sort == "arrival":
                        if desc:
                            expected.reverse()
                    else:
                        expected.sort(key=lambda r: (r[sort] is None, r[sort]), reverse=desc)
                    page, count = index.page(Filter(ok=True), None, sort, desc, 1, 6)
                    assert count == len(expected)
                    assert page == [dict(row, step=None) for row in expected[1:7]]
                    pages[sort, desc] = page, count


def test_descending_episode_sort_keeps_nan_and_signed_zero_ties_in_arrival_order(tmp_path, monkeypatch):
    from prime_rl.dashboard import episodes

    index = episodes.EpisodeIndex(tmp_path / "cache")
    values = np.array([-0.0, np.nan, np.inf, 1.0, 0.0, -np.inf, 1.0, np.nan, np.inf])
    values.flags.writeable = False
    monkeypatch.setattr(index, "_column", lambda name, n, ids: values)
    assert index.select(Filter(), len(values), "reward", True).tolist() == [1, 7, 2, 8, 3, 6, 0, 4, 5]
    assert index.select(Filter(), len(values), "reward", False).tolist() == [5, 0, 4, 3, 6, 2, 8, 1, 7]


def test_episode_pages_match_stable_sort_after_restart_and_hash_collisions(tmp_path, monkeypatch):
    # Cross page, spill and key-width boundaries with a small fixture. Force
    # collisions in both the candidate filter and the trace partition.
    from prime_rl.dashboard import episodes

    monkeypatch.setattr(episodes, "_BATCH", 4)
    monkeypatch.setattr(episodes, "_PENDING", 5)
    monkeypatch.setattr(episodes, "_checksum", lambda _: 0)
    groups = ["", "A", "a\0", "a", None, "a", "😇", "a\0\0", "a\0a", "μ", None]
    path = tmp_path / "index"
    cache = tmp_path / "cache"
    path.touch()
    rows = []
    # Enough different trace ids for a full link insert plus a partial one.
    for batch in (groups * 6, ["x" * 500, "a\0", "A"]):
        with path.open("ab") as f:
            for group in batch:
                line = len(rows) + 1
                row = {
                    "line": line,
                    "id": f"e{line}",
                    "trace_ids": [f"t{line}"],
                    "group": group,
                    "reward": line % 3 if line % 4 else None,
                }
                rows.append(row)
                f.write(_line(row))
        source = (episodes.Source.capture(path, tmp_path),)
        index = episodes.episode_index(tmp_path, cache)
        with index.open(source):
            assert index.state.count == len(rows)
        # Opening the database in a fresh reader must restore persisted state.
        with episodes.EpisodeIndex(index.database).open(source) as reader:
            for field in ("group", "reward"):
                for desc in (False, True):
                    for upto in (0, 4, 7, len(rows)):
                        ref = sorted(rows[:upto], key=lambda r: (r[field] is None, r[field]), reverse=desc)
                        page, total = reader.page(Filter(), upto, field, desc, 1, 7)
                        assert total == len(ref)
                        assert page == [dict(row, step=None) for row in ref[1:8]]
            for q in [Filter(episode="e6"), Filter(trace="t6"), Filter(episode="e6", trace="t6")]:
                assert reader.page(q, None, "group", True, 0, 1) == ([dict(rows[5], step=None)], 1)
            assert reader.page(Filter(episode="e1", trace="t2"), None, "group", False, 0, 1) == ([], 0)


def test_live_table_and_viewer_follow_the_reference_fold(tmp_path):
    pending = get_pending_dir(tmp_path)
    pending.mkdir(parents=True)
    identity = {"id": "e", "started": 20.0, "env": "a", "kind": "train"}
    (pending / "e.json").write_bytes(_line(identity))
    (pending / "f.json").write_bytes(_line({"id": "f", "started": 10.0}))
    live = get_live_dir(tmp_path) / "t.jsonl"
    table = LiveTable(tmp_path)
    view = LiveTranscript()
    compact_view = LiveTranscript()

    def check():
        result = table.read(None, progressive=False)
        expected = live_rows(tmp_path)
        rows = result["rows"]
        for row in [*rows, *expected]:
            row.pop("elapsed")
        assert rows == expected
        assert table.read(result["etag"], progressive=False) == {"unchanged": True}
        if live.exists():
            reference = read_live(live)
            assert view.read(live, live.stat(), False) == reference
            actual = compact_view.read(live, live.stat(), True)
            if reference is None:
                assert actual is None
                return
            assembly = EpisodeAssembly()
            for raw in live.read_bytes().splitlines(keepends=True):
                if raw.endswith(b"\n"):
                    assembly.apply(decode_live_change(raw))
            assert actual == (reference[0], assembly.traces["t"])

    check()
    header = _line(
        {
            "trace": "t",
            "open": {"id": "t", "task": {"data": {"idx": 1}}},
            "dispatch": identity,
            "set": {"num_turns": 0, "timing": {"boot": {"start": 1}}, "agent": {"name": "bot"}},
        }
    )
    delta = _line(
        {
            "trace": "t",
            "nodes": [
                {
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "one  two\n你好"}]},
                    "token_ids": [12, 23],
                    "mask": [True, False],
                },
                {"message": {"role": "tool", "content": "result"}},
            ],
            "set": {"num_turns": 1, "timing": {"agent": {"start": 2}}, "usage": {"cost": 1.0}},
            "pending": [{"role": "user", "content": "next"}],
        }
    )
    live.write_bytes(header + delta[:-4])
    check()
    with live.open("ab") as f:
        f.write(delta[-4:])
    check()
    compact = LiveTranscript().read(live, live.stat(), True)[1]
    assert compact["nodes"][0]["token_count"] == 2
    assert "token_ids" not in compact["nodes"][0]
    for update in (
        {"links": {"0": [{"node": 1}]}, "calls": [{"node": 1}], "set": {"errors": [{"type": "x"}]}, "pending": []},
        {"nodes": [{"message": {"role": "assistant", "content": " "}}]},
        {"request_rewrites": [{"id": 1}], "response_rewrites": [{"id": 2}]},
        {"set": {"errors": [], "timing": {"scoring": {"start": 3, "end": 4}}, "stop_condition": "done"}},
        {"discard": True},
        {"open": {"id": "t"}, "dispatch": identity},
    ):
        with live.open("ab") as f:
            f.write(_line({"trace": "t", **update}))
        check()
    live.write_bytes(header)
    check()
    replacement = tmp_path / "new"
    replacement.write_bytes(header.replace(b'"bot"', b'"new"') + delta)
    replacement.replace(live)
    check()
    live.unlink()
    check()


def test_live_deltas_are_resumable_by_independent_clients(tmp_path, monkeypatch):
    pending = get_pending_dir(tmp_path)
    pending.mkdir(parents=True)
    paths = [pending.parent / f"t{idx}.jsonl" for idx in range(3)]
    dispatch = [{"id": f"e{idx}", "started": 20 + idx} for idx in range(3)]
    headers = [
        _line({"trace": f"t{idx}", "open": {"id": f"t{idx}"}, "dispatch": identity})
        for idx, identity in enumerate(dispatch)
    ]
    for idx, path in enumerate(paths[:2]):
        path.write_bytes(headers[idx])
    (pending / "e0.json").write_bytes(_line(dispatch[0]))
    (pending / "e2.json").write_bytes(_line(dispatch[2]))
    table = LiveTable(tmp_path)
    slow, fast = {}, {}

    def update(client, *, progressive=False):
        result = table.read(client.get("etag"), progressive=progressive, cursor=client.get("cursor", ""))
        if result.get("unchanged"):
            return result
        slots = client.setdefault("slots", {})
        slots.update(zip(result["slots"], result["rows"], strict=True))
        if "order" in result:
            slots = client["slots"] = {key: slots[key] for key in result["order"]}
        client.update(cursor=result["cursor"], etag=result.get("etag"))
        if not result.get("partial"):
            expected = live_rows(tmp_path)
            for row in [*slots.values(), *expected]:
                row.pop("elapsed", None)
            assert list(slots.values()) == expected
        return result

    assert len(update(slow)["rows"]) == 3
    assert len(update(fast)["rows"]) == 3
    assert update(fast) == {"unchanged": True}
    for turns in range(3):
        with paths[1].open("ab") as stream:
            stream.write(_line({"trace": "t1", "set": {"num_turns": turns}}))
        data = update(fast)
        assert "order" not in data and len(data["rows"]) == 1
    paths[0].unlink()  # an old pending row becomes visible again
    paths[2].write_bytes(headers[2])
    assert len(update(fast)["rows"]) == 2
    assert len(update(slow)["rows"]) == 3
    assert "slots" not in table.read(None, progressive=False)
    table = LiveTable(tmp_path)
    # Stale cursors from another server reset the entire snapshot. Force one
    # file per response and have another client finish the scan in between.
    clock = iter(range(100))
    monkeypatch.setattr("prime_rl.dashboard.live.time.monotonic", lambda: next(clock))
    slow.pop("etag")
    assert update(slow, progressive=True)["partial"]
    fast.pop("etag")
    assert len(update(fast)["rows"]) == 3
    update(slow)
    slow.update(cursor=table.epoch + "9999999", etag=None)
    assert len(update(slow)["rows"]) == 3
    paths[1].unlink()
    paths[2].unlink()
    for path in pending.iterdir():
        path.unlink()
    assert update(fast)["order"] == []
    assert update(slow)["order"] == []


def test_large_live_file_yields_without_publishing_partial_updates(tmp_path, monkeypatch):
    from prime_rl.dashboard import live

    path = get_live_dir(tmp_path) / "t.jsonl"
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(live, "_FOLD_SLICE", 32)
    table = LiveTable(tmp_path)
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "set": {"num_turns": 1}}))
    first = table.read(None, progressive=False)
    with path.open("ab") as stream:
        for turns in range(2, 13):
            stream.write(_line({"trace": "t", "set": {"num_turns": turns}}))

    clock = iter(range(100))
    monkeypatch.setattr(live.time, "monotonic", lambda: next(clock))
    result = table.read(first["etag"], progressive=True)
    assert result["partial"] and result["rows"][0]["turns"] == 1
    while result.get("partial"):
        result = table.read(None, progressive=True)
        assert result["rows"][0]["turns"] in (1, 12)
    assert result["rows"][0]["turns"] == 12

    with path.open("ab") as stream:
        stream.write(_line({"trace": "t", "links": {"2": []}}))
    assert not table.read(None, progressive=False)["rows"]
    assert path.name in table.rejected
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}}))
    assert table.read(None, progressive=False)["rows"][0]["trace"] == "t"


def test_live_pending_and_stream_share_stem(tmp_path):
    pending = get_pending_dir(tmp_path)
    pending.mkdir(parents=True)
    # The same basename can be used by pending and active files. Equal
    # starts preserve pending directory order followed by sorted trace names.
    live = get_live_dir(tmp_path)
    (pending / "same.json").write_bytes(_line({"id": "pending", "started": 4}))
    for name in ("same", "a", "z"):
        dispatch = {"id": f"active-{name}", "started": 4}
        (live / f"{name}.jsonl").write_bytes(_line({"trace": name, "open": {"id": name}, "dispatch": dispatch}))
    table = LiveTable(tmp_path)
    initial = table.read(None, progressive=False, cursor="")
    assert [row["id"] for row in initial["rows"]] == ["pending", "active-a", "active-same", "active-z"]
    (live / "same.jsonl").unlink()
    second = table.read(initial["etag"], progressive=False, cursor=initial["cursor"])
    assert second["rows"] == []
    assert second["order"] == [initial["slots"][i] for i in (0, 1, 3)]
    assert table.read(second["etag"], progressive=False) == {"unchanged": True}


def test_equal_pending_starts_keep_directory_order(tmp_path):
    pending = get_pending_dir(tmp_path)
    pending.mkdir(parents=True)
    for name in "ab":
        (pending / f"{name}.json").write_bytes(_line({"id": name, "started": 42.0}))
    table = LiveTable(tmp_path)
    table.read(None, progressive=False)
    # Simulate an old insertion order that differs from the current one.
    table.pending = dict(reversed(table.pending.items()))
    rows = table.read(None, progressive=False)["rows"]
    assert [r["id"] for r in rows] == [r["id"] for r in live_rows(tmp_path)]


def test_live_initial_page_retains_late_links_on_deferred_nodes(tmp_path, monkeypatch):
    import msgspec

    from prime_rl.dashboard import live

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 512)
    monkeypatch.setattr(live, "_RECENT_NODES", 2)
    path = tmp_path / "live"
    node = {"message": {"role": "assistant", "content": "hello 🗺" * 20}}
    first = {"trace": "t", "open": {"id": "t"}, "nodes": [node] * 12}
    delta = {"trace": "t", "nodes": [node] * 8, "links": {"0": [{"node": 7}], "-1": [{"node": 8}]}}
    links = {"trace": "t", "links": {"0": [{"node": 9}], "3": [{"node": 4}]}}
    path.write_bytes(_line(first) + _line(delta) + _line(links))
    viewer = live.LiveViewer()
    raw, packed = viewer.open_page(path, path.stat(), "v", zstd=False)
    expected = live.LiveViewer().read(path, path.stat(), "v", None, paged=True)
    assert not packed and raw == msgspec.json.encode(expected)
    nodes = expected["traces"][0]["nodes"]
    assert nodes[0]["semantic_parents"] == [{"node": 7}, {"node": 9}]
    assert nodes[11]["semantic_parents"] == [{"node": 8}]
    assert all(n["deferred"] for n in nodes[:-2])
    assert viewer.messages(path, "v", [0, 11]) == {0: node["message"], 11: node["message"]}


def test_live_viewer_shares_initial_response_until_append_or_eviction(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import pyzstd

    from prime_rl.dashboard import live

    monkeypatch.setitem(server._run_registry, "streaming", tmp_path)
    path = server.live_path(tmp_path, "t")
    path.parent.mkdir(parents=True)
    message = {"role": "assistant", "content": "a" * 320}
    row = _line({"trace": "t", "nodes": [{"message": message}]})
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}}) + row * 900)
    viewer = live.live_viewer(path)
    reads = []
    read = viewer.read

    def counted(*args, **kwargs):
        reads.append(args[3])
        return read(*args, **kwargs)

    def fetch(codec=b"identity", etag=None):
        request = server.Request({"type": "http", "headers": [(b"accept-encoding", codec)]})
        doc = server.live_trace("streaming", "t", etag=etag, compact=True, updates=True, paged=True, request=request)
        if codec == b"zstd":
            assert doc.headers["content-encoding"] == "zstd" and doc.headers["vary"] == "Accept-Encoding"
            return pyzstd.decompress(doc.body)
        assert "content-encoding" not in doc.headers
        return doc.body

    monkeypatch.setattr(viewer, "read", counted)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first, second, third = pool.map(fetch, (b"zstd", b"gzip, zstd;q=0", b"identity, zstd;q=0.5"))
    version = json.loads(first)["etag"]
    expected = live.LiveViewer().read(path, path.stat(), version, None, paged=True)
    assert first == second == third == msgspec.json.encode(expected)
    assert len(viewer.initial[1]) <= 256 << 10 and reads == [None]
    viewer.bodies.clear()
    assert fetch() == first and reads == [None, None]

    with path.open("ab") as f:
        f.write(row[:-1])
    assert json.loads(fetch(etag=version))["changes"] == []
    partial = json.loads(fetch())
    assert partial["etag"] != version and len(partial["traces"][0]["nodes"]) == 900
    with path.open("ab") as f:
        f.write(b"\n")
    current = json.loads(fetch())
    assert len(current["traces"][0]["nodes"]) == 901
    # Another tab can replace this version's cursor with an older body tag.
    assert json.loads(fetch(etag=version))["changes"] == [decode_live_change(row)]
    assert json.loads(fetch()) == current and reads[-1] is None

    stat = path.stat()
    replacement = tmp_path / "fresh"
    replacement.write_bytes(path.read_bytes().replace(b"a" * 320, b"b" * 320))
    replacement.replace(path)
    assert viewer.open_page(path, stat, current["etag"], zstd=False) is None
    assert json.loads(fetch())["traces"][0]["nodes"][0]["message"]["content"] == "b" * 320


def test_live_viewer_reuses_small_manifest_for_a_wide_message(tmp_path, monkeypatch):
    import pytest

    from prime_rl.dashboard.live import LiveViewer

    path = tmp_path / "t.jsonl"
    message = {"role": "assistant", "content": "a" * (3 << 20)}
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "nodes": [{"message": message}]}))
    viewer = LiveViewer()
    first = viewer.open_page(path, path.stat(), "v", zstd=False)
    assert not first[1] and len(first[0]) < 64 << 10
    with monkeypatch.context() as patch:
        patch.setattr(viewer, "read", lambda *args, **kwargs: pytest.fail("read the entire transcript again"))
        assert viewer.open_page(path, path.stat(), "v", zstd=True) == first
    assert viewer.messages(path, "v", [0]) == {0: message}


def test_live_viewer_does_not_retain_large_unique_payload(tmp_path):
    import random

    from prime_rl.dashboard.live import LiveViewer

    path = tmp_path / "t.jsonl"
    message = {"role": "assistant", "content": random.Random(7).randbytes(320 << 10).hex()}
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "nodes": [{"message": message}]}))
    viewer = LiveViewer()
    data, packed = viewer.open_page(path, path.stat(), "v", zstd=False)
    assert not packed and viewer.initial is None
    assert json.loads(data)["traces"][0]["nodes"][0]["message"] == message


def test_live_viewer_updates_follow_snapshot_and_retry(tmp_path):
    from prime_rl.dashboard.live import LiveViewer, view_snapshot

    viewer = LiveViewer()
    path = tmp_path / "t.jsonl"
    dispatch = {"id": "episode", "env": "a"}
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "dispatch": dispatch}))
    assembly = EpisodeAssembly()
    previous = None
    version = 0

    def poll():
        nonlocal previous, version
        version += 1
        stat = path.stat()
        data = viewer.read(path, stat, str(version), previous)
        snapshot = LiveTranscript().read(path, stat, True)
        if snapshot is None:
            assert data is None
            return
        reference = view_snapshot(*snapshot, str(version))
        if "changes" in data:
            for change in data["changes"]:
                assembly.apply(change)
            assert assembly.traces["t"] == reference["traces"][0]
            assert data["stage"] == reference["live"]["stage"]
        else:
            assert data == reference
            assembly.traces["t"] = data["traces"][0]
        previous = data["etag"]
        return data

    assert "changes" not in poll()
    stream = _line(
        {
            "trace": "t",
            "nodes": [{"message": {"role": "assistant", "content": "ok"}}],
            "set": {"timing": {"agent": {"start": 100}}},
        }
    )
    with path.open("ab") as f:
        f.write(stream[:-4])
    assert poll()["changes"] == []
    with path.open("ab") as f:
        f.write(stream[-4:])
        f.write(_line({"trace": "t", "links": {"0": [{"node": 1}]}, "set": {"errors": ["x"]}, "pending": [{}]}))
    assert poll()["stage"] == "error"
    assert len(viewer.read(path, path.stat(), "3", "1")["changes"]) == 2
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "set": {"errors": []}, "pending": []}))
    assert poll()["stage"] == "running"
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "open": {"id": "t"}, "dispatch": dispatch}))
    assert "changes" not in poll()
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "links": {"0": []}}))
    assert poll() is None
    replacement = tmp_path / "replacement"
    replacement.write_bytes(_line({"trace": "t", "open": {"id": "t"}}))
    replacement.replace(path)
    assert "changes" not in poll()


def test_live_message_offsets_cover_batches_appends_and_stale_tabs(tmp_path, monkeypatch):
    from prime_rl.dashboard import live

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 1024)
    monkeypatch.setattr(live, "_RECENT_NODES", 3)
    path = tmp_path / "t.jsonl"
    viewer = live.LiveViewer()

    def append(start, count):
        nodes = [
            {"message": {"role": "assistant", "content": str(i) + "z" * 230, "tool_calls": [{"id": str(i)}]}}
            for i in range(start, start + count)
        ]
        with path.open("ab") as f:
            f.write(_line({"trace": "t", "nodes": nodes}))

    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}}))
    append(0, 2)
    first = viewer.read(path, path.stat(), "a", None, paged=True)
    assert "bodyTag" not in first
    append(2, 6)
    update = viewer.read(path, path.stat(), "b", "a", paged=True)
    assert update["bodyTag"] == "a" and update["deferUntil"] == 5
    append(8, 8)
    late = viewer.read(path, path.stat(), "c", "a", paged=True)
    assert len(late["changes"]) == 2 and late["deferUntil"] == 13
    other = viewer.read(path, path.stat(), "c", "b", paged=True)
    assert len(other["changes"]) == 1 and other["deferUntil"] == 13
    current = viewer.read(path, path.stat(), "d", None, paged=True)
    nodes = current["traces"][0]["nodes"]
    assert nodes[0]["message"] == {"role": "assistant", "tool_calls": [{"id": "0"}]}
    assert nodes[12]["deferred"] and "deferred" not in nodes[13]
    assert len(viewer.bodies["a"][1].locations) == len(nodes) == 16
    assert not viewer.bodies["a"][1].recent
    all_indices = list(reversed(range(len(nodes))))
    for tag in ("a", "d"):
        bodies = viewer.messages(path, tag, all_indices)
        assert [bodies[i]["content"] for i in all_indices] == [str(i) + "z" * 230 for i in all_indices]
    assert viewer.messages(path, "d", [-1]) is None
    assert viewer.messages(path, "expired", [0]) is None

    # Even one recent result can exceed the byte budget. The next append
    # must not resurrect it, including for a tab that missed the first poll.
    large = {"role": "assistant", "content": "🧪" * 420}
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "nodes": [{"message": large}]}))
    burst = viewer.read(path, path.stat(), "e", "d", paged=True)
    assert burst["deferUntil"] == 17 and burst["changes"][0]["nodes"][0]["deferred"]
    append(17, 1)
    for previous in ("e", "d", None):
        tail = viewer.read(path, path.stat(), "f", previous, paged=True)
        assert tail["deferUntil"] == 17
        assert viewer.messages(path, tail["bodyTag"], [16]) == {16: large}

    replacement = tmp_path / "new"
    replacement.write_bytes(path.read_bytes() + b"\n")
    replacement.replace(path)
    assert viewer.messages(path, "a", [0]) is None


def test_live_batched_message_reads_validate_selected_slices_and_bound_index(tmp_path, monkeypatch):
    import msgspec
    import pytest

    from prime_rl.dashboard import live

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 1024)
    monkeypatch.setattr(live, "_BURST_INDEX_BYTES", 1024)
    monkeypatch.setitem(server._run_registry, "batched", tmp_path)
    path = server.live_path(tmp_path, "t")
    path.parent.mkdir(parents=True)
    messages = [{"role": "assistant", "content": f"node {i} 🚀" + "z" * 2048} for i in range(32)]
    nodes = [{"message": m} for m in messages]
    # The first node occurs in metadata too. Whitespace separates neighbors.
    first = _line({"trace": "t", "open": {"id": "t", "extra": nodes[0]}, "nodes": nodes[:8]})
    path.write_bytes(first)
    viewer = live.live_viewer(path)
    assert viewer.read(path, path.stat(), "a", None, paged=True)["bodyTag"] == "a"
    with path.open("ab") as f:
        for i in range(8, 32, 8):
            f.write(_line({"trace": "t", "nodes": nodes[i : i + 8]}))
    update = viewer.read(path, path.stat(), "b", "a", paged=True)
    assert len(update["changes"]) == 3
    index = viewer.bodies["a"][1]
    assert index.batches[0][0] == first.rfind(json.dumps(nodes[0]).encode())
    assert len(index.batches) == 2 and index.batch_budget >= 0
    with monkeypatch.context() as patch:
        patch.setattr(live, "_committed", lambda *_: pytest.fail("reread a whole indexed row"))
        response = server.live_messages("batched", "t", "a", [10, 0, 10])
        assert response.body == msgspec.json.encode({0: messages[0], 10: messages[10]})
    assert viewer.messages(path, "a", [2, 19, 31]) == {i: messages[i] for i in (2, 19, 31)}

    # Simulate a rewrite that preserves both append checkpoints.
    with path.open("r+b") as f:
        f.seek(first.index(b"node 4"))
        f.write(b"edit 4")
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "pending": []}))
    with pytest.raises(server.HTTPException) as stale:
        server.live_messages("batched", "t", "a", [4])
    assert stale.value.status_code == 409


def test_live_single_message_reads_skip_token_vectors_and_validate_the_key(tmp_path, monkeypatch):
    import msgspec
    import pytest

    from prime_rl.dashboard import live, transcript

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 1024)
    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 1024)
    path = tmp_path / "live.jsonl"
    viewer = live.LiveViewer()
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "pad": " " * (live.PREFIX_BYTES + 10)}))
    viewer.read(path, path.stat(), "a", None, paged=True)
    messages = [{"role": "user", "content": "small"}, {"role": "assistant", "content": "🚀" + "x" * 8192}]
    with path.open("ab") as file:
        for message in messages:
            node = {"message": message, "token_ids": list(range(600))}
            file.write(msgspec.json.encode({"trace": "t", "nodes": [node]}) + b"\n")
    assert viewer.read(path, path.stat(), "b", "a", paged=True)["bodyTag"] == "a"
    index = viewer.bodies["a"][1]
    for i, offset in enumerate(index.locations):
        assert index.batches[offset][1] == len(msgspec.json.encode(messages[i]))
    expected = dict(enumerate(messages))
    assert viewer.messages(path, "a", [0, 1]) == expected
    with monkeypatch.context() as patch:
        patch.setattr(live, "_committed", lambda *_: pytest.fail("should skip training arrays"))
        assert viewer.message_page(path, "a", [1, 0]) == msgspec.json.encode(expected)

    # Preserve the body bytes, header and suffix. A different field name
    # at the same offset must not authorize the old body.
    with path.open("r+b") as file:
        file.seek(index.locations[1] + index.batches[index.locations[1]][0] - len(b'message":'))
        file.write(b"another")
        file.seek(0, 2)
        file.write(b"\n")
    assert viewer.message_page(path, "a", [1]) is None


def test_live_wide_content_borrows_text_without_losing_inline_fields(tmp_path, monkeypatch):
    import msgspec
    import pytest

    from prime_rl.dashboard import live, transcript

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 4096)
    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 4096)
    monkeypatch.setattr(transcript, "_WIRE_FIELD", 256)
    path = tmp_path / "t.jsonl"
    long = {"role": "assistant", "content": "x" * 7000 + "🎈"}
    inline = {"role": "assistant", "content": "a" * 800, "note": "b" * 150}
    media = {"content": [{"type": "image_url", "image_url": "c" * 5000}], "reasoning": "q" * 350}
    for message in (long, inline, media):
        raw = msgspec.json.encode({"trace": "t", "open": {"id": "t"}, "nodes": [{"message": message}]})
        if message is inline:
            raw = raw.replace(b"a" * 800, b"\\u0061" * 800)
        path.write_bytes(raw + b"\n")
        viewer = live.LiveViewer()
        expected = live.LiveViewer().read(path, path.stat(), "v", None, paged=True)
        with monkeypatch.context() as patch:
            if message is long:
                patch.setattr(transcript, "_decode_node", lambda _: pytest.fail("copied text"))
            first, packed = viewer.open_page(path, path.stat(), "v", zstd=False)
        assert not packed and first == msgspec.json.encode(expected)


def test_live_wide_message_previews_and_canonical_bytes(tmp_path, monkeypatch):
    import msgspec

    from prime_rl.dashboard import live, transcript

    monkeypatch.setattr(live, "_BODY_THRESHOLD", 4096)
    monkeypatch.setattr(transcript, "INLINE_MESSAGE_BYTES", 4096)
    monkeypatch.setitem(server._run_registry, "wide-live", tmp_path)
    path = server.live_path(tmp_path, "t")
    path.parent.mkdir(parents=True)
    # Whitespace crosses the chunk boundary. The normalized preview ends
    # with the first space, even though its following word is out of view.
    content = "x" * 159 + " \n" * (64 << 10) + "distant 🚀"
    first = {"role": "assistant", "content": content}
    path.write_bytes(_line({"trace": "t", "open": {"id": "t"}, "nodes": [{"message": first}]}))
    summary = live._Summary()
    summary.read(path, path.stat())
    assert summary.last == "x" * 159 + " "
    viewer = live.live_viewer(path)
    snapshot = viewer.read(path, path.stat(), "a", None, paged=True)
    assert snapshot["traces"][0]["nodes"][0]["messageBytes"] == len(content)

    reasoning = {"role": "assistant", "reasoning_content": content}
    tool = {"role": "assistant", "tool_calls": [{"id": "k", "function": {"arguments": content}}]}
    with path.open("ab") as f:
        f.write(_line({"trace": "t", "nodes": [{"message": reasoning}, {"message": tool}]}))
    update = viewer.read(path, path.stat(), "b", "a", paged=True)
    nodes = update["changes"][0]["nodes"]
    assert [n["messageBytes"] for n in nodes] == [len(msgspec.json.encode(m)) for m in (reasoning, tool)]
    assert nodes[1]["message"]["tool_calls"] == [{"id": "k"}]
    assert viewer.messages(path, "a", [0, 1, 2]) == {0: first, 1: reasoning, 2: tool}
    response = server.live_messages("wide-live", "t", "a", [2, 0, 2])
    assert response.body == msgspec.json.encode({0: first, 2: tool})


def test_live_page_spool_streams_and_falls_back_to_smaller_batches(tmp_path, monkeypatch):
    import asyncio
    import tempfile
    from types import SimpleNamespace

    import msgspec
    import pytest

    from prime_rl.dashboard import live

    monkeypatch.setattr(live, "_PAGE_LIMIT", 512 << 10)
    monkeypatch.setattr(live, "_MEMORY_PAGE_LIMIT", 512 << 10)
    monkeypatch.setitem(server._run_registry, "spool", tmp_path)
    path = server.live_path(tmp_path, "t")
    path.parent.mkdir(parents=True)
    text = "x" * 131070 + "🌈\n" + "y" * (400 << 10) + '\\"'
    messages = [{"role": "assistant", "content": text + str(i)} for i in range(4)]
    nodes = [{"message": message} for message in messages]
    path.write_bytes(msgspec.json.encode({"trace": "t", "open": {"id": "t"}, "nodes": nodes}) + b"\n")
    viewer = live.live_viewer(path)
    assert viewer.read(path, path.stat(), "a", None, paged=True)["bodyTag"] == "a"
    files = []

    def temporary():
        files.append(tempfile.TemporaryFile(dir=tmp_path))
        return files[-1]

    def request(indices):
        return server.live_messages("spool", "t", "a", indices)

    async def read(response, cancel=False):
        parts = []

        async def send(event):
            if event["type"] == "http.response.body":
                assert len(event["body"]) <= 512 << 10
                parts.append(event["body"])
                if cancel:
                    raise ConnectionResetError

        await response.stream_response(send)
        return b"".join(parts)

    monkeypatch.setattr(live, "tempfile", SimpleNamespace(TemporaryFile=temporary))
    response = request([3, 1, 3])
    assert not files[-1].closed
    assert asyncio.run(read(response)) == msgspec.json.encode({1: messages[1], 3: messages[3]})
    assert files[-1].closed
    with pytest.raises(ConnectionResetError):
        asyncio.run(read(request([2]), cancel=True))
    assert files[-1].closed
    for ids in ([0, -1], [2, 4], [10**40]):
        with pytest.raises(server.HTTPException) as stale:
            request(ids)
        assert stale.value.status_code == 409
    assert all(page.closed for page in files)

    def full():
        raise OSError("private storage details")

    monkeypatch.setattr(live.tempfile, "TemporaryFile", full)
    with pytest.raises(server.HTTPException) as batch:
        request([3, 0])
    assert batch.value.status_code == 413 and "private" not in batch.value.detail
    assert asyncio.run(read(request([2, 2]))) == msgspec.json.encode({2: messages[2]})


def test_live_page_preserves_validation_of_duplicate_keys_and_discarded_media():
    import msgspec
    import pytest

    from prime_rl.dashboard.transcript import decode_live_node

    long = b'"' + b"a" * (128 << 10) + b'"'
    message = b'{"content":' + long + b"}"
    node = b'{"message":' + message + b"}"
    for bad in (
        b'{"message":{"hidden":1e400,"hidden":0,"content":' + long + b"}}",
        b'{"message":{"hidden":1e400},"message":' + message + b"}",
        b'{"message":{"content":[{"image_url":1e400}],"reasoning":' + long + b"}}",
        node + b',{"message":{"hidden":1e400}}',
    ):
        raw = b'{"trace":"t","nodes":[' + bad + b"]}\n"
        for wire in (True, False):
            with pytest.raises(msgspec.DecodeError):
                value = decode_live_change(raw, wire=wire)["nodes"][0]
                if isinstance(value, msgspec.Raw):
                    decode_live_node(value, wire=wire)


def test_live_positions_restore_only_contributors(tmp_path, monkeypatch):
    from prime_rl.dashboard import live

    monkeypatch.setattr(live, "_MIN_CHECKPOINT", 1)
    cache = tmp_path / "cache"
    path = get_live_dir(tmp_path) / "t.jsonl"
    path.parent.mkdir(parents=True)
    secret = "sensitive task and message"
    dispatch = {"id": "episode", "started": 40, "task": secret}
    events = [
        {"dispatch": dispatch, "open": {"id": "t"}, "set": {"agent": {"name": "obsolete"}}},
        {"open": {"id": "t"}, "set": {"agent": {"name": "bot"}, "num_branches": 3}},
        {"set": {"timing": {"setup": {"start": 1}}}},
        {"set": {"errors": ["err", "more"], "usage": {"cost": 1.5}}},
        {"nodes": [{"message": {"role": "assistant", "content": "x" * 159 + "  " + secret}}]},
    ]
    events.extend({"nodes": [{}], "set": {"num_turns": i}} for i in range(1000))
    events.extend(
        [
            {"links": {"988": [{"node": 2}]}, "pending": [{}, {}]},
            {"nodes": [{"message": {"role": "assistant", "content": "\t "}}]},
        ]
    )
    late = _line({"trace": "t", "links": {"1001": [{"node": 0}]}, "set": {"errors": [], "num_turns": 1001}})
    path.write_bytes(b"".join(_line({"trace": "t", **event}) for event in events) + late[:-2])
    decode = live._decode
    count = 0

    def counted(raw):
        nonlocal count
        count += 1
        return decode(raw)

    monkeypatch.setattr(live, "_decode", counted)

    def restart():
        nonlocal count
        count = 0
        table = LiveTable(tmp_path, cache)
        rows = table.read(None, progressive=False)["rows"]
        expected = live_rows(tmp_path)
        for row in [*rows, *expected]:
            row.pop("elapsed")
        assert rows == expected
        return count

    assert restart() == len(events)
    (checkpoint,) = cache.iterdir()
    assert secret.encode() not in checkpoint.read_bytes()
    assert restart() < 10
    with path.open("ab") as stream:
        stream.write(late[-2:])
    assert restart() < 10
    assert restart() < 10
    raw = checkpoint.read_bytes()
    checkpoint.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert restart() == len(events) + 1
    replacement = tmp_path / "replacement"
    replacement.write_bytes(path.read_bytes().replace(b'"bot"', b'"new"') + b"\n")
    replacement.replace(path)
    assert restart() == len(events) + 1
    path.unlink()
    assert restart() == 0
    assert not checkpoint.exists()


def test_signal_pages_match_compacted_and_sparse_streams():
    from prime_rl.dashboard.signals import SIGNAL_FIELDS, SignalIndex
    from prime_rl.monitors.file.traces.update import fold_trace_updates

    nodes = [
        {"token_ids": [10, 11], "mask": [0, 1], "is_content": [0, 1], "logprobs": [-0.2]},
        {"token_ids": [12, 13], "parent": 0, "mask": [1, 0], "logprobs": [-0.1, -0.2]},
        {"token_ids": [14], "parent": 0, "mask": [True], "logprobs": [-0.3]},
    ]
    trace = {"id": "t", "nodes": nodes}
    trainer = np.array([np.nan, -0.2, -0.4, 0], dtype=np.float32)
    updates = [
        {"info": {"advantage": 0.5, "advantage_branches": [1]}},
        {"branches": [{"index": 0, "token_advantages": [0.2, 0.4]}, {"index": 1, "token_advantages": [0.8]}]},
        {
            "branches": [
                {"index": 0, "trainer_logprobs": trainer, "entropies": [None, 0.2, 0.7, 0.5]},
                {"index": 1, "trainer_logprobs": [None, None, -0.5], "entropies": [None, None]},
            ]
        },
    ]
    index = SignalIndex(_line({"traces": [trace]}), lambda tid: updates, 0.3)
    updates[-1]["branches"][0]["trainer_logprobs"] = server._float_values(trainer)
    stamped = fold_trace_updates(trace, updates)
    meta = index.traces[0]
    assert meta["annotated"] == stamped == 3
    assert meta["eps"] == 0.3 and meta["maxAbsAdv"] == 0.8 and meta["maxEntropy"] == 0.7
    assert meta["flags"] == [63, 61, 53]
    for i, node in enumerate(nodes):
        for signal, fields in SIGNAL_FIELDS.items():
            page = index.page(0, i, signal)
            for key in ("token_ids", "mask", *fields):
                assert page.get(key) == node.get(key)
    assert set(index.page(0, 2, "advantage")) == {"token_ids", "mask", "advantages"}


def test_scalar_credit_retains_number_type_on_sparse_pages():
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex

    encode = msgspec.json.encode
    for count in (8, 2 * PAGE_TOKENS + 8):
        node = {"token_ids": [1234] * count, "mask": [False, True] * (count // 2)}
        raw = encode({"traces": [{"id": "t", "nodes": [node]}]}) + b"\n"
        for value in (-0.0, 0.125, True, -(2**63), 2**53 + 1, 2**70 + 1, None, "unknown", {}):
            updates = [
                make_update("t", info={"advantage": value}),
                # An incomplete later assignment must preserve the scalar.
                make_update("t", branches={0: {"advantages": [None] * count}}),
            ]
            index = SignalIndex(raw, lambda _: updates, 0.1)
            numeric = isinstance(value, (int, float))
            assert index.traces[0]["maxAbsAdv"] == (abs(float(value)) if numeric else 0)
            for start in range(0, count, PAGE_TOKENS):
                page = index.page(0, 0, "advantage", start // PAGE_TOKENS)
                expected = [value] * (min(PAGE_TOKENS, count - start) // 2) if numeric else None
                assert encode(page["advantages"]) == encode(expected)


def test_large_inline_advantages_preserve_json_precision_and_sparse_pages(tmp_path):
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex
    from prime_rl.monitors.file.traces.chunks import seal

    values = [0.1234567890123456, -0.0, 1e-19, 0.0625] * 6144
    mixed = [*values, 2**53 + 1]
    branches = {i: {"token_advantages": v} for i, v in enumerate((values, mixed, [*values, None]))}
    update = make_update("t", info={"advantage": 0.25}, branches=branches)
    path = tmp_path / "00000.jsonl"
    encode = msgspec.json.encode
    path.write_bytes(encode(update) + b"\n")
    rows = [(tmp_path, {"chunk": 0, "offset": 0})]
    node = {"token_ids": [1234] * (2 * len(values)), "mask": [False, True] * len(values)}
    raw = encode({"traces": [{"id": "t", "nodes": [node]}]}) + b"\n"
    for sealed in (False, True):
        if sealed:
            seal(path)
        assert server._updates_at(rows, packed=False) == [update]
        updates = server._updates_at(rows, packed=True)
        packed = updates[0]["branches"][0]["token_advantages"]
        assert packed.dtype == np.float64
        assert encode(packed.tolist()) == encode(values)
        assert encode(updates[0]["branches"][1:]) == encode(update["branches"][1:])
        index = SignalIndex(raw, lambda _: updates, 0.1)
        assert index.traces[0]["maxAbsAdv"] == max(values)
        for part in (0, 5, 23):
            start = part * PAGE_TOKENS // 2
            page = index.page(0, 0, "advantage", part)
            assert encode(page["advantages"]) == encode(values[start : start + PAGE_TOKENS // 2])


def test_large_legacy_annotation_streams_keep_sparse_nulls_and_fallbacks(tmp_path):
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex, packed_update
    from prime_rl.monitors.file.traces.chunks import seal

    encode = msgspec.json.encode
    mask = [False, True] * 16384
    count = len(mask)
    node = {"token_ids": [1] * count, "mask": mask, "logprobs": [-0.25] * sum(mask)}
    raw = encode({"traces": [{"id": "t", "nodes": [node]}]}) + b"\n"
    values = [None, -0.0, None, 1e-300, None, -0.1234567890123456, None, 0.5] * (count // 8)
    branch = {"trainer_logprobs": values, "entropies": values, "advantages": [-0.0] * count}
    # A null at a sampled position or a truncated stream must leave the old values intact.
    later = {"trainer_logprobs": [0.75] * (count - 1) + [None], "entropies": [0.75] * (count - 1)}
    path = tmp_path / "00000.jsonl"
    rows = []
    with path.open("wb") as out:
        for update in (branch, later):
            rows.append((tmp_path, {"trace_id": "t", "offset": out.tell()}))
            out.write(encode({"version": 1, "trace_id": "t", "branches": [{"index": 0, **update}]}) + b"\n")

    for sealed in (False, True):
        if sealed:
            seal(path)
        plain = server._updates_at(rows, packed=False)
        packed = server._updates_at(rows, packed=True)
        assert all(v.dtype == np.float64 for k, v in packed[0]["branches"][0].items() if k != "index")
        before = SignalIndex(raw, lambda _: plain, 0.1)
        after = SignalIndex(raw, lambda _: packed, 0.1)
        assert encode(after.complete(0)) == encode(before.complete(0))
        for signal in ("advantage", "entropy", "mismatch_kl"):
            for part in (0, 7, count // PAGE_TOKENS - 1):
                assert encode(after.page(0, 0, signal, part)) == encode(before.page(0, 0, signal, part))

    for extra in (2**53 + 1, "0.125", False, {"k": 1}):
        mixed = encode(make_update("t", branches={0: {"entropies": [*values, extra]}}))
        assert encode(packed_update(mixed)) == mixed


def test_constant_inline_credit_keeps_short_slices_and_checks_the_whole_array():
    import msgspec

    from prime_rl.dashboard import signals

    encode = msgspec.json.encode
    n = 32768
    raw = encode(make_update("t", branches={0: {"token_advantages": [-0.0] * (n + 3)}}))
    update = signals.packed_update(raw)
    credit = update["branches"][0]["token_advantages"]
    assert credit.strides == (0,)
    nodes = [
        {"token_ids": [1] * n, "mask": [True] * n},
        {"parent": 0, "token_ids": [2] * 8, "mask": [False, True] * 4},
    ]
    body = encode({"traces": [{"id": "t", "nodes": nodes}]}) + b"\n"
    index = signals.SignalIndex(body, lambda _: [update], 0.1)
    assert encode(index.page(0, 1, "advantage")["advantages"]) == b"[-0.0,-0.0,-0.0]"

    offset = raw.find(b"-0.0", 128 << 10)
    for other in (b"-1.0", b"-0e0"):
        changed = raw[:offset] + other + raw[offset + 4 :]
        actual = signals.packed_update(changed)["branches"][0]["token_advantages"]
        expected = msgspec.json.decode(changed)["branches"][0]["token_advantages"]
        assert actual.strides != (0,) and encode(actual.tolist()) == encode(expected)


def test_inline_credit_checks_number_types_across_block_boundaries():
    import msgspec

    from prime_rl.dashboard import signals

    # The E and its sign straddle a comparison block. A number with both
    # a decimal point and exponent can hide an integer in aggregate counts.
    prefix = b"[" + b"1e2," * ((256 << 10) // 4 - 2) + b"1234567E-3,"
    for suffix, packed in (
        (b"1E+9]", True),
        (b"1.0e-8,-0.0]", True),
        (b"1.0e-8,9007199254740993]", False),
        (b"[2.5]]", False),
        (b"null]", False),
    ):
        raw = prefix + suffix
        values = signals._credit(msgspec.Raw(raw))
        assert isinstance(values, np.ndarray) is packed
        expected = msgspec.json.decode(raw)
        assert msgspec.json.encode(values.tolist() if packed else values) == msgspec.json.encode(expected)


def test_signal_binary_values_match_fold_across_branches_and_sealing(tmp_path):
    from copy import deepcopy

    from prime_rl.dashboard.signals import SIGNAL_FIELDS, BinaryValues, SignalIndex
    from prime_rl.monitors.file.traces.chunks import seal
    from prime_rl.monitors.file.traces.update import fold_trace_updates

    path = tmp_path / "00000.bin"
    trace = {
        "id": "t",
        "nodes": [
            {"token_ids": [3, 4, 5], "mask": [False, True, True], "logprobs": [-0.24, -0.21]},
            {"token_ids": [6, 7], "mask": [True], "parent": 0, "logprobs": [-0.53]},
            {"token_ids": [8], "mask": [True], "parent": 0, "logprobs": [-0.86]},
        ],
    }
    with path.open("wb") as out:
        out.write(b"prefix")

        def ref(*values):
            at = out.tell()
            out.write(np.array(values, dtype=np.float32).tobytes())
            return {"bin": 0, "offset": at, "count": len(values)}

        updates = [
            {"info": {"advantage": 0.65, "advantage_branches": [1]}},
            {
                "branches": [
                    {
                        "index": 0,
                        "trainer_logprobs": ref(np.nan, -0.22, -0.27, -0.57, np.nan),
                        "entropies": ref(np.inf, 0.6, 0.7, 0.8, 0.9),
                        "advantages": ref(1, 2, 3, 4, 5),
                    }
                ]
            },
            # A NaN at a sampled position retains the earlier assignment
            # for the whole shared node. The child update is independent.
            {
                "branches": [
                    {
                        "index": 1,
                        "trainer_logprobs": ref(0, 0.4, np.nan, -0.88),
                        "entropies": ref(1, 0.1, 0.2, np.inf),
                        "advantages": ref(0, 0.1),
                    }
                ]
            },
            {"branches": [{"index": 1, "advantages": {"bin": 0, "offset": out.tell() - 4, "count": 4}}]},
        ]
    for sealed in (False, True):
        if sealed:
            seal(path)
        packed, plain = deepcopy(updates), deepcopy(updates)
        for u, v in zip(packed, plain):
            server.resolve_stream_refs(tmp_path, u, packed=True)
            server.resolve_stream_refs(tmp_path, v)
        assert isinstance(packed[1]["branches"][0]["trainer_logprobs"], BinaryValues)
        assert packed[-1]["branches"][0]["advantages"] is None
        expected = deepcopy(trace)
        count = fold_trace_updates(expected, plain)
        index = SignalIndex(_line({"traces": [trace]}), lambda _: packed, 0.21)
        assert index.traces[0]["annotated"] == count == 3
        for i, node in enumerate(expected["nodes"]):
            for signal, fields in SIGNAL_FIELDS.items():
                page = index.page(0, i, signal)
                for name in fields:
                    assert page[name] == node.get(name)


def test_sparse_pages_read_only_the_two_visible_binary_blocks(monkeypatch):
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex

    n = 44 * PAGE_TOKENS
    mask = [False, True, True, True] * (n // 4)
    node = {"token_ids": [1] * n, "mask": mask}
    raw = msgspec.json.encode({"traces": [{"id": "t", "nodes": [node]}]}) + b"\n"
    entropy = np.arange(n, dtype=np.float32) / 8
    credit = np.arange(sum(mask), dtype=np.float64) / 3
    update = {"branches": [{"index": 0, "entropies": entropy, "token_advantages": credit}]}
    index = SignalIndex(raw, lambda _: [update], 0.1)
    reads = []
    read = index._read

    def record(location):
        data = read(location)
        if "values" in data:
            reads.append(len(data["values"]))
        return data

    monkeypatch.setattr(index, "_read", record)
    # Page 21 spans sampled positions 32256:33792, across the first block boundary.
    start = 21 * PAGE_TOKENS
    page = index.page(0, 0, "entropy", 21)
    assert page["entropies"] == entropy[start : start + PAGE_TOKENS][mask[start : start + PAGE_TOKENS]].tolist()
    assert reads == [32768 * 4] * 2
    reads.clear()
    page = index.page(0, 0, "advantage", 21)
    assert page["advantages"] == credit[32256:33792].tolist()
    assert reads == [32768 * 8] * 2


def test_large_inline_token_pages_keep_sparse_offsets_and_exact_numbers():
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex

    count = 65539
    mask = [False, True, True, True] * ((count + 1) // 4)
    ids = [2**60 + i for i in range(count)]
    sampled = sum(mask[:count])
    entropy = ([None, -0.0, 2**67 + 3, -0.1234567890123456] * ((sampled + 3) // 4))[:sampled]
    node = {"token_ids": ids, "mask": mask, "entropies": entropy, "advantages": entropy[:-1]}
    encode = msgspec.json.encode
    raw = encode({"traces": [{"id": "t", "nodes": [node]}]}) + b"\n"
    index = SignalIndex(raw, lambda _: [], 0.1)
    # Cross a sampled block boundary and ignore the extra final mask entry.
    for part in (0, 5, 32):
        start = part * PAGE_TOKENS
        stop = min(count, start + PAGE_TOKENS)
        page = index.page(0, 0, "entropy", part)
        assert page["token_ids"] == ids[start:stop]
        assert page["mask"] == mask[start:stop]
        assert encode(page["entropies"]) == encode(entropy[sum(mask[:start]) : sum(mask[:stop])])
        assert index.page(0, 0, "advantage", part)["advantages"] is None
    assert list(index.id_ranges(0, [(0, 8190, 8195)])) == [ids[8190:8195]]
    assert list(index.raw_ids(0, [0])) == [encode(ids)]
    blocks = list(index.ids(0, [0], split=True))
    assert len(blocks) > 1 and [v for block in blocks for v in block] == ids


def test_signal_pages_preserve_offsets_and_sampled_positions(monkeypatch, tmp_path):
    import pytest

    from prime_rl.dashboard.signals import PAGE_TOKENS, SignalIndex

    length = PAGE_TOKENS * 3 + 7
    mask = [(i % 3 == 0 and i >= PAGE_TOKENS) for i in range(length)]
    node = {
        "token_ids": list(range(length)),
        "mask": mask,
        "is_content": mask[:-11],
        "logprobs": [-0.5] * length,
        "trainer_logprobs": [-i / length for i in range(sum(mask))],
        "entropies": [1.5] * 8,  # mismatched lengths stay unavailable on every page
    }
    trace = {"nodes": [node, {}, {"token_ids": [5, 8]}, {"token_ids": [11]}]}
    index = SignalIndex(_line({"traces": [trace, {"nodes": []}]}), lambda _: [], 0.1, "model")
    monkeypatch.setattr(server, "_signals", {(tmp_path, 1, "v1"): index})
    monkeypatch.setitem(server._run_registry, "rl", tmp_path)
    parts = [(0, i) for i in range(4)]
    monkeypatch.setattr(server, "get_tokenizer", lambda _: None)
    response = server.token_nodes("rl", 1, "v1", 0, "mismatch_kl", parts)
    pages = json.loads(response.body)
    for key in ("mask", "logprobs", "trainer_logprobs", "token_ids"):
        assert [v for page in pages for v in page[key]] == node[key]
    assert sum(len(p["mask"]) for p in pages) == length
    for i, p in enumerate(pages):
        assert len(p["trainer_logprobs"]) == sum(p["mask"])
        assert len(p["token_ids"]) <= PAGE_TOKENS
        assert not index.page(0, 0, "entropy", i)["entropies"]
    assert [v for i in range(4) for v in index.page(0, 0, "is_content", i)["is_content"]] == node["is_content"]
    branch = [0, 1, 3]

    def render(path=branch, **options):
        return json.loads(server.rendered_branch("rl", 1, "v1", 0, path, **options).body)

    assert render()["status"] == "tokenizer_unavailable"
    assert render(ids=True)["ids"] == json.dumps([*node["token_ids"], 11], separators=(",", ":"))
    assert json.loads(server.rendered_branch("rl", 1, "v1", 1, []).body)["status"] == "missing_token_ids"

    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens is False
            return f"{len(ids)}:{ids[-1]}"

    monkeypatch.setattr(server, "get_tokenizer", lambda _: Tokenizer())
    assert render()["text"] == f"{length + 1}:11"
    assert render([2, 3])["text"] == "3:11"
    assert json.loads(server.token_nodes("rl", 1, "v1", 0, "mask", [(2, 0)]).body)[0]["token_strs"] == ["1:5", "1:8"]
    for path in ([-1], [0, 0], [3, 4]):
        with pytest.raises(server.HTTPException) as bad:
            render(path)
        assert bad.value.status_code == 400
    for query in ([(0, 4)], [(1, -1)], [(-1, 0)], [(0, 0)] * 65):
        with pytest.raises(server.HTTPException) as bad:
            server.token_nodes("rl", 1, "v1", 0, "mask", query)
        assert bad.value.status_code == 400
    with pytest.raises(server.HTTPException) as expired:
        server.token_nodes("rl", 1, "old", 0, "mask", [(0, 0)])
    assert expired.value.status_code == 409


def test_signal_menu_keeps_near_zero_kl_candidates():
    from prime_rl.dashboard.signals import SignalIndex

    differences = [-1.296058771416142e-8, 1.15e-8, 1.1990284320972933e-8]
    trace = {"nodes": [{"token_ids": [1, 2, 3], "trainer_logprobs": differences, "logprobs": [0.0] * 3}]}
    index = SignalIndex(_line({"traces": [trace]}), lambda tid: [], 0.2)
    assert index.traces[0]["deltas"] == differences


def test_packed_kl_ties_keep_all_candidates_and_default_json():
    import asyncio

    import msgspec

    from prime_rl.dashboard.signals import _combined

    # Math.exp(d) - d - 1 may reach its maximum at an interior candidate.
    ties = np.array([0.0, 1.000034e-8, 1.0000342e-8])
    dense = np.linspace(-1e-7, 1e-7, 65543)
    mixed = np.unique(np.concatenate([ties, dense]))
    source = [_combined([dense]), _combined([ties]), _combined([ties, dense])]
    data = {"traces": [{"deltas": values} for values in source]}
    expected = [dense, ties, mixed]
    plain = server._signal_result(data, packed=False)
    assert plain.body == msgspec.json.encode({"traces": [{"deltas": v.tolist()} for v in expected]})
    assert server._signal_result([data["traces"][1]], packed=True).media_type == "application/json"

    async def collect():
        result = server._signal_result(data, packed=True)
        assert result.media_type == "application/x-prime-rl-signals"
        return [chunk async for chunk in result.body_iterator]

    header, *parts = asyncio.run(collect())
    assert len(header) % 8 == 0 and header.endswith(b"\n")
    assert [row["deltas"] for row in msgspec.json.decode(header)["traces"]] == [len(dense), ties.tolist(), len(mixed)]
    assert max(map(len, parts)) <= 256 << 10
    assert b"".join(parts) == np.concatenate([dense, mixed]).astype("<f8").tobytes()


def test_large_sampled_logits_stream_across_exponents_and_reject_truncation():
    from io import BytesIO

    import msgspec
    import pytest

    from prime_rl.dashboard.signals import LocatedSignals

    # The first block ends midway through an exponent.
    raw = b"[" + b"0.0," * 32767 + b"1e-218," + b"-0.0,-0.125," * 16384 + b"1.234567890123456]"
    assert raw[(128 << 10) - 3 : 128 << 10] == b"1e-"
    reads = []

    class Reader(BytesIO):
        def read(self, size):
            reads.append(size)
            return super().read(size)

    index = LocatedSignals([], None, None)
    position = (6, len(raw))
    logits = index._logits(Reader(b"prefix" + raw + b"suffix"), position)
    assert max(reads) <= 128 << 10
    assert logits.tobytes() == np.array(msgspec.json.decode(raw), dtype=np.float64).tobytes()
    with pytest.raises(EOFError):
        index._logits(Reader(b"prefix" + raw[:-1]), position)


def test_many_float32_kl_ties_keep_global_extremes_and_signed_zero():
    from prime_rl.dashboard.signals import _extreme_deltas

    trainer = np.array([-0.12, 0.0, -0.241] * 43693, dtype=np.float32)
    for mixed in (False, True):
        if mixed:
            trainer[1::9] = -0.0
        sampled = trainer.astype(np.float64)
        unique, idx = np.unique(trainer, return_inverse=True)
        short = np.array([float(str(v)) for v in unique])[idx]
        expected = np.unique(short - sampled)
        assert _extreme_deltas(trainer, sampled).tobytes() == expected.tobytes()
        sampled[0] -= 1
        sampled[-1] += 2
        assert _extreme_deltas(trainer, sampled).tolist() == [short[-1] - sampled[-1], short[0] - sampled[0]]


def test_compact_counts_only_top_level_tokens():
    for ids in (None, [], [1], [-1, 123456789], list(range(1000)), [[1, 2]] * 100, ["abc,def"] * 100):
        raw = _line({"trace": "t", "nodes": [{"token_ids": ids}]})
        assert decode_live_change(raw)["nodes"][0]["token_count"] == len(ids or [])
    assert (
        decode_live_change(b'{"trace":"t","nodes":[{"token_ids":[' + b" " * 128 + b"]}]}\n")["nodes"][0]["token_count"]
        == 0
    )


def test_annotated_menu_delays_normalization_until_overlay(tmp_path, monkeypatch):
    import msgspec

    from prime_rl.dashboard.signals import PAGE_TOKENS, LocatedSignals

    monkeypatch.setitem(server._run_registry, "probs", tmp_path)
    monkeypatch.setattr(server, "get_tokenizer", lambda model: None)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    nodes = [
        {"token_ids": [1, 2], "mask": [True, False], "logprobs": [-0.5]},
        {"token_ids": [3, 4], "mask": [True, True], "parent": 0, "logprobs": [-3.5, -0.25]},
        {"token_ids": [5], "mask": [False], "parent": 1},
    ]
    count = 17 * PAGE_TOKENS + 7
    mask = [i % 3 != 0 for i in range(count)]
    probs = [-i / count for i in range(count) if mask[i]]
    values = [-i / (2 * count) for i in range(count)]
    nodes.append({"token_ids": list(range(count)), "mask": mask, "parent": 2, "logprobs": probs})
    ep = {"id": "e", "traces": [{"id": "one", "nodes": nodes}]}
    (stream / "00000.jsonl").write_bytes(msgspec.json.encode(ep) + b"\n")
    get_index_path(stream).write_bytes(_line(index_row(1, ep, 0, 0)))
    updates = get_annotations_dir(tmp_path) / "trainer"
    updates.mkdir(parents=True)
    update = make_update(
        "one", info={"advantage": 0.75}, branches={0: {"trainer_logprobs": [-0.25, None, -0.5, -0.75, None] + values}}
    )
    (updates / "00000.jsonl").write_bytes(_line(update))
    get_index_path(updates).write_bytes(_line(update_index_row(update, 0, 0)))
    record = server.get_episode("probs", 1, compact=True, paged=True)
    assert "logprobs" not in record["traces"][0]["nodes"][0]
    menu = json.loads(server.signal_coverage("probs", 1, menu=True).body)
    version = menu["version"]
    index = server._token_snapshot("probs", 1, version, 0)
    assert isinstance(index, LocatedSignals)
    assert menu["traces"][0]["deferred"]
    assert menu["traces"][0]["flags"] == [53, 53, 0, 53]
    assert menu["traces"][0]["maxAbsAdv"] == 0.75
    page = json.loads(server.token_nodes("probs", 1, version, 0, "mismatch_kl", [(0, 0)], normalize=True).body)[0]
    assert page["trainer_logprobs"] == [-0.25]
    assert max(page["deltas"]) == 3
    full = json.loads(server.signal_coverage("probs", 1).body)
    assert "deferred" not in full["traces"][0]
    assert full["traces"][0]["deltas"] == page["deltas"]
    # A sparse stream at a page boundary may straddle two stored blocks.
    parts = [(3, k) for k in [1, 5, 17, 1]]
    pages = json.loads(server.token_nodes("probs", 1, version, 0, "stable_mask", parts).body)
    for (_, part), page in zip(parts, pages, strict=True):
        start, stop = part * PAGE_TOKENS, min(count, (part + 1) * PAGE_TOKENS)
        assert page["token_ids"] == list(range(start, stop))
        assert page["mask"] == mask[start:stop]
        assert page["logprobs"] == probs[sum(mask[:start]) : sum(mask[:stop])]
        assert page["trainer_logprobs"] == [values[i] for i in range(start, stop) if mask[i]]


def test_located_signals_slice_long_json_arrays_lazily(tmp_path, monkeypatch):
    from prime_rl.dashboard.signals import PAGE_TOKENS, LocatedSignals

    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    monkeypatch.setitem(server._run_registry, "ranges", tmp_path)
    n = 17 * PAGE_TOKENS + 3
    nodes = [
        {"token_ids": list(range(n)), "mask": [0, 1] * (n // 2), "is_content": [True] * (n + 2)},
        {"token_ids": [4] * n, "mask": None, "is_content": []},
    ]
    ep = {"id": "e", "traces": [{"id": "one", "nodes": nodes}]}
    prefix = b"{}\n"
    (stream / "00000.jsonl").write_bytes(prefix + _line(ep))
    get_index_path(stream).write_bytes(_line(index_row(1, ep, 0, len(prefix))))
    server.get_episode("ranges", 1, compact=True, paged=True)
    version = json.loads(server.signal_coverage("ranges", 1).body)["version"]
    index = server._token_snapshot("ranges", 1, version, 0)
    assert isinstance(index, LocatedSignals) and not index.boundaries
    parts = [(0, 17), (1, 7), (0, 1), (1, 17), (0, 0), (0, 7), (1, 0)]
    for _ in range(2):
        response = server.token_nodes("ranges", 1, version, 0, "is_content", parts)
        for (i, part), page in zip(parts, json.loads(response.body), strict=True):
            start = part * PAGE_TOKENS
            stop = min(n, start + PAGE_TOKENS)
            for name, values in nodes[i].items():
                assert page[name] == (values[start:stop] if values is not None else None)
    assert list(index.ids(0, [1, 0])) == [nodes[1]["token_ids"], nodes[0]["token_ids"]]


def test_paged_finished_messages_keep_full_text_and_refresh_updates(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import pytest

    from prime_rl.dashboard import projection

    monkeypatch.setattr(projection, "_INLINE", 840)
    monkeypatch.setattr(projection, "_cache", {})
    monkeypatch.setattr(server, "_signals", {})
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    monkeypatch.setitem(server._run_registry, "chat", tmp_path)
    body = "x" * 239 + "    " + ("⚙️ data\n" * 4096)
    nodes = [
        {"message": {"role": "user", "content": "hello"}, "token_ids": [9]},
        {
            "message": {
                "role": "assistant",
                "content": body,
                "reasoning_content": "thinking",
                "tool_calls": [{"id": "k", "function": {"name": "f", "arguments": "{}"}}],
            },
            "token_ids": [1, 2, 3],
            "mask": [True] * 3,
            "parent": 0,
        },
        {"message": {"role": "tool", "content": "result:" + body, "tool_call_id": "k"}, "parent": 1},
    ]
    trace = {"id": "bot", "nodes": nodes, "calls": [{"node": 1, "time": {"start": 1, "end": 2}}]}
    episode = {"id": "ep", "traces": [trace, {"id": "second", "nodes": nodes}]}
    path = stream / "00000.jsonl"
    path.write_bytes(msgspec.json.encode(episode) + b"\n")
    get_index_path(stream).write_bytes(_line(index_row(1, episode, 0, 0)))

    def read():
        return server.get_episode("chat", 1, compact=True, paged=True)

    with ThreadPoolExecutor(max_workers=4) as workers:
        records = list(workers.map(lambda _: read(), range(8)))
    first = records[0]
    assert all(rec == first for rec in records)
    assert len(projection._cache) == 1
    tag = first["bodyTag"]
    assert body not in str(first)
    compact = first["traces"][0]["nodes"]
    assert "deferred" not in compact[0]
    assert compact[1]["deferred"] and compact[1]["token_count"] == 3 and "mask" not in compact[1]
    assert compact[1]["message"]["tool_calls"] == [{"id": "k"}]
    assert compact[2]["message"]["tool_call_id"] == "k"
    assert server.get_episode_timeline("chat", 1) == server.project_episode_timeline(episode)
    for trace_index in (0, 1):
        recovered = json.loads(server.episode_messages("chat", 1, trace_index, tag, [2, 1, 1]).body)
        assert recovered == {"1": nodes[1]["message"], "2": nodes[2]["message"]}
    for indices in ([0], [-1], [3], [2] * 129):
        with pytest.raises(server.HTTPException) as err:
            server.episode_messages("chat", 1, 0, tag, indices)
        assert err.value.status_code == 400

    # Two traces share an episode. Offsets must address the selected node
    # even when a page request is out of order or contains a repeated index.
    menu = json.loads(server.signal_coverage("chat", 1).body)
    version = menu["version"]
    assert menu["traces"][1]["flags"] == [0, 1, 0]
    assert isinstance(server._token_snapshot("chat", 1, version, 0), server.LocatedSignals)
    response = server.token_nodes("chat", 1, version, 1, "mask", [(1, 0), (0, 0), (1, 0)])
    assert [node["token_ids"] for node in json.loads(response.body)] == [[1, 2, 3], [9], [1, 2, 3]]
    assert json.loads(server.rendered_branch("chat", 1, version, 1, [0, 1, 2], ids=True).body)["ids"] == "[9,1,2,3]"

    # The underlying episode is cached, annotation scalars are always fresh.
    updates = get_annotations_dir(tmp_path) / "orchestrator"
    updates.mkdir(parents=True)
    update = make_update("bot", info={"effective": True, "ship": {"step": 12}, "advantage": 0.75})
    get_index_path(updates).write_bytes(_line(update_index_row(update, 0, 0)))
    (updates / "00000.jsonl").write_bytes(_line(update))
    current = read()
    assert current["traces"][0]["info"]["ship"]["step"] == 12
    assert current["bodyTag"] == tag
    assert "advantages" not in current["traces"][0]["nodes"][1]
    assert "info" not in first["traces"][0]
    after = json.loads(server.signal_coverage("chat", 1).body)
    assert after["version"] != version
    assert after["traces"][0]["maxAbsAdv"] == 0.75
    assert after["traces"][1]["maxAbsAdv"] == 0

    projection._cache.clear()
    assert json.loads(server.episode_messages("chat", 1, 0, tag, [1]).body)["1"]["content"] == body
    nodes[1]["message"]["content"] = "new value"
    replacement = path.with_suffix(".tmp")
    replacement.write_bytes(msgspec.json.encode(episode) + b"\n")
    replacement.replace(path)
    updated = read()
    assert updated.get("bodyTag") != tag
    with pytest.raises(server.HTTPException) as stale:
        server.token_nodes("chat", 1, version, 1, "mask", [(1, 0)])
    assert stale.value.status_code == 409
    assert updated["traces"][0]["nodes"][1]["message"]["content"] == "new value"
    projection._cache.clear()
    with pytest.raises(server.HTTPException) as changed:
        server.episode_messages("chat", 1, 0, tag, [1])
    assert changed.value.status_code == 409


def test_large_transcript_reads_at_arbitrary_boundaries(tmp_path, monkeypatch):
    import io

    import msgspec
    import pytest

    from prime_rl.dashboard import series, transcript

    nodes = [
        {
            "message": {"content": 'a }],{"nodes":[ 💬', "tool_calls": [{"name": "a"}, {"name": "b"}]},
            "token_ids": list(range(257)),
            "mask": mask,
            "parent": 0 if i else None,
        }
        for i, mask in enumerate(([False] * 257, [False] * 256 + [True], [1, 0], [], None))
    ]
    trace = {"nodes": nodes, "calls": [{"node": i, "time": {"start": i}} for i in range(len(nodes))]}
    episode = {"traces": [trace, {"nodes": []}, {"id": "none"}, trace]}
    raw = msgspec.json.encode(episode)
    expected = transcript.decode_transcript(raw)
    timeline = server.project_episode_timeline(episode)
    for block in (9, 21, 48, 163, 1287, len(raw)):
        monkeypatch.setattr(transcript, "_BLOCK", block)
        monkeypatch.setattr(series, "_SUMMARY_LIMIT", block)
        for suffix in (b"", b'\n{"traces":[]}\n'):
            stream = io.BytesIO(b"prefix\n" + raw + suffix)
            stream.seek(7)
            assert transcript.read_transcript(stream) == expected
            stream.seek(7)
            header, end = series._record(stream, 7)
            assert end == stream.tell() == 7 + len(raw) + bool(suffix)
            assert series._summary(1, header) == series._summary(1, raw)
            stream.seek(7)
            assert server.project_episode_timeline(transcript.read_transcript(stream, timeline=True)) == timeline

    monkeypatch.setattr(transcript, "_BLOCK", 409)
    episode["task"] = {"nodes": [{"other": "evidence"}]}
    for row in (_line(episode), msgspec.json.encode(episode)):
        assert transcript.read_transcript(io.BytesIO(row)) == transcript.decode_transcript(row)

    path = tmp_path / "stream"
    path.mkdir()
    chunk = path / "00000.jsonl"
    torn = raw[: raw.rindex("💬".encode()) + 2]
    chunk.write_bytes(torn + b'"}]}\n')
    with pytest.raises(server.HTTPException) as bad:
        server.read_episode_at(path, 1, (0, 0), compact=True)
    assert bad.value.status_code == 422
    chunk.write_bytes(raw + b"\n")
    assert server.read_episode_at(path, 1, (0, 0), compact=True) == expected


def test_transcript_preserves_display_and_timeline_without_streams(tmp_path, monkeypatch):
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    monkeypatch.setitem(server._run_registry, "rl", tmp_path)
    trace = {
        "id": "t",
        "nodes": [
            {"message": {"role": "user", "content": "hello"}, "parent": None, "mask": [False], "token_ids": [11]},
            {
                "message": {"role": "assistant", "content": "answer"},
                "parent": 0,
                "token_ids": [1, 2],
                "mask": [True, True],
                "logprobs": [-0.3, -0.2],
            },
        ],
        "calls": [{"node": 1, "time": {"start": 1, "end": 2}}],
        "info": {"kind": "train", "arrival": {"time": 2}},
        "rewards": {"score": {"score": 1}},
        "reward": 1,
    }
    ep = {"id": "ep", "traces": [trace], "ok": True}
    (stream / "00000.jsonl").write_bytes(_line(ep))
    get_index_path(stream).write_bytes(_line(index_row(1, ep, 0, 0)))
    annotations = get_annotations_dir(tmp_path) / "trainer"
    annotations.mkdir(parents=True)
    update = make_update(
        "t",
        info={"effective": True, "ship": {"step": 5}, "advantage": 0.25},
        branches={0: {"trainer_logprobs": {"bin": 0, "offset": 0, "count": 3}}},
    )
    (annotations / "00000.jsonl").write_bytes(_line(update))
    get_index_path(annotations).write_bytes(_line(update_index_row(update, 0, 0)))
    (annotations / "00000.bin").write_bytes(np.array([np.nan, -0.32, -0.14], dtype=np.float32).tobytes())
    full = server.get_episode("rl", 1)["traces"][0]
    compact = server.get_episode("rl", 1, compact=True)["traces"][0]
    for key in ("info", "calls", "reward", "rewards"):
        assert compact[key] == full[key]
    assert full["nodes"][1]["trainer_logprobs"] == [-0.32, -0.14]
    assert full["nodes"][1]["advantages"] == [0.25, 0.25]
    assert [n["token_count"] for n in compact["nodes"]] == [1, 2]
    assert [n["message"] for n in compact["nodes"]] == [n["message"] for n in full["nodes"]]
    assert not any("mask" in n or "token_ids" in n for n in compact["nodes"])
    assert server.get_episode_timeline("rl", 1) == server.project_episode_timeline(ep)
    cmd = {"run": "rl", "step": 5, "kind": "train", "subset": "effective", "episode": "ep"}
    assert server.validate_view_command(cmd)["line"] == 1


def test_annotation_floats_preserve_shortest_round_trip_and_nulls(monkeypatch):
    from prime_rl.dashboard import signals

    rng = np.random.default_rng(42)
    repeated = np.resize(np.asarray([0, -0.0, np.inf, -np.inf, np.nan, 0.1, -0.707], np.float32), 16384)
    powers = np.exp2(np.arange(-149, 128)).astype(np.float32)
    midpoints = np.arange(2**23 + 1, 2**23 + 600, 2, dtype=np.float32) / 32
    edges = np.concatenate((powers, np.nextafter(powers, np.float32(0)), -powers, midpoints, repeated[:16]))
    random = rng.normal(size=32769).astype(np.float32)
    for values in (repeated[:2048], repeated, edges, edges[::-1], random):
        expected = [float(str(v)) if np.isfinite(v) else None for v in values]
        assert json.dumps(server._float_values(values)) == json.dumps(expected)
        with monkeypatch.context() as fallback:
            fallback.setattr(signals, "orjson", None)
            assert json.dumps(server._float_values(values)) == json.dumps(expected)
