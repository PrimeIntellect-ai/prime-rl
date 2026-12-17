"""Simultaneous first loads and LRU pressure must not split reader locks."""

import gc
import sqlite3
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from prime_rl.dashboard import cache, episodes, metrics, series


def test_line_scan_limits_unfinished_records_and_validates_a_second_read():
    from io import BytesIO

    class Observed(BytesIO):
        copied = 0
        block = 0

        def read(self, n=-1):
            self.copied += n
            return super().read(n)

        def readinto(self, buf):
            self.block = max(self.block, len(buf))
            return super().readinto(buf)

    size = 3 * cache.ROW_PROBE + 27
    row = b"x" * size + b"\n"
    f = Observed(b"one\n" + row + b"three\n")
    for limit in (size - 1, size):
        f.seek(4)
        assert not cache.finish_line(f, f.readline(cache.ROW_PROBE), limit)
        assert f.tell() == limit + 4
        assert f.copied == 0 and f.block == 256 << 10
    f.seek(4)
    assert cache.finish_line(f, f.readline(cache.ROW_PROBE), size + 7) == row
    assert f.copied == len(row) and f.readline() == b"three\n"

    class Changed(Observed):
        def read(self, n=-1):
            return b"\n" + super().read(n)[1:]

    f = Changed(row)
    with pytest.raises(FileNotFoundError):
        cache.finish_line(f, f.readline(cache.ROW_PROBE), len(row))


def test_live_tail_defers_large_partial_records_across_appends(tmp_path):
    from prime_rl.dashboard.live import _Tail

    tail = _Tail()
    path = tmp_path / "live.jsonl"
    first = b'{"header":true}' + b"\n"
    second = b"x" * (2 * cache.ROW_PROBE + 1)
    path.write_bytes(first + second)
    snapshot = path.stat()
    with path.open("ab") as f:
        f.write(b"\nthird\n")
    assert list(tail.lines(path, snapshot)) == [first]
    assert tail.offset == len(first)
    assert list(tail.lines(path, path.stat(), limit=1)) == [second + b"\n"]
    assert list(tail.lines(path, path.stat())) == [b"third\n"]
    assert tail.offset == path.stat().st_size
    with path.open("ab") as f:
        f.write(b"next")
    assert not list(tail.lines(path, path.stat()))


def test_priority_timeout_retries_a_smaller_suffix_before_falling_back(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    import msgspec

    monkeypatch.setattr(metrics, "_PRIORITY_BYTES", 12 * 1024)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(metrics, "time", clock)
    source = b'{"step":null,"time":1.0,"x":42}\n' * 512
    stream = BytesIO(source)
    limit = len(source)
    head = metrics._Head(
        "test", 1, 2, "rl", 0.0, low=limit, high=limit, size=limit, eof=True, priority=limit, scan_bytes=8192
    )

    def stalled(f, start, limit, deadline):
        yield start, b'{"step":5,"train":1}\n'
        clock.now = deadline + 1.0
        yield limit, None

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(metrics._SCHEMA)
        registry = metrics._Slots(db, head)
        original = metrics._candidates
        monkeypatch.setattr(metrics, "_candidates", stalled)
        for next_size in (2048, 1024):
            assert metrics._training_history(db, registry, head, stream)
            assert head.priority == limit and head.scan_bytes == next_size
            assert not head.early and head.max_step is None and head.offset == 0
            assert not registry.slots
        assert not metrics._training_history(db, registry, head, stream)
        assert head.priority == 0  # Stop retrying when even the smallest probe is too slow.

        head.priority = limit
        head.scan_bytes = 8192
        assert metrics._training_history(db, registry, head, stream)
        monkeypatch.setattr(metrics, "_candidates", original)
        assert metrics._training_history(db, registry, head, stream)
        assert 0 < head.priority < limit
        assert not head.early and head.max_step is None and head.offset == 0
        # Even an instantaneous retry (e.g. the OS cached the same
        # suffix) must not immediately trigger another oversized scan.
        assert head.scan_bytes == 3072
        for size in (4608, 6912):
            head = msgspec.msgpack.decode(msgspec.msgpack.encode(head), type=metrics._Head)
            assert metrics._training_history(db, registry, head, stream)
            assert head.scan_bytes == size


def test_metric_batches_skip_already_indexed_rows_and_respect_snapshot(monkeypatch):
    from io import BytesIO

    class Short(BytesIO):
        def readinto(self, buf):
            assert self.tell() + len(buf) <= limit
            return super().readinto(buf[:9])

    rows = [b"1\n", b"22\n", b"skip\n", b"4\n", b"skip\n", b"6" * 20 + b"\n", b"7\n", b"8" * 64]
    raw = b"".join(rows)
    limit = len(raw)
    for reader in (BytesIO, Short):
        for size in (1, 6, 12, 16, 32, 64):
            monkeypatch.setattr(metrics, "ROW_PROBE", size)
            f = reader(raw + b"\ntoo late\n")
            pos = len(rows[0])
            f.seek(pos)
            read = metrics._batch_reader(f, pos, limit)
            for row in rows[1:-1]:
                if row != b"skip\n":
                    assert read(pos) == row
                pos += len(row)
            assert not read(pos)


@pytest.mark.parametrize("width", [127, 128, 8192, 8193])
def test_first_wide_measurements_preserve_order_and_merge_axes(width):
    import struct

    block = metrics._Block(metrics._Head("test", 0, 0, "rl", None))
    block.add({"step": 0, "producer": "infer", "ignored": None}, 0)
    values = {f"key/{i}": i for i in reversed(range(width))}
    block.add({"time": 3, **values, "diagnostic": False}, 100)
    block.add({"step": 1, "producer": "infer", "rollout/window": 5, "key/0": 7}, 900000)
    assert list(block.series) == [(key, "infer") for key in values]
    assert block.first == list(range(100, 100 + width))
    assert block.axes["key/0", "infer"] == metrics.TIME | metrics.WINDOW
    pairs = list(block._pairs())
    assert pairs[0] == struct.pack("<dd", 0, width - 1)
    assert pairs[-1] == struct.pack("<dddd", 0, 0, 5, 7)


def test_inference_schema_preserves_sparse_rows_and_new_field_order(monkeypatch):
    from io import BytesIO

    import msgspec

    # Real inference logs may contain thousands of counters. Mix in a
    # different producer, new keys, holes, changed types and duplicate keys.
    keys = [f"worker/{i}/" + "bytes_" * 10 for i in range(1050)]
    regular = {k: 0.1 if i % 3 else i for i, k in enumerate(keys)}
    # Keep the exact double representation through the packed row path.
    for key, value in zip(keys, (5e-324, -0.0, 2**53 + 1, -(2**100), 1.7976931348623157e308), strict=False):
        regular[key] = value
    rows = [msgspec.json.encode({"step": None, "time": i, **regular}) for i in range(12)]
    rows += [
        msgspec.json.encode({"_timestamp": 13, **dict(reversed(list(regular.items())[8:]))}),
        msgspec.json.encode({"time": 14, **regular, keys[9]: 2**96, keys[12]: -0.0}),
        rows[-1][:-1] + b',"time":15,"new/b":-2,"new/a":5}',
        rows[-1][:-1] + b',"time":16,"new/a":3,"new/b":5}',
        msgspec.json.encode({"time": 17, **regular, keys[1]: None, keys[0]: True}),
        msgspec.json.encode({"time": 18, "step": 2, "producer": "infer", **regular}),
        rows[-1][:-1] + b',"\xff":1}',
    ]
    raw = b"\n".join(rows) + b"\n"
    assert len(raw) < metrics.FIRST_BLOCK
    observed = []
    original = metrics._Block.add_inference

    def record(block, line, registry):
        if original(block, line, registry):
            observed.append(len(block.x))
            return True
        return False

    def capture(method):
        monkeypatch.setattr(metrics._Block, "add_inference", method)
        head = metrics._Head("test", 0, 0, "rl", None)
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(metrics._SCHEMA)
            metrics._index_block(db, metrics._Slots(db, head), head, BytesIO(raw), len(raw))
            return head, db.execute("SELECT * FROM series").fetchall(), db.execute("SELECT * FROM pages").fetchall()

    # Ensure the expensive-reordering fallback isn't machine-speed dependent here.
    monkeypatch.setattr(metrics.time, "thread_time", lambda: 0)
    optimized, series, pages = capture(record)
    ordinary, other_series, other_pages = capture(lambda *_: False)
    assert {12, 13, 14} <= set(observed)
    assert series == other_series and pages == other_pages
    # The next scan budget is smaller to pay for the reusable schema.
    assert 0 < optimized.block_bytes < ordinary.block_bytes
    optimized.block_bytes = ordinary.block_bytes
    assert optimized == ordinary


def test_metric_catalog_keeps_scalars_while_skipping_large_diagnostics(tmp_path, monkeypatch):
    from prime_rl.dashboard import server

    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(server, "get_run_dir", lambda run: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda root: path)
    # Reading the header, legacy rows and indexed catalog must all survive
    # an invalid UTF-8 key. An overflow in ignored data still rejects the row.
    n = 256 << 10
    invalid = b'{"\xff":10,"step":101,"bad":100}' + b"\n"
    ok = b'{"step":1,"loss":2.0,"time":15.0}' + b"\n"
    prefix = b'{"step":102,"large":[' + b" " * (n - 3)
    out_of_range = prefix + b"2E+309," + b"0," * (2 * n) + b'0],"bad":1}' + b"\n"
    bad_end = b'{"step":103,"extra":"' + b"x" * (4 * n) + b'\xff","bad":3}' + b"\n"
    path.write_bytes(invalid + ok)
    assert server.read_metrics("run")["rows"] == [{"step": 1, "loss": 2.0, "time": 15.0}]
    assert server._first_metric_time(path, ()) is None

    chart = b'{"step":2,"time":[' + b"[1,2,0.003]," * n + b'false],"loss":-1.25}' + b"\n"
    path.write_bytes(invalid + ok + bad_end + out_of_range + chart)
    index = metrics.MetricIndex(path, tmp_path / "cache")
    result = index.catalog("sft", None, None, 0)
    assert not result["complete"]
    assert [s[1] for s in result["series"]] == ["loss"]
    result = index.catalog("sft", None, result["generation"], result["offset"])
    assert result["complete"] and not result["series"]
    assert result["max_step"] == 2
    assert result["offset"] == path.stat().st_size


@pytest.mark.parametrize(
    ("begin", "pattern", "end"),
    [
        (b'"', "中💡".encode(), b'"'),
        (b'"', rb"quote\"\\\uD83D\uDE03", b'"'),
        (b"[", b"[1,2,0.125],", b"null]"),
    ],
)
def test_metric_diagnostic_stream_preserves_columns_and_source_boundaries(tmp_path, begin, pattern, end):
    from prime_rl.dashboard import server

    path = tmp_path / "metrics.jsonl"
    header = b'{"step":1,"time":7.5,"producer":"trainer","extra":'
    suffix = b',"loss":0.125}' + b"\r\n"
    with path.open("wb") as f:
        f.write(header + begin)
        chunk = pattern * (65536 // len(pattern))
        for _ in range(144):
            f.write(chunk)
        f.write(end + suffix[:-1])
    size = path.stat().st_size
    assert server._first_metric_time(path, ()) == 7.5
    index = metrics.MetricIndex(path, tmp_path / "cache")
    cat = index.catalog("sft", 7.5, None, 0)
    assert cat["offset"] == 0
    second = b'{"step":2,"loss":4}\n'
    with path.open("ab") as f:
        f.write(b"\n" + second)
    limit = path.stat().st_size
    with path.open("rb") as f:
        read = metrics._batch_reader(f, 0, limit)
        short = read(0)
        assert metrics.ROW_PROBE < len(short) < 2 * metrics.ROW_PROBE
        assert f.tell() == size + 1 and short.endswith(suffix)
        row = metrics._wide_row(short)
        assert row["loss"] == 0.125 and row["producer"] == "trainer"
        assert read(size + 1) == second
    cat = index.catalog("sft", 7.5, cat["generation"], 0)
    assert cat["offset"] == size + 1 and cat["max_step"] == 1
    assert [item[1] for item in cat["series"]] == ["loss"]
    cat = index.catalog("sft", 7.5, cat["generation"], cat["offset"])
    assert cat["offset"] == limit and cat["max_step"] == 2


def test_metric_stream_never_skips_another_key_producer_or_invalid_section():
    from io import BytesIO

    pad = b"x" * (1280 << 10)
    nums = b"0," * (640 << 10)
    for row in (
        rb'{"step":1,"pr\u006fducer":"' + pad + pad + b'"}',
        b'{"step":1,"x":"' + pad + b"\xff" + pad + b'"}',
        b'{"step":1,"x":"' + pad + b'","loss":2,"y":"' + pad + b'"}',
        b'{"step":1,"x":[' + nums + b'1],"loss":3,"y":[' + nums + b"2]}",
        b'{"step":1,"x":[' + nums + b"1e309," + nums + b"2]}",
    ):
        f = BytesIO(row + b"\n" + b" " * (8 << 20))
        result = metrics.finish_metric(f, f.readline(metrics.ROW_PROBE), f.getbuffer().nbytes)
        assert result == row + b"\n"
        assert f.tell() == len(row) + 1


def test_competing_header_reads_share_large_diagnostics_across_catalog_and_picker(tmp_path, monkeypatch):
    from prime_rl.dashboard import server

    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"time":1.5,"step":1,"extra":"' + b"x" * cache.ROW_PROBE + b'"}\n')
    other = tmp_path / "other.jsonl"
    other.write_bytes(b'{"time":2.5}\n')
    original = server.finish_metric
    ready = threading.Event()
    resume = threading.Event()
    seen = []

    def read(*args, **kwargs):
        seen.append(1)
        ready.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(server, "finish_metric", read)
    with ThreadPoolExecutor(max_workers=5) as pool:
        calls = [pool.submit(server.metric_start, path, "rl", tmp_path, path.stat()) for _ in range(4)]
        try:
            assert ready.wait(5)
            assert pool.submit(server.metric_start, other, "rl", tmp_path).result(timeout=3) == 2.5
        finally:
            resume.set()
        assert all(call.result(timeout=3) == 1.5 for call in calls)
    assert seen == [1]
    path.write_bytes(b'{"time":4.5}\n')
    assert server.metric_start(path, "rl", tmp_path) == 4.5
    path.unlink()
    assert server.metric_start(path, "rl", tmp_path) == tmp_path.stat().st_mtime
    path.symlink_to(path)
    assert server.metric_start(path, "rl", tmp_path) == tmp_path.stat().st_mtime


def test_long_metric_header_and_snapshot_commit_on_newline(tmp_path, monkeypatch):
    from prime_rl.dashboard import server

    path = tmp_path / "metrics.jsonl"
    row = b'{"time":1.5,"step":2,"notes":"' + b"a" * (5 << 20) + b'","loss":1.25}'
    path.write_bytes(row)
    monkeypatch.setattr(server, "get_run_dir", lambda run: tmp_path)
    monkeypatch.setattr(server, "metrics_file", lambda root: path)
    assert server.metric_start(path, "rl", tmp_path) == 1.5
    assert server.read_metrics("run") == {"rows": [], "offset": 0, "size": len(row)}
    index = metrics.MetricIndex(path, tmp_path / "index")
    cat = index.catalog("rl", 1.5, None, 0)
    assert cat["complete"] and cat["offset"] == 0
    with path.open("ab") as f:
        f.write(b'\n{"step":3, "loss":5}\n')
    assert server.metric_start(path, "rl", tmp_path) == 1.5
    page = server.read_metrics("run")
    assert page["offset"] == len(row) + 1 and page["rows"][0]["loss"] == 1.25
    cat = index.catalog("rl", 1.5, cat["generation"], 0)
    assert cat["offset"] == len(row) + 1 and cat["max_step"] == 2 and not cat["complete"]
    cat = index.catalog("rl", 1.5, cat["generation"], cat["offset"])
    assert cat["offset"] == path.stat().st_size and cat["max_step"] == 3 and cat["complete"]


def test_cache_opens_unrelated_runs_independently_and_releases_idle_readers():
    class Reader:
        pass

    ready = threading.Event()
    finish = threading.Event()
    calls = []

    @cache.index_cache(maxsize=1)
    def open_index(path):
        calls.append(path)
        if path == "first":
            ready.set()
            assert finish.wait(10)
        return Reader()

    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(open_index, "first")
        assert ready.wait(10)
        try:
            other = pool.submit(open_index, "second")
            waiting = pool.submit(open_index, path="first")
            assert isinstance(other.result(5), Reader)
        finally:
            finish.set()
        assert waiting.result() is first.result()
    assert calls == ["first", "second"]
    # Evict 'first', but do not construct it again while it is in use.
    open_index("third")
    assert open_index("first") is first.result()
    assert calls == ["first", "second", "third"]
    ref = weakref.ref(first.result())
    del first, waiting
    open_index("fourth")
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("factory", [episodes.episode_index, metrics.metric_index, series.summary_index])
def test_concurrent_index_readers_share_one_instance(tmp_path, factory):
    barrier = threading.Barrier(8)

    def read(_):
        barrier.wait(10)
        return factory(tmp_path / "source", tmp_path / "cache")

    with ThreadPoolExecutor(max_workers=8) as pool:
        readers = list(pool.map(read, range(8)))
    assert len({id(reader) for reader in readers}) == 1


def test_open_failure_does_not_poison_index():
    class Reader:
        pass

    attempts = []

    @cache.index_cache(maxsize=1)
    def open_index():
        if not attempts:
            attempts.append(True)
            raise OSError
        return Reader()

    with pytest.raises(OSError):
        open_index()
    assert open_index() is open_index()


@pytest.mark.parametrize("unsafe", ["public", "file_link", "directory_link", "hard_link"])
def test_private_indexes_leave_shared_caches_and_links_alone(tmp_path, unsafe):
    from prime_rl.dashboard import live

    run = tmp_path / "metrics.jsonl"
    run.write_bytes(b'{"step":1,"loss":0.5}\n')
    parent = tmp_path / "cache"
    original = tmp_path / "original"
    original.touch()
    if unsafe == "directory_link":
        directory = tmp_path / "other"
        directory.mkdir(mode=0o700)
        parent.symlink_to(directory)
    else:
        parent.mkdir(mode=0o700)
    path = cache.cache_path(run, parent)
    checkpoint = path.with_suffix(".msgpack")
    if unsafe == "public":
        parent.chmod(0o755)
    elif unsafe in {"file_link", "hard_link"}:
        for name in (path, checkpoint):
            if unsafe == "file_link":
                name.symlink_to(original)
            else:
                name.hardlink_to(original)

    index = metrics.MetricIndex(run, parent)
    assert index.catalog("rl", None, None, 0)["complete"]
    assert index.database != path and not index.database.parent.stat().st_mode & 0o077
    live._write_positions(checkpoint, {"t": live._Position(live._stamp(run.stat()), 0, [], 0, 0, b"")})
    live._write_positions(checkpoint, {})
    assert original.read_bytes() == b""
    if unsafe in {"file_link", "hard_link"}:
        assert path.samefile(original) and checkpoint.samefile(original)
    else:
        assert not list(parent.iterdir())


@pytest.mark.parametrize("damage", ["missing", "empty", "corrupt", "partial"])
def test_concurrent_metric_readers_recover_cache_and_resume_appends(tmp_path, damage):
    path = tmp_path / "metrics.jsonl"
    directory = tmp_path / "cache"
    path.write_bytes(b'{"step":1,"loss":7}\n')
    readers = [metrics.MetricIndex(path, directory) for _ in range(2)]
    first = readers[0].catalog("rl", None, None, 0)
    original = readers[0].database
    if damage == "missing":
        original.unlink()
        directory.rmdir()
    elif damage == "empty":
        original.write_bytes(b"")
    elif damage == "corrupt":
        original.write_bytes(b"damaged sqlite")
    else:
        with closing(sqlite3.connect(original)) as db:
            db.execute("DROP TABLE pages")
    damaged = original.read_bytes() if original.exists() else None
    with path.open("ab") as f:
        f.write(b'{"step":2,"reward":1}\n')

    barrier = threading.Barrier(2)

    def resume(reader):
        barrier.wait(10)
        return reader.catalog("rl", None, first["generation"], first["offset"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(resume, readers)
    assert readers[0].database == readers[1].database
    if damaged:
        assert original.read_bytes() == damaged and original != readers[0].database
    generation = left["generation"]
    assert generation == right["generation"] != first["generation"]
    assert left["series"] == right["series"] == [(0, "loss", "trainer", 0), (1, "reward", "trainer", 0)]
    assert readers[1].read(first["generation"], 0, first["offset"], [0]) is None
    with path.open("ab") as f:
        f.write(b'{"step":3,"loss":6}\n')
    after = readers[0].catalog("rl", None, generation, left["offset"])
    assert after["generation"] == generation and after["series"] == []
    data, end = readers[1].read(generation, left["offset"], after["offset"], [0])
    assert end == after["offset"] and data


@pytest.mark.parametrize("damage", ["gap", "tail", "short", "frame"])
def test_damaged_episode_column_never_returns_partial_values(tmp_path, monkeypatch, damage):
    import pyzstd

    monkeypatch.setattr(episodes, "_BATCH", 2)
    source = tmp_path / "episodes"
    source.write_bytes(b'{"arrival":1}\n' * 5)
    sources = (episodes.Source.capture(source),)
    table = episodes.EpisodeIndex(tmp_path / "db")
    with table.open(sources):
        assert table._column("arrival", 3).tolist() == [1, 1, 1]
    original = table.database
    with closing(sqlite3.connect(original)) as db, db:
        if damage in ("gap", "tail"):
            db.execute("DELETE FROM columns WHERE field='arrival' AND page=?", (1 if damage == "gap" else 2,))
        else:
            raw = pyzstd.compress(b"12345678") if damage == "short" else b"bad"
            db.execute("UPDATE columns SET data=? WHERE field='arrival' AND page=1", (raw,))
    saved = original.read_bytes()
    with pytest.raises(cache.InvalidCache), table.open(sources):
        table.arrivals(episodes.Filter())
    with table.open(sources):
        assert table.arrivals(episodes.Filter()).tolist() == [1] * 5
    assert original != table.database and saved == original.read_bytes()


@pytest.mark.parametrize("damage", ["head", "page"])
def test_invalid_metric_blob_recovers_on_next_catalog(tmp_path, damage):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"step":1,"loss":7}\n')
    index = metrics.MetricIndex(path, tmp_path / "cache")
    first = index.catalog("rl", None, None, 0)
    original = index.database
    with closing(sqlite3.connect(original)) as db, db:
        db.execute("UPDATE progress SET head=x'c1'" if damage == "head" else "UPDATE pages SET data=x'00c1'")
    saved = original.read_bytes()
    with pytest.raises(cache.InvalidCache):
        index.read(first["generation"], 0, first["offset"], [0])
    next_catalog = index.catalog("rl", None, None, 0)
    assert index.database != original and saved == original.read_bytes()
    assert first["generation"] != next_catalog["generation"]
    assert index.read(next_catalog["generation"], 0, next_catalog["offset"], [0])[0]


def test_indexes_bound_partial_appends_and_resume_large_rows(tmp_path, monkeypatch):
    path = tmp_path / "stream.index.jsonl"
    first = b'{"line":1,"id":"one"}\n'
    second = b'{"line":2,"chunk":1,"id":"two","trace_id":"t","info":"' + b"x" * cache.ROW_PROBE + b'"}\n'
    (tmp_path / "00000.jsonl").write_bytes(b'{"id":"one"}\n')
    (tmp_path / "00001.jsonl").write_bytes(b'{"id":"two"}\n')
    path.write_bytes(first)
    before = episodes.Source.capture(path, tmp_path)
    with path.open("ab") as f:
        f.write(second[:-1])
    index = episodes.EpisodeIndex(tmp_path / "episodes")
    summaries = series.SummaryIndex(tmp_path / "summaries")

    def observe(f, position):
        assert f.tell() <= before.size
        return cache.prefix_hash(f, position)

    with monkeypatch.context() as patch:
        patch.setattr(episodes, "prefix_hash", observe)
        with index.open((before,)), summaries.open(before) as rows:
            assert index.state.count == rows.state.count == 1
    partial = episodes.Source.capture(path, tmp_path)
    with index.open((partial,)), summaries.open(partial) as rows:
        assert index.state.cursors[0].position == rows.state.cursor.position == len(first)
    with path.open("ab") as f:
        f.write(b"\n")
    complete = episodes.Source.capture(path, tmp_path)
    with index.open((complete,)), summaries.open(complete) as rows:
        assert index.state.count == rows.state.count == 2
        assert index._records([1])[0]["id"] == "two"
        assert index._annotation_rows("t", (complete,), [0, len(first)])[0][1]["id"] == "two"


@pytest.mark.parametrize("route", ["episodes", "episodes/series", "episodes/1?compact=true"])
def test_replaced_index_never_supplies_rows_at_old_offsets(tmp_path, monkeypatch, route):
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import server

    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setitem(server._run_registry, "changing", tmp_path)
    stream = server.get_trace_stream(tmp_path)
    producer = server.get_annotations_dir(tmp_path) / "trainer"
    stream.mkdir(parents=True)
    producer.mkdir(parents=True)
    episode_path = server.get_index_path(stream)
    update_path = server.get_index_path(producer)
    episode_path.write_bytes(b'{"line":1,"id":"one","trace_ids":["t"]}\n')
    (stream / "00000.jsonl").write_bytes(b'{"id":"one","traces":[{"id":"t","nodes":[]}]}\n')
    update_path.write_bytes(b'{"trace_id":"t","info":{"step":1}}\n')
    with server.browse_index(tmp_path, stream) as table:
        sources = table.sources
    # The producer rotates between snapshot capture and opening a selected row.
    target = update_path if route.startswith("episodes/1") else episode_path
    replacement = tmp_path / "next"
    replacement.write_bytes(target.read_bytes().replace(b"one", b"two").replace(b'"step":1', b'"step":2'))
    replacement.replace(target)
    with TestClient(server.app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(server, "stream_sources", lambda *args: sources)
            assert client.get(f"/api/runs/changing/{route}").status_code == 409
        assert client.get(f"/api/runs/changing/{route}").status_code == 200


def test_damaged_bare_record_rebuilds_only_the_summary_index(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_bytes(b'{"id":"one"}\n')
    source = episodes.Source.capture(path)
    summaries = series.SummaryIndex(tmp_path / "summaries")
    table = episodes.EpisodeIndex(tmp_path / "episodes")
    with summaries.open(source) as rows:
        assert rows.at(0)[1]["id"] == "one"
    original = summaries.database
    with closing(sqlite3.connect(original)) as db, db:
        db.execute("UPDATE records SET data=x'ff'")
    with pytest.raises(cache.InvalidCache), summaries.open(source) as rows, table.open((source,), rows):
        pytest.fail("damaged summary reached the reader")
    assert summaries.database != original and table.database == tmp_path / "episodes"
    with summaries.open(source) as rows, table.open((source,), rows):
        assert rows.at(0)[1]["id"] == "one" and table.state.count == 1


def test_full_cache_preserves_single_generation(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"step":1,"loss":7}\n')
    index = metrics.MetricIndex(path, tmp_path / "cache")
    first = index.catalog("rl", None, None, 0)
    database = index.database
    with path.open("ab") as f:
        for i in range(1000):
            f.write(f'{{"step":{i + 2},"k{i}":1}}\n'.encode())

    connect = cache._connect

    def limit_pages(*args):
        db = connect(*args)
        size = db.execute("PRAGMA page_count").fetchone()[0]
        db.execute(f"PRAGMA max_page_count={size}")
        return db

    with monkeypatch.context() as m:
        m.setattr(cache, "_connect", limit_pages)
        with pytest.raises(sqlite3.OperationalError) as error:
            index.catalog("rl", None, first["generation"], first["offset"])
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    assert index.database == database
    after = index.catalog("rl", None, first["generation"], first["offset"])
    assert after["generation"] == first["generation"] and len(after["series"]) == 1000
