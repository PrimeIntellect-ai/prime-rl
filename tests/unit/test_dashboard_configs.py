"""Run header, attempt, and document parity for the dashboard config tab."""

import json
import os

import msgspec
import pytest
from fastapi.testclient import TestClient

from prime_rl.dashboard import configs, metadata, server
from prime_rl.utils.pathing import get_eval_plan_path


@pytest.fixture
def run(tmp_path, monkeypatch):
    path = tmp_path / "demo"
    (path / "configs").mkdir(parents=True)
    monkeypatch.setattr(server, "_run_registry", {"demo": path})
    return path


def test_header_projects_expected_episodes_and_preserves_plan_api(run):
    configs = run / "configs"
    (configs / "eval.json").write_text(
        json.dumps(
            {
                "model": "test",
                "source": [
                    {"name": "one", "env": {"taskset": {"id": "foo", "tasks": [{}, {}]}}, "group_size": 3},
                    {"env": {"taskset": {"id": "bar"}}, "select": {"limit": 17}},
                ],
            }
        )
    )
    plan = get_eval_plan_path(run)
    plan.parent.mkdir(parents=True)
    steps = {"one": {"0": 10, "32": 12}, "bar": {"0": 0}}
    plan.write_text(json.dumps(steps))
    header = server.run_meta(run, compact=True)
    assert header["model"] == "test" and header["env"] == "foo+bar"
    assert header["total_episodes"] == 23 and header["eval_totals"] == {"one": 6, "bar": 17}
    assert "eval_plan" not in header
    assert header.pop("eval_expected") == {"one": 22, "bar": 0}
    assert server.run_meta(run) == {**header, "eval_plan": steps}
    plan.write_bytes(b'{"one":')
    assert server.run_meta(run, compact=True)["eval_expected"] == {}
    assert server.run_meta(run)["eval_plan"] == {}
    plan.write_text('{"one":{"0":1}}')
    assert server.run_meta(run, compact=True)["eval_expected"] == {"one": 1}


def test_large_task_count_preserves_nested_values_and_dictionary_semantics(monkeypatch):
    monkeypatch.setattr(metadata, "_TASK_PAGE", 64)
    for n in range(64):
        giant = ["x" * n + '\\"[[{},]"]' * 32, list(range(100)), '{"quoted": ",,"}']
        tasks = [{"id": i} for i in range(128)] + [giant, 4, False, {"more": giant}]
        source = {"name": "mix", "env": {"taskset": {"tasks": tasks}}, "group_size": 2}
        assert metadata.header(msgspec.json.encode({"source": [source]}))["eval_totals"] == {"mix": 2 * len(tasks)}
    cases = [(b"[" + b" " * 128 + b"]", None), (b'{"a":1,"a":3,"b":[]}', 2), (b"[" + b"2," * 100 + b"1]", 101)]
    for raw, expected in cases:
        doc = b'{"source":[{"env":{"taskset":{"tasks":' + raw + b"}}}]}"
        assert metadata.header(doc)["total_episodes"] == expected


def test_header_handles_disappearing_stream_and_skips_catalog_projection(run, monkeypatch):
    (run / "configs" / "orchestrator.json").write_bytes(b'{"max_steps":7}')
    with monkeypatch.context() as check:
        check.setattr(metadata, "header", lambda _: pytest.fail("catalog decoded a config"))
        assert server.metric_catalog("demo").status_code == 200

    stream = server.get_trace_stream(run)
    index = server.get_index_path(stream)
    index.parent.mkdir(parents=True)
    index.write_bytes(b"{}\n")
    assert not server.run_meta(run, compact=True, progress=False)["has_traces"]
    assert server.run_meta(run)["last_step"] is None
    stream.mkdir()
    assert server.run_meta(run, compact=True, progress=False)["has_traces"]


def test_first_metric_rechecks_copy_with_preserved_mtime_and_handles_rotation(run):
    from types import SimpleNamespace

    path = run / "metrics.jsonl"
    path.write_bytes(b'{"time":11}\n')
    # Simulate a copy preserving file size, mtime and inode, without
    # depending on the host filesystem's timestamp resolution.
    info = SimpleNamespace(st_mode=path.stat().st_mode, st_dev=1, st_ino=2, st_size=12, st_mtime_ns=3, st_ctime_ns=4)
    assert server.metric_start(path, "rl", run, info) == 11
    path.write_bytes(b'{"time":12}\n')
    info.st_ctime_ns += 1
    assert server.metric_start(path, "rl", run, info) == 12
    info.st_ctime_ns += 1
    path.unlink()
    assert server.metric_start(path, "rl", run, info) == run.stat().st_mtime


def test_eval_header_projects_task_pages_through_a_config_rotation(run, monkeypatch):
    path = run / "configs" / "eval.json"
    item = msgspec.json.encode({"prompt": [{"text": 'literal \\"tasks\\":[1,2]'}, {"text": "]},["}]})
    tasks = b"[" + (item + b",") * 12000 + b"null]"
    raw = (
        b'{"source":[{"name":"big","group_size":2,"env":{"taskset":{"tasks":'
        + tasks
        + b'}}},{"name":"selected","select":{"limit":7},"env":{"taskset":{"tasks":'
        + tasks
        + b'}}},{"name":"last","env":{"taskset":{"tasks":'
        + tasks
        + b',"tasks":[1,2]}}}]}'
    )
    path.write_bytes(raw)
    assert metadata.project(path, metadata.header)["eval_totals"] == {"big": 24002, "selected": 7, "last": 2}
    path.write_bytes(raw[:-5])
    assert metadata.project(path, metadata.header) == {}

    # Replace the file after the first page has been read. The projection
    # must belong to one version, including the fields after the tasks.
    path.write_bytes(raw)
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b'{"model":"new","max_steps":31}')
    first = metadata._task_prefix

    def rotate(*args, **kwargs):
        if replacement.exists():
            replacement.replace(path)
        return first(*args, **kwargs)

    monkeypatch.setattr(metadata, "_task_prefix", rotate)
    assert metadata.project(path, metadata.header)["model"] == "new"
    assert metadata.project(path, metadata.header)["max_steps"] == 31


def test_config_metadata_cache_is_bounded_and_invalidated(run, monkeypatch):
    monkeypatch.setattr(metadata, "_LIMIT", 4)
    monkeypatch.setattr(metadata, "_cache", metadata.OrderedDict())
    parent = run / "configs"
    for i in range(9):
        path = parent / f"env-{i}.json"
        path.write_text('{"max_steps":13}')
        assert metadata.project(path, metadata.header)["max_steps"] == 13
    assert len(metadata._cache) == 4
    huge = parent / "huge.json"
    huge.write_text(json.dumps({"model": "s" * (metadata._MAX_BYTES + 1)}))
    assert len(metadata.project(huge, metadata.header)["model"]) == metadata._MAX_BYTES + 1
    assert (huge, metadata.header) not in metadata._cache
    stat = path.stat()
    other = parent / "other"
    other.write_text('{"max_steps":25}')
    os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    other.replace(path)
    assert metadata.project(path, metadata.header)["max_steps"] == 25
    (parent / "trainer.json").write_text('{"model":{"name":"trainer"},"loss":{"type":"ipo","eps":0.01}}')
    (parent / "orchestrator.json").write_text(" {\n } ")
    assert server.run_meta(run)["model"] == "trainer"
    assert server.ipo_eps(run) == 0.01


@pytest.mark.parametrize("kind", ["configs", "logs"])
def test_copy_without_latest_symlink_and_attempt_selection(run, kind):
    parent = run / kind
    for i in [2, 5, 12]:
        (parent / f"attempt_{i}").mkdir(parents=True)
    (parent / "attempt_22").touch()
    latest = parent / "latest"
    latest.mkdir()
    get = server.list_configs if kind == "configs" else server.list_logfiles
    assert get("demo")["attempts"] == [2, 5, 12]
    assert get("demo")["attempt"] == 12
    latest.rmdir()
    latest.symlink_to("attempt_5")
    assert get("demo")["attempt"] == 5
    assert get("demo", attempt="2")["attempt"] == 2
    with pytest.raises(server.HTTPException) as exc:
        get("demo", attempt="no")
    assert exc.value.status_code == 400


def test_config_stream_pins_open_file_and_preserves_raw_bytes(run):
    import asyncio

    path = run / "configs" / "rl.toml"
    block = 256 << 10
    source = b"x" * (block - 1) + b"\r\n\xff" + b"y" * (block - 3) + b"\r\r\nend"
    expected = source.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    path.write_bytes(source)
    url = "/api/runs/demo/config/content?file=rl.toml"
    with TestClient(server.app) as client:
        for codec in ("gzip", "identity"):
            response = client.get(url, headers={"Accept-Encoding": codec})
            assert response.status_code == 200
            assert response.content == expected
            assert response.headers["content-type"] == "text/plain; charset=utf-8"
            assert "content-length" not in response.headers

        streaming = server.config_content("demo", path.name)
        replacement = run / "new"
        replacement.write_bytes(b"fresh\r\n")
        replacement.replace(path)
        chunks = []

        async def send(message):
            if message["type"] == "http.response.body":
                chunks.append(message["body"])

        asyncio.run(streaming.stream_response(send))
        assert b"".join(chunks) == expected
        response = client.get(url)
        assert response.content == b"fresh\n"
        assert response.headers["content-length"] == "6"


def test_config_disconnect_during_a_read_closes_after_the_read_returns():
    import asyncio
    import threading

    reading, release, closed = threading.Event(), threading.Event(), threading.Event()

    def parts():
        try:
            yield b"first"
            reading.set()
            release.wait(3)
            yield b"second"
        finally:
            closed.set()

    async def cancel():
        async def send(message):
            pass

        response = server._DocumentStream(parts(), "text/plain")
        task = asyncio.create_task(response.stream_response(send))
        try:
            assert await asyncio.to_thread(reading.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        assert await asyncio.to_thread(closed.wait, 2)

    asyncio.run(cancel())


def test_resolved_stream_preserves_json_and_rejects_invalid_sources(run):
    base = run / "configs" / "resolved"
    (base / "envs").mkdir(parents=True)
    # Split a UTF-8 sequence between validation chunks and keep original number spellings.
    valid = b'{"data":"' + b"a" * ((128 << 10) - 10) + '🚀", "n": 1e-5}'.encode()
    (base / "trainer.json").write_bytes(valid)
    (base / "envs" / 'a".json').write_bytes(b'{"x":1}')
    (base / "truncated.json").write_bytes(valid[:-1])
    (base / "invalid.json").write_bytes(valid.replace("🚀".encode(), b"\xff"))
    expected = {
        "trainer": msgspec.Raw(msgspec.json.format(valid.decode(), indent=-1).encode()),
        'envs/a"': {"x": 1},
        "invalid": {},
        "truncated": {},
    }
    with TestClient(server.app) as client:
        response = client.get("/api/runs/demo/config/content?file=resolved", headers={"Accept-Encoding": "identity"})
        assert response.status_code == 200
        assert response.content == msgspec.json.encode(expected)
        assert "content-length" not in response.headers


@pytest.mark.parametrize("file", ["rl.toml", "command.txt", "trainer.json"])
def test_config_preview_defers_file_replaced_between_stat_and_read(run, monkeypatch, file):
    path = run / "configs" / file
    path.write_text("{}")
    large = run / "new"
    large.write_text('"' + "x" * (256 << 10) + '"')
    original = type(path).open

    def replace(target, *args, **kwargs):
        if target == path and large.exists():
            large.replace(path)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(type(path), "open", replace)
    listing = server.list_configs("demo", preview=True)
    name = "resolved" if file.endswith(".json") else file
    assert name in listing["files"] and name not in listing["content"]
    assert not large.exists()


def test_manifest_previews_small_files_and_defers_large_ones(run):
    parent = run / "configs" / "attempt_1"
    base = parent / "resolved"
    (base / "envs" / "train").mkdir(parents=True)
    (parent / "rl.toml").write_bytes(b"max_steps = 23\r\n")
    (parent / "trainer.toml").touch()
    (parent / "command.txt").write_text("uv run rl @ rl.toml")
    (base / "envs" / "train" / "abc.json").write_text('{"test":"ü"}')
    (base / "trainer.json").write_text('{"loss":"mse"}')
    (base / "inference.json").write_text('{"partial":')
    doc = {"trainer": {"loss": "mse"}, "inference": {}, "envs/train/abc": {"test": "ü"}}
    with TestClient(server.app) as client:
        root = "/api/runs/demo/config"
        listing = client.get(root + "s").json()
        assert listing == {
            "attempt": 1,
            "attempts": [1],
            "files": ["rl.toml", "trainer.toml", "resolved", "command.txt"],
        }
        preview = client.get(root + "s?preview=true").json()["content"]
        assert preview["rl.toml"] == "max_steps = 23\n"
        assert preview["command.txt"] == "uv run rl @ rl.toml"
        assert preview["resolved"] == msgspec.json.encode(doc).decode()
        assert client.get(root + "/content?file=resolved").json() == doc
        assert client.get(root + "?file=resolved").json()["content"] == preview["resolved"]
        huge = base / "orchestrator.json"
        for tag in ("one", "two"):
            doc["orchestrator"] = {tag: ["🚀"] * 40000}
            huge.write_text(json.dumps(doc["orchestrator"]))
            assert "resolved" not in client.get(root + "s?preview=true").json()["content"]
            assert client.get(root + "/content?file=resolved").json() == doc
            for _ in range(2):
                assert json.loads(client.get(root + "?file=resolved").json()["content"]) == doc
        assert len(configs._cache) <= 4
        assert client.get(root + "/content?file=missing.toml").status_code == 404
