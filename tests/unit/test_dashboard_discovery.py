"""Discovery must notice changing runs without changing live links."""

import json
import os
from pathlib import Path

import pytest

from prime_rl.dashboard import server
from prime_rl.dashboard.discovery import Discovery


@pytest.fixture
def roots(tmp_path, monkeypatch):
    dirs = [tmp_path / "a" / "outputs", tmp_path / "b" / "outputs", tmp_path / "other"]
    for root in dirs:
        root.mkdir(parents=True)
    monkeypatch.setattr(server, "output_dirs", dirs)
    monkeypatch.setattr(server, "isolated", True)
    monkeypatch.setattr(server, "_discovery", Discovery())
    monkeypatch.setattr(server, "_run_registry", {})
    return dirs


def test_daemon_probe_checks_instance_without_discovery(roots, tmp_path, monkeypatch):
    from io import BytesIO
    from urllib.response import addinfourl

    from fastapi.testclient import TestClient

    from prime_rl.entrypoints import dashboard as launcher

    base = "http://localhost:7788"
    record = tmp_path / "daemon.json"
    monkeypatch.setattr(launcher, "STATE_DIR", tmp_path)
    monkeypatch.setattr(launcher, "DAEMON_FILE", record)
    monkeypatch.setattr(server, "DAEMON_FILE", record)
    record.write_text("[]")
    assert server.claim_daemon(base)
    info = json.loads(record.read_text())
    paths = []

    with TestClient(server.app) as client:

        def probe(url, timeout):
            paths.append(url.removeprefix(base))
            response = client.get(url, headers={"accept-encoding": "identity"})
            return addinfourl(BytesIO(response.content), response.headers, url, code=response.status_code)

        monkeypatch.setattr(launcher.urllib.request, "urlopen", probe)
        with monkeypatch.context() as blocked:
            blocked.setattr(server, "_catalog", lambda: pytest.fail("health must not scan runs"))
            assert launcher.find_daemon() == info
            record.write_text(json.dumps({**info, "instance": "stale"}))
            assert launcher.find_daemon() is None
            server.release_daemon()
            assert record.exists()
            assert paths == ["/api/health", "/api/health"]

        legacy = {"pid": os.getpid(), "url": base}
        record.write_text(json.dumps(legacy))
        assert launcher.find_daemon() == legacy
        assert paths[-1] == "/api/runs?selected="
        assert server.claim_daemon(base)
        server.release_daemon()
        assert launcher.find_daemon() is None


def test_cli_registers_canonical_dirs_without_rescanning_registry(roots, tmp_path, monkeypatch, capsys):
    import sys

    from prime_rl.entrypoints import dashboard as launcher

    first, second, _ = roots
    alias = tmp_path / "alias"
    alias.symlink_to(first)
    registry = tmp_path / "dirs.json"
    registry.write_text(json.dumps([str(second)]))
    monkeypatch.setattr(launcher, "STATE_DIR", tmp_path)
    monkeypatch.setattr(launcher, "DIRS_FILE", registry)
    monkeypatch.setattr(server, "_view_url", "")
    monkeypatch.setattr(server, "set_proc_title", lambda name: None)
    monkeypatch.setattr(server, "claim_daemon", lambda url: False)
    monkeypatch.setattr(server, "free_port", lambda host, port: port)
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **kwargs: None)
    monkeypatch.setattr(server, "tracked_dirs", lambda: pytest.fail("already have a valid CLI root"))
    monkeypatch.setattr(sys, "argv", ["dashboard", str(alias), str(tmp_path / "missing")])
    server.main()
    assert server.output_dirs == [alias]
    assert json.loads(registry.read_text()) == [str(second), str(first.resolve())]
    output = capsys.readouterr()
    assert str(first.resolve()) in output.out
    assert "does not exist" in output.err


def test_registration_repairs_malformed_registry_and_keeps_valid_paths(roots, tmp_path, monkeypatch):
    from prime_rl.entrypoints import dashboard as launcher

    first, second, third = map(Path.resolve, roots)
    registry = tmp_path / "dirs.json"
    monkeypatch.setattr(launcher, "STATE_DIR", tmp_path)
    monkeypatch.setattr(launcher, "DIRS_FILE", registry)
    monkeypatch.setattr(server, "DIRS_FILE", registry)
    for malformed in (None, 15, "bad", {"path": "bad"}):
        registry.write_text(json.dumps(malformed))
        launcher.register_dirs([first, first])
        assert server.registered_dirs() == [first]

    registry.write_text(json.dumps([str(second), None, [], 15, str(first), {}, str(second)]))
    launcher.register_dirs([first])
    assert server.registered_dirs() == [second, first]
    launcher.register_dirs([first, third, third])
    assert server.registered_dirs() == [second, first, third]
    inode = registry.stat().st_ino
    launcher.register_dirs([third, second, first])
    assert registry.stat().st_ino == inode


def test_registry_skips_aliases_but_keeps_distinct_project_roots(roots, tmp_path, monkeypatch):
    first, second, other = roots
    alias = tmp_path / "alias"
    alias.symlink_to(first)
    monkeypatch.setattr(server, "isolated", False)
    monkeypatch.setattr(server, "output_dirs", [first])
    monkeypatch.setattr(server, "registered_dirs", lambda: [first, alias, second, tmp_path / "missing", other])
    assert server.tracked_dirs() == roots
    alias.unlink()
    alias.symlink_to(other)
    assert server.tracked_dirs() == [first, alias, second, other]


def test_slow_multiple_roots_preserve_aliases_and_large_root_order(roots, tmp_path, monkeypatch):
    import itertools

    from prime_rl.dashboard import discovery

    dirs = [tmp_path / f"project-{i}" / "outputs" for i in range(16)]
    for base in dirs:
        (base / "run" / "configs").mkdir(parents=True)
    for i in range(130):
        (dirs[-1] / f"job-{i}" / "logs").mkdir(parents=True)
    alias = tmp_path / "link"
    alias.symlink_to(dirs[0])
    monkeypatch.setattr(server, "output_dirs", dirs[:8])
    monkeypatch.setattr(server, "isolated", False)
    monkeypatch.setattr(server, "registered_dirs", lambda: dirs[8:] + [alias])
    expected = Discovery().scan(dirs)
    monkeypatch.setattr(discovery, "monotonic", itertools.count().__next__)
    found = server._catalog()
    assert found.names == expected.names and found.references == expected.references
    assert server._catalog() is found

    def no_workers(*, max_workers):
        raise RuntimeError("thread limit")

    monkeypatch.setattr(discovery, "ThreadPoolExecutor", no_workers)
    alias.unlink()
    alias.symlink_to(roots[0])
    (roots[0] / "added" / "logs").mkdir(parents=True)
    assert server.scan_runs()["added"] == alias / "added"
    assert server._directory_label() == ", ".join(str(path.resolve()) for path in dirs[:8])


def test_queued_refreshes_share_a_scan_fresh_enough_for_all(roots, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    captured, resume = threading.Event(), threading.Event()
    arrived = threading.Barrier(4)
    lock, scan = server._discovery_lock, server._discovery.scan
    scans = []

    class Queue:
        def __enter__(self):
            if captured.is_set():
                arrived.wait(timeout=5)
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def paused(bases):
        page = scan(bases)
        scans.append(page)
        if len(scans) == 1:
            captured.set()
            assert resume.wait(timeout=5)
        return page

    monkeypatch.setattr(server, "_discovery_lock", Queue())
    monkeypatch.setattr(server._discovery, "scan", paused)
    with ThreadPoolExecutor(max_workers=4) as pool:
        before = pool.submit(server.scan_runs)
        assert captured.wait(timeout=5)
        (roots[0] / "new" / "logs").mkdir(parents=True)
        queued = [pool.submit(server.scan_runs) for _ in range(3)]
        arrived.wait(timeout=5)
        resume.set()
        assert before.result() == {}
        assert all(job.result() == {"new": roots[0] / "new"} for job in queued)
        assert len(scans) == 2


def test_terminal_starts_serving_before_a_slow_listing_and_reuses_browser_scans(roots, monkeypatch):
    import sys
    import threading
    from unittest.mock import Mock

    first = roots[0]
    (first / "demo" / "configs").mkdir(parents=True)
    entered, release = threading.Event(), threading.Event()
    scan = server._discovery.scan
    live = Mock()

    def slow(bases):
        entered.set()
        assert release.wait(timeout=3)
        return scan(bases)

    def serve(*args, **kwargs):
        assert entered.wait(timeout=3)
        release.set()

    monkeypatch.setattr(server._discovery, "scan", slow)
    monkeypatch.setattr(server, "_view_url", "")
    monkeypatch.setattr(server, "set_proc_title", lambda name: None)
    monkeypatch.setattr(server, "free_port", lambda host, port: port)
    monkeypatch.setattr(server.uvicorn, "run", serve)
    monkeypatch.setattr("rich.live.Live", lambda *args, **kwargs: live)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys, "argv", ["dashboard", "--isolated", str(first)])
    server.main()
    live.stop.assert_called_once()
    assert "demo" in live.update.call_args.args[0].plain

    (first / "next" / "logs").mkdir(parents=True)
    assert "next" in server._catalog().paths
    monkeypatch.setattr(server._discovery, "scan", lambda bases: pytest.fail("redundant terminal scan"))
    assert "next" in server._catalog(terminal=True).paths


def test_marker_changes_and_symlink_targets(roots, tmp_path):
    first, _, _ = roots
    path = first / "run"
    path.mkdir()
    (first / ".hidden" / "configs").mkdir(parents=True)
    (first / "file").touch()
    assert not server.scan_runs()
    (path / "logs").mkdir()
    found = server._catalog()
    assert found.paths == {"run": path}
    assert server._catalog() is found
    (path / "logs").rmdir()
    assert not server.scan_runs()
    target = tmp_path / "external"
    (path / "configs").symlink_to(target)
    assert not server.scan_runs()
    (path / "logs").symlink_to(tmp_path / "other-target")
    missing = server._catalog()
    assert not missing.paths
    assert server._catalog() is missing
    target.mkdir()
    linked = server._catalog()
    assert linked.paths == {"run": path}
    assert server._catalog() is linked
    target.rmdir()
    assert not server.scan_runs()
    (tmp_path / "other-target").mkdir()
    assert server.scan_runs() == {"run": path}
    (path / "monitors").mkdir()
    (tmp_path / "other-target").rmdir()
    fallback = server._catalog()
    assert fallback.paths == {"run": path}
    target.mkdir()
    assert server._catalog() is fallback


def test_discovery_preserves_wide_stat_fields_and_shared_path_spelling(roots):
    from types import SimpleNamespace

    from prime_rl.dashboard import discovery

    root = roots[0] / ".." / "outputs"
    path = root / "demo"
    (path / "configs").mkdir(parents=True)
    info = SimpleNamespace(st_dev=1, st_ino=2**95, st_mtime=0.0, st_mtime_ns=2**70, st_ctime_ns=0)
    entry = SimpleNamespace(path=str(path), name=path.name, stat=lambda: info)
    first = discovery._inspect(entry, None, str(root))
    assert str(first.path) == str(path)
    assert discovery._inspect(entry, first, str(root)) is first
    info.st_mtime_ns += 1
    assert discovery._inspect(entry, first, str(root)) is not first


def test_slow_discovery_and_serial_fallback_match(roots, monkeypatch):
    from prime_rl.dashboard import discovery

    first = roots[0]
    for i in range(160):
        (first / f"job-{i}" / "logs").mkdir(parents=True)
    expected = Discovery().scan([first])
    monkeypatch.setattr(discovery, "monotonic", iter(range(12)).__next__)
    slow = Discovery()
    assert slow.scan([first]).paths == expected.paths
    assert slow.scan([first]).references == expected.references

    def no_workers(*, max_workers):
        assert max_workers <= 4
        raise RuntimeError("thread limit")

    monkeypatch.setattr(discovery, "ThreadPoolExecutor", no_workers)
    (first / "job-93" / "logs").rmdir()
    (first / "added" / "configs").mkdir(parents=True)
    result = slow.scan([first])
    assert "job-93" not in result.paths and result.paths["added"] == first / "added"
    assert len(result.paths) == 160
    assert slow.scan([first]) is result


def test_qualify_same_basename_preserving_existing_winner(roots):
    for root in roots:
        (root / "job" / "monitors").mkdir(parents=True)
    (roots[2] / "outputs@2:job" / "logs").mkdir(parents=True)
    registry = server.scan_runs()
    assert registry["outputs:job"] == roots[1] / "job"
    assert registry["other:job"] == roots[2] / "job"
    assert registry["outputs@2:job"] == roots[2] / "outputs@2:job"
    assert len(registry) == 4
    assert roots[0] / "job" in registry.values()
    for key, path in registry.items():
        assert server.get_run_dir(key) == path
    assert "job" not in registry


def test_config_lookup_reads_one_attempt_and_follows_rotation(roots, monkeypatch):
    run = roots[0] / "job"
    configs = run / "configs"
    for number in (2, 7):
        (configs / f"attempt_{number}").mkdir(parents=True)
    link = configs / "latest"
    link.symlink_to("../elsewhere/attempt_2")
    with monkeypatch.context() as patch:
        patch.setattr(server, "config_attempt_numbers", lambda _: pytest.fail("unexpected directory scan"))
        assert server.config_attempt_dir(run) == (configs / "attempt_2", 2)
        assert server.config_attempt_dir(run, "7") == (configs / "attempt_7", 7)
        link.unlink()
        link.symlink_to("attempt_7")
        assert server.config_attempt_dir(run)[1] == 7
    link.unlink()
    assert server.config_attempt_dir(run)[1] == 7
    (configs / "attempt_7").rmdir()
    assert server.config_attempt_dir(run)[1] == 2
    target = roots[1] / "external"
    (configs / "attempt_9").symlink_to(target)
    assert server.config_attempt_dir(run)[1] == 2
    target.mkdir()
    assert server.config_attempt_dir(run)[1] == 9
    target.rmdir()
    assert server.config_attempt_dir(run)[1] == 2


def test_picker_version_tracks_order_but_always_refreshes_header(roots):
    first = roots[0]
    for n in ["z", "a", 'b"name']:
        path = first / n
        (path / "configs").mkdir(parents=True)
        os.utime(path, (100, 100))
    initial = json.loads(server.picker("z").body)
    assert initial["names"] == ["a", 'b"name', "z"]
    assert initial["current"]["name"] == "z"
    assert initial["current"]["type"] == "other"
    (first / "z/configs/sft.json").write_text('{"model":"test-run"}')
    next_page = json.loads(server.picker("z", initial["version"]).body)
    assert "names" not in next_page
    assert next_page["current"]["model"] == "test-run"
    assert next_page["current"]["type"] == "sft"
    os.utime(first / "z", (150, 150))
    moved = json.loads(server.picker("missing", initial["version"]).body)
    assert moved["version"] != initial["version"]
    assert moved["names"] == ["z", "a", 'b"name']
    assert moved["current"]["name"] == "z"
    assert [r["name"] for r in server.list_runs(selected="a")["runs"]] == moved["names"]
    assert all("last_step" in r for r in server.list_runs()["runs"])


def test_active_picker_follows_directory_across_name_collisions(roots, monkeypatch):
    a, b, other = roots
    selected = a / "job"
    (selected / "configs").mkdir(parents=True)
    page = json.loads(server.picker("job").body)
    ref = page["current"]["run_ref"]
    assert ref == server.get_run("job", progress=False, compact=True)["run_ref"]
    assert "run_ref" not in server.get_run("job")
    (other / "job" / "logs").mkdir(parents=True)
    assert json.loads(server.picker("job", ref=ref).body)["current"]["name"] == "outputs:job"
    (b / "job" / "logs").mkdir(parents=True)
    current = json.loads(server.picker("outputs:job", ref=ref).body)["current"]
    assert current["name"] == "outputs@2:job"
    assert current["run_ref"] == ref
    assert server.get_run_dir("outputs:job") == b / "job"
    with monkeypatch.context() as patch:
        patch.setattr(server, "scan_runs", lambda: pytest.fail("active reads should not rescan the catalog"))
        assert server.get_run_dir(ref) == selected
        with pytest.raises(server.HTTPException, match="not found"):
            server.validate_view_command({"run": ref})
        # A stale snapshot must not redirect a page to a replacement directory.
        selected.rename(a / "moved")
        (selected / "configs").mkdir(parents=True)
        with pytest.raises(server.HTTPException, match="no longer available"):
            server.get_run_dir(ref)
    missing = json.loads(server.picker(current["name"], ref=ref).body)
    assert missing["missing"] and "current" not in missing
    (selected / "configs").rmdir()
    selected.rmdir()
    (a / "moved").rename(selected)
    assert json.loads(server.picker(ref=ref).body)["current"]["run_ref"] == ref
    monkeypatch.setattr(server, "output_dirs", roots[1:])
    assert json.loads(server.picker(ref=ref).body)["missing"]
    with pytest.raises(server.HTTPException, match="no longer available"):
        server.get_run_dir(ref)


def test_private_read_can_warm_a_restarted_server_once(roots, monkeypatch):
    selected = roots[0] / "job"
    (selected / "logs").mkdir(parents=True)
    ref = json.loads(server.picker("job").body)["current"]["run_ref"]
    monkeypatch.setattr(server, "_discovery", Discovery())
    monkeypatch.setattr(server, "_run_registry", {})
    assert server.get_run_dir(ref) == selected
    monkeypatch.setattr(server._discovery, "scan", lambda _: pytest.fail("unexpected rescan"))
    assert server.get_run_dir(ref) == selected
    with pytest.raises(server.HTTPException, match="no longer available"):
        server.get_run_dir("." + "0" * 32)


def test_active_reference_handles_dot_root_and_symlink_rotation(roots, monkeypatch):
    first, second, _ = roots
    for base in (first, second):
        (base / "job" / "configs").mkdir(parents=True)
    monkeypatch.chdir(first)
    monkeypatch.setattr(server, "output_dirs", [Path(".")])
    ref = json.loads(server.picker().body)["current"]["run_ref"]
    assert server.get_run_dir(ref) == Path("job")
    assert json.loads(server.picker(ref=ref).body)["current"]["name"] == "job"

    link = first / "active"
    link.symlink_to(first / "job")
    current = json.loads(server.picker("active").body)["current"]
    assert current["run_ref"] != ref
    link.unlink()
    link.symlink_to(second / "job")
    with pytest.raises(server.HTTPException, match="no longer available"):
        server.get_run_dir(current["run_ref"])
    assert json.loads(server.picker(ref=current["run_ref"]).body)["missing"]
    assert json.loads(server.picker("active").body)["current"]["run_ref"] != current["run_ref"]


def test_early_request_identifies_the_directory_actually_read(roots):
    from fastapi.testclient import TestClient

    first, second, other = roots
    for root in (first, other):
        (root / "job" / "logs").mkdir(parents=True)
    with TestClient(server.app) as client:
        url = "/api/runs/outputs:job/reports"
        headers = {"X-Prime-Prefetch": "1"}
        assert "X-Prime-Run" not in client.get(url).headers
        early = client.get(url, headers=headers)
        assert early.status_code == 200
        (second / "job" / "logs").mkdir(parents=True)
        current = json.loads(server.picker("outputs:job").body)["current"]
        assert early.headers["X-Prime-Run"] != current["run_ref"]
        assert server.get_run_dir(early.headers["X-Prime-Run"]) == first / "job"
        assert client.get(url, headers=headers).headers["X-Prime-Run"] == current["run_ref"]


def test_comparison_tracks_one_source_after_alias_reassignment(roots, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "state")
    first, second, other = roots

    def add(root, step):
        monitor = root / "job" / "monitors" / "file"
        monitor.mkdir(parents=True)
        row = {"step": step, "time": 100, "producer": "trainer", "loss": 0.5}
        (monitor / "metrics.jsonl").write_text(json.dumps(row) + "\n")

    add(first, 7)
    add(other, 12)
    with TestClient(server.app) as client:
        active = json.loads(server.picker("other:job").body)["current"]["run_ref"]
        path = "/api/runs/outputs:job/metrics/catalog"
        peer = client.get(path, params={"compare": "true", "compact": "true"}).json()
        assert peer["max_step"] == 7
        ref = peer["run_ref"]
        add(second, 39)
        page = client.post("/api/picker", params={"ref": active}, json=[ref, "invalid"]).json()
        assert page["peers"] == {ref: "outputs@2:job"}
        assert page["current"]["name"] == "other:job"
        assert client.get(f"/api/runs/{ref}/metrics/catalog").json()["max_step"] == 7
        public = client.get(path).json()
        assert "run_ref" not in public and public["max_step"] == 39
