"""Damaged annotation fields must not take other token overlays offline."""

import msgspec
import pytest

from prime_rl.dashboard import projection, server, transcript
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.index import index_row
from prime_rl.monitors.file.traces.update import make_update, update_index_row


@pytest.mark.parametrize("located", [False, True])
@pytest.mark.parametrize(
    "broken",
    [
        {"entropies": 1},
        {"entropies": "bad"},
        {"entropies": [[0.5], [0.25]]},
        {"entropies": ["bad", 0.25]},
        {"entropies": [2**1400, 1]},
        {"token_advantages": {"k": 1}},
        {"token_advantages": 0.25},
        {"advantages": [{"value": 2}, 0]},
    ],
)
def test_partial_update_keeps_previous_values_and_later_corrections(tmp_path, monkeypatch, broken, located):
    monkeypatch.setitem(server._run_registry, "partial", tmp_path)
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server, "_signals", {})
    monkeypatch.setattr(projection, "_cache", {})
    if located:
        monkeypatch.setattr(transcript, "_BLOCK", 64)
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    node = {"token_ids": [8, 9], "mask": [True, True], "logprobs": [-1.5, -0.25]}
    ep = {"id": "ep", "traces": [{"id": "t", "nodes": [node]}]}
    encode = msgspec.json.encode
    (stream / "00000.jsonl").write_bytes(encode(ep) + b"\n")
    get_index_path(stream).write_bytes(encode(index_row(1, ep, 0, 0)) + b"\n")

    producer = get_annotations_dir(tmp_path) / "trainer"
    producer.mkdir(parents=True)
    body = producer / "00000.jsonl"
    prior = make_update("t", branches={0: {"advantages": [1, 2], "entropies": [3, 4]}})
    good = {"trainer_logprobs": [-0.5, -0.25]}
    info = {"advantage": 42} if "entropies" not in broken else {}
    update = make_update("t", info=info, branches={0: {**good, **broken}})
    initial = encode(prior) + b"\n"
    body.write_bytes(initial + encode(update) + b"\n")
    get_index_path(producer).write_bytes(
        encode(update_index_row(prior, 0, 0)) + b"\n" + encode(update_index_row(update, 0, len(initial))) + b"\n"
    )
    server.get_episode("partial", 1, compact=True, paged=True)

    def menu(previous=None):
        return msgspec.json.decode(server.signal_coverage("partial", 1, menu=True, previous=previous).body)

    first = menu()
    assert first["pending"]
    snap = server._token_snapshot("partial", 1, first["version"], 0)
    assert isinstance(snap, server.LocatedSignals) == located
    full = server.get_episode("partial", 1)["traces"][0]["nodes"][0]
    for signal, field, expected in [
        ("advantage", "advantages", [1, 2]),
        ("entropy", "entropies", [3, 4]),
        ("mismatch_kl", "trainer_logprobs", good["trainer_logprobs"]),
    ]:
        page = server.token_nodes("partial", 1, first["version"], 0, signal, [(0, 0)])
        assert msgspec.json.decode(page.body)[0][field] == full[field] == expected

    fixed = make_update("t", branches={0: {**good, "advantages": [2**72, -(2**78)]}})
    body.write_bytes(initial + encode(fixed) + b"\n")
    latest = menu(first["version"])
    assert not latest.get("pending")
    page = server.token_nodes("partial", 1, latest["version"], 0, "advantage", [(0, 0)])
    assert msgspec.json.decode(page.body)[0]["advantages"] == [2**72, -(2**78)]


@pytest.mark.parametrize(
    "info, restriction",
    [
        (True, None),
        ({"ship": 7}, None),
        ({"advantage": 2**1400}, None),
        ({"advantage": 1.0, "advantage_branches": 0}, []),
        ({"advantage": 1.0, "advantage_branches": [0, None, "1"]}, [0]),
    ],
)
def test_bad_branch_metadata_does_not_broaden_credit(tmp_path, info, restriction):
    good = {"index": 0, "trainer_logprobs": ["-0.25", "-0.5"]}
    row = {"trace_id": "t", "info": info, "branches": [good, {"index": "1", "entropies": [0.5]}]}
    (tmp_path / "00000.jsonl").write_bytes(msgspec.json.encode(row) + b"\n")
    files = server._AnnotationFiles()
    (clean,) = server._updates_at([(tmp_path, {"trace_id": "t"})], packed=True, files=files)
    assert files.pending and clean["branches"] == [good]
    assert clean["info"].get("advantage_branches") == restriction
    if restriction is None:
        assert clean["info"] == {}


@pytest.mark.parametrize("mode", ["empty", "complete", "truncated", "missing", "corrupt", "invalid"])
@pytest.mark.parametrize("restricted", [False, True])
def test_failed_binary_credit_preserves_previous_values(tmp_path, mode, restricted):
    import struct
    from copy import deepcopy

    from prime_rl.monitors.file.traces.update import fold_trace_updates

    nodes = [{"token_ids": [i], "parent": parent, "mask": [True]} for i, parent in enumerate((None, 0, 0))]
    trace = {"id": "t", "nodes": nodes}
    previous = make_update("t", info={"advantage": 0.125})
    info = {"advantage": 0.5}
    if restricted:
        info["advantage_branches"] = [0]
    ref = {"bin": 0, "offset": 0, "count": 2}
    values = struct.pack("<ff", -0.25, -0.75)
    binary = tmp_path / "00000.bin"
    if mode == "invalid":
        del ref["offset"]
    elif mode == "empty":
        ref["count"] = 0
        binary.write_bytes(b"")
    elif mode == "truncated":
        binary.write_bytes(values[:-1])
    elif mode == "corrupt":
        binary.with_suffix(".bin.zst").write_bytes(b"invalid compressed data")
    elif mode == "complete":
        binary.write_bytes(values)
    update = make_update("t", info=info, branches={1: {"advantages": ref, "entropies": [0.25, 0.375]}})
    (tmp_path / "00000.jsonl").write_bytes(msgspec.json.encode(update) + b"\n")
    rows = [(tmp_path, {"trace_id": "t"})]
    full = deepcopy(trace)
    fold_trace_updates(full, [previous, *server._updates_at(rows, packed=False)])
    files = server._AnnotationFiles()
    updates = server._updates_at(rows, packed=True, files=files)
    raw = msgspec.json.encode({"traces": [trace]}) + b"\n"
    index = server.SignalIndex(raw, lambda _: [previous, *updates], 0.1)
    expected = [0.125] * 3
    if mode == "complete":
        expected = [-0.25, 0.125, -0.75]
    elif mode == "empty":
        expected = [0.5, 0.5, 0.125 if restricted else 0.5]
    assert files.pending == (mode not in ("empty", "complete"))
    assert [node["advantages"][0] for node in full["nodes"]] == expected
    assert [index.page(0, i, "advantage")["advantages"][0] for i in range(3)] == expected
    assert index.page(0, 2, "entropy")["entropies"] == full["nodes"][2]["entropies"] == [0.375]


@pytest.mark.parametrize("sealed", [False, True])
def test_oversized_update_reads_exactly_one_record(tmp_path, sealed):
    from prime_rl.monitors.file.traces.chunks import open_chunk, seal

    path = tmp_path / "00000.jsonl"
    record = msgspec.json.encode({"trace_id": "t", "extra": "🚀"})
    block = 256 << 10
    lines = [record.ljust(n - 1) + b"\n" for n in (block - 1, block, block + 1, 4 * block + 50)]
    lines.append(record.ljust(block * 2))
    path.write_bytes(b"".join(lines))
    if sealed:
        seal(path)
    with open_chunk(tmp_path, 0) as stream:
        for expected in lines:
            assert server._annotation_line(stream) == expected
        assert not server._annotation_line(stream)


@pytest.mark.parametrize(
    "value, expected", [(None, True), (2**72, True), ("0.25", True), (2**1400, False), ({}, False)]
)
def test_column_validation_crosses_block_boundaries(value, expected):
    values = [0, 1.25, None, False] * 4096
    for i in (4095, 4096, len(values) - 1):
        values[i] = value
        assert server._signal_column(values) == expected
        values[i] = 0
