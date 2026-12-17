import verifiers.v1 as vf

from prime_rl.dashboard.server import project_episode_timeline
from prime_rl.monitors.file.traces.index import index_record, index_row, summarize_episode


def _node(
    parent: int | None,
    timestamp: float,
    semantic_parents: list[dict] | None = None,
    message: dict | None = None,
) -> dict:
    return {
        "parent": parent,
        "semantic_parents": semantic_parents or [],
        "timestamp": timestamp,
        "message": message or {"role": "assistant", "content": f"node {timestamp}"},
    }


def _call(
    node: int,
    start: float,
    end: float,
    *,
    prompt_tokens: int = 100,
    cached_tokens: int = 20,
) -> dict:
    return {
        "node": node,
        "time": {"start": start, "end": end},
        "usage": {
            "prompt_tokens": prompt_tokens,
            "cached_input_tokens": cached_tokens,
            "completion_tokens": 10,
        },
    }


def _episode(nodes: list[dict], calls: list[dict]) -> dict:
    return {
        "traces": [
            {
                "nodes": nodes,
                "calls": calls,
                "is_completed": True,
                "agent": {"name": "root", "config": {"model": "test-model"}},
                "timing": {"agent": {"start": 0.0, "end": 10.0}},
            }
        ]
    }


def test_episode_summary_excludes_copied_assistant_context_from_turns() -> None:
    response = {"role": "assistant", "content": "Search the property details"}
    nodes = [
        {"parent": None, "message": {"role": "user", "content": "Find a property"}},
        {"parent": 0, "message": response, "sampled": True},
        {"parent": 0, "message": response.copy(), "sampled": False},
        {"parent": 2, "message": {"role": "tool", "tool_call_id": "call-0", "content": "Property details"}},
        {"parent": 3, "message": {"role": "assistant", "content": "Found it"}, "sampled": True},
        {"parent": 0, "message": response.copy()},
    ]
    task = {"type": "Task", "data": {"idx": 0}}
    trace = {"task": task, "agent": {"config": {}}}
    episode = vf.WireEpisode.model_validate(
        {
            "task": task,
            "traces": [
                {**trace, "nodes": nodes},
                {**trace, "nodes": [{"parent": None, "message": response.copy(), "sampled": True}]},
            ],
        }
    )

    assert summarize_episode(1, episode.to_record())["turns"] == 3
    assert index_row(1, index_record(episode), chunk=0, offset=0)["turns"] == 3


def test_semantic_timeline_keeps_order_for_backwards_and_competing_links():
    # These links only become eligible on later passes. The compaction
    # reaches node 1 before the earlier-listed call from node 0 can do so.
    nodes = [
        _node(None, 0, [{"node": 2, "type": "subagent_call"}]),
        _node(0, 1, [{"node": 0, "type": "subagent_call"}, {"node": 5, "type": "compaction"}]),
        _node(1, 2, [{"node": 4, "type": "subagent_call"}]),
        _node(2, 3, [{"node": 5, "type": "subagent_call"}]),
        _node(3, 4, [{"node": 5, "type": "subagent_call"}]),
        _node(4, 5),
    ]
    calls = [_call(i, i, i + 0.5) for i in reversed(range(6))]
    result = project_episode_timeline(_episode(nodes, calls))
    contexts = [lane["context"] for lane in result["semantic_lanes"] if "context" in lane]
    assert [(c["agent"], c["index"]) for c in contexts] == [
        ("subagent 4", 0),
        ("root", 1),
        ("subagent 3", 0),
        ("subagent 1", 0),
        ("subagent 2", 0),
        ("root", 0),
    ]
    spans = [s for s in result["lanes"][1]["spans"] if s["track"] == "activity"]
    assert [s["node_index"] for s in spans] == list(range(6))
    assert [s["label"] for s in spans] == [f"turn {n}" for n in range(6, 0, -1)]


def test_semantic_timeline_projects_concurrent_fork_join() -> None:
    nodes = [
        _node(None, 0.0),
        _node(0, 2.0),
        _node(0, 4.0, [{"node": 1, "type": "subagent_call"}]),
        _node(0, 4.1, [{"node": 1, "type": "subagent_call"}]),
        _node(
            1,
            7.0,
            [
                {"node": 1, "type": "continuation"},
                {"node": 2, "type": "subagent_return"},
                {"node": 3, "type": "subagent_return"},
                {"node": 2, "type": "vendor:review"},
            ],
        ),
    ]
    calls = [
        _call(1, 1.0, 2.0),
        _call(2, 3.0, 4.0),
        _call(3, 3.1, 4.1),
        _call(4, 6.0, 7.0),
    ]

    timeline = project_episode_timeline(_episode(nodes, calls))

    assert [lane["label"] for lane in timeline["semantic_lanes"]] == [
        "root",
        "root · context 0",
        "subagent 1 · context 0",
        "subagent 2 · context 0",
    ]
    assert [lane["usage"]["model_calls"] for lane in timeline["semantic_lanes"][1:]] == [
        2,
        1,
        1,
    ]
    assert [lane["usage"]["total_tokens"] for lane in timeline["semantic_lanes"][1:]] == [
        140,
        130,
        130,
    ]
    assert [lane["usage"]["latest_context_tokens"] for lane in timeline["semantic_lanes"][1:]] == [
        120,
        120,
        120,
    ]
    assert [lane["context"] for lane in timeline["semantic_lanes"][1:]] == [
        {"agent": "root", "index": 0},
        {"agent": "subagent 1", "index": 0},
        {"agent": "subagent 2", "index": 0},
    ]
    assert [edge["type"] for edge in timeline["semantic_edges"]] == [
        "subagent_call",
        "subagent_call",
        "continuation",
        "subagent_return",
        "subagent_return",
        "vendor:review",
    ]


def test_semantic_timeline_starts_new_context_after_compaction() -> None:
    nodes = [
        _node(None, 0.0),
        _node(0, 2.0),
        _node(1, 4.0, [{"node": 1, "type": "continuation"}]),
        _node(2, 6.0, [{"node": 2, "type": "compaction"}]),
    ]
    calls = [
        _call(1, 1.0, 2.0, prompt_tokens=150),
        _call(2, 3.0, 4.0),
        _call(3, 5.0, 6.0, prompt_tokens=50, cached_tokens=10),
    ]

    timeline = project_episode_timeline(_episode(nodes, calls))

    assert [lane["label"] for lane in timeline["semantic_lanes"]] == [
        "root",
        "root · context 0",
        "root · context 1",
    ]
    assert [lane["usage"]["model_calls"] for lane in timeline["semantic_lanes"][1:]] == [
        2,
        1,
    ]
    assert [lane["usage"]["total_tokens"] for lane in timeline["semantic_lanes"][1:]] == [
        190,
        70,
    ]
    assert [lane["usage"]["latest_context_tokens"] for lane in timeline["semantic_lanes"][1:]] == [
        120,
        60,
    ]
    assert [lane["usage"]["max_context_tokens"] for lane in timeline["semantic_lanes"][1:]] == [
        170,
        60,
    ]
    assert [lane["context"] for lane in timeline["semantic_lanes"][1:]] == [
        {"agent": "root", "index": 0},
        {"agent": "root", "index": 1},
    ]
    assert [edge["type"] for edge in timeline["semantic_edges"]] == [
        "continuation",
        "compaction",
    ]


def test_semantic_timeline_keeps_rejected_and_accepted_compaction_attempts() -> None:
    nodes = [
        _node(None, 0.0),
        _node(0, 2.0),
        _node(1, 4.0, [{"node": 1, "type": "compaction_attempt"}]),
        _node(1, 5.0, [{"node": 1, "type": "compaction_attempt"}]),
        _node(0, 7.0, [{"node": 3, "type": "compaction"}]),
    ]
    nodes[2]["mask"] = [True]
    nodes[3]["mask"] = [True]
    calls = [
        _call(1, 1.0, 2.0),
        _call(2, 3.0, 4.0),
        _call(3, 4.0, 5.0),
        _call(4, 6.0, 7.0),
    ]

    timeline = project_episode_timeline(_episode(nodes, calls))
    attempts = [lane for lane in timeline["semantic_lanes"] if lane.get("compaction_attempt")]

    assert [attempt["compaction_attempt"]["accepted"] for attempt in attempts] == [
        False,
        True,
    ]
    assert [attempt["spans"][1]["trainable"] for attempt in attempts] == [
        True,
        True,
    ]
    assert [attempt["context"] for attempt in attempts] == [
        {"agent": "root", "index": 0},
        {"agent": "root", "index": 0},
    ]
    assert timeline["semantic_lanes"][-1]["context"] == {
        "agent": "root",
        "index": 1,
    }


def test_semantic_timeline_falls_back_to_physical_only() -> None:
    nodes = [_node(None, 0.0), _node(0, 2.0)]
    timeline = project_episode_timeline(_episode(nodes, [_call(1, 1.0, 2.0)]))

    assert timeline["lanes"]
    assert timeline["semantic_lanes"] == []
    assert timeline["semantic_edges"] == []


def test_physical_and_semantic_activity_labels_are_independent():
    nodes = [_node(None, 0), _node(0, 1, [{"node": 0, "type": "subagent_call"}])]
    episode = _episode(nodes, [_call(0, 0, 1), _call(1, 1, 2)])
    for compact in (False, True):
        result = project_episode_timeline(episode, compact=compact)
        physical = [s for lane in result["lanes"] for s in lane["spans"] if s["track"] == "activity"]
        semantic = [s for lane in result["semantic_lanes"] for s in lane["spans"] if s["track"] == "activity"]
        assert [s["label"] for s in physical] == ["turn 1", "turn 2"]
        assert [s["label"] for s in semantic] == ["turn 1", "turn 1"]


def test_semantic_timeline_recovers_interrupted_tool_continuation() -> None:
    nodes = [
        _node(None, 0.0),
        _node(0, 2.0),
        _node(
            0,
            4.0,
            [{"node": 1, "type": "subagent_call"}],
            {"role": "assistant", "tool_calls": [{"id": "first-tool"}]},
        ),
        _node(
            2,
            5.0,
            message={"role": "tool", "tool_call_id": "first-tool", "content": "result"},
        ),
        _node(
            3,
            6.0,
            [{"node": 2, "type": "continuation"}],
            {"role": "assistant", "tool_calls": [{"id": "interrupted-tool"}]},
        ),
        _node(
            4,
            7.0,
            message={"role": "tool", "tool_call_id": "interrupted-tool", "content": "result"},
        ),
        _node(5, 8.0),
    ]
    calls = [
        _call(1, 1.0, 2.0),
        _call(2, 3.0, 4.0),
        _call(4, 5.0, 6.0),
        _call(6, 7.0, 8.0),
    ]

    timeline = project_episode_timeline(_episode(nodes, calls))

    assert [lane["label"] for lane in timeline["semantic_lanes"]] == [
        "root",
        "root · context 0",
        "subagent 1 · context 0",
    ]
    assert timeline["semantic_lanes"][2]["usage"]["model_calls"] == 3
    assert timeline["semantic_edges"][-1] == {
        "trace_index": 0,
        "source_node": 4,
        "target_node": 6,
        "type": "continuation",
        "inferred": True,
    }


def test_semantic_continuations_reuse_only_valid_shared_tools() -> None:
    source = {"role": "assistant", "tool_calls": [{"id": "x"}]}
    tool = {"role": "tool", "tool_call_id": "x"}
    nodes = [
        _node(None, 0, message=source),
        _node(0, 1, message=tool),
        _node(1, 2, message={"role": "tool", "tool_call_id": "wrong"}),
        _node(2, 3),  # The invalid child does not poison the shared prefix.
        _node(1, 4),
        _node(6, 5, message=tool),
        _node(5, 6, message=tool),
        _node(5, 7),  # A cycle of tools has no issuing call.
        _node(4, 8, [{"node": 4, "type": "continuation"}]),
        _node(1, 9),
        _node(11, 10, message=source),
        _node(10, 11, message=tool),
        _node(11, 12),  # An issuer can be its sibling's source but never its own.
    ]
    calls = [_call(i, i, i + 0.5) for i in (0, 3, 4, 7, 8, 9, 10, 12)]
    result = project_episode_timeline(_episode(nodes, calls), compact=True)
    assert [(e["source_node"], e["target_node"]) for e in result["semantic_edges"]] == [
        (4, 8),
        (0, 4),
        (0, 9),
        (10, 12),
    ]


def test_semantic_timeline_labels_unrecoverable_components_as_unlinked() -> None:
    nodes = [
        _node(None, 0.0),
        _node(0, 2.0),
        _node(1, 4.0, [{"node": 1, "type": "continuation"}]),
        _node(0, 6.0),
    ]
    timeline = project_episode_timeline(_episode(nodes, [_call(1, 1.0, 2.0), _call(2, 3.0, 4.0), _call(3, 5.0, 6.0)]))

    assert [lane["label"] for lane in timeline["semantic_lanes"]] == [
        "root",
        "root · context 0",
        "unlinked 1 · context 0",
    ]
    assert timeline["semantic_lanes"][2]["context"] == {
        "agent": "unlinked 1",
        "index": 0,
        "unlinked": True,
    }


def test_semantic_timeline_marks_cancelled_and_failed_subagents() -> None:
    # A parent spawns three subagents: A returns, B is cancelled (parent -> child subagent_cancel),
    # C fails on return (child -> parent subagent_failed).
    nodes = [
        _node(None, 0.0),
        _node(0, 1.0),  # parent's spawning turn
        _node(0, 2.0, [{"node": 1, "type": "subagent_call"}]),  # A
        _node(0, 2.1, [{"node": 1, "type": "subagent_call"}, {"node": 5, "type": "subagent_cancel"}]),  # B
        _node(0, 2.2, [{"node": 1, "type": "subagent_call"}]),  # C
        _node(
            1,
            6.0,
            [
                {"node": 1, "type": "continuation"},
                {"node": 2, "type": "subagent_return"},  # A returned
                {"node": 4, "type": "subagent_failed"},  # C failed on return
            ],
        ),
    ]
    calls = [_call(1, 0.5, 1.0), _call(2, 2.0, 3.0), _call(3, 2.1, 5.0), _call(4, 2.2, 3.2), _call(5, 5.6, 6.0)]
    timeline = project_episode_timeline(_episode(nodes, calls))

    status = {lane["label"]: lane["status"] for lane in timeline["semantic_lanes"]}
    assert status["subagent 1 · context 0"] == "completed"
    assert status["subagent 2 · context 0"] == "cancelled"
    assert status["subagent 3 · context 0"] == "failed"
    cancelled = next(l for l in timeline["semantic_lanes"] if l["label"] == "subagent 2 · context 0")
    assert cancelled["context"]["outcome"] == "cancelled"
    assert "subagent_cancel" in {e["type"] for e in timeline["semantic_edges"]}


def test_compact_timeline_shares_one_projection_and_negotiates_compression(tmp_path, monkeypatch):
    import gzip
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import pyzstd
    from fastapi.testclient import TestClient

    from prime_rl.dashboard import projection, server
    from prime_rl.monitors.file.traces import get_index_path, get_trace_stream

    monkeypatch.setattr(server, "_run_registry", {"demo": tmp_path})
    monkeypatch.setattr(server, "STATE_DIR", tmp_path / "cache")
    monkeypatch.setattr(projection, "_cache", {})
    stream = get_trace_stream(tmp_path)
    stream.mkdir(parents=True)
    chunk = stream / "00000.jsonl"
    nodes = [_node(i - 1 if i else None, i) for i in range(160)]
    data = _episode(nodes, [_call(i, i, i + 1) for i in range(len(nodes))])
    chunk.write_bytes(msgspec.json.encode(data) + b"\n")
    get_index_path(stream).write_bytes(msgspec.json.encode(index_row(1, data, chunk=0, offset=0)) + b"\n")
    expected = msgspec.json.encode(server.get_episode_timeline("demo", 1, compact=True))
    built = []

    def project(*args, **kwargs):
        built.append(True)
        return project_episode_timeline(*args, **kwargs)

    monkeypatch.setattr(server, "project_episode_timeline", project)
    with ThreadPoolExecutor(4) as pool:
        assert all(
            body == expected for body in pool.map(lambda _: server.timeline_response("demo", 1, True).body, range(4))
        )
    with TestClient(server.app) as client:
        for accept, codec in (
            ("gzip, zstd", "zstd"),
            ("gzip;q=1, zstd;q=0.5", "gzip"),
            ("zstd;q=0, gzip;q=0", None),
            ("identity;q=1, zstd;q=0.8", None),
        ):
            url = "/api/runs/demo/episodes/1/timeline?compact=true"
            with client.stream("GET", url, headers={"Accept-Encoding": accept}) as response:
                assert response.status_code == 200
                assert response.headers.get("content-encoding") == codec
                assert "accept-encoding" in response.headers["vary"].lower()
                raw = b"".join(response.iter_raw())
                if codec:
                    raw = (pyzstd if codec == "zstd" else gzip).decompress(raw)
                assert raw == expected
    assert len(built) == 1

    frame, size = server._timeline_snapshot("demo", 1, True)._timeline_frame
    frame.truncate(size // 2)
    assert server.timeline_response("demo", 1, True).body == expected
    assert len(built) == 2 and frame.closed

    replacement = tmp_path / "replacement"
    replacement.write_bytes(chunk.read_bytes().replace(b"node 10", b"edit 10"))
    replacement.replace(chunk)
    body = server.timeline_response("demo", 1, True).body
    assert len(built) == 3 and body != expected and b"edit 10" in body


def test_short_timeline_of_long_conversation_is_shared():
    import io

    import msgspec

    from prime_rl.dashboard.projection import Projection

    data = _episode([_node(i - 1 if i else None, i) for i in range(2048)], [])
    snapshot = Projection(io.BytesIO(msgspec.json.encode(data)), ("sparse",))
    expected = msgspec.json.encode(project_episode_timeline(snapshot.record(timeline=True), compact=True))
    assert snapshot.compact_timeline(project_episode_timeline, zstd=True) == (expected, False)

    def unexpected(*args, **kwargs):
        raise AssertionError("rebuilt compact timeline")

    assert snapshot.compact_timeline(unexpected) == (expected, False)


def test_timeline_omits_unrelated_metadata_but_preserves_diagnostics():
    import io

    import msgspec

    from prime_rl.dashboard.projection import Projection

    nodes = [_node(i - 1 if i else None, i) for i in range(130)]
    episode = _episode(nodes, [dict(_call(1, 1, 2), error={"message": "extra details"})])
    trace = episode["traces"][0]
    trace.update(
        info={"judge_calls": ["extra"]},
        tools=[{"name": "ignored"}],
        stop_condition="failure",
        errors=[{"message": "failed"}],
        num_input_tokens=500,
        num_output_tokens=300,
        rewards={"score": 1},
        reward=1,
        usage={"cost": 0.25},
    )
    snapshot = Projection(io.BytesIO(msgspec.json.encode(episode)), ("metadata",))
    full = snapshot.record(timeline=True)
    lane = snapshot.record(timeline=True, view="lanes")["traces"][0]
    assert "info" not in lane and "tools" not in lane and "error" not in lane["calls"][0]
    expected = msgspec.json.encode(project_episode_timeline(full, compact=True))
    assert snapshot.compact_timeline(project_episode_timeline) == (expected, False)
