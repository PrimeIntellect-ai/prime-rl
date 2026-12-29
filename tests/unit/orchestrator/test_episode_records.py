"""Episodes reach the orchestrator as their heads and the records their env worker serialized,
with deltas for the live view. Every record written to disk or uploaded must carry plain JSON
lists, and the orchestrator writes the worker's bytes as they are."""

import asyncio

import msgspec
import verifiers.v1 as vf
from prime_runs.sinks.base import stamp_run, to_mapping
from prime_runs.sinks.traces import names_run
from prime_traces.traces import _encode_record
from verifiers.v1.delta import DeltaStreamer

from prime_rl import monitors
from prime_rl.configs.blocks.monitors import FileMonitorConfig
from prime_rl.env.encoding import pack, unpack
from prime_rl.env.heads import EpisodeHead, recorded_head
from prime_rl.env.worker import stamp_dispatch
from prime_rl.monitors.file.monitor import FileMonitor, in_trace_sample
from prime_rl.monitors.file.traces import get_annotations_dir, get_index_path, get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_path
from prime_rl.monitors.file.traces.index import index_row, summarize_episode
from prime_rl.monitors.file.traces.live import get_live_dir, read_live
from prime_rl.monitors.file.traces.update import fold_trace_updates
from prime_rl.monitors.prime import RecordUpload
from prime_rl.orchestrator import dispatcher
from prime_rl.orchestrator.algo.routing import (
    assign_advantage,
    assign_advantages,
    assign_reward_advantage,
    assign_rl_weight,
)
from prime_rl.orchestrator.annotations import log_arrival, stamp_arrival, stamp_batch
from prime_rl.utils.staging import StagingBuffer
from tests.unit.orchestrator.test_train_sink import trace, whole_episode


async def _noop(_):
    return None


def _over_the_wire(source: vf.Episode) -> tuple[EpisodeHead, list[dict]]:
    """The episode as the orchestrator receives it: its head holding its record, and the
    deltas that streamed its traces."""
    traces = source.traces
    deltas = [unpack(pack(delta)) for _, delta, _ in DeltaStreamer(lambda: traces, _noop).diff()]
    return recorded_head(source, float_decimals=4), deltas


def _assert_plain_streams(node: dict) -> None:
    for name in ("token_ids", "mask", "is_content", "logprobs", "advantages", "reference_logprobs"):
        if node.get(name) is not None:
            assert isinstance(node[name], list), name


def test_eval_heads_keep_usage_and_records_without_training_layouts():
    source = whole_episode([trace()])
    trained = recorded_head(source).traces[0]
    assert trained.has_sampled_tokens and trained.token_layout and trained.trainable_tokens == 2
    for run in (vf.TrainRunInfo(id="r", work=vf.EvalWorkInfo(step=3)), vf.EvalRunInfo(id="eval")):
        source.record_run(run)
        head = recorded_head(source)
        item = head.traces[0]
        assert not item.token_layout and not item.trainable_tokens and not item.versions
        assert item.reward == trained.reward and item.num_total_tokens == trained.num_total_tokens
        assert head.take_record().json == source.to_json(float_decimals=None)


def test_received_episode_writes_plain_records(tmp_path):
    received, deltas = _over_the_wire(whole_episode([trace()]))
    record = received.take_record()
    assign_advantage(received.traces[0], 0.7)

    monitor = FileMonitor(FileMonitorConfig())
    asyncio.run(monitor.init(tmp_path))
    asyncio.run(monitor.log_annotations(stamp_arrival(received, record, "train", step=1)))
    asyncio.run(monitor.log_records([(received, record)], step=1, kind="train"))
    asyncio.run(monitor.log_live([{"delta": delta, "dispatch": {"id": "d"}} for delta in deltas]))
    asyncio.run(monitor.log_annotations(stamp_batch([received], step=1)))

    # The trace stream: the episode record, as every reader of the run directory parses it
    stream = get_trace_stream(tmp_path)
    (line,) = chunk_path(stream, 0).read_bytes().splitlines()
    written = msgspec.json.decode(line)
    for node in written["traces"][0]["nodes"]:
        _assert_plain_streams(node)
    assert written["traces"][0]["nodes"][2]["token_ids"] == [3, 4]
    assert written["traces"][0]["nodes"][2]["logprobs"] == [-0.1, -0.2]
    # Its index row knows when the episode arrived, which the record itself does not
    (row,) = get_index_path(stream).read_bytes().splitlines()
    assert msgspec.json.decode(row)["arrival"] is not None

    # The live trace file folds back to the same tokens
    (live,) = get_live_dir(tmp_path).glob("*.jsonl")
    _, live_trace = read_live(live)
    for node in live_trace["nodes"]:
        _assert_plain_streams(node)
    assert [node["token_ids"] for node in live_trace["nodes"]] == [[1], [2], [3, 4]]

    # The annotation stream: the arrival, then the shipped cohort's advantage
    stream = get_annotations_dir(tmp_path) / "unknown"
    arrival, shipped = (msgspec.json.decode(line) for line in chunk_path(stream, 0).read_bytes().splitlines())
    assert arrival["info"]["arrival"]["step"] == 1 and arrival["info"]["kind"] == "train"
    assert shipped["info"]["advantage"] == 0.7 and shipped["info"]["effective"]
    # A reader folding the updates onto the record sees the advantage on every sampled token
    fold_trace_updates(written["traces"][0], [arrival, shipped])
    assert [node.get("advantages") for node in written["traces"][0]["nodes"]] == [None, None, [0.7, 0.7]]


def test_received_episode_encodes_as_its_record_did(tmp_path):
    """The file monitor writes the worker's record bytes as they are, with the index row of
    the record; the Prime SDK uploads the same bytes for a record that names its run."""
    source = whole_episode([trace(), trace()])
    source.errors.append(vf.Error(type="Retry", message="recovered", traceback="frame " * 4096))
    source.traces[0].metrics["test_score"] = 0.75
    source.traces[0].timing.agent.start = 1.0
    source.traces[0].timing.agent.end = 3.0
    source.traces[0].timing.agent.model.duration = 1.5
    source.record_run(vf.TrainRunInfo(id="prime-run", work=vf.TrainWorkInfo(step=1)))
    received, _ = _over_the_wire(source)
    record = received.take_record()
    assert "task" not in record.index
    assert "traceback" not in record.index["errors"][0]
    assert "metrics" not in record.index["traces"][0]
    assert all("task" not in trace for trace in record.index["traces"])
    assert record.json == source.to_json()

    monitor = FileMonitor(FileMonitorConfig())
    asyncio.run(monitor.init(tmp_path))
    asyncio.run(monitor.log_records([(received, record)], step=1, kind="train"))

    stream = get_trace_stream(tmp_path)
    (line,) = chunk_path(stream, 0).read_bytes().splitlines()
    assert line == record.json
    for node in msgspec.json.decode(line)["traces"][0]["nodes"]:
        _assert_plain_streams(node)
    (row,) = get_index_path(stream).read_bytes().splitlines()
    full = msgspec.json.decode(record.json)
    detailed = summarize_episode(1, full, 0)
    assert detailed["metrics"]["test_score"] == 0.75
    assert detailed["timing"]["agent/model"] == 1.5
    expected = index_row(1, full, 0, 0)
    for field in ("metrics", "rewards", "timing"):
        del detailed[field]
    assert expected == {**detailed, "chunk": 0}
    assert msgspec.json.decode(row) == msgspec.json.decode(msgspec.json.encode(expected, enc_hook=str))

    # With the run recorded on the episode and its traces, as the env worker does, the SDK
    # uploads `to_json` as is; it carries what the SDK stamped on the record before.
    upload = RecordUpload(received, record)
    assert names_run(upload, "prime-run", "train")
    assert msgspec.json.decode(upload.to_json()) == msgspec.json.decode(
        _encode_record(stamp_run(to_mapping(source), "prime-run", "train"), 1)
    )
    # A record that does not name the run maps to what the SDK keys to its run, unchanged.
    assert msgspec.json.decode(msgspec.json.encode(to_mapping(upload))) == msgspec.json.decode(record.json)
    assert msgspec.json.decode(_encode_record(stamp_run(to_mapping(upload), "other", "train"), 1)) == (
        msgspec.json.decode(_encode_record(stamp_run(to_mapping(source), "other", "train"), 1))
    )
    # Restamping onto a different run matches the SDK's `stamp_run` without decoding every field,
    # and preserves `run.work` so `RftSamplesSink` still keys the episode to its dispatch step.
    restamped = RecordUpload(received, record, run_id="other", run_type="train")
    expected_json = restamped.to_json()
    queue = StagingBuffer("eval uploads", len(record.json))
    asyncio.run(queue.stage([upload.payload]))
    asyncio.run(queue.stage([restamped.payload]))
    assert upload.to_json() == record.json
    assert upload.payload.data and not restamped.payload.data
    # A retry after the queue owner has moved on must see the same record.
    del queue
    assert restamped.to_json() == expected_json
    assert names_run(restamped, "other", "train")
    assert restamped.run.work == received.run.work
    assert [t.run.work for t in restamped.traces] == [received.run.work, received.run.work]
    assert msgspec.json.decode(restamped.to_json()) == msgspec.json.decode(
        _encode_record(stamp_run(to_mapping(source), "other", "train"), 1)
    )


def test_a_folded_advantage_credits_only_trainable_branches():
    """A rejected compaction attempt's branch never trains, so a reader folding the cohort's
    advantage onto the record leaves its tokens uncredited."""
    nodes = [
        vf.MessageNode(message=vf.UserMessage(content="q"), token_ids=[1], mask=[False]),
        vf.MessageNode(
            parent=0,
            message=vf.AssistantMessage(content="kept"),
            sampled=True,
            token_ids=[2, 3],
            mask=[True, True],
            logprobs=[-0.1, -0.2],
        ),
        vf.MessageNode(
            parent=0,
            semantic_parents=[vf.ParentLink(node=1, type="compaction_attempt")],
            message=vf.AssistantMessage(content="rejected"),
            sampled=True,
            token_ids=[4],
            mask=[True],
            logprobs=[-0.3],
        ),
    ]
    source = whole_episode([trace()])
    source.traces[0].nodes = nodes
    received = recorded_head(source)
    record = msgspec.json.decode(received.take_record().json)
    assign_advantage(received.traces[0], 0.5)
    fold_trace_updates(record["traces"][0], stamp_batch([received], step=1))
    assert [node.get("advantages") for node in record["traces"][0]["nodes"]] == [None, [0.5, 0.5], None]


def test_folded_token_advantages_land_on_the_tokens_they_credit():
    """Per-token credit after a fork: a reader folds each branch's advantages onto its record,
    the shared answer taking them from the first branch, as it trained."""
    nodes = [
        vf.MessageNode(message=vf.UserMessage(content="q"), token_ids=[1], mask=[False]),
        vf.MessageNode(
            parent=0, message=vf.AssistantMessage(content="A"), sampled=True, token_ids=[2, 3], mask=[True, True]
        ),
        vf.MessageNode(
            parent=1, message=vf.AssistantMessage(content="B1"), sampled=True, token_ids=[4, 5], mask=[True, True]
        ),
        vf.MessageNode(parent=1, message=vf.AssistantMessage(content="B2"), sampled=True, token_ids=[6], mask=[True]),
    ]
    source = whole_episode([trace()])
    source.traces[0].nodes = nodes
    b1, b2 = (
        next(b.index for b in source.traces[0].branches if b.nodes[-1].message.content == leaf) for leaf in ("B1", "B2")
    )
    received = recorded_head(source)
    record = msgspec.json.decode(received.take_record().json)
    assign_advantages(received.traces[0], b1, [1.0, 2.0, 3.0, 4.0])
    assign_advantages(received.traces[0], b2, [-1.0])
    fold_trace_updates(record["traces"][0], stamp_batch([received], step=1))
    assert [node.get("advantages") for node in record["traces"][0]["nodes"]] == [None, [1.0, 2.0], [3.0, 4.0], [-1.0]]


def test_stamp_batch_records_credit_provenance_when_present():
    credited = recorded_head(whole_episode([trace()]))
    record = msgspec.json.decode(credited.take_record().json)
    assign_reward_advantage(credited.traces[0], shaped_reward=0.8, baseline=0.3)
    assign_rl_weight(credited.traces[0], 0.25)

    updates = stamp_batch([credited], step=4)
    info = updates[0]["info"]
    assert info["advantage"] == 0.5
    assert info["shaped_reward"] == 0.8
    assert info["baseline"] == 0.3
    assert info["rl_weight"] == 0.25

    fold_trace_updates(record["traces"][0], updates)
    folded_info = record["traces"][0]["info"]
    assert folded_info["shaped_reward"] == 0.8
    assert folded_info["baseline"] == 0.3
    assert folded_info["rl_weight"] == 0.25

    plain = recorded_head(whole_episode([trace()]))
    assign_advantage(plain.traces[0], 0.5)
    plain_info = stamp_batch([plain], step=4)[0]["info"]
    assert "shaped_reward" not in plain_info
    assert "baseline" not in plain_info
    assert "rl_weight" not in plain_info


def test_sampled_episodes_keep_their_arrival_under_a_trace_sample(tmp_path, monkeypatch):
    group = next(f"g{i}" for i in range(100) if in_trace_sample(f"g{i}", 0.5))
    monitor = FileMonitor(FileMonitorConfig(trace_sample=0.5))
    asyncio.run(monitor.init(tmp_path))
    monkeypatch.setattr(monitors, "MONITORS", [monitor])

    arrived = [recorded_head(whole_episode([trace()], group=group), float_decimals=4) for _ in range(2)]
    for episode in arrived:
        asyncio.run(log_arrival(episode, "train", step=1))

    stream = get_annotations_dir(tmp_path) / "unknown"
    updates = [msgspec.json.decode(line) for line in chunk_path(stream, 0).read_bytes().splitlines()]
    assert [update["trace_id"] for update in updates] == [episode.traces[0].id for episode in arrived]
    assert all(update["info"]["arrival"]["step"] == 1 for update in updates)


def test_a_timed_out_train_rollout_is_recorded_as_failed():
    timed_out = trace()
    timed_out.record_timeout("rollout")
    source = whole_episode([timed_out])
    stamp_dispatch(source, vf.TrainRunInfo(id="run", work=vf.TrainWorkInfo(step=1)), "env", "g")

    head = recorded_head(source, float_decimals=4)
    record = head.take_record()
    assert not head.ok and head.traces[0].last_error.type == "Timeout"
    (written,) = msgspec.json.decode(record.json)["traces"]
    assert written["ok"] is False and written["errors"][-1]["type"] == "Timeout"
    assert record.index["ok"] is False


def test_large_eval_record_blocks_the_next_put_until_read(monkeypatch):
    monkeypatch.setattr(dispatcher, "EVAL_QUEUE_BYTES", 1)
    first, _ = _over_the_wire(whole_episode([trace()]))
    second, _ = _over_the_wire(whole_episode([trace()]))

    async def run():
        queue = dispatcher._EvalQueue(maxsize=2)
        await queue.put(first)
        assert queue.record_bytes == first.record_bytes > 1
        waiting = asyncio.create_task(queue.put(second))
        await asyncio.sleep(0)
        assert queue.full() and not waiting.done()
        assert queue.get_nowait() is first
        await asyncio.wait_for(waiting, timeout=1)
        assert await queue.get() is second
        assert queue.record_bytes == 0 and not queue.full()

    asyncio.run(run())
