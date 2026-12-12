"""The env-serve wire: a trace's deltas cross msgpack once each and reassemble into
the trace the worker finished with, for whoever shows it live."""

import asyncio
import copy

import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.delta import DeltaStreamer, EpisodeAssembly, dump
from verifiers.v1.episode import EnvInfo, Episode, WireEpisode
from verifiers.v1.graph import MessageNode
from verifiers.v1.semantic import ParentLink
from verifiers.v1.trace import ModelCall, TimeSpan, TraceTask
from verifiers.v1.types import AssistantMessage, Usage, UserMessage

from prime_rl.env.encoding import pack, unpack
from prime_rl.env.worker import _reuse_text, progress_delta


class MyTask(vf.TaskData):
    prompt: str
    answer: str


def test_group_shares_only_matching_text_in_multimodal_prompts():
    url = "data:image/png;base64," + "A" * 8192
    parts = [{"type": "text", "text": "a" * 8192}, {"type": "image_url", "image_url": {"url": url}}]
    data = {"prompt": [{"role": "user", "content": parts}]}
    previous = vf.TaskData.model_validate(data)
    wire = unpack(pack(data))
    wire["prompt"][0]["content"][0]["text"] = "b" * 8192
    _reuse_text(wire, previous)
    current = vf.TaskData.model_validate(wire)
    old, new = previous.prompt[0].content, current.prompt[0].content
    assert new[0].text == "b" * 8192 and old[0].text == "a" * 8192
    assert new[1].image_url.url is old[1].image_url.url
    new[1].image_url.url = "different"
    assert old[1].image_url.url == url


async def settle() -> None:
    """Let a notified change reach the wire: the flush is a callback that starts a task."""
    for _ in range(3):
        await asyncio.sleep(0)


def make_trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="MyTask", data=MyTask(idx=0, prompt="q", answer="a")),
    )


def add_turn(trace: vf.Trace, reply: str) -> None:
    parent = len(trace.nodes) - 1 if trace.nodes else None
    if parent is None:
        trace.nodes.append(MessageNode(parent=None, message=UserMessage(content="q")))
        parent = 0
    trace.nodes.append(
        MessageNode(
            parent=parent,
            message=AssistantMessage(content=reply),
            sampled=True,
            token_ids=[1, 2, 3],
            mask=[False, True, True],
            logprobs=[-0.1, -0.2],
        )
    )
    trace.calls.append(
        ModelCall(
            node=len(trace.nodes) - 1,
            usage=Usage(prompt_tokens=3, completion_tokens=2),
            time=TimeSpan(start=1.0, end=2.0),
        )
    )
    trace.notify()


@pytest.mark.asyncio
async def test_failed_send_is_diffed_again():
    """A delta the wire refused is not lost: its cursor stays and the next flush
    carries the same content, so the client still assembles the whole trace."""
    traces: list[vf.Trace] = []
    frames: list[bytes] = []
    fail = {"on": False}

    async def send(data: dict) -> None:
        if fail["on"]:
            raise OSError("host unreachable")
        frames.append(pack(data))

    async with DeltaStreamer(lambda: traces, send) as streamer:
        trace = make_trace()
        traces.append(trace)
        streamer.watch(trace)
        await settle()
        fail["on"] = True
        add_turn(trace, "a1")
        await settle()
        fail["on"] = False
        add_turn(trace, "a2")
        await settle()
        traces = [trace]
    assembly = EpisodeAssembly()
    for frame in frames:
        assembly.apply(unpack(frame))
    assert len(assembly.traces[trace.id]["nodes"]) == 3
    assert len(assembly.traces[trace.id]["calls"]) == 2


@pytest.mark.asyncio
async def test_deltas_stream_once_and_reassemble_the_episode():
    traces: list[vf.Trace] = []
    frames: list[bytes] = []

    async def send(data: dict) -> None:
        frames.append(pack(data))

    async with DeltaStreamer(lambda: traces, send) as streamer:
        trace = make_trace()
        traces.append(trace)
        streamer.watch(trace)
        trace.timing.boot.start = 1.0
        trace.notify()
        await settle()
        assert len(frames) == 1, "the mint and the boot span coalesce into one delta"
        add_turn(trace, "a1")
        trace.nodes[1].routed_experts = np.arange(6, dtype=np.uint8).reshape(3, 2, 1)
        await settle()
        add_turn(trace, "a2")
        trace.nodes[0].semantic_parents.append(ParentLink(node=1, type="reply"))
        await settle()
        trace.record_reward("match", 1.0)
        trace.stop("agent_completed")
        trace.ok = True
        episode = Episode(env=EnvInfo(id="my-env"), task=trace.task, ok=True, traces=[trace])
        traces = list(episode.traces)
    # The exit flushed the tail (reward, stop, ok) without re-sending any node.
    deltas = [unpack(frame) for frame in frames]
    sent_nodes = sum(len(delta.get("nodes", [])) for delta in deltas)
    sent_calls = sum(len(delta.get("calls", [])) for delta in deltas)
    assert (sent_nodes, sent_calls) == (3, 2)
    assert sum("open" in delta for delta in deltas) == 1
    assert any("links" in delta for delta in deltas)
    assert deltas[-1]["set"]["stop_condition"] == "agent_completed"

    handed = copy.deepcopy(deltas)
    assembly = EpisodeAssembly()
    for delta in deltas:
        assembly.apply(delta)
    assert deltas == handed, "assembling never mutates a delta the caller holds"
    head = dump(episode, exclude={"traces"})
    traces = [{key: value for key, value in assembly.traces[trace.id].items() if key != "pending"}]
    rebuilt = WireEpisode.model_validate(unpack(pack({**head, "traces": traces})))
    assert rebuilt.ok and rebuilt.traces[0].id == trace.id
    assert rebuilt.traces[0].messages == trace.messages
    # Training arrays stay in the worker.
    assert rebuilt.traces[0].nodes[1].routed_experts is None
    assert rebuilt.traces[0].nodes[0].semantic_parents == trace.nodes[0].semantic_parents
    assert rebuilt.traces[0].rewards["match"].value == 1.0
    assert rebuilt.traces[0].stop_condition == "agent_completed"
    assert len(rebuilt.traces[0].calls) == 2

    # Without a live view, a client sees only the trace's progress: its calls' usage and phases.
    progress = [progress_delta(delta) for delta in deltas]
    assert not any("nodes" in delta or "links" in delta for delta in progress if delta is not None)
    assert sum(len(delta.get("calls", [])) for delta in progress if delta is not None) == 2


@pytest.mark.asyncio
async def test_discarded_attempt_drops_its_trace():
    traces: list[vf.Trace] = []
    frames: list[bytes] = []

    async def send(data: dict) -> None:
        frames.append(pack(data))

    async with DeltaStreamer(lambda: traces, send) as streamer:
        first = make_trace()
        traces.append(first)
        streamer.watch(first)
        add_turn(first, "a1")
        await settle()
        traces = []  # the attempt is retried
        second = make_trace()
        traces.append(second)
        streamer.watch(second)
        await settle()
    deltas = [unpack(frame) for frame in frames]
    assert {"trace": first.id, "discard": True} in deltas
    assembly = EpisodeAssembly()
    for delta in deltas:
        assembly.apply(delta)
    assert list(assembly.traces) == [second.id]
