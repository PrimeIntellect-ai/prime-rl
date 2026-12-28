import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import TraceTask
from verifiers.v1.types import AssistantMessage, UserMessage

from prime_rl.configs.components.orchestrator.sources import DetectorConfig
from prime_rl.env.detectors import build_detectors, detect

DETECTORS_MODULE = """
def empty_reply(trace):
    return not trace.last_reply


def mentions(trace, *, word):
    return trace.last_reply.count(word)
"""


class MyTask(vf.TaskData):
    prompt: str


def trace_replying(reply: str) -> vf.Trace:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="MyTask", data=MyTask(idx=0, prompt="q")),
    )
    trace.nodes.append(MessageNode(parent=None, message=UserMessage(content="q")))
    trace.nodes.append(MessageNode(parent=0, message=AssistantMessage(content=reply), sampled=True))
    return trace


def test_detectors_record_their_results_as_trace_metrics(tmp_path, monkeypatch):
    (tmp_path / "my_detectors.py").write_text(DETECTORS_MODULE)
    monkeypatch.syspath_prepend(tmp_path)
    detectors = build_detectors(
        [
            DetectorConfig(import_path="my_detectors.empty_reply"),
            DetectorConfig(import_path="my_detectors.mentions", name="tests", kwargs={"word": "test"}),
        ]
    )
    assert detect(detectors, [trace_replying(""), trace_replying("test, test and test")]) == [
        {"detector/empty_reply": 1.0, "detector/tests": 0.0},
        {"detector/empty_reply": 0.0, "detector/tests": 3.0},
    ]
