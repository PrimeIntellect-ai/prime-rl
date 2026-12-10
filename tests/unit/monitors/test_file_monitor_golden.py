"""The file monitor, eval resume and record writers produce the same bytes as the golden files."""

import asyncio
import time
from pathlib import Path

import numpy as np
import verifiers.v1 as vf

from prime_rl.configs.blocks.monitors import FileMonitorConfig
from prime_rl.eval.resume import stamp_config
from prime_rl.monitors.file.monitor import FileMonitor
from prime_rl.monitors.file.traces import get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_path
from prime_rl.monitors.file.traces.update import make_update
from prime_rl.orchestrator.annotations import stamp_arrival
from prime_rl.utils.record import write_record
from tests.unit.orchestrator.test_episode_records import _over_the_wire

GOLDEN = Path(__file__).parent / "golden"
NOW = 1765000000.25

INFO = {
    "reward": 0.1,
    "small": 1e-7,
    "big": 2**63 - 1,
    "negative": -1.5,
    "nan": float("nan"),
    "text": 'é😀 "quoted" </script>\n\u2028',
    "nested": {"empty": {}, "list": [], "none": None, "flag": True},
    "f32": np.float32(0.1),
    "i64": np.int64(7),
}


def write_run(output_dir: Path, source: vf.Episode) -> None:
    received, deltas = _over_the_wire(source)
    record = received.take_record()
    monitor = FileMonitor(FileMonitorConfig(compress=False))

    async def run() -> None:
        await monitor.init(output_dir, producer="orchestrator")
        await monitor.log_annotations(stamp_arrival(received, record, "train", step=1))
        await monitor.log_records([(received, record)], step=1, kind="train")
        dispatch = {"id": "d", "kind": "eval", "group": None}
        await monitor.log_live([{"pending": "p", "dispatch": dispatch}])
        keyed = {**dispatch, "keys": {1: "int", 2.5: "float"}}
        await monitor.log_live([{"delta": delta, "dispatch": keyed} for delta in deltas])
        logprobs = np.array([0.1, -1.25, np.nan, 1e-7, 3.4028235e38], dtype=np.float32)
        await monitor.log_annotations(
            [
                make_update("annotated", info=INFO, branches={0: {"trainer_logprobs": logprobs}}),
                make_update("plain", info={"origin": 3}, branches={0: {"advantages": [0.1, 0.2]}}),
            ]
        )
        await monitor.log_eval_plan("gsm8k", 3, 100)
        await monitor.log_eval_plan("gsm8k", 4, 50)
        await monitor.finalize()

    asyncio.run(run())
    write_record(output_dir / "record.json", {"info": {k: v for k, v in INFO.items() if k not in ("f32", "i64")}})
    stamp_config(output_dir, {"model": {"name": "m", "lr": 3e-4}, "envs": [{"id": "gsm8k", "args": {}}]})


def written(output_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(output_dir)): path.read_bytes()
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "metrics.jsonl"
    }


def test_writers_match_golden_files(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: NOW)
    (line,) = chunk_path(get_trace_stream(GOLDEN), 0).read_bytes().splitlines()
    write_run(tmp_path, vf.Episode.model_validate_json(line))
    files = written(tmp_path)
    assert files.keys() == written(GOLDEN).keys()
    for name, golden in written(GOLDEN).items():
        assert files[name] == golden, name
