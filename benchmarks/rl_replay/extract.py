"""Extract replayable rollouts from a run's trace stream (``monitors/file/traces``).

Writes one ``<id>.pkl.zst`` per successful single-trace train rollout: the trace's token tree (assistant nodes keep only
their generation prefix, since replay regenerates the completion) and, per model call, the assistant node, its
completion length, the gap to the next call, and the recorded prompt and cached-prompt token counts.

    uv run python benchmarks/rl_replay/extract.py outputs/my-run replay/ --chunks 40 41 42
"""

import argparse
import io
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
import orjson
import zstandard


def lines_of(path: str):
    if path.endswith(".zst"):
        with open(path, "rb") as f:
            yield from io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f, read_size=1 << 24), 1 << 24)
    else:
        with open(path, "rb") as f:
            yield from f


def convert(episode: dict) -> dict:
    (trace,) = episode["traces"]
    nodes = trace["nodes"]
    calls = trace["calls"]
    parent = np.array([-1 if n.get("parent") is None else n["parent"] for n in nodes], dtype=np.int32)
    sampled = np.array([bool(n.get("sampled")) for n in nodes])
    completion = {c["node"]: c["usage"]["completion_tokens"] for c in calls}
    tokens = []
    for i, n in enumerate(nodes):
        ids = np.asarray(n["token_ids"], dtype=np.int32)
        tokens.append(ids[: len(ids) - completion[i]] if sampled[i] else ids)
    replay_calls = []
    for k, c in enumerate(calls):
        next_start = calls[k + 1]["time"]["start"] if k + 1 < len(calls) else c["time"]["end"]
        usage = c["usage"]
        # Recorded prompt_tokens counts only the prompt tokens the engine computed (not served from its prefix cache).
        cached = usage.get("cached_input_tokens") or 0
        replay_calls.append(
            {
                "node": c["node"],
                "completion": usage["completion_tokens"],
                "gap": max(0.0, next_start - c["time"]["end"]),
                "prompt": usage["prompt_tokens"] + cached,
                "cached": cached,
            }
        )
    return {"id": episode["id"], "parent": parent, "tokens": tokens, "sampled": sampled, "calls": replay_calls}


def extract_chunk(job: tuple[str, str, dict[int, str]]) -> int:
    out_dir, path, wanted = job
    n = 0
    for lineno, line in enumerate(lines_of(path), 1):
        if lineno not in wanted:
            continue
        episode = orjson.loads(line)
        assert episode["id"] == wanted[lineno], (path, lineno)
        if len(episode["traces"]) != 1 or not all(n.get("token_ids") for n in episode["traces"][0]["nodes"]):
            continue
        with open(os.path.join(out_dir, f"{episode['id']}.pkl.zst"), "wb") as f:
            f.write(zstandard.ZstdCompressor(level=3).compress(pickle.dumps(convert(episode), protocol=5)))
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--chunks", type=int, nargs="*", help="Stream chunks to read (default: all)")
    parser.add_argument("--min-turns", type=int, default=0)
    args = parser.parse_args()

    traces = os.path.join(args.run_dir, "monitors/file/traces")
    rows = [json.loads(line) for line in open(os.path.join(traces, "stream.index.jsonl"))]
    first_line = {}
    for r in rows:  # index line numbers count across chunks
        first_line.setdefault(r["chunk"], r["line"])
    wanted: dict[int, dict[int, str]] = {}
    for r in rows:
        if args.chunks and r["chunk"] not in args.chunks:
            continue
        if r["ok"] and r["kind"] == "train" and r["turns"] >= args.min_turns:
            wanted.setdefault(r["chunk"], {})[r["line"] - first_line[r["chunk"]] + 1] = r["id"]
    os.makedirs(args.out_dir, exist_ok=True)
    files = os.listdir(os.path.join(traces, "stream"))
    jobs = [
        (args.out_dir, os.path.join(traces, "stream", next(f for f in files if f.startswith(f"{chunk:05d}."))), lines)
        for chunk, lines in wanted.items()
    ]
    with Pool(max(1, min(len(jobs), os.cpu_count() or 1))) as pool:
        print("extracted", sum(pool.map(extract_chunk, jobs)), "rollouts")


if __name__ == "__main__":
    main()
