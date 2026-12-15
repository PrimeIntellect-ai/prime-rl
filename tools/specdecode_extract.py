"""Extract DSpark training hidden states for the segments `specdecode_segments.py` sampled.

Sends each request's token prefix to an extraction server (`recipes/deepseek-v4-flash-0731/specdecode/extract.toml`)
with its segment ranges; `SegmentHiddenStatesConnector` writes `<out>/<id>.safetensors` holding the captured layers at
those positions only. Requests whose file already exists are skipped, so an interrupted run resumes. With `--stage-dir`
(a node-local directory) the server writes there and the client moves each finished file to `<out>`, which keeps
shared-filesystem latency out of the server's forward pass.

    uv run python tools/specdecode_extract.py <segments dir> <out dir> --url http://localhost:8000 [--concurrency 64]
"""

import argparse
import asyncio
import fcntl
import json
import shutil
import time
from pathlib import Path

import httpx
import numpy as np


def wait_for_file(written: Path, out: Path) -> None:
    """The connector holds an exclusive lock on `<file>.lock` until its write completes."""
    lock = written.with_name(written.name + ".lock")
    with open(lock) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
    lock.unlink(missing_ok=True)
    if written != out:
        partial = out.with_name(out.name + ".partial")
        shutil.copyfile(written, partial)
        partial.rename(out)
        written.unlink()


async def extract(client: httpx.AsyncClient, model: str, request_path: Path, out: Path, stage: Path) -> int:
    data = np.load(request_path)
    ranges = data["ranges"].tolist()
    prompt = data["token_ids"][: max(e for _, e in ranges)].tolist()
    assert len(prompt) == max(e for _, e in ranges), f"{request_path} has ranges past its tokens"
    response = await client.post(
        "/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "kv_transfer_params": {"hidden_states_path": str(stage / out.name), "ranges": ranges},
        },
    )
    response.raise_for_status()
    await asyncio.to_thread(wait_for_file, stage / out.name, out)
    return len(prompt)


async def run(args) -> None:
    rows = [json.loads(line) for line in open(args.segments / "manifest.jsonl")]
    # Two in-flight requests writing one file deadlock the connector's per-file lock.
    assert len({r["id"] for r in rows}) == len(rows), "duplicate request ids in the manifest"
    rows = [r for r in rows if r["prompt_tokens"] < args.max_prompt_tokens]
    rows = [r for r in rows if not (args.out / f"{r['id']}.safetensors").exists()]
    rows.sort(key=lambda r: -r["prompt_tokens"])
    print(f"{len(rows)} requests to extract, {sum(r['prompt_tokens'] for r in rows) / 1e6:.1f}M prefill tokens")
    args.out.mkdir(parents=True, exist_ok=True)
    stage = args.stage_dir or args.out
    stage.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(args.concurrency)
    done_tokens, start = 0, time.time()

    async with httpx.AsyncClient(base_url=args.url, timeout=httpx.Timeout(3600.0)) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]

        async def one(row: dict) -> None:
            nonlocal done_tokens
            async with semaphore:
                request_path = args.segments / "requests" / f"{row['id']}.npz"
                tokens = await extract(client, model, request_path, args.out / f"{row['id']}.safetensors", stage)
                done_tokens += tokens
                elapsed = time.time() - start
                print(f"{row['id']} {row['prompt_tokens']} tokens; {done_tokens / elapsed:.0f} tok/s", flush=True)

        await asyncio.gather(*(one(row) for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("segments", type=Path, help="output dir of specdecode_segments.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-prompt-tokens", type=int, default=262144, help="skip longer requests (max_model_len)")
    parser.add_argument(
        "--stage-dir", type=Path, help="node-local directory the server writes to before the move to <out>"
    )
    args = parser.parse_args()
    args.segments, args.out = args.segments.resolve(), args.out.resolve()
    args.stage_dir = args.stage_dir and args.stage_dir.resolve()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
