"""Measure speculative decoding on replayed agent turns and on AIME, per request.

`build-replay` samples turns of an RL run's eval episodes (e.g. DeepSWE at each reasoning effort): a request is the
conversation up to one assistant turn, with the episode's tools and sampling, so the model generates that turn again
at the turn's real context length. `build-aime` writes AIME problems at each depth. `run` streams the requests at a
fixed concurrency against a server started with `per_request_spec_decode_metrics = "detailed"` and records, per
request, the prompt length, client-side TTFT and inter-token latency, and the server's per-request `metrics` (timing and
every verify step's accepted / drafted tokens).

    uv run python tools/specdecode_bench.py build-replay <run_dir> <out.jsonl> --env-prefix deepswe --traces 40
    uv run python tools/specdecode_bench.py build-aime <out.jsonl> --depths low high max --samples 4
    uv run python tools/specdecode_bench.py run <requests.jsonl> <results.jsonl> --concurrency 64
"""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx


def openai_function(spec: dict) -> dict:
    """Trace tools and tool calls keep the function fields at the top level; the chat API nests them."""
    if "function" in spec:
        return spec
    return {"type": "function", "function": {k: v for k, v in spec.items() if k not in ("type", "id")}}


def chat_message(message: dict) -> dict:
    out = {"role": message["role"]}
    for key in ("content", "reasoning_content", "tool_call_id", "name"):
        if message.get(key) is not None:
            out[key] = message[key]
    if message.get("tool_calls"):
        out["tool_calls"] = [{"id": call["id"], **openai_function(call)} for call in message["tool_calls"]]
    return out


def build_replay(args) -> None:
    from prime_rl.monitors.file.traces.chunks import open_chunk

    traces_dir = Path(args.source) / "monitors/file/traces"
    entries = [json.loads(line) for line in open(traces_dir / "stream.index.jsonl")]
    entries = [e for e in entries if e["env"].startswith(args.env_prefix) and e.get("ok") and e.get("turns")]
    rng = random.Random(args.seed)
    by_env = {}
    for e in entries:
        by_env.setdefault(e["env"], []).append(e)
    with open(args.out, "w") as out:
        for env, env_entries in sorted(by_env.items()):
            rng.shuffle(env_entries)
            written = 0
            for entry in env_entries:
                if written == args.traces:
                    break
                with open_chunk(traces_dir / "stream", entry["chunk"]) as f:
                    f.seek(entry["offset"])
                    trace = json.loads(f.readline())["traces"][0]
                nodes, calls = trace["nodes"], trace["calls"]
                if len(calls) < args.turns:
                    continue
                sampling = trace["agent"]["config"]["sampling"]
                picks = sorted({int(q * (len(calls) - 1) / (args.turns - 1)) for q in range(args.turns)})
                for k in picks:
                    call = calls[k]
                    path, node = [], nodes[call["node"]].get("parent")
                    while node is not None:
                        path.append(node)
                        node = nodes[node].get("parent")
                    request = {
                        "id": f"{entry['id']}-{k}",
                        "env": env,
                        "turn": k,
                        "turns": len(calls),
                        "context_tokens": call["usage"]["prompt_tokens"] + call["usage"].get("cached_input_tokens", 0),
                        "messages": [chat_message(nodes[i]["message"]) for i in reversed(path)],
                        "tools": [openai_function(tool) for tool in trace.get("tools") or []] or None,
                        "temperature": sampling["temperature"],
                        "top_p": sampling["top_p"],
                        "chat_template_kwargs": sampling.get("chat_template_kwargs") or {},
                        "max_tokens": args.max_tokens,
                    }
                    out.write(json.dumps(request) + "\n")
                written += 1
            print(f"{env}: {written} episodes")


def build_aime(args) -> None:
    from datasets import load_dataset

    rows = load_dataset("MathArena/aime_2026", split="train", revision="10b4e45b7a503075d4da8a0d57916a4f06ce6bd2")
    instruction = "Solve the following math problem. Explain your reasoning and put the final answer in \\boxed{}.\n\n"
    with open(args.out, "w") as out:
        for depth in args.depths:
            for i, row in enumerate(rows):
                for s in range(args.samples):
                    request = {
                        "id": f"aime26-{depth}-{i}-{s}",
                        "env": f"aime26-{depth}",
                        "answer": str(int(row["answer"])),
                        "messages": [{"role": "user", "content": instruction + row["problem"]}],
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "chat_template_kwargs": {"depth": depth},
                        "max_tokens": args.max_tokens,
                    }
                    out.write(json.dumps(request) + "\n")


async def one_request(client: httpx.AsyncClient, model: str, request: dict) -> dict:
    body = {
        "model": model,
        "messages": request["messages"],
        "temperature": request["temperature"],
        "top_p": request["top_p"],
        "max_tokens": request["max_tokens"],
        "chat_template_kwargs": request["chat_template_kwargs"],
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": False},
    }
    if request.get("tools"):
        body["tools"] = request["tools"]
    start = time.perf_counter()
    first, last, text, usage, metrics, finish = None, None, [], None, None, None
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            now = time.perf_counter()
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = "".join(delta.get(k) or "" for k in ("content", "reasoning", "reasoning_content"))
                if piece or delta.get("tool_calls"):
                    first = first or now
                    last = now
                    text.append(delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
            usage = chunk.get("usage") or usage
            metrics = chunk.get("metrics") or metrics
    result = {k: request[k] for k in ("id", "env", "context_tokens", "turn", "answer") if k in request}
    completion = (usage or {}).get("completion_tokens", 0)
    result.update(
        prompt_tokens=(usage or {}).get("prompt_tokens"),
        completion_tokens=completion,
        finish_reason=finish,
        ttft=None if first is None else first - start,
        itl=None if first is None or completion < 2 else (last - first) / (completion - 1),
        latency=time.perf_counter() - start,
        metrics=metrics,
    )
    if "answer" in request:
        import verifiers.v1 as vf

        result["correct"] = float(vf.verify_boxed_math_answer("".join(text), request["answer"], timeout_seconds=5))
    return result


async def run(args) -> None:
    requests = [json.loads(line) for line in open(args.requests)]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in open(args.out)}
    requests = [r for r in requests if r["id"] not in done]
    random.Random(0).shuffle(requests)
    semaphore = asyncio.Semaphore(args.concurrency)
    out = open(args.out, "a")
    start = time.time()
    tokens = 0
    async with httpx.AsyncClient(base_url=args.url, timeout=httpx.Timeout(None)) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]

        async def bounded(request: dict) -> None:
            nonlocal tokens
            async with semaphore:
                try:
                    result = await one_request(client, model, request)
                except httpx.HTTPError as e:
                    print(f"{request['id']} failed: {e!r}", flush=True)
                    return
            tokens += result["completion_tokens"]
            out.write(json.dumps(result) + "\n")
            out.flush()
            print(
                f"{result['id']} ctx {result['prompt_tokens']} out {result['completion_tokens']} "
                f"agg {tokens / (time.time() - start):.0f} tok/s",
                flush=True,
            )

        await asyncio.gather(*(bounded(r) for r in requests))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("build-replay")
    replay.add_argument("source", help="RL run dir with monitors/file/traces")
    replay.add_argument("out", type=Path)
    replay.add_argument("--env-prefix", default="deepswe")
    replay.add_argument("--traces", type=int, default=40, help="episodes per env")
    replay.add_argument("--turns", type=int, default=6, help="turns per episode, spread over its length")
    replay.add_argument("--max-tokens", type=int, default=4096)
    replay.add_argument("--seed", type=int, default=0)
    aime = sub.add_parser("build-aime")
    aime.add_argument("out", type=Path)
    aime.add_argument("--depths", nargs="+", default=["low", "high", "max"])
    aime.add_argument("--samples", type=int, default=4)
    aime.add_argument("--max-tokens", type=int, default=131072)
    runner = sub.add_parser("run")
    runner.add_argument("requests", type=Path)
    runner.add_argument("out", type=Path)
    runner.add_argument("--url", default="http://localhost:8000")
    runner.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()
    if args.command == "build-replay":
        build_replay(args)
    elif args.command == "build-aime":
        build_aime(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
