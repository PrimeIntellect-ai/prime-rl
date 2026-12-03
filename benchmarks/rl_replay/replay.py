"""Replay extracted rollouts turn by turn against an inference server, at fixed numbers of rollouts in flight.

Each turn's prompt is the recorded context (the trace's token tree) with every earlier assistant completion replaced by
the tokens this replay generated, so the prefix cache sees what a live rollout sends. Each call generates exactly the
recorded completion length (``ignore_eos``), then the rollout sleeps the recorded tool gap. Every slot that joins a
level starts its first rollout at a random turn (one cold prefill, flagged ``cold``) so the context-length mix is near
steady state from the start; later rollouts start at turn 0. New slots of a level are spread over a ramp.

Writes OUT_DIR/requests.jsonl (one row per call), OUT_DIR/metrics.jsonl (engine ``/metrics`` scraped every 10 s) and
OUT_DIR/levels.json. Summarize with summarize.py.

    uv run python benchmarks/rl_replay/replay.py http://localhost:8000 replay/ out/ --model Qwen/Qwen3-30B-A3B \\
        --schedule 128:1200,192:1200 --metrics-urls http://localhost:8100,http://localhost:8101 \\
        --sampling '{"top_p": 0.99, "top_k": 256, "logprobs": 1}'
"""

import argparse
import asyncio
import glob
import json
import os
import pickle
import random
import resource
import time
import uuid

import aiohttp
import numpy as np
import orjson
import uvloop
import zstandard

SCRAPE_S = 10.0
COUNTERS = (
    "prompt_tokens",
    "generation_tokens",
    "prompt_tokens_cached",
    "prefix_cache_queries",
    "prefix_cache_hits",
    "num_preemptions",
    "request_success",
    "spec_decode_num_drafts",
    "spec_decode_num_accepted_tokens",
)
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
HISTOGRAMS = (
    "request_queue_time_seconds",
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_prefill_kv_computed_tokens",
    "iteration_tokens_total",
)
KEEP = {f"{c}_total" for c in COUNTERS} | set(GAUGES) | {f"{h}_{s}" for h in HISTOGRAMS for s in ("sum", "count")}


def load(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.loads(zstandard.ZstdDecompressor().decompress(f.read()))


class Replay:
    def __init__(self, args: argparse.Namespace, paths: list[str]):
        self.args = args
        self.url = args.url.rstrip("/") + "/inference/v1/generate"
        self.paths = paths
        self.next_path = 0
        self.rng = random.Random(args.seed)
        self.sampling = json.loads(args.sampling)
        self.req_log = open(os.path.join(args.out_dir, "requests.jsonl"), "ab")
        self.state = {"slots": 0, "in_request": 0, "in_gap": 0, "rollouts_done": 0, "requests_done": 0, "errors": 0}
        self.stopping = False

    def take_path(self) -> str:
        if self.next_path % len(self.paths) == 0:
            self.rng.shuffle(self.paths)
        path = self.paths[self.next_path % len(self.paths)]
        self.next_path += 1
        return path

    async def rollout(self, session: aiohttp.ClientSession, rec: dict, start: int) -> None:
        parent, tokens, sampled, calls = rec["parent"], rec["tokens"], rec["sampled"], rec["calls"]
        completion = {c["node"]: c["completion"] for c in calls}
        generated: dict[int, np.ndarray] = {}
        rng = np.random.default_rng(self.rng.randrange(1 << 30))
        salt = uuid.uuid4().hex[:12]
        prev_node, prev_total = None, 0
        for k in range(start, len(calls)):
            if self.stopping:
                return
            node = calls[k]["node"]
            path = []
            p = node
            while p != -1:
                path.append(p)
                p = int(parent[p])
            path.reverse()
            parts = []
            for a in path:
                parts.append(tokens[a])
                if sampled[a] and a != node:
                    if a not in generated:  # an assistant turn before the start turn: random tokens of its length
                        generated[a] = rng.integers(1000, 100000, completion[a], dtype=np.int32)
                    parts.append(generated[a])
            prompt = np.concatenate(parts)
            n = min(calls[k]["completion"], self.args.max_model_len - len(prompt))
            if n <= 0:
                return
            ideal_new = len(prompt) - prev_total if prev_node in path else len(prompt)
            sampling = {**self.sampling, "max_tokens": n, "ignore_eos": True}
            body = orjson.dumps(
                {"model": self.args.model, "token_ids": prompt, "sampling_params": sampling, "cache_salt": salt},
                option=orjson.OPT_SERIALIZE_NUMPY,
            )
            self.state["in_request"] += 1
            t0 = time.time()
            status, out_ids, cached, err = 0, None, None, None
            try:
                async with session.post(
                    self.url, data=body, headers={"Content-Type": "application/json", "X-Session-ID": salt}
                ) as r:
                    status = r.status
                    raw = await r.read()
                if status == 200:
                    data = orjson.loads(raw)
                    out_ids = data["choices"][0]["token_ids"]
                    cached = ((data.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                else:
                    err = raw[:300].decode(errors="replace")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                err = repr(e)
            t1 = time.time()
            self.state["in_request"] -= 1
            self.req_log.write(
                orjson.dumps(
                    {
                        "t0": t0,
                        "t1": t1,
                        "sess": salt,
                        "k": k,
                        "cold": k == start and start > 0,
                        "prompt": len(prompt),
                        "ideal_new": int(ideal_new),
                        "n": n,
                        "status": status,
                        "cached": cached,
                        "err": err,
                    }
                )
                + b"\n"
            )
            if status != 200:
                self.state["errors"] += 1
                return
            self.state["requests_done"] += 1
            generated[node] = np.asarray(out_ids, dtype=np.int32)
            prev_node, prev_total = node, len(prompt) + len(out_ids)
            self.state["in_gap"] += 1
            await asyncio.sleep(calls[k]["gap"])
            self.state["in_gap"] -= 1

    async def slot(self, session: aiohttp.ClientSession) -> None:
        self.state["slots"] += 1
        cold_start = True
        while not self.stopping:
            rec = await asyncio.to_thread(load, self.take_path())
            start = self.rng.randrange(len(rec["calls"])) if cold_start else 0
            cold_start = False
            await self.rollout(session, rec, start)
            self.state["rollouts_done"] += 1

    async def scrape(self, session: aiohttp.ClientSession) -> None:
        with open(os.path.join(self.args.out_dir, "metrics.jsonl"), "ab") as f:
            while not self.stopping:
                t = time.time()
                engines = await asyncio.gather(*(self.scrape_one(session, u) for u in self.args.metrics_urls))
                f.write(orjson.dumps({"t": t, "client": dict(self.state), "engines": engines}) + b"\n")
                f.flush()
                self.req_log.flush()
                await asyncio.sleep(max(0.0, SCRAPE_S - (time.time() - t)))

    async def scrape_one(self, session: aiohttp.ClientSession, base: str) -> dict | None:
        try:
            async with session.get(base.rstrip("/") + "/metrics", timeout=aiohttp.ClientTimeout(total=8)) as r:
                text = await r.text()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None
        vals: dict[str, float] = {}
        for line in text.splitlines():
            if not line.startswith("vllm:"):
                continue
            name, _, value = line.rpartition(" ")
            name = name[len("vllm:") :].split("{", 1)[0]
            if name in KEEP:
                vals[name] = vals.get(name, 0.0) + float(value)
        return vals

    async def run(self, schedule: list[tuple[int, float]]) -> None:
        connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=3600)
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=self.args.request_timeout)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            scraper = asyncio.create_task(self.scrape(session))
            slots: list[asyncio.Task] = []
            levels = []
            for inflight, secs in schedule:
                t = time.time()
                levels.append({"inflight": inflight, "start": t, "end": t + secs})
                with open(os.path.join(self.args.out_dir, "levels.json"), "w") as f:
                    json.dump(levels, f)
                new = inflight - len(slots)
                gap = min(self.args.ramp_s, secs / 4) / max(1, new)
                for _ in range(new):
                    slots.append(asyncio.create_task(self.slot(session)))
                    await asyncio.sleep(gap)
                await asyncio.sleep(max(0.0, t + secs - time.time()))
            self.stopping = True
            for s in slots:
                s.cancel()
            await asyncio.gather(*slots, return_exceptions=True)
            scraper.cancel()
            await asyncio.gather(scraper, return_exceptions=True)
        self.req_log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="Server or router base URL")
    parser.add_argument("replay_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--schedule", required=True, help="Comma list of inflight:seconds, e.g. 128:1200,192:1200")
    parser.add_argument("--metrics-urls", type=lambda s: s.split(","), help="Engine base URLs to scrape (default: url)")
    parser.add_argument("--sampling", default='{"temperature": 1.0, "logprobs": 1}', help="Sampling params JSON")
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--ramp-s", type=float, default=240.0, help="Spread a level's new slots over this long")
    parser.add_argument("--request-timeout", type=float, default=14400.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.metrics_urls = args.metrics_urls or [args.url]

    # One socket per in-flight request: lift the soft fd limit (often 1024) to the hard limit.
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.replay_dir, "*.pkl.zst")))
    schedule = [(int(a), float(b)) for a, b in (x.split(":") for x in args.schedule.split(","))]
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump({**vars(args), "num_rollouts": len(paths)}, f, indent=1)
    uvloop.run(Replay(args, paths).run(schedule))


if __name__ == "__main__":
    main()
