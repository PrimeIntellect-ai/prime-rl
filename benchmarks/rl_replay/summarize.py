"""Steady-state summary per in-flight level of replay.py runs.

The window of a level runs from max(level start + warmup, last cold request of the level done + 30 s) to the level end.
Rates are totals over all scraped engines. ``prefill_tok_s`` is what the engines computed; ``ideal_new_tok_s`` is what
a perfect prefix cache would compute (the tokens new since the rollout's previous call).

    uv run python benchmarks/rl_replay/summarize.py out/ [out2/ ...] --warmup-s 300
"""

import argparse
import json
import os

import numpy as np
import orjson


def total(engines: list[dict | None], name: str) -> float:
    return sum(e.get(name, 0.0) for e in engines if e)


def summarize(run_dir: str, warmup_s: float) -> list[dict]:
    levels = json.load(open(os.path.join(run_dir, "levels.json")))
    scrapes = [orjson.loads(line) for line in open(os.path.join(run_dir, "metrics.jsonl"), "rb")]
    requests = [orjson.loads(line) for line in open(os.path.join(run_dir, "requests.jsonl"), "rb")]
    rows = []
    for level in levels:
        cold_done = [
            r["t1"] for r in requests if r["cold"] and r["status"] == 200 and level["start"] <= r["t0"] < level["end"]
        ]
        w0 = max(level["start"] + warmup_s, max(cold_done, default=0) + 30)
        w1 = min(level["end"], scrapes[-1]["t"])
        window = [s for s in scrapes if w0 <= s["t"] <= w1 and all(s["engines"])]
        if len(window) < 3:
            rows.append({"inflight": level["inflight"], "window_s": 0})
            continue
        a, b = window[0], window[-1]
        dt = b["t"] - a["t"]

        def rate(name: str) -> float:
            return (total(b["engines"], name) - total(a["engines"], name)) / dt

        def hist_mean(name: str) -> float:
            n = rate(f"{name}_count")
            return rate(f"{name}_sum") / n if n else float("nan")

        def gauge(name: str, agg=np.mean) -> float:
            return float(np.mean([agg([e[name] for e in s["engines"]]) for s in window]))

        prompt = rate("prompt_tokens_total")
        queries = rate("prefix_cache_queries_total")
        drafts = rate("spec_decode_num_drafts_total")
        done = [r for r in requests if w0 <= r["t1"] <= w1 and r["status"] == 200]
        latency = np.array([r["t1"] - r["t0"] for r in done]) if done else np.array([np.nan])
        rows.append(
            {
                "inflight": level["inflight"],
                "window_s": round(dt),
                "gen_tok_s": rate("generation_tokens_total"),
                "prompt_tok_s": prompt,
                "prefill_tok_s": rate("request_prefill_kv_computed_tokens_sum"),
                "ideal_new_tok_s": sum(r["ideal_new"] for r in done) / dt,
                "prefix_hit": rate("prefix_cache_hits_total") / queries if queries else float("nan"),
                "kv_mean": gauge("kv_cache_usage_perc"),
                "kv_max": gauge("kv_cache_usage_perc", np.max),
                "running": gauge("num_requests_running", np.sum),
                "waiting": gauge("num_requests_waiting", np.sum),
                "preempt_per_min": 60 * rate("num_preemptions_total"),
                "ttft_s": hist_mean("time_to_first_token_seconds"),
                "queue_s": hist_mean("request_queue_time_seconds"),
                "req_decode_tok_s": 1 / hist_mean("inter_token_latency_seconds"),
                "engine_steps_s": rate("iteration_tokens_total_count") / len(b["engines"]),
                "accept_len": 1 + rate("spec_decode_num_accepted_tokens_total") / drafts if drafts else float("nan"),
                "lat_p50_s": float(np.percentile(latency, 50)),
                "lat_p90_s": float(np.percentile(latency, 90)),
                "errors": sum(1 for r in requests if w0 <= r["t1"] <= w1 and r["status"] != 200),
            }
        )
    return rows


COLUMNS = [
    ("inflight", "{:>8d}"),
    ("window_s", "{:>8d}"),
    ("gen_tok_s", "{:>9.0f}"),
    ("prefill_tok_s", "{:>9.0f}"),
    ("ideal_new_tok_s", "{:>9.0f}"),
    ("prefix_hit", "{:>6.3f}"),
    ("kv_mean", "{:>6.2f}"),
    ("kv_max", "{:>6.2f}"),
    ("running", "{:>7.0f}"),
    ("waiting", "{:>7.1f}"),
    ("preempt_per_min", "{:>7.1f}"),
    ("ttft_s", "{:>6.2f}"),
    ("req_decode_tok_s", "{:>7.1f}"),
    ("engine_steps_s", "{:>6.1f}"),
    ("accept_len", "{:>6.2f}"),
    ("lat_p50_s", "{:>7.1f}"),
    ("lat_p90_s", "{:>7.1f}"),
    ("errors", "{:>6d}"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--warmup-s", type=float, default=300.0)
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        rows = summarize(run_dir, args.warmup_s)
        json.dump(rows, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
        print(f"== {run_dir}")
        print(" ".join(c for c, _ in COLUMNS))
        for r in rows:
            print(" ".join(f.format(r[c]) if c in r else "-" for c, f in COLUMNS))


if __name__ == "__main__":
    main()
