"""Markdown table of the ``result.json`` files of bench_modelexpress.py, the smallest model first.

python benchmarks/weight_broadcast/summarize.py RUN_DIR...
"""

import json
import sys
from pathlib import Path

COLUMNS = {
    "Model": lambda r: f"`{r['model']}`",
    "Trainer": lambda r: r["trainer"],
    "Engine": lambda r: r["engine"],
    "Weights (GB)": lambda r: f"{r['model_gb']:.0f}",
    "Read by all GPUs (GB)": lambda r: f"{r['read_gb']:.0f}",
    "Reads per GPU": lambda r: f"{r['reads_per_worker']:,}",
    "First transfer (s)": lambda r: f"{r['first_update_s']:.1f}",
    "Transfer, median / max (s)": lambda r: f"{r['update_s']:.2f} / {r['update_max_s']:.2f}",
    "Inference paused, median (s)": lambda r: f"{r['paused_s']:.2f}",
    "Trainer blocked (s)": lambda r: f"{r['trainer_blocked_s']:.2f}",
    "GB/s": lambda r: f"{r['gb_per_s']:.0f}",
}


def main() -> None:
    results = [json.loads((Path(run) / "result.json").read_text()) for run in sys.argv[1:]]
    print(f"| {' | '.join(COLUMNS)} |")
    print(f"|{'|'.join(['---'] * 3 + ['---:'] * (len(COLUMNS) - 3))}|")
    for result in sorted(results, key=lambda result: result["model_gb"]):
        print(f"| {' | '.join(cell(result) for cell in COLUMNS.values())} |")


if __name__ == "__main__":
    main()
