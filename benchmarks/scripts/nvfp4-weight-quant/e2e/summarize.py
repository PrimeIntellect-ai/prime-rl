"""Compare trainer steps 4 through 20 and the exact logged first-step losses."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass
class Result:
    seconds: float
    minimum: float
    maximum: float
    tokens_per_gpu: float
    peak_gib: float
    loss: float

    def __str__(self) -> str:
        return (
            f"{self.seconds:.3f} [{self.minimum:.3f}, {self.maximum:.3f}], "
            f"{self.tokens_per_gpu:.0f}, {self.peak_gib:.2f}, {self.loss!r}"
        )


def summarize(run: Path) -> Result:
    steps = defaultdict(dict)
    with (run / "monitors/file/metrics.jsonl").open() as metrics:
        for line in metrics:
            row = json.loads(line)
            if row.get("producer") == "trainer":
                steps[row["step"]].update(row)
    steady = [steps[step] for step in range(4, 21)]
    times = [step["time/step"] for step in steady]
    return Result(
        median(times),
        min(times),
        max(times),
        median(step["perf/throughput_per_gpu"] for step in steady),
        max(step["perf/peak_allocated_memory"] for step in steady),
        steps[1]["loss/mean"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    print("Seconds [min, max], tokens/s/GPU, peak allocated GiB, step 1 loss")
    print("| Configuration | Main | PR | Step time change | Identical loss |")
    print("|---|---|---|---:|---|")
    results = {}
    for name in ("qag", "bf16", "qag-cache", "qag-repeat"):
        main, pr = (summarize(args.output_dir / f"{arm}-{name}") for arm in ("main", "pr"))
        change = pr.seconds / main.seconds - 1
        same_loss = main.loss.hex() == pr.loss.hex()
        print(f"| {name} | {main} | {pr} | {change:+.2%} | {same_loss} |")
        results[name] = main, pr

    for arm, first, repeat in zip(("main", "PR"), results["qag"], results["qag-repeat"], strict=True):
        print(
            f"{arm} QAG repeat vs first {repeat.seconds - first.seconds:+.3f} s ({repeat.seconds / first.seconds - 1:+.2%})"
        )


if __name__ == "__main__":
    main()
