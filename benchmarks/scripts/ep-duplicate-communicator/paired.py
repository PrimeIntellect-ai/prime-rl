"""Paired step-time deltas (fix minus base) per round of run_arm.sh runs, with a 95% t interval over rounds."""

import argparse
import statistics
from pathlib import Path

from compare import metrics

T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def step_times(run_dir: Path, warmup: int) -> list[float]:
    return [row["time/step"] for row in metrics(run_dir) if row["step"] > warmup]


def interval(deltas: list[float]) -> tuple[float, float]:
    mean = statistics.mean(deltas)
    half = T_975[len(deltas) - 1] * statistics.stdev(deltas) / len(deltas) ** 0.5
    return mean, half


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="directory holding <layout>-r<round>-<arm> run directories")
    parser.add_argument("layout", help="layout prefix, e.g. cp8")
    parser.add_argument("--warmup", type=int, default=5, help="steps excluded from the timing statistics")
    args = parser.parse_args()
    rounds = sorted(int(path.name.split("-r")[1].split("-")[0]) for path in args.out.glob(f"{args.layout}-r*-base"))
    stats = {"median": statistics.median, "mean": statistics.mean}
    per_arm = {arm: {name: [] for name in stats} for arm in ("base", "fix")}
    deltas = {name: [] for name in stats}
    print(f"{args.layout}: fix minus base per round, steps > {args.warmup}, in ms and percent of base")
    print(f"{'round':>5} {'base median':>12} {'fix median':>11} {'d median':>9} {'d mean':>9}")
    for round_ in rounds:
        times = {arm: step_times(args.out / f"{args.layout}-r{round_}-{arm}", args.warmup) for arm in ("base", "fix")}
        for name, stat in stats.items():
            for arm in times:
                per_arm[arm][name].append(stat(times[arm]))
            deltas[name].append(per_arm["fix"][name][-1] - per_arm["base"][name][-1])
        base_median = per_arm["base"]["median"][-1]
        print(
            f"{round_:>5} {base_median:>12.4f} {per_arm['fix']['median'][-1]:>11.4f} "
            f"{deltas['median'][-1] * 1e3:>+6.1f} ms {deltas['mean'][-1] * 1e3:>+6.1f} ms "
            f"({deltas['median'][-1] / base_median:+.2%}, {deltas['mean'][-1] / per_arm['base']['mean'][-1]:+.2%})"
        )
    for name in stats:
        mean, half = interval(deltas[name])
        base = statistics.mean(per_arm["base"][name])
        print(
            f"{name} delta over {len(rounds)} rounds: {mean * 1e3:+.2f} ms, 95% t interval "
            f"[{(mean - half) * 1e3:+.2f}, {(mean + half) * 1e3:+.2f}] ms "
            f"({mean / base:+.3%} [{(mean - half) / base:+.3%}, {(mean + half) / base:+.3%}])"
        )
    for arm in ("base", "fix"):
        medians = per_arm[arm]["median"]
        print(
            f"{arm} median over rounds: {statistics.mean(medians):.4f} s, range {(max(medians) - min(medians)) * 1e3:.1f} ms, "
            f"stdev {statistics.stdev(medians) * 1e3:.1f} ms"
        )


if __name__ == "__main__":
    main()
