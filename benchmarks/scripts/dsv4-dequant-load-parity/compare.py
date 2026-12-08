"""Compare two arms' per-rank digests, load times, peak memory and load errors written by `load_and_digest.py`.

uv run python benchmarks/scripts/dsv4-dequant-load-parity/compare.py BASE_OUT PR_OUT
"""

import argparse
import json
from pathlib import Path

BF16_HINT = "PrimeIntellect/DeepSeek-V4.1-Flash-bf16"


def load_ranks(out_dir: Path) -> list[dict]:
    """The rank records of one arm, ordered by rank."""
    return sorted(
        (json.loads(path.read_text()) for path in out_dir.glob("rank*.json")), key=lambda record: record["rank"]
    )


def first_mismatch(a: dict, b: dict) -> str | None:
    """The first state-dict entry whose digest, dtype or shape differs between two records of the same rank."""
    for name in sorted(a.keys() | b.keys()):
        if a.get(name) != b.get(name):
            return name
    return None


def summarize(name: str, ranks: list[dict]) -> str:
    """One line with an arm's commit, slowest-rank load time and largest per-rank peak memory, or its error."""
    errors = {(record["error_type"], record["error_message"]) for record in ranks if "error_type" in record}
    if errors:
        return f"{name}: {ranks[0]['commit'][:9]} error {sorted(errors)}"
    seconds = max(record["load_seconds"] for record in ranks)
    allocated = max(record["peak_allocated_gib"] for record in ranks)
    reserved = max(record["peak_reserved_gib"] for record in ranks)
    return f"{name}: {ranks[0]['commit'][:9]} load {seconds:.1f} s, peak allocated {allocated:.1f} GiB, reserved {reserved:.1f} GiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arm_a", type=Path)
    parser.add_argument("arm_b", type=Path)
    args = parser.parse_args()

    arm_a, arm_b = load_ranks(args.arm_a), load_ranks(args.arm_b)
    print(summarize(str(args.arm_a), arm_a))
    print(summarize(str(args.arm_b), arm_b))
    if [record["rank"] for record in arm_a] != [record["rank"] for record in arm_b]:
        raise SystemExit("rank sets differ")

    errored = ["error_type" in record for record in arm_a + arm_b]
    if any(errored):
        same = all(errored) and {(r["error_type"], BF16_HINT in r["error_message"]) for r in arm_a + arm_b} == {
            ("ValueError", True)
        }
        print(f"both arms raise ValueError naming {BF16_HINT}: {'yes' if same else 'no'}")
        return

    for a, b in zip(arm_a, arm_b):
        mismatch = first_mismatch(a["digests"], b["digests"])
        if mismatch is not None:
            print(f"digest match: no (first mismatch rank {a['rank']}: {mismatch})")
            return
    entries = sum(len(record["digests"]) for record in arm_a)
    print(f"digest match: yes ({entries} local entries over {len(arm_a)} ranks)")


if __name__ == "__main__":
    main()
