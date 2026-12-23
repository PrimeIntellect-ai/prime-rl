"""Checkpoint-level bits-per-byte (BPB) behavioral contamination audit.

Implements the consecutive-checkpoint loss-drop contamination filter described in
Prime Intellect's INTELLECT-5-mini pretraining report (2026-12-22):

Given per-document BPB scores evaluated across an ordered sequence of pretraining
checkpoints, flags any evaluation document whose fractional BPB drop between two
consecutive checkpoints is at least `drop_threshold` (default 5%) deeper than its
category median change:

    frac_delta_i(t) = (bpb_i(t) - bpb_i(t-1)) / bpb_i(t-1)
    rel_delta_i(t)  = frac_delta_i(t) - median_{j in cat(i)}(frac_delta_j(t))
    flagged if min_t rel_delta_i(t) <= -drop_threshold

Input JSONL format (one record per checkpoint in ascending step order):
    {"step": 1000, "tokens_seen": 1000000, "docs": [
        {"doc_id": "...", "category": "code", "bpb": 0.412, "relationship": "unknown"},
        ...
    ]}
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_checkpoint_bpb_jsonl(path: str | Path) -> dict:
    """Loads ordered per-checkpoint BPB records into a dense `(C, D)` matrix."""
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if len(records) < 2:
        raise ValueError(f"Need at least 2 checkpoints to audit consecutive drops; got {len(records)}")

    records.sort(key=lambda r: int(r["step"]))
    doc_meta: list[dict] = []
    doc_index: dict[str, int] = {}
    for d in records[0]["docs"]:
        doc_index[d["doc_id"]] = len(doc_meta)
        doc_meta.append(
            {
                "doc_id": d["doc_id"],
                "category": d.get("category", "general"),
                "relationship": d.get("relationship", "unknown"),
            }
        )

    mat = np.full((len(records), len(doc_meta)), np.nan, dtype=np.float64)
    steps: list[int] = []
    tokens_seen: list[int] = []
    for t, rec in enumerate(records):
        steps.append(int(rec["step"]))
        tokens_seen.append(int(rec.get("tokens_seen", 0)))
        for d in rec["docs"]:
            idx = doc_index.get(d["doc_id"])
            if idx is not None:
                mat[t, idx] = float(d["bpb"])

    return {"steps": steps, "tokens_seen": tokens_seen, "docs": doc_meta, "bpb_matrix": mat}


def run_behavioral_contamination_audit(
    steps: list[int],
    docs: list[dict],
    bpb_matrix: np.ndarray,
    drop_threshold: float = 0.05,
) -> dict:
    """Applies the >=5% consecutive-checkpoint relative BPB drop contamination filter."""
    mat = np.asarray(bpb_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError(f"Expected 2D (num_ckpts>=2, num_docs) BPB matrix; got {mat.shape}")
    n_ckpts, n_docs = mat.shape

    categories = sorted({d["category"] for d in docs})
    cat_indices = {cat: [i for i, d in enumerate(docs) if d["category"] == cat] for cat in categories}

    flagged: dict[str, dict] = {}
    max_rel_drop = np.zeros(n_docs, dtype=np.float64)

    for t in range(1, n_ckpts):
        prev_bpb = mat[t - 1]
        curr_bpb = mat[t]
        frac_change = (curr_bpb - prev_bpb) / np.maximum(prev_bpb, 1e-9)

        for cat, idxs in cat_indices.items():
            cat_changes = frac_change[idxs]
            valid = cat_changes[np.isfinite(cat_changes)]
            cat_median = float(np.median(valid)) if valid.size else 0.0
            rel_changes = cat_changes - cat_median

            for local_i, doc_idx in enumerate(idxs):
                rel = float(rel_changes[local_i])
                if not math.isfinite(rel):
                    continue
                if rel < max_rel_drop[doc_idx]:
                    max_rel_drop[doc_idx] = rel
                if rel <= -drop_threshold:
                    doc_id = docs[doc_idx]["doc_id"]
                    prev = flagged.get(doc_id)
                    if prev is None or rel < prev["rel_delta"]:
                        flagged[doc_id] = {
                            "doc_id": doc_id,
                            "category": cat,
                            "relationship": docs[doc_idx].get("relationship", "unknown"),
                            "step_from": int(steps[t - 1]),
                            "step_to": int(steps[t]),
                            "rel_delta": rel,
                            "bpb_from": float(prev_bpb[doc_idx]),
                            "bpb_to": float(curr_bpb[doc_idx]),
                        }

    final_bpb = mat[-1]
    clean_mask = np.array([d["doc_id"] not in flagged for d in docs], dtype=bool)

    by_category: dict[str, dict] = {}
    for cat, idxs in cat_indices.items():
        cat_final = final_bpb[idxs]
        cat_clean = [i for i in idxs if clean_mask[i]]
        by_category[cat] = {
            "total": len(idxs),
            "flagged": len(idxs) - len(cat_clean),
            "raw_final_bpb": float(np.nanmean(cat_final)),
            "filtered_final_bpb": float(np.nanmean(final_bpb[cat_clean])) if cat_clean else float("nan"),
        }

    return {
        "drop_threshold": drop_threshold,
        "num_checkpoints": n_ckpts,
        "num_docs": n_docs,
        "num_flagged": len(flagged),
        "raw_final_bpb": float(np.nanmean(final_bpb)),
        "filtered_final_bpb": float(np.nanmean(final_bpb[clean_mask])) if clean_mask.any() else float("nan"),
        "by_category": by_category,
        "flagged_docs": sorted(flagged.values(), key=lambda r: r["rel_delta"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit per-checkpoint BPB trajectories for contamination.")
    parser.add_argument("input_jsonl", help="Path to checkpoint BPB JSONL file.")
    parser.add_argument("--drop-threshold", type=float, default=0.05, help="Relative drop threshold (default: 0.05).")
    parser.add_argument("--out", help="Optional output JSON report path.")
    args = parser.parse_args()

    loaded = load_checkpoint_bpb_jsonl(args.input_jsonl)
    report = run_behavioral_contamination_audit(
        steps=loaded["steps"],
        docs=loaded["docs"],
        bpb_matrix=loaded["bpb_matrix"],
        drop_threshold=args.drop_threshold,
    )
    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
