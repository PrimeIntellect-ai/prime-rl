"""Unit tests for tools/audit_contamination.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "audit_contamination.py"
_SPEC = importlib.util.spec_from_file_location("audit_contamination", _TOOL_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_behavioral_filter_flags_leaked_doc_and_preserves_clean_docs(tmp_path: Path):
    rows = [
        {
            "step": 100,
            "tokens_seen": 10_000,
            "docs": [
                {"doc_id": "c0", "category": "code", "bpb": 0.60},
                {"doc_id": "c1", "category": "code", "bpb": 0.62},
                {"doc_id": "c2", "category": "code", "bpb": 0.58},
                {"doc_id": "leaked", "category": "code", "bpb": 0.61},
            ],
        },
        {
            "step": 200,
            "tokens_seen": 20_000,
            "docs": [
                {"doc_id": "c0", "category": "code", "bpb": 0.59},
                {"doc_id": "c1", "category": "code", "bpb": 0.61},
                {"doc_id": "c2", "category": "code", "bpb": 0.57},
                {"doc_id": "leaked", "category": "code", "bpb": 0.51},  # -16.4% vs ~-1.7% median
            ],
        },
        {
            "step": 300,
            "tokens_seen": 30_000,
            "docs": [
                {"doc_id": "c0", "category": "code", "bpb": 0.58},
                {"doc_id": "c1", "category": "code", "bpb": 0.60},
                {"doc_id": "c2", "category": "code", "bpb": 0.56},
                {"doc_id": "leaked", "category": "code", "bpb": 0.54},
            ],
        },
    ]
    jsonl = tmp_path / "bpb.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = _MOD.load_checkpoint_bpb_jsonl(jsonl)
    report = _MOD.run_behavioral_contamination_audit(
        loaded["steps"], loaded["docs"], loaded["bpb_matrix"], drop_threshold=0.05
    )

    assert report["num_flagged"] == 1
    assert report["flagged_docs"][0]["doc_id"] == "leaked"
    assert report["flagged_docs"][0]["step_to"] == 200
    assert report["by_category"]["code"]["flagged"] == 1
    assert report["filtered_final_bpb"] == pytest.approx((0.58 + 0.60 + 0.56) / 3.0)
    assert report["filtered_final_bpb"] > report["raw_final_bpb"]
