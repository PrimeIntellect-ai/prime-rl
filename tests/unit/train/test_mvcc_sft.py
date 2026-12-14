import json
from pathlib import Path

import numpy as np
import pytest
import torch

from prime_rl.configs.sft import HFDatasetSourceConfig, SFTConfig, SFTDataConfig, SFTValConfig
from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    AgentTraceProgram,
    MutationOp,
    MutationProgram,
    TurnSegment,
)
from prime_rl.trainer.data import CatDataset, cat_collate
from prime_rl.trainer.models.inkling2.mvcc import _build_dag_event_schedule, program_total_computed_tokens
from prime_rl.trainer.sft.data import MVCCJsonlSource, SFTDataset


def _make_single_agent_program(rollout_id: str = "r0") -> MutationProgram:
    return MutationProgram(
        rollout_id=rollout_id,
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=[10, 11, 12, 13],
                generated_token_ids=[101, 102, 103],
                rollout_logprobs=[],
                dropped_trailing_token=True,
                edits_after_turn=[MutationOp(op="evict_blocks", blocks=[0], scope="all")],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[103, 20, 21],
                generated_token_ids=[201, 202],
                rollout_logprobs=[],
                dropped_trailing_token=False,
                edits_after_turn=[],
            ),
        ],
        metadata={"unit_block_size": 16},
    )


def _make_multi_agent_program_with_quirks(rollout_id: str = "r_ma") -> MutationProgram:
    """Includes both a duplicate trailing turn_idx=0 and a split-segment `__seg0` import ref."""
    return MutationProgram(
        rollout_id=rollout_id,
        agents=[
            AgentTraceProgram(
                agent_id="worker__seg0",
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[1, 2, 3],
                        generated_token_ids=[51, 52],
                        rollout_logprobs=[],
                        dropped_trailing_token=True,
                        edits_after_turn=[MutationOp(op="scale_kv", k_scale=1.1, v_scale=1.0, positions=[0, 1])],
                    ),
                    TurnSegment(
                        turn_idx=0,  # duplicate trailing turn_idx quirk
                        input_token_ids=[52, 4],
                        generated_token_ids=[53, 54],
                        rollout_logprobs=[],
                        dropped_trailing_token=False,
                        edits_after_turn=[],
                    ),
                ],
            ),
            AgentTraceProgram(
                agent_id="root",
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[10, 11],
                        generated_token_ids=[61, 62],
                        rollout_logprobs=[],
                        dropped_trailing_token=True,
                        edits_after_turn=[
                            MutationOp(
                                op="import_span_kv",
                                src_agent_id="worker",  # resolves to worker__seg0
                                src_turn_idx=0,
                                src_edit_idx=1,
                                src_positions=[0, 1],
                            )
                        ],
                    ),
                    TurnSegment(
                        turn_idx=1,
                        input_token_ids=[62, 12],
                        generated_token_ids=[63, 64],
                        rollout_logprobs=[],
                        dropped_trailing_token=False,
                        edits_after_turn=[],
                    ),
                ],
            ),
        ],
        metadata={"unit_block_size": 16},
    )


def test_mvcc_jsonl_source_alignment_and_packing(tmp_path: Path) -> None:
    jsonl = tmp_path / "mvcc.jsonl"
    p0 = _make_single_agent_program("r0")
    p1 = _make_multi_agent_program_with_quirks("r1")
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"rollout_id": "r0", "kv_mutation_program": json.loads(p0.to_json())}),
                json.dumps({"rollout_id": "r1", "kv_mutation_program": json.loads(p1.to_json())}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    src = MVCCJsonlSource(jsonl, name="mvcc_test", shuffle=False, seq_len=64)
    assert src.size == 2

    # Check single-agent exact token/target/loss_mask alignment
    s0 = src.sample(0)
    assert s0 is not None
    assert s0["input_ids"].tolist() == [10, 11, 12, 13, 101, 102, 103, 20, 21, 201, 202]
    assert s0["target_ids"][s0["loss_mask"]].tolist() == [101, 102, 103, 201, 202]
    assert s0["kv_unit_block_size"] == 16
    assert program_total_computed_tokens(MutationProgram.from_json(s0["mutation_programs"][0])) == len(s0["input_ids"])

    # Check multi-agent quirk sanitization + DAG schedule validity
    s1 = src.sample(1)
    assert s1 is not None
    assert s1["target_ids"][s1["loss_mask"]].tolist() == [51, 52, 53, 54, 61, 62, 63, 64]
    parsed_p1 = MutationProgram.from_json(s1["mutation_programs"][0])
    _build_dag_event_schedule(parsed_p1, 0, len(s1["input_ids"]))

    # Check CatDataset packing + padding preserves mutation_programs & DAG schedules
    ds = SFTDataset([src], max_epochs=1, dp_rank=0, dp_size=1)
    cat_ds = CatDataset(ds, seq_len=64, pad_to_multiple_of=64)
    packs = [cat_collate([p]) for p in cat_ds]
    assert len(packs) == 1
    batch = packs[0]
    assert batch["input_ids"].shape == (1, 64)
    assert int(batch["seq_lens"].sum()) == 64
    assert len(batch["mutation_programs"]) == 2
    assert batch["kv_unit_block_size"] == 16
    offset = 0
    for p_json, sl in zip(batch["mutation_programs"], batch["seq_lens"].tolist()):
        _build_dag_event_schedule(MutationProgram.from_json(p_json), offset, sl)
        offset += sl


def test_sft_config_allows_mvcc_jsonl_without_typed_renderer(tmp_path: Path) -> None:
    jsonl = tmp_path / "mvcc.jsonl"
    jsonl.write_text("{}\n", encoding="utf-8")
    cfg = SFTConfig(
        max_steps=10,
        data=SFTDataConfig(
            seq_len=128,
            batch_size=2,
            micro_batch_size=1,
            source=[HFDatasetSourceConfig(name="train", dataset=str(jsonl), format="mvcc_jsonl")],
        ),
        val=SFTValConfig(
            interval=5,
            data=SFTDataConfig(
                seq_len=128,
                batch_size=1,
                micro_batch_size=1,
                source=[HFDatasetSourceConfig(name="val", dataset=str(jsonl), format="mvcc_jsonl")],
            ),
        ),
    )
    assert cfg.data.source[0].format == "mvcc_jsonl"
