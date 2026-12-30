import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from prime_rl.configs.components.trainer.data import (
    HFDatasetSourceConfig,
    PretrainDataConfig,
    SFTDataConfig,
    SFTValConfig,
    TokenSourceConfig,
)
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    AgentTraceProgram,
    MutationOp,
    MutationProgram,
    TurnSegment,
    build_event_schedule,
    program_computed_length,
)
from prime_rl.trainer.data import (
    CatDataset,
    cat_collate,
    get_dataset_progress,
    get_dataset_state,
    setup_dataloader,
    with_workers,
)
from prime_rl.trainer.sft.data import MVCCJsonlSource, SFTDataset, load_sft_dataset, setup_sft_dataset


def _load_compiler_modules():
    """Load Inkling-2 config and MVCC compiler on CPU without importing GPU/Triton model kernels."""
    directory = Path(__file__).resolve().parents[4] / "src/prime_rl/trainer/models/inkling2"
    modules = []
    config_name = "prime_rl.trainer.models.inkling2.configuration_inkling2"
    previous_config = sys.modules.get(config_name)
    try:
        for name in ("configuration_inkling2", "mvcc"):
            spec = importlib.util.spec_from_file_location(f"_mvcc_sft_test_{name}", directory / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            modules.append(module)
            if name == "configuration_inkling2":
                sys.modules[config_name] = module
    finally:
        if previous_config is None:
            sys.modules.pop(config_name, None)
        else:
            sys.modules[config_name] = previous_config
    return modules


_config_mod, _mvcc_mod = _load_compiler_modules()
Inkling2TextConfig = _config_mod.Inkling2TextConfig
compile_inkling2_mvcc_plan = _mvcc_mod.compile_inkling2_mvcc_plan
program_total_computed_tokens = _mvcc_mod.program_total_computed_tokens


def _tiny_inkling2_config() -> Inkling2TextConfig:
    return Inkling2TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window_size=64,
        sconv_kernel_size=4,
    )


def _make_evicting_program(rollout_id: str = "r0", unit_block_size: int = 16) -> MutationProgram:
    """Two-turn single-agent program that evicts block 0 (16 tokens) between turn 0 and turn 1."""
    return MutationProgram(
        rollout_id=rollout_id,
        segments=[
            TurnSegment(
                turn_idx=0,
                input_token_ids=list(range(10, 42)),  # 32 prompt tokens (blocks 0 and 1)
                generated_token_ids=[101, 102, 103, 104],  # 3 computed (dropped trailing 104), 4 supervised
                rollout_logprobs=[],
                dropped_trailing_token=True,
                edits_after_turn=[MutationOp(op="evict_blocks", blocks=[0], scope="all")],
            ),
            TurnSegment(
                turn_idx=1,
                input_token_ids=[104, 50, 51, 52],  # 4 delta tokens
                generated_token_ids=[201, 202, 203],  # 3 computed, 3 supervised (trailing not dropped)
                rollout_logprobs=[],
                dropped_trailing_token=False,
                edits_after_turn=[],
            ),
        ],
        metadata={"unit_block_size": unit_block_size},
    )


def _make_multi_agent_program_with_quirks(rollout_id: str = "r_ma") -> MutationProgram:
    """Multi-agent DAG with duplicate trailing turn_idx=0 and split-segment `__seg0` import reference."""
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


def _make_reverse_ordered_dag_program(rollout_id: str = "r_rev") -> MutationProgram:
    """Co-packed multi-agent DAG where root (serialized first) imports from worker (serialized later)."""
    return MutationProgram(
        rollout_id=rollout_id,
        agents=[
            AgentTraceProgram(
                agent_id="root",
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[10, 11, 12, 13],
                        generated_token_ids=[61, 62, 63],
                        rollout_logprobs=[],
                        dropped_trailing_token=True,
                        edits_after_turn=[],
                    ),
                    TurnSegment(
                        turn_idx=1,
                        input_token_ids=[63, 14, 15],
                        generated_token_ids=[64, 65],
                        rollout_logprobs=[],
                        dropped_trailing_token=True,
                        edits_after_turn=[
                            MutationOp(
                                op="import_span_kv",
                                src_agent_id="worker",
                                src_turn_idx=0,
                                src_edit_idx=0,
                                src_positions=[0, 1],
                            )
                        ],
                    ),
                    TurnSegment(
                        turn_idx=2,
                        input_token_ids=[65, 16],
                        generated_token_ids=[66, 67],
                        rollout_logprobs=[],
                        dropped_trailing_token=False,
                        edits_after_turn=[],
                    ),
                ],
            ),
            AgentTraceProgram(
                agent_id="worker",
                segments=[
                    TurnSegment(
                        turn_idx=0,
                        input_token_ids=[1, 2, 3, 4],
                        generated_token_ids=[51, 52, 53],
                        rollout_logprobs=[],
                        dropped_trailing_token=False,
                        edits_after_turn=[],
                    ),
                ],
            ),
        ],
        metadata={"unit_block_size": 16},
    )


def test_sft_trainer_config_validates_mvcc_jsonl_and_kv_programming(tmp_path: Path) -> None:
    jsonl = tmp_path / "mvcc.jsonl"
    jsonl.write_text("{}\n", encoding="utf-8")

    # SFTTrainerConfig auto-enables kv_programming and skips typed renderer requirement for all-mvcc_jsonl
    trainer_cfg = SFTTrainerConfig(
        max_steps=10,
        model={"name": "/local/inkling2-checkpoint"},
        data=SFTDataConfig(
            seq_len=128,
            batch_size=2,
            micro_batch_size=1,
            num_workers=0,
            source=[HFDatasetSourceConfig(name="train", dataset=str(jsonl), format="mvcc_jsonl")],
        ),
        val=SFTValConfig(
            interval=5,
            data=SFTDataConfig(
                seq_len=128,
                batch_size=1,
                micro_batch_size=1,
                num_workers=0,
                source=[HFDatasetSourceConfig(name="val", dataset=str(jsonl), format="mvcc_jsonl")],
            ),
        ),
    )
    assert trainer_cfg.data.source[0].format == "mvcc_jsonl"
    assert trainer_cfg.data.source[0].mvcc_program_field == "kv_mutation_program"
    assert trainer_cfg.data.num_workers == 0
    assert trainer_cfg.kv_programming is True

    # SFTConfig entrypoint propagates kv_programming=True to trainer_config()
    sft_cfg = SFTConfig(
        max_steps=10,
        model={"name": "/local/inkling2-checkpoint"},
        data=SFTDataConfig(
            seq_len=128,
            batch_size=2,
            micro_batch_size=1,
            num_workers=0,
            source=[HFDatasetSourceConfig(name="train", dataset=str(jsonl), format="mvcc_jsonl")],
        ),
    )
    assert sft_cfg.kv_programming is True
    assert sft_cfg.trainer_config().kv_programming is True

    # Explicit kv_programming=True validates cleanly, and non-MVCC configs default to kv_programming=False
    explicit_cfg = SFTTrainerConfig(
        kv_programming=True,
        model={"name": "/local/inkling2-checkpoint"},
        data=SFTDataConfig(
            seq_len=128,
            batch_size=2,
            micro_batch_size=1,
            source=[HFDatasetSourceConfig(name="train", dataset=str(jsonl), format="mvcc_jsonl")],
        ),
    )
    assert explicit_cfg.kv_programming is True
    assert SFTTrainerConfig(data=SFTDataConfig(fake={"length": "fixed"})).kv_programming is False

    # Standard HF sources keep kv_programming=False and still require a typed renderer
    with pytest.raises(ValueError, match="typed renderer"):
        SFTTrainerConfig(
            model={"name": "/local/unregistered-model"},
            data=SFTDataConfig(
                seq_len=128,
                batch_size=2,
                micro_batch_size=1,
                source=[HFDatasetSourceConfig(name="train", dataset="org/dataset")],
            ),
        )

    # PretrainDataConfig still forbids num_workers=0
    with pytest.raises(ValueError):
        PretrainDataConfig(
            num_workers=0,
            source=[TokenSourceConfig(name="pretrain", path=tmp_path)],
        )


def test_mvcc_jsonl_source_token_alignment_quirks_and_truncation(tmp_path: Path) -> None:
    jsonl = tmp_path / "mvcc.jsonl"
    p0 = _make_evicting_program("r0", unit_block_size=16)
    p1 = _make_multi_agent_program_with_quirks("r1")
    p2 = _make_reverse_ordered_dag_program("r2")
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"rollout_id": "r0", "kv_mutation_program": json.loads(p0.to_json())}),
                json.dumps({"rollout_id": "r1", "mutation_program": json.loads(p1.to_json())}),
                json.dumps({"rollout_id": "r2", "kv_mutation_program": json.loads(p2.to_json())}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    src = MVCCJsonlSource(jsonl, name="mvcc_test", shuffle=False, seq_len=64)
    assert src.size == 3

    # Single-agent exact token / target / loss_mask alignment
    s0 = src.sample(0)
    assert s0 is not None
    expected_in = list(range(10, 42)) + [101, 102, 103] + [104, 50, 51, 52] + [201, 202, 203]
    assert s0["input_ids"].tolist() == expected_in
    assert s0["target_ids"][s0["loss_mask"]].tolist() == [101, 102, 103, 104, 201, 202, 203]
    assert s0["seq_lens"] == [len(expected_in)]
    assert s0["kv_unit_block_size"] == 16
    parsed_p0 = MutationProgram.from_json(s0["mutation_programs"][0])
    assert program_computed_length(parsed_p0) == program_total_computed_tokens(parsed_p0) == len(expected_in)

    # Multi-agent quirk sanitization (duplicate turn_idx + split-segment __seg0 import ref)
    s1 = src.sample(1)
    assert s1 is not None
    assert s1["target_ids"][s1["loss_mask"]].tolist() == [51, 52, 53, 54, 61, 62, 63, 64]
    parsed_p1 = MutationProgram.from_json(s1["mutation_programs"][0])
    assert [seg.turn_idx for seg in parsed_p1.agents[0].segments] == [0, 1]
    assert parsed_p1.agents[1].segments[0].edits_after_turn[0].src_agent_id == "worker__seg0"
    build_event_schedule(parsed_p1, 0, len(s1["input_ids"]))

    # Single-agent truncation keeps input_ids / target_ids / loss_mask / MutationProgram aligned
    trunc_src = MVCCJsonlSource(jsonl, name="mvcc_trunc", shuffle=False, seq_len=36)
    st0 = trunc_src.sample(0)
    assert st0 is not None
    assert len(st0["input_ids"]) == 36
    assert program_computed_length(MutationProgram.from_json(st0["mutation_programs"][0])) == 36
    assert st0["target_ids"][st0["loss_mask"]].tolist() == [101, 102, 103, 104]

    # Multi-agent safe_kv_cut truncation backs up strictly below seq_len to a causally closed prefix
    dag_trunc_src = MVCCJsonlSource(jsonl, name="mvcc_dag_trunc", shuffle=False, seq_len=15)
    st2 = dag_trunc_src.sample(2)
    assert st2 is not None
    parsed_st2 = MutationProgram.from_json(st2["mutation_programs"][0])
    assert len(st2["input_ids"]) == program_computed_length(parsed_st2) < 15
    build_event_schedule(parsed_st2, 0, len(st2["input_ids"]))


def test_mvcc_jsonl_packing_compiles_exact_mvcc_replay_plan_matching_rl(tmp_path: Path) -> None:
    """Verify SFT micro-batches compile via compile_inkling2_mvcc_plan with exact post-eviction masks,
    compacted positions, sconv replay, CP sharding, and exact parity with RL's MVCC replay contract."""
    jsonl = tmp_path / "mvcc.jsonl"
    p0 = _make_evicting_program("r0", unit_block_size=16)  # 42 tokens: 35 in turn 0 + 7 in turn 1
    p1 = _make_multi_agent_program_with_quirks("r1")  # 17 tokens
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

    data_cfg = SFTDataConfig(
        seq_len=64,
        batch_size=1,
        micro_batch_size=1,
        pad_to_seq_len=True,
        num_workers=0,
        shuffle=False,
        source=[HFDatasetSourceConfig(name="mvcc", dataset=str(jsonl), format="mvcc_jsonl")],
    )
    # load_sft_dataset skips mvcc_jsonl without touching HF
    assert load_sft_dataset(data_cfg) == {}

    ds = setup_sft_dataset(tokenizer=None, config=data_cfg, dp_rank=0, dp_size=1, max_epochs=1)
    dl = setup_dataloader(ds, data_cfg, cp=2)
    batches = list(dl)
    assert len(batches) == 1
    batch = batches[0]

    # Micro-batch layout matches RL trainer MVCC contract
    assert batch["input_ids"].shape == (1, 64)
    assert batch["target_ids"].shape == (1, 64)
    assert batch["loss_mask"].shape == (1, 64)
    assert batch["seq_lens"].tolist() == [42, 22]  # 17 real + 5 trailing pad tokens folded into last doc
    assert len(batch["mutation_programs"]) == 2
    assert batch["kv_unit_block_size"] == 16
    assert not batch["loss_mask"][0, 59:].any()

    # Compile MVCC plan identically to trainer/train.py and trainer/rl/train.py
    model_cfg = _tiny_inkling2_config()
    parsed = [MutationProgram.from_json(p) for p in batch["mutation_programs"]]
    sft_plan = compile_inkling2_mvcc_plan(
        parsed,
        batch["seq_lens"].tolist(),
        model_cfg,
        unit_block_size=int(batch.get("kv_unit_block_size", 64)),
        device="cpu",
        cp_size=1,
        cp_rank=0,
    )

    # Doc 0: turn 0 (tokens 0..34) sees positions 0..34; turn 1 (tokens 35..41) runs after evicting block 0 (16 tokens)
    assert sft_plan.position_ids[0, :35].tolist() == list(range(35))
    assert sft_plan.position_ids[0, 35:42].tolist() == list(range(19, 26))

    layer0 = sft_plan.for_visit(0)
    # In doc 0 epoch 0 (turn 0), block 0 (tokens 0..15) is visible (kv_phys_pos >= 0);
    # in epoch 1 (turn 1), block 0 is evicted (kv_phys_pos < 0) while tokens 16..34 shift to physical pos 0..18!
    assert layer0.kv_phys_pos[0, 0, :16].tolist() == list(range(16))
    assert (layer0.kv_phys_pos[0, 1, :16] < 0).all().item() is True
    assert layer0.kv_phys_pos[0, 1, 16:35].tolist() == list(range(19))
    # Verify FlexAttention BlockMask mask_mod enforces post-eviction visibility directly
    mask_mod = layer0.block_mask.mask_mod
    q_turn0 = torch.tensor(34)
    q_turn1 = torch.tensor(35)
    evicted_k = torch.arange(16)
    surviving_k = torch.arange(16, 35)
    assert mask_mod(0, 0, q_turn0, evicted_k).all().item() is True
    assert mask_mod(0, 0, q_turn1, evicted_k).any().item() is False
    assert mask_mod(0, 0, q_turn1, surviving_k).all().item() is True
    # Doc 1 includes scale_kv on worker__seg0 -> shadow KV materialization steps exist
    assert layer0.has_shadow_steps is True

    # Parity check: compiling the same programs via RL's exact call signature yields identical plan tensors
    rl_plan = compile_inkling2_mvcc_plan(
        [MutationProgram.from_json(p) if isinstance(p, str) else p for p in batch["mutation_programs"]],
        batch["seq_lens"].tolist(),
        model_cfg,
        unit_block_size=int(batch.get("kv_unit_block_size", 64)),
        device="cpu",
        cp_size=1,
        cp_rank=0,
    )
    assert torch.equal(sft_plan.position_ids, rl_plan.position_ids)
    assert torch.equal(sft_plan.for_visit(0).kv_phys_pos, rl_plan.for_visit(0).kv_phys_pos)
    assert torch.equal(sft_plan.for_visit(0).q_phys_pos, rl_plan.for_visit(0).q_phys_pos)
    assert torch.equal(sft_plan.for_visit(0).q_epoch, rl_plan.for_visit(0).q_epoch)

    # CP sharding (cp_size=2) compiles cleanly for both ranks
    for cp_rank in (0, 1):
        cp_plan = compile_inkling2_mvcc_plan(
            parsed,
            batch["seq_lens"].tolist(),
            model_cfg,
            unit_block_size=int(batch.get("kv_unit_block_size", 64)),
            device="cpu",
            cp_size=2,
            cp_rank=cp_rank,
        )
        assert cp_plan.for_visit(0).q_epoch.shape == (1, 64)
        assert cp_plan.position_ids.shape == (1, 64)


def test_mvcc_mixed_packing_with_non_mvcc_sample() -> None:
    """Packing a non-MVCC sample alongside an MVCC sample preserves None sentinel alignment."""
    p0 = _make_evicting_program("r0", unit_block_size=16)
    n0 = program_computed_length(p0)
    mvcc_sample = {
        "input_ids": np.arange(n0, dtype=np.int64),
        "target_ids": np.arange(n0, dtype=np.int64),
        "position_ids": np.arange(n0, dtype=np.int64),
        "loss_mask": np.ones(n0, dtype=bool),
        "seq_lens": [n0],
        "mm_kwargs": None,
        "mm_token_type_ids": None,
        "mutation_programs": [p0.to_json()],
        "kv_unit_block_size": 16,
    }
    plain_sample = {
        "input_ids": np.arange(10, dtype=np.int64),
        "target_ids": np.arange(10, dtype=np.int64),
        "position_ids": np.arange(10, dtype=np.int64),
        "loss_mask": np.ones(10, dtype=bool),
        "seq_lens": [10],
        "mm_kwargs": None,
        "mm_token_type_ids": None,
    }

    class _ListDS(SFTDataset):
        def __init__(self, items):
            self.items = items
            self.num_samples = {}
            self.num_tokens = {}

        def state_dict(self):
            return {"step": 0, "epoch": 0}

        def __iter__(self):
            yield from self.items

    cat = CatDataset(_ListDS([mvcc_sample, plain_sample]), seq_len=64, pad_to_multiple_of=64)
    batch = cat_collate([next(iter(cat))])
    assert batch["seq_lens"].tolist() == [n0, 64 - n0]
    assert len(batch["mutation_programs"]) == 2
    assert batch["mutation_programs"][0] is not None
    assert batch["mutation_programs"][1] is None

    parsed = [MutationProgram.from_json(p) if p is not None else None for p in batch["mutation_programs"]]
    plan = compile_inkling2_mvcc_plan(
        parsed, batch["seq_lens"].tolist(), _tiny_inkling2_config(), unit_block_size=16, device="cpu"
    )
    assert plan.position_ids[0, n0:].tolist() == list(range(64 - n0))


def test_mvcc_num_workers_zero_state_and_resume(tmp_path: Path) -> None:
    """num_workers=0 dataloader supports state_dict, progress, saved_view, and clean resume."""
    jsonl = tmp_path / "mvcc.jsonl"
    rows = [
        json.dumps({"rollout_id": f"r{i}", "kv_mutation_program": json.loads(_make_evicting_program(f"r{i}").to_json())})
        for i in range(4)
    ]
    jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")

    data_cfg = SFTDataConfig(
        seq_len=64,
        batch_size=1,
        micro_batch_size=1,
        pad_to_seq_len=True,
        num_workers=0,
        shuffle=False,
        source=[HFDatasetSourceConfig(name="mvcc", dataset=str(jsonl), format="mvcc_jsonl")],
    )
    ds1 = setup_sft_dataset(tokenizer=None, config=data_cfg, dp_rank=0, dp_size=1)
    dl1 = setup_dataloader(ds1, data_cfg, cp=1)
    it1 = iter(dl1)
    b0 = next(it1)
    b1 = next(it1)
    state = dl1.state_dict()
    assert "worker_0" in get_dataset_state(dl1)
    prog = get_dataset_progress(dl1)
    assert prog["num_samples"]["mvcc"] >= 2
    b2_expected = next(it1)

    # Resume into a fresh num_workers=0 dataloader
    ds2 = setup_sft_dataset(tokenizer=None, config=data_cfg, dp_rank=0, dp_size=1)
    dl2 = setup_dataloader(ds2, data_cfg, cp=1)
    dl2.load_state_dict(with_workers(state, 0))
    view = ds2.saved_view(dl2, None, 0, 1, read_rank_state=lambda r: state if r == 0 else None)
    assert view[2] is False  # unchanged layout & mixture
    b2_resumed = next(iter(dl2))
    assert torch.equal(b2_resumed["input_ids"], b2_expected["input_ids"])
    assert b2_resumed["mutation_programs"] == b2_expected["mutation_programs"]
    assert not torch.equal(b0["input_ids"], torch.zeros_like(b0["input_ids"]))
    assert b1["mutation_programs"] is not None

    # Resuming num_workers=0 state into num_workers=1 raises a clear error
    with pytest.raises(ValueError, match="num_workers=0"):
        with_workers(state, 1)
