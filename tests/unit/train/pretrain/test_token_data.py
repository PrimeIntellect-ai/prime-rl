import shutil
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import prime_rl.trainer.pretrain.data as pretrain_data
from prime_rl.configs.components.trainer.data import PretrainDataConfig
from prime_rl.trainer.data import setup_dataloader, with_workers
from prime_rl.trainer.pretrain.data import (
    TokenDataset,
    TokenSampler,
    TokenShards,
    detect_separator,
    document_edges,
    permute,
    saved_data_state,
    setup_token_dataset,
    warn_if_no_document_separator,
)
from prime_rl.trainer.pretrain.loss_groups import group_counts, group_weights
from prime_rl.utils.bin_packing import fill_rows, whole_misfit


def write_shard(path: Path, documents: list[list[int]]) -> None:
    """A datatrove DocumentTokenizer shard: uint32 tokens, uint64 cumulative document ends, metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.array([token for document in documents for token in document], dtype="<u4").tofile(path)
    np.cumsum([len(document) for document in documents], dtype="<u8").tofile(f"{path}.index")
    Path(f"{path}.metadata").write_text("tokenizer|4\n0\n0")


def consecutive_documents(lengths: list[int], first: int = 0) -> list[list[int]]:
    """Documents of the given lengths whose tokens are their positions in the stream, from ``first`` on."""
    starts = (first + np.cumsum([0, *lengths])).tolist()
    return [list(range(start, start + length)) for start, length in zip(starts, lengths)]


def data_config(tmp_path: Path, sources: dict[str, dict], **data) -> PretrainDataConfig:
    """Sources of the folders ``tmp_path / name``, with their settings (weight, repetitions)."""
    return PretrainDataConfig(
        source=[{"name": name, "path": tmp_path / name, **settings} for name, settings in sources.items()],
        **{"seq_len": 16, "batch_size": 4, **data},
    )


def take(dataset, num_rows: int) -> list[dict]:
    rows = iter(dataset)
    return [next(rows) for _ in range(num_rows)]


def plan(sampler, steps: int) -> tuple[list, list[dict]]:
    """The first ``steps`` steps and the cursors after them."""
    planned, cursors, cursor = [], [], sampler.start()
    for _ in range(steps):
        step, cursor = sampler.plan(cursor)
        planned.append(step)
        cursors.append(cursor)
    return planned, cursors


# Long documents (cut into pieces), an empty one, and two files.
LENGTHS = [5, 40, 0, 7, 16, 17, 3, 33, 1, 9, 12, 20, 2, 27, 0, 11]


def write_source(folder: Path, lengths: list[int], first: int = 0) -> None:
    documents = consecutive_documents(lengths, first)
    write_shard(folder / "00.ds", documents[: len(documents) // 2])
    write_shard(folder / "01.ds", documents[len(documents) // 2 :])


def test_rows_keep_every_prediction_of_a_pass(tmp_path):
    """The source holds exactly 4 steps of tokens (and an empty file). Its rows are full, positions restart at every
    segment, and they score every prediction within a document exactly once; the other scored targets are document
    starts after document ends. The pieces of the long documents land in several steps, and the next pass reads the
    units in another order. Without document masking, a row is one sequence."""
    lengths = [*LENGTHS, 4 * 4 * 16 - sum(LENGTHS)]
    write_source(tmp_path / "a", lengths)
    write_shard(tmp_path / "a" / "02.ds", [[], []])
    dataset = setup_token_dataset(data_config(tmp_path, {"a": {}}, seed=3), dp_rank=0, dp_size=1)
    rows = take(dataset, 4 * 4)
    starts = np.cumsum([0, *lengths])[:-1]
    within = {(t, t + 1) for start, n in zip(starts, lengths) for t in range(start, start + n - 1)}
    ends, firsts = {s + n - 1 for s, n in zip(starts, lengths) if n}, {s for s, n in zip(starts, lengths) if n}
    scored, other = Counter(), []
    for row in rows:
        assert len(row["input_ids"]) == sum(row["seq_lens"]) == 16
        assert row["position_ids"].tolist() == [p for n in row["seq_lens"] for p in range(n)]
        for token, target, score in zip(row["input_ids"], row["target_ids"], row["loss_mask"]):
            if score and (token, target) in within:
                scored[token, target] += 1
            elif score:
                other.append((token, target))
    assert set(scored) == within and set(scored.values()) == {1}
    assert all(token in ends and target in firsts for token, target in other)
    # The 40-token document, tokens 5-44, is cut into 3 pieces.
    steps = {i // 4 for i, row in enumerate(rows) if any(5 <= token < 45 for token in row["input_ids"])}
    assert len(steps) > 1
    planned = plan(dataset.sampler, 8)[0]
    passes = [
        [
            (file, t)
            for step in planned[k : k + 4]
            for _, file, begin, end, _, _ in step.units
            for t in range(begin, end)
        ]
        for k in (0, 4)
    ]
    assert passes[0] != passes[1] and sorted(passes[0]) == sorted(passes[1])
    # Without document masking, a row is one sequence.
    config = data_config(tmp_path, {"a": {}}, document_masking=False)
    row = take(setup_token_dataset(config, dp_rank=0, dp_size=1), 1)[0]
    assert row["seq_lens"] == [16] and row["position_ids"].tolist() == list(range(16))


def test_every_step_holds_the_mixture(tmp_path):
    """Without weights, a and b get their natural shares, by their tokens; with weights, their weight over the sum of
    the weights (0 stops b). After every step, every source's tokens are within seq_len of its share, the rest of a
    unit cut at a step's end included."""
    write_source(tmp_path / "a", LENGTHS * 20)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 30, 10**6)
    for weights in ((None, None), (1.0, 3.0), (1.0, 0.0)):
        sources = {name: {} if weight is None else {"weight": weight} for name, weight in zip("ab", weights)}
        sampler = setup_token_dataset(data_config(tmp_path, sources, batch_size=8), dp_rank=0, dp_size=1).sampler
        for step, cursor in enumerate(plan(sampler, 20)[1]):
            assert np.abs(np.array(cursor["tokens"]) - sampler.weights * (step + 1) * 128).max() <= 16


def test_repetitions_read_a_subset_that_many_times(tmp_path):
    """With 2.5 repetitions over 12 steps, a reads a subset of a fifth of its tokens (weight 0.5): every token of it
    two or three times, no other token, and exactly its share of the run. A larger budget's subset holds the smaller
    one's. The metrics count tokens, unique tokens, repetitions and the mean piece length in a step's rows."""
    write_source(tmp_path / "a", [5, 40, 7, 16, 17, 3, 33, 9, 12, 20, 27, 11] * 10)
    write_shard(tmp_path / "b" / "00.ds", consecutive_documents([8] * 200, 10**6))
    sources = {"a": {"weight": 0.5, "repetitions": 2.5}, "b": {"weight": 0.5}}

    def read(max_steps: int) -> tuple[Counter, object, dict]:
        sampler = setup_token_dataset(
            data_config(tmp_path, sources, batch_size=8), max_steps=max_steps, dp_rank=0, dp_size=1
        ).sampler
        planned, cursors = plan(sampler, max_steps)
        tokens = Counter(
            (file, t)
            for step in planned
            for source, file, begin, end, _, _ in step.units
            if source == 0
            for t in range(begin, end)
        )
        return tokens, sampler, cursors[-1]

    tokens, sampler, cursor = read(12)
    assert sampler.set_tokens[0] >= 12 * 128 * 0.5 / 2.5 > sampler.set_tokens[0] - 16
    assert len(tokens) == sampler.set_tokens[0] and set(tokens.values()) == {2, 3}
    assert abs(cursor["tokens"][0] - 12 * 128 * 0.5) <= 16
    metrics = sampler.progress(cursor)
    assert metrics["progress/a/unique_tokens"] == sampler.set_tokens[0]
    assert metrics["progress/a/repetitions"] == cursor["tokens"][0] / sampler.set_tokens[0]
    assert metrics["progress/mean_segment_length"] == 128 / sum(cursor["pieces"])
    assert set(read(6)[0]) <= set(read(24)[0])


def test_subsets_and_resumes_fail_clearly(tmp_path):
    """A subset larger than its source fails at startup. A resume fails when a source's files differ, on a state from
    before the sources could change, and on one whose subsets don't record what they depend on; a source may move to
    another folder."""
    write_shard(tmp_path / "a" / "00.ds", consecutive_documents([8] * 100))
    with pytest.raises(ValueError, match="needs 1,600 unique tokens but has 800"):
        setup_token_dataset(
            data_config(tmp_path, {"a": {"repetitions": 1.0}}, batch_size=10), max_steps=10, dp_rank=0, dp_size=1
        )
    state = setup_token_dataset(data_config(tmp_path, {"a": {}}), max_steps=10, dp_rank=0, dp_size=1).state_dict()
    shutil.copytree(tmp_path / "a", tmp_path / "moved" / "a")
    moved = data_config(tmp_path / "moved", {"a": {}})
    setup_token_dataset(moved, max_steps=10, dp_rank=0, dp_size=1).load_state_dict(state)
    old = {**state, "cursor": {key: value for key, value in state["cursor"].items() if key != "mix_start"}}
    with pytest.raises(ValueError, match="from before the sources could change"):
        setup_token_dataset(data_config(tmp_path, {"a": {}}), max_steps=10, dp_rank=0, dp_size=1).load_state_dict(old)
    subset = data_config(tmp_path, {"a": {"repetitions": 2.0}})
    tokens_only = setup_token_dataset(subset, max_steps=10, dp_rank=0, dp_size=1).state_dict()
    tokens_only["plan"]["subsets"]["a"] = tokens_only["plan"]["subsets"]["a"]["tokens"]
    with pytest.raises(ValueError, match="records its subsets without what they depend on"):
        setup_token_dataset(subset, max_steps=10, dp_rank=0, dp_size=1, resume=(tokens_only, 5))
    write_shard(tmp_path / "a" / "01.ds", consecutive_documents([8] * 10, 800))
    with pytest.raises(ValueError, match="Source a: files"):
        setup_token_dataset(data_config(tmp_path, {"a": {}}), max_steps=10, dp_rank=0, dp_size=1).load_state_dict(state)


def data_state(states: list[dict]) -> dict:
    """The data state of the first worker of the first GPU's dataloader state."""
    return next(iter(states[0]["_snapshot"]["_worker_snapshots"].values()))["dataset_state"]["dataset"]


def global_rows(
    config: PretrainDataConfig, gpus: int, steps: int, states=None, max_steps: int | None = None, steps_done: int = 0
) -> tuple[list[list], list[dict]]:
    """Every step's rows over all GPUs (sorted), and every GPU's dataloader state after the last step; resumed from
    ``states`` after ``steps_done`` steps."""
    rows, new_states = [[] for _ in range(steps)], []
    # As the trainer: a resume sizes the subsets from the checkpoint's data state.
    resume = None if states is None else (data_state(states), steps_done)
    for rank in range(gpus):
        dataset = setup_token_dataset(config, dp_rank=rank, dp_size=gpus, max_steps=max_steps, resume=resume)
        loader = setup_dataloader(dataset, config, cp=1)
        if states is not None:
            # As the checkpoint manager: a rank the saved run did not have loads rank 0's state.
            loader.load_state_dict(with_workers(states[rank] if rank < len(states) else states[0], config.num_workers))
        batches = iter(loader)
        for step in range(steps):
            for _ in range(config.batch_size // (gpus * config.micro_batch_size)):
                batch = next(batches)
                rows[step] += batch["input_ids"].view(-1, config.seq_len).tolist()
        new_states.append(loader.state_dict())
    return [sorted(step_rows) for step_rows in rows], new_states


@pytest.mark.parametrize(
    ("gpus_before", "gpus_after", "workers_after"), [(2, 2, 2), (4, 2, 2), (2, 4, 2), (2, 2, 1), (2, 2, 4)]
)
def test_resume_continues_the_stream(tmp_path, gpus_before, gpus_after, workers_after):
    """A run stopped after step 3 (mid-pass) or after the step where b starts its second pass, and resumed, also on
    another number of GPUs or dataloader workers, reads the rows of an uninterrupted run."""
    write_source(tmp_path / "a", LENGTHS)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4], 10**6)
    sources = {"a": {"weight": 0.4}, "b": {"weight": 0.6}}
    config = data_config(tmp_path, sources, micro_batch_size=1, num_workers=2, batch_size=8)
    sampler = setup_token_dataset(config, dp_rank=0, dp_size=1).sampler
    cursor, wrap = sampler.start(), None
    while wrap is None:
        cursor = sampler.plan(cursor)[1]
        wrap = cursor["rows"] // config.batch_size if cursor["units"][1] >= sampler.num_units[1] else None
    uninterrupted, _ = global_rows(config, gpus_before, wrap + 3)
    for stop in (3, wrap):
        before, states = global_rows(config, gpus_before, stop)
        after, _ = global_rows(
            config.model_copy(update={"num_workers": workers_after}), gpus_after, wrap + 3 - stop, states
        )
        assert before + after == uninterrupted


def read_by_source(steps: list[list]) -> dict[int, list[int]]:
    """The tokens in the rows of ``steps`` by source: a's are below 10**6, b's below 2 * 10**6, then c's."""
    read = defaultdict(list)
    for token in (token for rows in steps for row in rows for token in row):
        read[token // 10**6].append(token)
    return read


def first_in_order(sampler, source: int, num_tokens: int, first_pass: int = 0) -> list[int]:
    """The source's first ``num_tokens`` tokens in the order of its passes from ``first_pass`` on."""
    set_units = sampler.set_units[source]
    units = sampler.locate(np.full(set_units, source), first_pass * set_units + np.arange(set_units))
    tokens = [token for _, file, begin, end, _, _ in units for token in sampler.shards.tokens(file)[begin:end]]
    return tokens[:num_tokens]


@pytest.mark.parametrize(
    ("weights_after", "gpus_after", "workers_after"), [((0.2, 0.8), 2, 2), ((0.2, 0.8), 4, 1), ((1.0, 0.0), 2, 2)]
)
def test_resume_with_another_mix_reads_on(tmp_path, weights_after, gpus_after, workers_after):
    """Resumed with other weights (b paused by weight 0, or not) and a larger batch, also on other numbers of GPUs and
    workers, every source reads on in its order: no unit twice, none skipped. From the change on, every step holds the
    new mixture (the source that is behind does not catch up), and the metrics count every source's tokens since the
    start."""
    write_source(tmp_path / "a", LENGTHS * 10)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 40, 10**6)
    old = data_config(
        tmp_path, {"a": {"weight": 0.5}, "b": {"weight": 0.5}}, batch_size=8, micro_batch_size=1, num_workers=2
    )
    sources = {name: {"weight": weight} for name, weight in zip("ab", weights_after)}
    new = data_config(tmp_path, sources, batch_size=16, micro_batch_size=1, num_workers=workers_after)
    before, states = global_rows(old, 2, 4)
    after, states = global_rows(new, gpus_after, 4, states)
    sampler = setup_token_dataset(new, dp_rank=0, dp_size=1).sampler
    read = read_by_source(before + after)
    for source in (0, 1):
        assert sorted(read[source]) == sorted(first_in_order(sampler, source, len(read[source])))
    for steps in range(1, 5):
        since = read_by_source(after[:steps])
        assert all(abs(len(since[s]) - sampler.weights[s] * steps * 16 * 16) <= 16 for s in (0, 1))
    state = next(iter(states[0]["_snapshot"]["_worker_snapshots"].values()))["dataset_state"]["dataset"]
    metrics = sampler.progress(state["cursor"])
    assert [metrics["progress/a/num_tokens"], metrics["progress/b/num_tokens"]] == [len(read[0]), len(read[1])]
    assert state["step"] == 4 * 8 + 4 * 16


def test_resume_adds_and_removes_sources(tmp_path):
    """Resumed without b (the first source, so a's files move) and with c: a reads on in its order, c from its start,
    and b no more, whether the unit cut at the step's end was a's or b's."""
    write_source(tmp_path / "a", LENGTHS * 10)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 40, 10**6)
    write_source(tmp_path / "c", [3, 21, 8, 13] * 40, 2 * 10**6)
    settings = {"micro_batch_size": 1, "num_workers": 2, "batch_size": 8}
    old = data_config(tmp_path, {"b": {"weight": 0.5}, "a": {"weight": 0.5}}, **settings)
    new = data_config(tmp_path, {"a": {"weight": 0.5}, "c": {"weight": 0.5}}, **settings)
    sampler = setup_token_dataset(old, dp_rank=0, dp_size=1).sampler
    cursor, stops = sampler.start(), {}
    while len(stops) < 2:
        cursor = sampler.plan(cursor)[1]
        if cursor["rest"]:
            stops.setdefault(cursor["rest"][0], cursor["rows"] // 8)
    sampler = setup_token_dataset(new, dp_rank=0, dp_size=1).sampler
    for stop in stops.values():
        before, states = global_rows(old, 2, stop)
        after, _ = global_rows(new, 2, 4, states)
        read = read_by_source(before + after)
        assert 1 not in read_by_source(after)
        assert sorted(read[0]) == sorted(first_in_order(sampler, 0, len(read[0])))
        assert sorted(read[2]) == sorted(first_in_order(sampler, 1, len(read[2])))


def cursor_of(states: list[dict]) -> dict:
    """The cursor in the first GPU's dataloader state (all workers of all GPUs hold the same one)."""
    return data_state(states)["cursor"]


def test_resume_with_another_seq_len_starts_new_passes(tmp_path):
    """Resumed mid-pass with seq_len 16 -> 32, every source starts a new pass: what it reads from there are the first
    units of that pass (none twice), and the rows are full."""
    write_source(tmp_path / "a", LENGTHS * 10)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 40, 10**6)
    old = data_config(tmp_path, {"a": {}, "b": {}}, micro_batch_size=1, num_workers=2, batch_size=8)
    new = old.model_copy(update={"seq_len": 32})
    _, states = global_rows(old, 2, 3)
    after, _ = global_rows(new, 2, 3, states)
    assert {len(row) for rows in after for row in rows} == {32}
    sampler = setup_token_dataset(new, dp_rank=0, dp_size=1).sampler
    read = read_by_source(after)
    for source in (0, 1):
        new_pass = -(-cursor_of(states)["units"][source] // sampler.set_units[source])
        assert sorted(read[source]) == sorted(first_in_order(sampler, source, len(read[source]), new_pass))


@pytest.mark.parametrize(
    ("change", "factor"),
    [({}, 1.0), ({"batch_size": 16}, 1.5), ({"weights": (0.25, 0.75)}, 0.75), ({"seed": 1}, 1.0)],
)
def test_resume_sizes_the_subset_by_the_run(tmp_path, change, factor):
    """Resumed at mid-run with a doubled batch, a lower weight or another seed, the subset of a (2 repetitions) holds
    a's tokens over the whole run over 2: 1.5, 0.75 or 1 times the first one, not 2 or 0.5 (a has too few tokens for 2),
    and as many tokens as its units hold in the order of the seed. a starts a new pass over it and by the end of the run
    has read its tokens twice; b, without repetitions, reads on in its pass unless the seed changed. Without a change,
    the resume reads the rows of an uninterrupted run."""
    write_source(tmp_path / "a", LENGTHS * 5)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 40, 10**6)

    def config(weights: tuple[float, float], batch_size: int, seed: int) -> PretrainDataConfig:
        sources = {"a": {"weight": weights[0], "repetitions": 2.0}, "b": {"weight": weights[1]}}
        return data_config(tmp_path, sources, micro_batch_size=1, num_workers=2, batch_size=batch_size, seed=seed)

    old = config((0.5, 0.5), 8, 0)
    new = config(change.get("weights", (0.5, 0.5)), change.get("batch_size", 8), change.get("seed", 0))
    before, states = global_rows(old, 2, 10, max_steps=20)
    after, end = global_rows(new, 2, 10, states, max_steps=20, steps_done=10)
    first = setup_token_dataset(old, dp_rank=0, dp_size=1, max_steps=20).sampler.set_tokens[0]
    # As the trainer: the data state comes from the checkpoint's dataloader files.
    (tmp_path / "dataloader").mkdir()
    torch.save(states[0], tmp_path / "dataloader" / "rank_0.pt")
    resume = (saved_data_state(tmp_path / "dataloader"), 10)
    sampler = setup_token_dataset(new, dp_rank=0, dp_size=1, max_steps=20, resume=resume).sampler

    assert abs(sampler.set_tokens[0] - factor * first) <= 2 * 16
    assert sampler.set_tokens[0] == len(first_in_order(sampler, 0, 10**9))
    assert abs(cursor_of(end)["tokens"][0] / sampler.set_tokens[0] - 2) < 0.1
    read_before, read_after = read_by_source(before), read_by_source(after)
    new_pass = -(-cursor_of(states)["units"][0] // sampler.set_units[0])
    assert set(read_after[0]) <= set(first_in_order(sampler, 0, 10**9, new_pass))
    read_b = read_before[1] + read_after[1]
    if "seed" not in change:
        assert sorted(read_b) == sorted(first_in_order(sampler, 1, len(read_b)))
    if not change:
        assert before + after == global_rows(old, 2, 20, max_steps=20)[0]
        # The subset stays however far the tokens read are from the plan.
        state = data_state(states)
        state["cursor"]["tokens"][0] += 100
        assert (
            setup_token_dataset(old, dp_rank=0, dp_size=1, max_steps=20, resume=(state, 10)).sampler.set_tokens[0]
            == first
        )


def test_eod_mask_loss(tmp_path):
    """With the separator, an EOS input has no loss and every other position keeps its loss, and the last word of a
    document still learns to predict EOS."""
    eos = 999
    words = consecutive_documents([2, 6, 1, 11, 3, 4, 9, 5, 2, 7] * 6)
    write_shard(tmp_path / "a" / "00.ds", [[*document, eos] for document in words])
    config = data_config(tmp_path, {"a": {}})
    off = take(setup_token_dataset(config, dp_rank=0, dp_size=1), 40)
    masked_dataset = setup_token_dataset(config, dp_rank=0, dp_size=1)
    masked_dataset.eod_mask_token = eos
    on = take(masked_dataset, 40)
    eos_inputs = word_to_eos = 0
    for plain, masked in zip(off, on):
        assert all(np.array_equal(plain[k], masked[k]) for k in ("input_ids", "target_ids", "position_ids", "seq_lens"))
        for token, target, before, after in zip(
            masked["input_ids"], masked["target_ids"], plain["loss_mask"], masked["loss_mask"]
        ):
            assert after == (before and token != eos)
            eos_inputs += before and token == eos
            if before and target == eos and token != eos:
                word_to_eos += 1
    assert eos_inputs > 0 and word_to_eos > 0


def test_long_documents_are_cached(tmp_path):
    """The table of long documents is cached and read back, and a changed folder gets a new one."""
    write_source(tmp_path / "a", LENGTHS)
    config = data_config(tmp_path, {"a": {}})
    for _ in range(2):
        sampler = setup_token_dataset(config, cache_dir=tmp_path / "cache", dp_rank=0, dp_size=1).sampler
        assert (sampler.long_documents.tolist(), sampler.pieces_before.tolist()) == (
            [1, 5, 7, 11, 13],
            [0, 2, 3, 5, 6, 7],
        )
    write_source(tmp_path / "a", [40, *LENGTHS[1:], 3])
    changed = setup_token_dataset(config, cache_dir=tmp_path / "cache", dp_rank=0, dp_size=1).sampler
    assert changed.long_documents.tolist()[0] == 0


def test_fill_rows():
    """Every row is full. Best fit keeps every item whole where cutting their concatenation every 16 tokens would cut
    the second; only an item that fits nowhere is cut."""
    assert fill_rows([9, 16, 7], num_rows=2, capacity=16).tolist() == [[0, 1, 0, 16], [1, 0, 0, 9], [1, 2, 0, 7]]
    pieces = fill_rows([10, 10, 10, 2], num_rows=2, capacity=16)
    assert np.bincount(pieces[:, 0], pieces[:, 3]).tolist() == [16, 16]
    assert sorted(map(tuple, pieces[:, 1:3].tolist())) == [(0, 0), (1, 0), (2, 0), (2, 6), (3, 0)]
    # Whole items go first, in their order, and are never cut; beside other items each goes into the emptiest row
    # (spread), and the others fill the gaps.
    pieces = fill_rows([10, 10, 10, 2], num_rows=2, capacity=16, whole=[False, True, False, True])
    assert pieces[np.isin(pieces[:, 1], [1, 3])].tolist() == [[0, 1, 0, 10], [1, 3, 0, 2]]
    assert np.bincount(pieces[:, 0], pieces[:, 3]).tolist() == [16, 16]
    # Whole items alone may leave room; whole_misfit finds the first that fits nowhere.
    assert fill_rows([9, 9], num_rows=2, capacity=16, whole=[True, True]).tolist() == [[0, 0, 0, 9], [1, 1, 0, 9]]
    assert whole_misfit([9, 7, 9], 2, 16) == 3 and whole_misfit([9, 9, 7], 1, 16) == 1
    assert whole_misfit([4, 4, 16], 2, 16) == 3 and whole_misfit([4, 4, 16], 2, 16, spread=True) == 2
    with pytest.raises(ValueError, match="fits in no row"):
        fill_rows([9, 9], num_rows=1, capacity=16, whole=[True, True])


def test_whole_sources_are_never_cut(tmp_path):
    """b and c's documents are never cut: each whole piece is its whole document, read once per pass. With a, every row
    is full and every source holds its share within a few documents; with b and c alone, a step ends short and its rows
    are padded, unscored, as a document of their own. A replan from a saved cursor gives the same steps. A whole
    source with a document longer than seq_len fails."""
    write_source(tmp_path / "a", LENGTHS * 20)
    write_source(tmp_path / "b", [3, 9, 16, 5, 12, 1, 7, 14] * 20, 10**6)
    write_source(tmp_path / "c", [11, 4, 15, 8, 2, 13] * 20, 2 * 10**6)
    shards = [TokenShards([tmp_path / name]) for name in "abc"]
    for weights in ((0.4, 0.4, 0.2), (0.0, 0.6, 0.4)):
        sampler = TokenSampler(list("abc"), shards, list(weights), [None] * 3, 8, 16, whole=[False, True, True])
        planned, cursors = plan(sampler, 12)
        reads = Counter()
        for step in planned:
            for row in range(8):
                segments = step.row_segments(row)
                whole = segments[segments[:, 0] > 0]
                assert (whole[:, 2:4] == whole[:, 4:6]).all()
                reads.update(map(tuple, whole[:, 1:3].tolist()))
                assert (segments[:, 3] - segments[:, 2]).sum() == 16 or weights[0] == 0
        assert set(reads.values()) == {1}
        tokens = np.array(cursors[-1]["tokens"])
        assert np.abs(tokens - sampler.weights * tokens.sum()).max() <= 2 * 16
        resumed = TokenSampler(list("abc"), shards, list(weights), [None] * 3, 8, 16, whole=[False, True, True])
        step, _ = resumed.plan(cursors[5])
        assert all(np.array_equal(x, y) for x, y in zip(step, planned[6]))
    step = min(planned, key=lambda step: step.pieces[:, 2].sum())
    lengths = [int(step.pieces[step.row_starts[row] : step.row_starts[row + 1], 2].sum()) for row in range(8)]
    assert sum(lengths) < 8 * 16
    dataset = TokenDataset(sampler)
    for row, length in enumerate(lengths):
        sample = dataset.sample(step.row_segments(row))
        assert len(sample["input_ids"]) == sum(sample["seq_lens"]) == 16
        assert sum(sample["seq_lens"][:-1]) == length or length == 16
        assert not sample["loss_mask"][length - 1 :].any()
    write_source(tmp_path / "c", [11, 4, 17, 8], 2 * 10**6)
    with pytest.raises(ValueError, match="Source c: 1 documents are longer than seq_len"):
        TokenSampler(
            list("abc"),
            [*shards[:2], TokenShards([tmp_path / "c"])],
            [1, 1, 1],
            [None] * 3,
            8,
            16,
            whole=[False, True, True],
        )


def test_unit_order_needs_no_table():
    for n in [1, 2, 7, 250, 4097]:
        assert sorted(permute(np.arange(n), n, key=3).tolist()) == list(range(n))
    assert permute(np.arange(250), 250, key=3).tolist() != permute(np.arange(250), 250, key=4).tolist()
    # Per index domains and keys: two permutations at once.
    both = permute(np.r_[np.arange(7), np.arange(250)], np.r_[[7] * 7, [250] * 250], np.r_[[3] * 7, [4] * 250])
    assert both.tolist() == [*permute(np.arange(7), 7, 3).tolist(), *permute(np.arange(250), 250, 4).tolist()]
    # 10^15 units: any unit is computed directly, without a permutation table.
    units = permute(np.arange(4), 10**15, key=3)
    assert len(set(units.tolist())) == 4 and (units < 10**15).all()


def test_separator_check_skips_empty_files_and_documents(tmp_path: Path, monkeypatch):
    """Both folders start with an empty file and an empty document. Only the one whose first real document has no
    separator warns, and only real documents are read: an empty first document does not wrap around to the last
    token."""
    eos = 1
    for name, document in (("separated", [5, 6, eos]), ("run-together", [5, 6, 7])):
        for file, documents in (("00.ds", []), ("01.ds", [[], document])):
            write_shard(tmp_path / name / file, documents)
    warnings = []
    monkeypatch.setattr(pretrain_data, "get_logger", lambda: SimpleNamespace(warning=warnings.append))
    tokenizer = SimpleNamespace(all_special_ids=[eos], added_tokens_decoder={}, bos_token_id=None, decode=str)
    shards = TokenShards([tmp_path / "separated", tmp_path / "run-together"])
    warn_if_no_document_separator(shards, tokenizer)
    assert len(warnings) == 1
    assert "run-together" in warnings[0]
    edges = {folder.name: edges for folder, edges in document_edges(shards, 16).items()}
    assert edges == {"separated": ([5], [eos]), "run-together": ([5], [7])}
    with pytest.raises(ValueError, match=r"run-together: .*\(7\)"):
        detect_separator(TokenShards([tmp_path / "run-together"]), tokenizer)


EOS = 999  # every document ends with it, as the tokenizer writes the shards


def test_eod_mask_loss_detects_the_shared_separator(tmp_path):
    """The separator is the special token all checked documents of all folders end with."""
    for name, separator in (("a", EOS), ("b", EOS), ("c", EOS + 1)):
        documents = [[*document, separator] for document in consecutive_documents([3, 5, 2] * 8)]
        write_shard(tmp_path / name / "00.ds", documents)
    # EOS + 1 is special only as an added token, like Qwen's <|endoftext|> once the trainer sets pad to EOS.
    added_tokens_decoder = {EOS + 1: SimpleNamespace(special=True)}
    tokenizer = SimpleNamespace(
        all_special_ids=[EOS], added_tokens_decoder=added_tokens_decoder, bos_token_id=None, decode=str
    )
    assert detect_separator(TokenShards([tmp_path / "a", tmp_path / "b"]), tokenizer) == EOS
    assert detect_separator(TokenShards([tmp_path / "c"]), tokenizer) == EOS + 1
    with pytest.raises(ValueError, match=r"/a: .*\(999\); .*/c: .*\(1000\)"):
        detect_separator(TokenShards([tmp_path / "a", tmp_path / "c"]), tokenizer)


def test_eod_mask_loss_masks_nothing_on_bos_separated_shards(tmp_path, monkeypatch):
    """Documents that start with BOS and end with ordinary tokens have nothing to mask: BOS predicts each document's
    first token."""
    bos = 1
    write_shard(tmp_path / "a" / "00.ds", [[bos, *document] for document in consecutive_documents([3, 5, 2] * 8)])
    tokenizer = SimpleNamespace(all_special_ids=[bos], added_tokens_decoder={}, bos_token_id=bos, decode=str)
    infos = []
    monkeypatch.setattr(pretrain_data, "get_logger", lambda: SimpleNamespace(info=infos.append))
    assert detect_separator(TokenShards([tmp_path / "a"]), tokenizer) is None
    assert len(infos) == 1


def test_losses_per_source(tmp_path):
    """Every position of a micro-batch of two rows carries its source, and the label weights of loss shares give the
    shares' objective: 0.5 x b's mean loss + 0.5 x the mean loss of a and c, then a and c alone once b has no labels."""
    write_source(tmp_path / "a", LENGTHS * 4)
    write_source(tmp_path / "b", [6, 30, 9, 2, 18, 4] * 10, 10**6)
    config = data_config(tmp_path, {"a": {}, "b": {}}, batch_size=8, micro_batch_size=2)
    batches = iter(setup_dataloader(setup_token_dataset(config, dp_rank=0, dp_size=1), config, cp=1))
    micro_batches = [next(batches) for _ in range(4)]
    for batch in micro_batches:
        assert batch["loss_groups"].shape == batch["input_ids"].shape == (1, 32)
        assert torch.equal(batch["loss_groups"], (batch["input_ids"] >= 10**6).long())
    counts = group_counts(micro_batches, 2)
    assert counts.tolist() == [
        sum(int(b["loss_mask"][b["loss_groups"] == g].sum()) for b in micro_batches) for g in (0, 1)
    ]
    shares = torch.tensor([float("nan"), 0.5, float("nan")], dtype=torch.float64)
    for counts in ([300, 100, 50], [300, 0, 50]):
        counts = torch.tensor(counts, dtype=torch.float64)
        losses = [torch.rand(int(n), dtype=torch.float64) for n in counts]
        weights = group_weights(counts, shares)
        objective = sum(weights[g] * losses[g].sum() for g in range(3)) / counts.sum()
        rest = torch.cat([losses[0], losses[2]]).mean()
        assert torch.isclose(objective, 0.5 * losses[1].mean() + 0.5 * rest if counts[1] else rest)
