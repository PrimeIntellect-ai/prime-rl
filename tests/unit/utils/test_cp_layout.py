import pytest
import torch

from prime_rl.utils.cp import cp_chunk_spans, cp_sequence_order, cp_token_positions, shard_for_cp


@pytest.mark.parametrize("cp", [1, 2, 4, 8])
@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
def test_shards_cover_the_row_once_and_agree_with_the_token_positions(cp, layout):
    total = 16 * cp
    row = torch.arange(total)[None]
    shards = [shard_for_cp(row, rank, cp, layout=layout)[0] for rank in range(cp)]
    for rank, shard in enumerate(shards):
        assert torch.equal(shard, cp_token_positions(total, rank, cp, layout, row.device))
    assert torch.equal(torch.cat(shards).sort().values, row[0])


@pytest.mark.parametrize("cp", [2, 4, 8])
def test_sequence_order_puts_a_gather_back_in_row_order(cp):
    total = 16 * cp
    row = torch.arange(total)[None]
    gathered = torch.cat([shard_for_cp(row, rank, cp, layout="zigzag")[0] for rank in range(cp)])
    assert torch.equal(gathered[cp_sequence_order(total, cp, "zigzag", row.device)], row[0])
    assert cp_sequence_order(total, cp, "contiguous", row.device) is None


def test_zigzag_ranks_read_the_same_causal_work_on_one_document():
    # Under causal attention a query at position p reads p + 1 keys; zigzag shards even that out.
    total, cp = 1024, 8

    def work(layout: str) -> list[int]:
        return [
            sum(b * (b + 1) // 2 - a * (a + 1) // 2 for a, b in cp_chunk_spans(total, r, cp, layout)) for r in range(cp)
        ]

    assert len(set(work("zigzag"))) == 1
    assert max(work("contiguous")) > 10 * min(work("contiguous"))


def test_zigzag_rows_must_split_into_twice_the_ranks():
    with pytest.raises(ValueError, match="2 \\* cp size"):
        shard_for_cp(torch.arange(12)[None], 0, 4, layout="zigzag")


@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
def test_uneven_rows_are_refused_rather_than_losing_tokens(layout):
    # 6 tokens at cp = 2 zigzag would floor to 1-token chunks and leave positions 4 and 5 to no rank.
    with pytest.raises(ValueError, match="do not split evenly"):
        cp_chunk_spans(6 if layout == "zigzag" else 5, 0, 2, layout)
