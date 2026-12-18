import pytest
import torch

from prime_rl.utils.cp import cp_chunk_spans, cp_sequence_order, cp_token_positions, shard_for_cp


@pytest.mark.parametrize("cp", [1, 2, 4, 8])
@pytest.mark.parametrize("balanced", [False, True])
def test_shards_cover_the_row_once_and_agree_with_the_token_positions(cp, balanced):
    total = 16 * cp
    row = torch.arange(total)[None]
    shards = [shard_for_cp(row, rank, cp, balanced=balanced)[0] for rank in range(cp)]
    for rank, shard in enumerate(shards):
        assert torch.equal(shard, cp_token_positions(total, rank, cp, balanced, row.device))
    assert torch.equal(torch.cat(shards).sort().values, row[0])


@pytest.mark.parametrize("cp", [2, 4, 8])
def test_sequence_order_puts_a_gather_back_in_row_order(cp):
    total = 16 * cp
    row = torch.arange(total)[None]
    gathered = torch.cat([shard_for_cp(row, rank, cp, balanced=True)[0] for rank in range(cp)])
    assert torch.equal(gathered[cp_sequence_order(total, cp, True, row.device)], row[0])
    assert cp_sequence_order(total, cp, False, row.device) is None


def test_balanced_ranks_read_the_same_causal_work():
    # Under causal attention a query at position p reads p + 1 keys; balanced shards even that out.
    total, cp = 1024, 8

    def work(balanced: bool) -> list[int]:
        return [
            sum(b * (b + 1) // 2 - a * (a + 1) // 2 for a, b in cp_chunk_spans(total, r, cp, balanced))
            for r in range(cp)
        ]

    assert len(set(work(True))) == 1
    assert max(work(False)) > 10 * min(work(False))


def test_balanced_rows_must_split_into_twice_the_ranks():
    with pytest.raises(ValueError, match="2 \\* cp size"):
        shard_for_cp(torch.arange(12)[None], 0, 4, balanced=True)
