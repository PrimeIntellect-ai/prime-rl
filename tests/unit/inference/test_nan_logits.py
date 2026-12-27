import torch

from prime_rl.inference.vllm.nan_logits import sum_rows_per_request


def test_nans_are_counted_for_the_request_that_owns_the_row():
    # Speculative verification: the requests own 1, 3, 1 and 2 logits rows.
    rows = torch.tensor([0, 0, 5, 0, 0, 7, 1], dtype=torch.int32)
    cu_num_logits = torch.tensor([0, 1, 4, 5, 7], dtype=torch.int32)
    assert sum_rows_per_request(rows, cu_num_logits).tolist() == [0, 5, 0, 8]
