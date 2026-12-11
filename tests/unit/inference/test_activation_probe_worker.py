from types import SimpleNamespace

import numpy as np
import torch
from vllm.sampling_params import SamplingParams

from prime_rl.inference.vllm.activation_probe import probe_worker_class


def _batch(req_ids, chunk_starts, chunk_lens, prompt_lens):
    batch = SimpleNamespace(
        req_ids=req_ids,
        idx_mapping_np=np.arange(len(req_ids)),
        num_computed_prefill_tokens_np=np.array(chunk_starts),
        num_scheduled_tokens=np.array(chunk_lens),
        query_start_loc_np=np.concatenate([[0], np.cumsum(chunk_lens)]),
        prefill_len_np=np.array(prompt_lens),
    )
    return batch, np.array(prompt_lens)


def test_probe_scores_every_prompt_row_across_chunks():
    """A probed prompt split over two prefill chunks gets every row, its last included, on the final chunk only.
    A request that did not opt in, and one whose prefix came from the cache, get nothing."""
    weight, bias = torch.randn(2, 8), torch.randn(2)
    worker = probe_worker_class()(4, torch.device("cpu"), weight=weight, bias=bias)
    probe = SamplingParams(max_tokens=1, extra_args={"prl_activation_probe": True})
    worker.add_request("probed", 0, probe)
    worker.add_request("cached", 1, probe)
    worker.add_request("plain", 2, SamplingParams(max_tokens=1))
    hidden = torch.randn(9, 8)

    # Step 1: 3 of the probed request's 5 tokens, 2 uncached tokens of the cached one, 2 of the plain one.
    batch, prompt_lens = _batch(["probed", "cached", "plain"], [0, 4, 0], [3, 2, 2], [5, 6, 2])
    assert worker.compute_prompt_token_id_logprobs(None, hidden[:7], batch, prompt_lens) == {}

    # Step 2: the probed request's last 2 tokens.
    batch, prompt_lens = _batch(["probed"], [3], [2], [5])
    out = worker.compute_prompt_token_id_logprobs(None, hidden[7:], batch, prompt_lens)
    torch.testing.assert_close(out["probed"], torch.cat([hidden[:3], hidden[7:]]) @ weight.T + bias)
    assert out.keys() == {"probed"} and worker.scores == {}
