"""Linear activation probe on the LM-head input, read out through vLLM's prompt-scoring path.

Set ``PRIME_ACTIVATION_PROBE_PATH`` to a safetensors file with ``weight`` ``[K, H]`` (or ``[H]``) and an optional
``bias`` ``[K]``. A ``/inference/v1/generate`` request with ``sampling_params.extra_args.prl_activation_probe = true``
then gets ``prompt_token_id_logprobs`` = the ``[num_prompt_tokens, K]`` fp32 scores ``hidden @ weight.T + bias``, where
row t is the LM-head input after the model read token t. Send ``skip_reading_prefix_cache = true``: a prefix served
from the cache is never forwarded, so such a request gets no scores. The opt-in is ignored on a request that sets
``prompt_logprob_token_ids`` or streams.
"""

import os

import torch


def probe_worker_class() -> type:
    from vllm.v1.worker.gpu.sample.prompt_logprob import CHUNK_SIZE, PromptLogprobsWorker

    class ActivationProbeWorker(PromptLogprobsWorker):
        """The runner hands this worker the hidden states of every scheduled token, and its per-request output
        reaches the response with no shape check. The stock state exists only for ``prompt_logprob_token_ids``
        requests and has no row for the last prompt token, so probed requests keep their own buffer."""

        def __init__(self, *args, weight: torch.Tensor, bias: torch.Tensor, **kwargs):
            super().__init__(*args, **kwargs)
            self.weight, self.bias = weight, bias
            # req_id -> its [prompt_len, K] scores, allocated on the first prefill chunk.
            self.scores: dict[str, torch.Tensor | None] = {}

        def add_request(self, req_id, req_idx, sampling_params):
            super().add_request(req_id, req_idx, sampling_params)
            if (sampling_params.extra_args or {}).get("prl_activation_probe") and (
                sampling_params.prompt_logprob_token_ids is None
            ):
                self.scores[req_id] = None

        def remove_request(self, req_id):
            # Also runs on preemption; the re-added request starts over from its first chunk.
            super().remove_request(req_id)
            self.scores.pop(req_id, None)

        def compute_prompt_token_id_logprobs(self, logits_fn, hidden_states, input_batch, prompt_lens):
            out = super().compute_prompt_token_id_logprobs(logits_fn, hidden_states, input_batch, prompt_lens)
            for i, req_id in enumerate(input_batch.req_ids):
                if req_id not in self.scores:
                    continue
                prompt_len = int(prompt_lens[input_batch.idx_mapping_np[i]])
                start = int(input_batch.num_computed_prefill_tokens_np[i])
                end = start + int(input_batch.num_scheduled_tokens[i])
                scores = self.scores[req_id]
                # Decode steps, resumed preemptions (as in the stock worker) and a prefix read from the cache.
                if start >= prompt_len or prompt_len < input_batch.prefill_len_np[i] or (scores is None and start):
                    del self.scores[req_id]
                    continue
                if scores is None:
                    scores = self.scores[req_id] = hidden_states.new_empty(
                        prompt_len, len(self.weight), dtype=torch.float32
                    )
                offset = int(input_batch.query_start_loc_np[i]) - start
                for row in range(start, min(end, prompt_len), CHUNK_SIZE):
                    stop = min(row + CHUNK_SIZE, end, prompt_len)
                    hidden = hidden_states[offset + row : offset + stop].float()
                    scores[row:stop] = torch.addmm(self.bias, hidden, self.weight.T)
                if end >= prompt_len:
                    # The final prefill chunk is the only step the scheduler emits this output on.
                    out[req_id] = self.scores.pop(req_id)
            return out

    return ActivationProbeWorker


def patch_activation_probe() -> None:
    """With ``PRIME_ACTIVATION_PROBE_PATH`` set, each model runner swaps its prompt-scoring worker (built in
    ``load_model``, on the last pipeline stage of generate models) for one that also scores opted-in requests."""
    path = os.environ.get("PRIME_ACTIVATION_PROBE_PATH")
    if not path:
        return
    from safetensors.torch import load_file
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    worker_class = probe_worker_class()
    load_model = GPUModelRunner.load_model

    def load_model_with_probe(self, *args, **kwargs):
        result = load_model(self, *args, **kwargs)
        if self.prompt_logprobs_worker is not None:
            if self.cache_config.kv_sharing_fast_prefill:
                # Only the last prompt row then holds the LM-head input (vLLM rejects prompt scoring likewise).
                raise ValueError("The activation probe cannot read prompt rows with --kv-sharing-fast-prefill")
            tensors = load_file(path, device=str(self.device))
            weight = torch.atleast_2d(tensors["weight"].float())
            if weight.ndim != 2 or weight.shape[1] != self.model_config.get_hidden_size():
                raise ValueError(
                    f"Activation probe weight {tuple(weight.shape)} does not match the model's hidden size"
                )
            bias = tensors["bias"].float().reshape(len(weight)) if "bias" in tensors else weight.new_zeros(len(weight))
            self.prompt_logprobs_worker = worker_class(
                self.max_num_reqs, self.device, logprobs_mode=self.model_config.logprobs_mode, weight=weight, bias=bias
            )
        return result

    GPUModelRunner.load_model = load_model_with_probe
