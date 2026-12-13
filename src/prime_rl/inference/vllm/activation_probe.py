"""The trainer's activation probes (``prime_rl.trainer.activation_probe``), run by vLLM on prompt-only requests.

The engine loads the probes listed under ``[[vllm.additional_config.activation_probe]]``, each an
``ActivationProbeConfig``. A ``/inference/v1/generate`` request with ``sampling_params.extra_args.prl_activation_probe``
set to a mask (one 0 or 1 per prompt token) runs every probe once on the whole prompt, as the trainer does on a
sample. For each metric it gets back the sum of its values over the masked tokens and their number (for a per-sample
output, its value and 1, or 0 and 0 when the mask is empty) in ``prompt_token_id_logprobs``: the JSON list of metric
names, a newline, then the float32 sums followed by the float32 counts. Send
``max_tokens = 1`` and ``skip_reading_prefix_cache = true``: a prefix read from the cache is never forwarded, so it has
no hidden states.

Hidden states k < L come from vLLM's EAGLE-3 aux outputs (the input of decoder layer k, residual included), switched
on only if a probe reads one. L is the model's output, the LM head's input. Probes below L cannot be combined with a
speculator that reads aux hidden states (EAGLE-3, DFlash) or with pipeline or prefill-context parallelism.
"""

import json

import torch
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

from prime_rl.configs.blocks.activation_probe import ActivationProbeConfig
from prime_rl.trainer.activation_probe import load_probe, score_probe


class ActivationProbeWorker(PromptLogprobsWorker):
    """The runner hands this worker the hidden states of every scheduled token, and its per-request output reaches the
    response unchecked. A probed request collects its hidden states across prefill chunks and is scored on the last."""

    def __init__(self, *args, probes: list, num_states: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.probes, self.num_states = probes, num_states
        self.layers = set().union(*(indices for *_, indices in probes))  # every hidden state some probe reads
        self.aux_layers = sorted(self.layers - {num_states - 1})
        self.aux_hidden_states = []  # set by the runner before each step's sampling
        self.requests = {}  # req_id -> (mask, tokens, {k: [prompt_len, hidden]})

    def add_request(self, req_id, req_idx, sampling_params):
        super().add_request(req_id, req_idx, sampling_params)
        mask = (sampling_params.extra_args or {}).get("prl_activation_probe")
        if mask is not None:
            tokens = torch.empty(len(mask), dtype=torch.long, device=self.device)
            self.requests[req_id] = (async_tensor_h2d(mask, self.device, torch.bool), tokens, {})

    def remove_request(self, req_id):  # on abort or preemption; a preempted request starts over from its first chunk
        super().remove_request(req_id)
        self.requests.pop(req_id, None)

    def compute_prompt_token_id_logprobs(self, logits_fn, hidden_states, input_batch, prompt_lens):
        out = super().compute_prompt_token_id_logprobs(logits_fn, hidden_states, input_batch, prompt_lens)
        states = dict(zip(self.aux_layers, self.aux_hidden_states)) | {self.num_states - 1: hidden_states}
        for i, req_id in enumerate(input_batch.req_ids):
            if req_id not in self.requests:
                continue
            mask, tokens, buffers = self.requests[req_id]
            start = int(input_batch.num_computed_prefill_tokens_np[i])
            end = start + int(input_batch.num_scheduled_tokens[i])
            rows = slice(int(input_batch.query_start_loc_np[i]), int(input_batch.query_start_loc_np[i + 1]))
            tokens[start:end] = input_batch.input_ids[rows]
            for k in self.layers:  # copied now: the next step reuses this memory
                if k not in buffers:
                    buffers[k] = states[k].new_empty(len(mask), states[k].shape[1])
                buffers[k][start:end] = states[k][rows]
            if end == len(mask):  # the last chunk, the only step the scheduler emits this output on
                del self.requests[req_id]
                out[req_id] = self.score(buffers, tokens, mask)
        return out

    def score(self, buffers, tokens, mask):
        names, sums, counts = [], [], []
        for name, probe, indices in self.probes:
            hidden_states = tuple(buffers[k] if k in indices else None for k in range(self.num_states))
            for metric, (column, valid) in score_probe(name, probe, [(hidden_states, tokens, mask)]).items():
                names.append(metric)
                sums.append(torch.where(valid, column, 0).sum())
                counts.append(valid.float().sum())
        header = async_tensor_h2d(list(json.dumps(names).encode() + b"\n"), self.device, torch.uint8)
        return torch.cat([header, torch.stack(sums + counts).view(torch.uint8)])


def patch_activation_probe() -> None:
    """After vLLM loads the model, an engine with probes swaps its prompt-scoring worker for one that also runs them,
    and has the model return the hidden states below the last that the probes read."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    load_model = GPUModelRunner.load_model

    def load_model_with_probes(self, *args, **kwargs):
        load_model(self, *args, **kwargs)
        configs = self.vllm_config.additional_config.get("activation_probe")
        if not configs:
            return
        num_states = self.model_config.hf_text_config.num_hidden_layers + 1
        probes = [load_probe(ActivationProbeConfig.model_validate(c), num_states, self.device) for c in configs]
        worker = self.prompt_logprobs_worker = ActivationProbeWorker(
            self.max_num_reqs,
            self.device,
            logprobs_mode=self.model_config.logprobs_mode,
            probes=probes,
            num_states=num_states,
        )
        if worker.aux_layers:
            self.model.set_aux_hidden_state_layers(tuple(worker.aux_layers))
            self.use_aux_hidden_state_outputs = True
            sample_tokens = self.sample_tokens

            def sample_tokens_with_aux(grammar_output):
                # sample_tokens clears the step's state and passes only the final hidden states to the worker.
                if self.execute_model_state is not None:
                    worker.aux_hidden_states = self.execute_model_state.aux_hidden_states
                return sample_tokens(grammar_output)

            self.sample_tokens = sample_tokens_with_aux

    GPUModelRunner.load_model = load_model_with_probes
