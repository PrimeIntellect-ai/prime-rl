from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from vllm.sampling_params import SamplingParams
from vllm.utils import torch_utils
from vllm.utils.serial_utils import numpy2base64
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from prime_rl.eval.activation_probe import read_scores
from prime_rl.inference.vllm.activation_probe import ActivationProbeWorker, patch_activation_probe
from prime_rl.trainer.activation_probe import score_probe

NUM_LAYERS, HIDDEN = 4, 8
NUM_STATES = NUM_LAYERS + 1


class TokenProbe(nn.Module):
    layers = [1, -1]

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(HIDDEN, 2)

    def forward(self, hidden_states, tokens, mask):
        return self.linear((hidden_states[1] + hidden_states[-1]).float()) + tokens[:, None]


class SampleProbe(nn.Module):
    layers = [0]
    names = ["first", "count"]

    def forward(self, hidden_states, tokens, mask):
        return torch.stack([hidden_states[0][mask, 0].float().mean(), mask.sum().float()])


@pytest.fixture
def runner(monkeypatch) -> GPUModelRunner:
    """A runner with this module's probes configured, after the patched ``load_model``."""
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)  # pinned host memory needs a GPU
    monkeypatch.setattr(GPUModelRunner, "load_model", lambda self: None)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", lambda self, grammar_output: grammar_output)
    patch_activation_probe()
    configs = [{"import_path": f"{__name__}.TokenProbe"}, {"import_path": f"{__name__}.SampleProbe", "name": "sample"}]
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace(additional_config={"activation_probe": configs})
    runner.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(num_hidden_layers=NUM_LAYERS), logprobs_mode="raw_logprobs"
    )
    runner.device, runner.max_num_reqs, runner.execute_model_state = torch.device("cpu"), 4, None
    runner.model = SimpleNamespace(set_aux_hidden_state_layers=lambda layers: setattr(runner, "aux_layers", layers))
    GPUModelRunner.load_model(runner)
    return runner


def test_load_model_installs_the_probes_and_their_hidden_states(runner):
    worker = runner.prompt_logprobs_worker
    assert isinstance(worker, ActivationProbeWorker)
    assert runner.aux_layers == (0, 1) and runner.use_aux_hidden_state_outputs
    aux_hidden_states = [torch.zeros(1), torch.ones(1)]
    runner.execute_model_state = SimpleNamespace(aux_hidden_states=aux_hidden_states)
    assert runner.sample_tokens("grammar") == "grammar"
    assert worker.aux_hidden_states is aux_hidden_states


def test_worker_scores_a_chunked_prompt_like_the_trainer(runner):
    """A probed prompt over three prefill chunks, preempted after its first and interleaved with an unprobed request,
    gets each metric's masked sum and count, as the trainer's ``score_probe`` gives them on the whole prompt."""
    worker = runner.prompt_logprobs_worker
    length = 10
    states = [torch.randn(length, HIDDEN, dtype=torch.bfloat16) for _ in range(NUM_STATES)]
    tokens = torch.randint(0, 100, (length,))
    mask = [0, 0, 0, 1, 1, 1, 0, 1, 1, 1]

    def step(chunks):  # (req_id, start, length): the probed request "p" carries its states, "q" zeros
        rows = sum(n for *_, n in chunks)
        hidden = [torch.zeros(rows, HIDDEN, dtype=torch.bfloat16) for _ in range(NUM_STATES)]
        input_ids, offsets = torch.zeros(rows, dtype=torch.long), [0]
        for req_id, start, n in chunks:
            if req_id == "p":
                for k in range(NUM_STATES):
                    hidden[k][offsets[-1] : offsets[-1] + n] = states[k][start : start + n]
                input_ids[offsets[-1] : offsets[-1] + n] = tokens[start : start + n]
            offsets.append(offsets[-1] + n)
        worker.aux_hidden_states = [hidden[k] for k in worker.aux_layers]
        batch = SimpleNamespace(
            req_ids=[req_id for req_id, *_ in chunks],
            num_computed_prefill_tokens_np=np.array([start for _, start, _ in chunks]),
            num_scheduled_tokens=np.array([n for *_, n in chunks]),
            query_start_loc_np=np.array(offsets),
            input_ids=input_ids,
        )
        return worker.compute_prompt_token_id_logprobs(None, hidden[-1], batch, None)

    probe = SamplingParams(max_tokens=1, extra_args={"prl_activation_probe": mask})
    worker.add_request("p", 0, probe)
    worker.add_request("q", 1, SamplingParams(max_tokens=1))
    assert step([("p", 0, 4), ("q", 0, 5)]) == {}
    worker.remove_request("p")  # preempted: resent in full
    assert "p" not in worker.requests
    worker.add_request("p", 0, probe)
    assert step([("p", 0, 3), ("q", 5, 2)]) == {}
    assert step([("p", 3, 4)]) == {}
    out = step([("q", 7, 1), ("p", 7, 3)])
    assert out.keys() == {"p"} and not worker.requests

    scores = read_scores(numpy2base64(out["p"].numpy()))
    expected = {}
    for name, probe_module, indices in worker.probes:
        hidden_states = tuple(states[k] if k in indices else None for k in range(NUM_STATES))
        inputs = [(hidden_states, tokens, torch.tensor(mask, dtype=torch.bool))]
        for metric, (column, valid) in score_probe(name, probe_module, inputs).items():
            expected[metric] = [column[valid].sum().item(), valid.sum().item()]
    assert list(scores) == [
        "activation_probe/TokenProbe/0",
        "activation_probe/TokenProbe/1",
        "activation_probe/sample/first",
        "activation_probe/sample/count",
    ]
    assert {metric: value.tolist() for metric, value in scores.items()} == pytest.approx(expected, rel=1e-5)
