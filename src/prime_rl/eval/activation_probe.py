"""A verifiers metric that scores a finished rollout with the engine's activation probes
(``prime_rl.inference.vllm.activation_probe``).

Plug it into an eval source with ``env.taskset.task.metrics.activation_probe = { fn =
"prime_rl.eval.activation_probe:activation_probe" }``, and pin the agent to the engine's token client so the trace holds
the token ids the model read: ``env.agent.client = { type = "train", base_url = "http://<engine>/v1" }``, with the
sampling repeated under ``env.agent.sampling`` (a pinned client does not inherit it).

Each trainable branch, without its last token, is sent back to the engine as a prompt, with its sampled tokens as the
mask. A metric is the mean over the rollout's masked tokens, or over its branches for a per-sample output, and is left
out when every mask is empty. Text only: images are not sent.
"""

import asyncio
import io
import json

import httpx
import numpy as np
import pybase64
from openai import AsyncOpenAI
from verifiers.v1.clients.base import build_async_openai


def read_scores(encoded: str) -> dict[str, np.ndarray]:
    """Each metric's ``[sum, count]`` from the engine's ``prompt_token_id_logprobs``."""
    names, _, values = np.load(io.BytesIO(pybase64.b64decode(encoded))).tobytes().partition(b"\n")
    return dict(zip(json.loads(names), np.frombuffer(values, np.float32).reshape(2, -1).T))


async def score_branch(
    openai: AsyncOpenAI, model: str, token_ids: np.ndarray, mask: np.ndarray
) -> dict[str, np.ndarray]:
    base = str(openai.base_url).rstrip("/").removesuffix("/v1")
    # The last token is left out: with it, a branch that fills the context leaves no room for the one generated token.
    body = {
        "model": model,
        "token_ids": token_ids[:-1].tolist(),
        "sampling_params": {
            "max_tokens": 1,
            "skip_reading_prefix_cache": True,
            "extra_args": {"prl_activation_probe": mask[:-1].astype(int).tolist()},
        },
    }
    response = await openai.post(f"{base}/inference/v1/generate", cast_to=httpx.Response, body=body)
    return read_scores(response.json()["prompt_token_id_logprobs"])


async def activation_probe(trace) -> dict[str, float]:
    config = trace.agent.config
    async with build_async_openai(config.client) as openai:
        branches = await asyncio.gather(
            *(
                score_branch(openai, config.model, branch.token_ids, branch.sampled_mask)
                for branch in trace.branches
                if branch.trainable
            )
        )
    totals = {}
    for scores in branches:
        for name, sum_and_count in scores.items():
            totals[name] = totals.get(name, 0) + sum_and_count
    return {name: float(total[0] / total[1]) for name, total in totals.items() if total[1]}
