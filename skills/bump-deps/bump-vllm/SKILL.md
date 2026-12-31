---
name: bump-vllm
description: Bump vLLM in prime-rl - compare the wheels, check each backport against the release tag, refresh the pins vLLM drives, and validate on GPUs for each deployment path. Use when upgrading vLLM or reviewing a vLLM bump.
---

# Bump vLLM

prime-rl patches vLLM's private code in many places, and most of it fails only at runtime, on one
deployment shape. A green CI does not prove a bump.

## 1. Compare the wheels

```bash
gh release download v<old> --repo vllm-project/vllm -p 'vllm-*x86_64.whl' -D /tmp/vllm-old
gh release download v<new> --repo vllm-project/vllm -p 'vllm-*x86_64.whl' -D /tmp/vllm-new
uv run --no-project python -I skills/bump-deps/check_bump.py vllm /tmp/vllm-old/*.whl /tmp/vllm-new/*.whl
```

Audit every file it lists, not only `patches.py`. Trainer kernels and weight transports import vLLM too.

## 2. Check each backport against the tag

List the vLLM PRs that the code cites:

```bash
git grep -nE 'vllm(-project/vllm)?#[0-9]+|vllm/(pull|issues)/[0-9]+' -- src packages recipes tests pyproject.toml
```

For each merged PR, ask whether the release contains it:

```bash
sha=$(gh api repos/vllm-project/vllm/pulls/<pr> --jq 'select(.merged).merge_commit_sha')
gh api repos/vllm-project/vllm/compare/v<new>...$sha --jq .status
```

`behind` or `identical` means included. `diverged` or `ahead` means not included. Do not infer this from
dates: a PR merged before the release can miss its branch cut. Also read how the PR landed, because
the merged version can differ from the backport.

When vLLM ships its own version of something we vendor (kernels, a model), compare parity with the
trainer on both Hopper and Blackwell before you switch. Native code can match the trainer worse on one
of them.

## 3. Follow vLLM's pins

```bash
diff <(unzip -p /tmp/vllm-old/*.whl '*/METADATA' | grep ^Requires-Dist | sort) \
     <(unzip -p /tmp/vllm-new/*.whl '*/METADATA' | grep ^Requires-Dist | sort)
```

Move the packages that we pin too: torch, FlashInfer, `nvidia-cudnn-frontend` and `nvidia-cutlass-dsl`.
See their entries in [bump-deps](../SKILL.md).

## 4. Validate on GPUs

1. **GPU CI**: apply the `gpu-ci` label to the PR. It runs every GPU test on Modal, including
   `tests/unit/train/models/test_vllm_parity.py` on H100 and on B200. Kernels differ per architecture,
   so check both. Compare the logprob differences with `main`, not only with the tolerances.
2. **End-to-end runs**: CI covers few deployment shapes, and most patches fail only on one shape. Run
   a short `uv run rl` with a small model for each path that production uses:

| Path | Inference config |
|---|---|
| Deployment | `deployment.type`: `single_node`, `multi_node`, `disaggregated` (P/D) |
| P/D KV transfer | `bidirectional_kv_transfer`, with and without `spill_to_store` |
| KV cache offload | `kv_cache_offload.type`: `native` (CPU and disk tiers), `mooncake`; per P/D role too |
| Sparse attention | `hisparse`, on a DSA model |
| Weight broadcast | full weights, `weight_broadcast.sparse`, and a LoRA adapter (`trainer.model.lora`) |
| Sampling | `enable_return_sampling_mask` with truncated sampling, `vllm.speculative_config` |

Start each config from a recipe under `recipes/` that uses the path. A run covers only the paths its
config turns on. To find the request that fails, serve the config with `uv run inference` and send
requests by hand. Send them as the orchestrator does:

- Call `verifiers.v1.clients.generate.generate` with the production sampling. Pass the session in the
  `x-session-id` header: the router pins the session by it.
- Set `extra_args = {"prl_replay": True}` when `top_p` or `top_k` truncates. Without it, the response
  holds no replayed sampling support and the run skips that path.
- Run at least three turns per session, with the previous turns in the prompt. Only a later turn reads
  KV back from decode.
- Between two turns, pause and resume as a weight update in `src/prime_rl/orchestrator/clients.py` does:
  `/pause` prefill, then decode (`mode=keep`, `clear_cache=false`), then `/resume`. The update itself reads
  a version that a trainer has published, so check it with `tools/check_weight_update_bit_exact.py`.
- Find the roles by probing: prefill runs on the node that serves the router port. The order of
  `scontrol show hostnames` does not tell you.

A run passes when every request succeeds in every turn, each completion token has a logprob and a
support row, and no engine log holds a `Traceback`.
