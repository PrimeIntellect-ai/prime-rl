---
name: bump-vllm
description: Bump vLLM in prime-rl - compare the wheels, check each backport against the release tag, refresh the pins vLLM drives, and validate parity and P/D on GPUs. Use when upgrading vLLM or reviewing a vLLM bump.
---

# Bump vLLM

prime-rl patches vLLM's private code in many places, and most of it fails only at runtime, on one
deployment shape. A green CI does not prove a bump.

This skill adds the vLLM steps to the shared method in [bump-deps](../SKILL.md). Read that first.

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

1. **Full suite**: apply the `gpu-ci` label to the PR. It runs every GPU test on Modal H100s, including
   `tests/unit/train/models/test_vllm_parity.py`. Compare the logprob differences with `main`, not only
   with the tolerances.
2. **Parity on B200**: run the same test on a B200 node. Kernels differ per architecture, so a Hopper
   pass says nothing about Blackwell.
3. **P/D probe on B200**: CI has no disaggregated deployment, so run the probe below.

The B200 cluster has a two-node dev reservation: set `partition = "dev"` and `account = "dev"` under
`[slurm]`, and export `SBATCH_RESERVATION=dev` before you submit.

### P/D probe

Serve a small MoE with `uv run inference`: one prefill and one decode node. Copy the `[deployment]`,
`[vllm]` and KV settings from the production RL config. The probe covers only the paths its config
turns on, so enable every option production uses (bidirectional KV transfer and its spill, sampling
masks, speculative decoding).

Send requests as the orchestrator does:

- Call `renderers.client.generate` with the production sampling. Pass the session in the
  `x-session-id` header: the router pins the session by it.
- Set `extra_args = {"prl_replay": True}` when `top_p` or `top_k` truncates. Without it, the response
  holds no replayed sampling support and the probe skips that path.
- Run at least three turns per session, with the previous turns in the prompt. Only a later turn reads
  KV back from decode.
- Between two turns, run the weight update from `src/prime_rl/orchestrator/clients.py`: `/pause` prefill,
  then decode (`mode=keep`, `clear_cache=false`), `/update_weights` on all engines, `/resume`. Send
  `weight_version` next to `weight_dir`: the endpoint requires it.

Find the roles by probing: prefill runs on the node that serves the router port. The order of
`scontrol show hostnames` does not tell you.

Pass means: every request succeeds in every turn, each completion token has a logprob and a support
row, and no engine log holds a `Traceback`.
